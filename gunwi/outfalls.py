"""하천에 연결된 방류구와 하천 수위의 관계 (하천 종단 방향)."""
from functools import lru_cache

import numpy as np
import pandas as pd
from pyswmm import Output
from swmm.toolkit.shared_enum import LinkAttribute, NodeAttribute

from .runner import _template
from .scenarios import STAGE_RIVER, STATIONS

OPEN, CLOSED, DRY = '열림', '닫힘', '흐름 없음'


@lru_cache(maxsize=4)
def outfall_table(model):
    """고정수위(하천 연결) 방류구 표: 이름, 하천, 측점, 계획홍수위, 관저고, 관 높이, 방류관, 앞 맨홀, 하천 거리(m)."""
    sec, outf, cond, geom, xy = None, {}, {}, {}, {}
    for line in _template(model):
        s = line.strip()
        if s.startswith('['):
            sec = s; continue
        t = s.split()
        if not t:
            continue
        if sec == '[OUTFALLS]' and t[2] == 'FIXED':
            outf[t[0]] = (float(t[1]), float(t[3]))
        elif sec == '[CONDUITS]':
            cond[t[0]] = (t[1], t[2])
        elif sec == '[XSECTIONS]':
            geom[t[0]] = float(t[2])
        elif sec == '[COORDINATES]':
            xy[t[0]] = (float(t[1]), float(t[2]))
    st_name = {s: n for n, s, _ in STATIONS}
    rows = []
    for o, (inv, stage) in outf.items():
        link = next((k for k, (a, b) in cond.items() if b == o), None)
        if link is None:
            continue
        rows.append({'outfall': o, 'river': STAGE_RIVER.get(stage, 'sinan'), 'station': st_name.get(stage, ''),
                     'plan': stage, 'invert': inv, 'height': geom.get(link, 0.0), 'link': link,
                     'up_node': cond[link][0], 'mx': xy[o][0], 'my': xy[o][1]})
    df = pd.DataFrame(rows)
    df['chain'] = np.nan
    stations = {}
    for river, g in df.groupby('river'):
        # 측점(같은 계획홍수위 방류구들의 중심)을 계획홍수위 낮은 순(하류 -> 상류)으로 잇고, 방류구를 그 선에 투영
        cen = g.groupby('plan')[['mx', 'my']].mean().sort_index()
        pts = cen.values
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        stations[river] = pd.DataFrame({'plan': cen.index, 'chain': seg,
                                        'station': [st_name.get(s, '') for s in cen.index]})
        for i, r in g.iterrows():
            best = (np.inf, 0.0)
            for k in range(len(pts) - 1):
                a, b = pts[k], pts[k + 1]
                ab = b - a
                u = np.clip(np.dot((r.mx, r.my) - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
                d = np.hypot(*((a + u * ab) - (r.mx, r.my)))
                if d < best[0]:
                    best = (d, seg[k] + u * np.hypot(*ab))
            df.loc[i, 'chain'] = best[1] if len(pts) > 1 else 0.0
    return df.sort_values(['river', 'chain']).reset_index(drop=True), stations


def outfall_series(res, river, max_frames=120):
    """한 하천의 방류구별 시간 자료: 하천 수위, 관 속 수위(앞 맨홀), 방류 유량, 수문 상태."""
    tbl, stations = outfall_table(res.params.model)
    g = tbl[tbl.river == river].reset_index(drop=True)
    with Output(res.out_path) as out:
        inside = pd.DataFrame({r.outfall: out.node_series(r.up_node, NodeAttribute.HYDRAULIC_HEAD)
                               for r in g.itertuples()})
        flow = pd.DataFrame({r.outfall: out.link_series(r.link, LinkAttribute.FLOW_RATE) for r in g.itertuples()})
    times = inside.index
    roff = res.river
    if roff is None:
        off = pd.Series(np.nan, index=times)
    else:
        col = roff[river] if isinstance(roff, pd.DataFrame) else roff
        off = col.reindex(col.index.union(times)).interpolate('time').reindex(times)
    step = max(1, len(times) // max_frames)
    sel = times[::step]
    river_st = pd.DataFrame({r.outfall: r.plan + off.loc[sel].values for r in g.itertuples()}, index=sel)
    st_line = pd.DataFrame({p: p + off.loc[sel].values for p in stations[river].plan}, index=sel)
    inside, flow = inside.loc[sel], flow.loc[sel]
    status = pd.DataFrame(DRY, index=sel, columns=g.outfall)
    status[flow.abs() > 1e-4] = OPEN
    status[(flow.abs() <= 1e-4) & (river_st > inside + 1e-3) & (inside > g.set_index('outfall').invert + 0.01)] = CLOSED
    return {'table': g, 'stations': stations[river], 'times': sel, 't0': times[0],
            'river_stage': river_st, 'station_stage': st_line, 'inside': inside, 'flow': flow, 'status': status}
