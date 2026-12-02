"""시나리오 조건으로 inp를 고쳐 SWMM(PySWMM)을 실행하고 결과를 정리한다."""
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
from pyswmm import Links, Nodes, Output, Simulation
from swmm.toolkit.shared_enum import LinkAttribute, NodeAttribute, SystemAttribute

from .inundation import estimate, summary
from .scenarios import MODELS, MODES, RAINS, RIVERS, STAGE_RIVER, STATIONS


@dataclass
class Params:
    model: str = 'base'
    rain: str = 'T50'
    rain_factor: float = 1.0      # 강우 할증 배율 (기후변화)
    imperv_delta: float = 0.0     # 불투수율 가감 (%p, 도시화)
    rough_factor: float = 1.0     # 관 조도계수 배율 (노후화)
    mode: str = 'fast'
    custom_rain: list = None      # [(datetime, mm/hr), ...] 외부(API) 강우. 있으면 rain 대신 사용
    custom_label: str = ''
    # 하천 수위 조건 (scenarios.RIVER_MODES). 수위는 각 방류구 계획홍수위 기준 차이(m)로 정의
    river_mode: str = 'plan'
    river_base: float = -3.0      # 가상: 평상시 수위 (두 하천 공통)
    river_peak: float = -0.5      # 가상: 위천 본류 첨두 수위
    river_lag: float = 4.0        # 가상: 위천 본류 첨두 시각 (강우 첨두 후, 시간)
    sinan_peak: float = -0.5      # 가상: 신안천 첨두 수위
    sinan_lag: float = 1.0        # 가상: 신안천 첨두 시각
    river_obs: list = None        # 실측: [(datetime, 계획홍수위 기준 m), ...] 두 하천 공통
    river_label: str = ''

    def river_text(self):
        if self.river_mode == 'synthetic':
            return (f'하천 가상(위천 {self.river_peak:+g} m +{self.river_lag:g} h, '
                    f'신안천 {self.sinan_peak:+g} m +{self.sinan_lag:g} h)')
        if self.river_mode == 'observed':
            return f'하천 실측(위천) + 가상(신안천 {self.sinan_peak:+g} m +{self.sinan_lag:g} h)'
        return '하천 ' + ('계획홍수위' if self.river_mode == 'plan' else '자유방류')

    def describe(self):
        r = (self.custom_label or '외부 강우') if self.custom_rain else RAINS[self.rain].label
        return (f"{MODELS[self.model]['label']} · {r} · 강우×{self.rain_factor:g} · "
                f"불투수 {self.imperv_delta:+g}%p · 조도×{self.rough_factor:g} · {self.river_text()}")


@dataclass
class Result:
    params: Params
    elapsed: float
    workdir: str
    kpi: dict
    nodes: pd.DataFrame           # 노드별 요약
    links: pd.DataFrame           # 관로별 요약
    system: pd.DataFrame          # 시간별 강우·유출·방류·월류
    warnings: list = field(default_factory=list)
    river: pd.DataFrame = None    # 하천 수위 (계획홍수위 기준 m), 열 = wicheon/sinan. 자유방류면 None
    inund: np.ndarray = None      # 간이 침수 추정 수심 격자 (gunwi.inundation, DTM 2 m)

    @property
    def out_path(self):
        return os.path.join(self.workdir, 'model.out')


@lru_cache(maxsize=4)
def _template(model):
    return open(MODELS[model]['inp'], encoding='ascii').read().splitlines()


@lru_cache(maxsize=4)
def link_geom(model):
    """관로별 단면 높이(m)·형상 (XSECTIONS)."""
    out, sec = {}, None
    for line in _template(model):
        s = line.strip()
        if s.startswith('['):
            sec = s; continue
        t = s.split()
        if sec == '[XSECTIONS]' and t:
            out[t[0]] = (float(t[2]), t[1])
    return out


def _rain_setup(p: Params):
    """(시작, 끝 'MM/DD/YYYY HH:MM:SS', 시계열 이름, 형식, 기록간격 'HH:MM', 간격 분)"""
    if p.custom_rain:
        t0, t1 = p.custom_rain[0][0], p.custom_rain[-1][0]
        dt = int((p.custom_rain[1][0] - t0).total_seconds() // 60) if len(p.custom_rain) > 1 else 60
        return (t0.strftime('%m/%d/%Y %H:%M:%S'), (t1 + pd.Timedelta(hours=3)).strftime('%m/%d/%Y %H:%M:%S'),
                'CUSTOM', 'INTENSITY', f'{dt // 60:02d}:{dt % 60:02d}', dt)
    r = RAINS[p.rain]
    h, m = map(int, r.interval.split(':'))
    return r.start, r.end, r.key, 'VOLUME', r.interval, h * 60 + m


@lru_cache(maxsize=32)
def _builtin_rain(model, key, interval_min):
    """모델 내장 강우 시계열 -> 강우강도(mm/hr) Series."""
    sec, rows = None, {}
    for line in _template(model):
        s = line.strip()
        if s.startswith('['):
            sec = s; continue
        t = s.split()
        if sec == '[TIMESERIES]' and len(t) == 4 and t[0] == key:
            rows[pd.Timestamp(f'{t[1]} {t[2]}')] = float(t[3]) * 60 / interval_min
    return pd.Series(rows).sort_index()


def rain_intensity(p: Params) -> pd.Series:
    if p.custom_rain:
        return pd.Series({pd.Timestamp(t): v for t, v in p.custom_rain}).sort_index() * p.rain_factor
    *_, key, _, _, dt = _rain_setup(p)
    return _builtin_rain(p.model, key, dt) * p.rain_factor


def river_offset(p: Params):
    """하천 수위(계획홍수위 기준 m)의 10분 간격 DataFrame, 열 = 하천(wicheon, sinan). 자유방류면 None.

    방류구 수위 = 그 방류구 측점의 계획홍수위 + 이 값 (하천별 수면을 계획홍수위 기울기대로 평행이동)."""
    start, end, *_ = _rain_setup(p)
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq='10min')
    if p.river_mode == 'free':
        return None
    if p.river_mode == 'plan':
        return pd.DataFrame({r: 0.0 for r in RIVERS}, index=idx)
    # 가상 수문곡선: 강우 1시간 이동평균 첨두 + 하천별 지연시간에 첨두. 상승 폭 4시간, 하강 폭 8시간
    rain = rain_intensity(p)
    rain = rain.reindex(pd.date_range(rain.index[0], rain.index[-1], freq='1min')).ffill().fillna(0)
    t_rain = rain.rolling('60min').mean().idxmax()
    out = {}
    for r, peak, lag in (('wicheon', p.river_peak, p.river_lag), ('sinan', p.sinan_peak, p.sinan_lag)):
        dh = np.asarray((idx - (t_rain + pd.Timedelta(hours=lag))).total_seconds() / 3600)
        shape = np.exp(-(dh / np.where(dh >= 0, 8.0, 4.0)) ** 2)
        out[r] = p.river_base + (peak - p.river_base) * shape
    if p.river_mode == 'observed':  # 위천 = 관측소 실측 (신안천은 관측소가 없어 가상 유지)
        if not p.river_obs:
            raise ValueError('실측 하천 수위 자료가 없습니다')
        s = pd.Series({pd.Timestamp(t): v for t, v in p.river_obs}).sort_index()
        out['wicheon'] = s.reindex(s.index.union(idx)).interpolate('time').ffill().bfill().reindex(idx).values
    return pd.DataFrame(out, index=idx)


def _stage_river(stage):
    """방류구 고정수위 -> 하천 (측점 계획홍수위와 같은 값). 목록에 없으면 가까운 측점."""
    return STAGE_RIVER.get(stage) or min(STATIONS, key=lambda s: abs(s[1] - stage))[2]


def build_inp(p: Params) -> str:
    """템플릿 inp에 시나리오 조건을 반영한 텍스트."""
    step = MODES[p.mode]['step']
    start, end, series, fmt, interval, dt = _rain_setup(p)
    roff = river_offset(p) if p.river_mode != 'plan' else None
    river_ts = {}   # 계획홍수위 -> 시계열 이름
    (sd, st), (ed, et) = start.split(), end.split()
    opts = {
        'START_DATE': sd, 'START_TIME': st, 'REPORT_START_DATE': sd, 'REPORT_START_TIME': st,
        'END_DATE': ed, 'END_TIME': et, 'REPORT_STEP': '00:05:00', 'WET_STEP': f'00:{interval[-2:]}:00'
        if interval.startswith('00') else '00:05:00',
        'ROUTING_STEP': str(step), 'LENGTHENING_STEP': str(step), 'VARIABLE_STEP': '0',
        'THREADS': str(min(4, os.cpu_count() or 1)),
    }
    out, sec, seen = [], None, set()
    for line in _template(p.model):
        s = line.strip()
        if s.startswith('['):
            if sec == '[OPTIONS]':
                out += [f'{k:<20} {v}' for k, v in opts.items() if k not in seen]
            if sec == '[TIMESERIES]' and p.custom_rain:
                out += [f'CUSTOM  {t:%m/%d/%Y %H:%M}  {v:.3f}' for t, v in p.custom_rain]
                out.append(f'CUSTOM  {p.custom_rain[-1][0] + pd.Timedelta(minutes=dt):%m/%d/%Y %H:%M}  0')
            if sec == '[TIMESERIES]' and roff is not None:
                for stage, name_ in river_ts.items():
                    col = roff[_stage_river(stage)]
                    out += [f'{name_}  {t:%m/%d/%Y %H:%M}  {stage + v:.3f}' for t, v in col.items()]
            sec = s
            out.append(line)
            if sec == '[REPORT]':
                out += ['INPUT NO', 'CONTROLS NO', 'SUBCATCHMENTS NONE', 'NODES ALL', 'LINKS ALL']
            continue
        t = s.split()
        if not t:
            out.append(line); continue
        if sec == '[OPTIONS]' and t[0] in opts:
            seen.add(t[0]); out.append(f'{t[0]:<20} {opts[t[0]]}'); continue
        if sec == '[OUTFALLS]' and t[2] == 'FIXED' and p.river_mode != 'plan':
            gated = t[4] if len(t) > 4 else 'NO'
            if p.river_mode == 'free':
                out.append(f'{t[0]}  {t[1]}  FREE  {gated}')
            else:
                stage = float(t[3])
                name_ = river_ts.setdefault(stage, f'RIV_{round(stage * 100)}')
                out.append(f'{t[0]}  {t[1]}  TIMESERIES  {name_}  {gated}')
            continue
        if sec == '[RAINGAGES]':
            out.append(f'{t[0]}  {fmt}  {interval}  {p.rain_factor:g}  TIMESERIES  {series}'); continue
        if sec == '[SUBCATCHMENTS]' and p.imperv_delta:
            t[4] = f'{min(100.0, max(0.0, float(t[4]) + p.imperv_delta)):.2f}'
            out.append('  '.join(t)); continue
        if sec == '[CONDUITS]' and p.rough_factor != 1:
            t[4] = f'{float(t[4]) * p.rough_factor:.4f}'
            out.append('  '.join(t)); continue
        if sec == '[REPORT]':
            continue
        out.append(line)
    if sec == '[TIMESERIES]' and p.custom_rain:  # TIMESERIES가 마지막 섹션인 경우 대비
        raise RuntimeError('TIMESERIES 섹션 뒤에 다른 섹션이 있어야 합니다')
    return '\n'.join(out) + '\n'


def _parse_rpt(path):
    txt = open(path, encoding='ascii', errors='replace').read()
    num = lambda pat: float(m.group(1)) if (m := re.search(pat, txt)) else float('nan')
    errs = [m for m in txt.splitlines() if m.strip().startswith(('ERROR', 'WARNING'))]
    ce = re.findall(r'Continuity Error \(%\) \.+\s+(-?[\d.]+)', txt)
    return {
        'rain_mm': num(r'Total Precipitation \.+\s+[\d.]+\s+([\d.]+)'),
        'runoff_mm': num(r'Surface Runoff \.+\s+[\d.]+\s+([\d.]+)'),
        'infil_mm': num(r'Infiltration Loss \.+\s+[\d.]+\s+([\d.]+)'),
        'flood_m3': num(r'Flooding Loss \.+\s+[\d.]+\s+([\d.]+)') * 1e3,
        'outflow_m3': num(r'External Outflow \.+\s+[\d.]+\s+([\d.]+)') * 1e3,
        'cont_runoff': float(ce[0]) if ce else float('nan'),
        'cont_flow': float(ce[1]) if len(ce) > 1 else float('nan'),
    }, errs


def run(p: Params, progress=None) -> Result:
    """시나리오 실행. progress(0~1) 콜백으로 진행률 전달."""
    work = tempfile.mkdtemp(prefix='gunwi_')
    inp = os.path.join(work, 'model.inp')
    open(inp, 'w', encoding='ascii').write(build_inp(p))
    t0 = time.time()
    node_rows, link_rows = [], []
    geom = link_geom(p.model)
    with Simulation(inp) as sim:
        sim.step_advance(900)
        for _ in sim:
            if progress:
                progress(sim.percent_complete)
        for n in Nodes(sim):
            s = n.statistics
            node_rows.append({
                'node': n.nodeid, 'type': 'outfall' if n.is_outfall() else 'storage' if n.is_storage() else 'junction',
                'invert': n.invert_elevation, 'depth_full': n.full_depth,
                'max_depth': s['max_depth'], 'peak_inflow': s['peak_total_inflow'],
                'flood_m3': s['flooding_volume'], 'flood_hr': s['flooding_duration'],
                'surcharge_hr': s['surcharge_duration'],
            })
        for l in Links(sim):
            if not l.is_conduit():
                continue
            s = l.conduit_statistics
            link_rows.append({
                'link': l.linkid, 'from': l.inlet_node, 'to': l.outlet_node, 'depth_full': geom[l.linkid][0], 'shape': geom[l.linkid][1],
                'peak_flow': s['peak_flow'], 'peak_velocity': s['peak_velocity'], 'peak_depth': s['peak_depth'],
                'full_hr': s['time_full_flow'], 'surcharged_hr': s['time_surcharged'],
            })
    elapsed = time.time() - t0
    nodes, links = pd.DataFrame(node_rows), pd.DataFrame(link_rows)
    links['depth_ratio'] = (links['peak_depth'] / links['depth_full']).clip(upper=1.0)

    with Output(os.path.join(work, 'model.out')) as out:
        sysdf = pd.DataFrame({
            'rain_mmhr': out.system_series(SystemAttribute.RAINFALL),
            'runoff_cms': out.system_series(SystemAttribute.RUNOFF_FLOW),
            'flood_cms': out.system_series(SystemAttribute.FLOOD_LOSSES),
            'outflow_cms': out.system_series(SystemAttribute.OUTFALL_FLOWS),
        })
    rpt, warns = _parse_rpt(os.path.join(work, 'model.rpt'))
    flooded = nodes[nodes.flood_m3 > 0.5]
    top = flooded.sort_values('flood_m3', ascending=False).head(1)
    kpi = {
        **rpt,
        'flood_nodes': len(flooded),
        'top_flood_node': top.node.iloc[0] if len(top) else '-',
        'top_flood_m3': float(top.flood_m3.iloc[0]) if len(top) else 0.0,
        'peak_outflow_cms': float(sysdf.outflow_cms.max()),
        'peak_outflow_time': sysdf.outflow_cms.idxmax(),
        'peak_flood_cms': float(sysdf.flood_cms.max()),
        'full_links': int((links.surcharged_hr > 0).sum()),
        'n_links': len(links),
        'elapsed': elapsed,
    }
    # 간이 침수 추정: 맨홀 월류량을 지형에 채움 (계산 0.1초 남짓)
    xy = node_xy(p.model)
    pts = [(*xy[n], v) for n, v in zip(nodes.node, nodes.flood_m3) if v > 0.5 and n in xy]
    inund = estimate(pts)
    s = summary(inund)
    kpi.update(inund_area=s['area_m2'], inund_max=s['max_depth'], inund_vol=s['volume_m3'])
    return Result(p, elapsed, work, kpi, nodes, links, sysdf, warns, river=river_offset(p), inund=inund)


@lru_cache(maxsize=4)
def node_xy(model):
    """노드 좌표 (EPSG:5187)."""
    sec, out = None, {}
    for line in _template(model):
        s = line.strip()
        if s.startswith('['):
            sec = s; continue
        t = s.split()
        if sec == '[COORDINATES]' and t:
            out[t[0]] = (float(t[1]), float(t[2]))
    return out


def node_series(res: Result, node: str) -> pd.DataFrame:
    with Output(res.out_path) as out:
        return pd.DataFrame({
            'depth_m': out.node_series(node, NodeAttribute.INVERT_DEPTH),
            'head_m': out.node_series(node, NodeAttribute.HYDRAULIC_HEAD),
            'inflow_cms': out.node_series(node, NodeAttribute.TOTAL_INFLOW),
            'flood_cms': out.node_series(node, NodeAttribute.FLOODING_LOSSES),
        })


def link_series(res: Result, link: str) -> pd.DataFrame:
    with Output(res.out_path) as out:
        return pd.DataFrame({
            'flow_cms': out.link_series(link, LinkAttribute.FLOW_RATE),
            'depth_m': out.link_series(link, LinkAttribute.FLOW_DEPTH),
            'velocity_ms': out.link_series(link, LinkAttribute.FLOW_VELOCITY),
            'capacity': out.link_series(link, LinkAttribute.CAPACITY),
        })
