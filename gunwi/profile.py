"""맨홀을 지나는 관로 종단면(지반·관저·관정·수위)."""
from functools import lru_cache

import numpy as np
import pandas as pd
from pyswmm import Output
from swmm.toolkit.shared_enum import NodeAttribute

from .runner import _template


@lru_cache(maxsize=4)
def topology(model):
    """노드 {이름: (관저고, 지반고 또는 None)}, 관로 {이름: (상류, 하류, 길이, 상류offset, 하류offset, 높이)}."""
    sec, nodes, links, geom = None, {}, {}, {}
    for line in _template(model):
        s = line.strip()
        if s.startswith('['):
            sec = s; continue
        t = s.split()
        if not t:
            continue
        if sec in ('[JUNCTIONS]', '[STORAGE]'):
            nodes[t[0]] = (float(t[1]), float(t[1]) + float(t[2]))
        elif sec == '[OUTFALLS]':
            nodes[t[0]] = (float(t[1]), None)
        elif sec == '[CONDUITS]':
            links[t[0]] = [t[1], t[2], float(t[3]), float(t[5]), float(t[6])]
        elif sec == '[XSECTIONS]':
            geom[t[0]] = float(t[2])
    for k, v in links.items():
        v.append(geom.get(k, 0.0))
    outs, ins = {}, {}
    for k, (a, b, *_) in links.items():
        outs.setdefault(a, []).append(k); ins.setdefault(b, []).append(k)
    return nodes, links, outs, ins


def path_through(model, node, up_m=300.0, down_m=800.0):
    """node를 지나는 경로. 상류는 가장 큰 관을 따라 up_m까지, 하류는 down_m 또는 방류구까지.
    반환: (노드 목록, 관로 목록) 상류 -> 하류 순서."""
    nodes, links, outs, ins = topology(model)
    down_n, down_l, cur, acc = [node], [], node, 0.0
    while outs.get(cur) and acc < down_m:
        l = max(outs[cur], key=lambda k: links[k][5])
        cur = links[l][1]
        if cur in down_n:
            break
        down_l.append(l); down_n.append(cur); acc += links[l][2]
    up_n, up_l, cur, acc = [], [], node, 0.0
    while ins.get(cur) and acc < up_m:
        l = max(ins[cur], key=lambda k: (links[k][5], links[k][2]))
        cur = links[l][0]
        if cur in up_n or cur in down_n:
            break
        up_l.append(l); up_n.append(cur); acc += links[l][2]
    return up_n[::-1] + down_n, up_l[::-1] + down_l


def profile_data(res, model, node_seq, link_seq, max_frames=120):
    """종단 형상과 시간별 수위. 반환 dict."""
    nodes, links, *_ = topology(model)
    x = np.concatenate([[0.0], np.cumsum([links[l][2] for l in link_seq])])
    inv = np.array([nodes[n][0] for n in node_seq])
    rim = np.array([nodes[n][1] if nodes[n][1] is not None else np.nan for n in node_seq])
    pipes = []  # (x0, x1, 관저0, 관저1, 높이)
    for i, l in enumerate(link_seq):
        a, b, L, o1, o2, h = links[l]
        pipes.append((x[i], x[i + 1], nodes[a][0] + o1, nodes[b][0] + o2, h, l))
    with Output(res.out_path) as out:
        heads = pd.DataFrame({n: out.node_series(n, NodeAttribute.HYDRAULIC_HEAD) for n in node_seq})
    step = max(1, len(heads) // max_frames)
    frames = heads.iloc[::step]
    return {'x': x, 'nodes': node_seq, 'links': link_seq, 'invert': inv, 'rim': rim, 'pipes': pipes,
            'heads': frames, 'max_head': heads.max().values, 't0': heads.index[0]}
