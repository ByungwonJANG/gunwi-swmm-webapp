"""시나리오 조건으로 inp를 고쳐 SWMM(PySWMM)을 실행하고 결과를 정리한다."""
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd
from pyswmm import Links, Nodes, Output, Simulation
from swmm.toolkit.shared_enum import LinkAttribute, NodeAttribute, SystemAttribute

from .scenarios import MODELS, MODES, RAINS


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

    def describe(self):
        r = (self.custom_label or '외부 강우') if self.custom_rain else RAINS[self.rain].label
        return (f"{MODELS[self.model]['label']} · {r} · 강우×{self.rain_factor:g} · "
                f"불투수 {self.imperv_delta:+g}%p · 조도×{self.rough_factor:g}")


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


def build_inp(p: Params) -> str:
    """템플릿 inp에 시나리오 조건을 반영한 텍스트."""
    step = MODES[p.mode]['step']
    if p.custom_rain:
        t0, t1 = p.custom_rain[0][0], p.custom_rain[-1][0]
        start = t0.strftime('%m/%d/%Y %H:%M:%S')
        end = (t1 + pd.Timedelta(hours=3)).strftime('%m/%d/%Y %H:%M:%S')
        dt = int((p.custom_rain[1][0] - t0).total_seconds() // 60) if len(p.custom_rain) > 1 else 60
        series, fmt, interval = 'CUSTOM', 'INTENSITY', f'{dt // 60:02d}:{dt % 60:02d}'
    else:
        r = RAINS[p.rain]
        start, end, series, fmt, interval = r.start, r.end, r.key, 'VOLUME', r.interval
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
    return Result(p, elapsed, work, kpi, nodes, links, sysdf, warns)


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
