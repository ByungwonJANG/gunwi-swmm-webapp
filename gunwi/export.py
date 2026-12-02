"""시나리오 결과 내려받기: 맨홀·관로 CSV, 관망·침수 GeoJSON, 실행에 쓴 inp."""
import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .geo import network
from .inundation import to_geojson_layers
from .runner import node_xy
from .scenarios import MODELS


@lru_cache(maxsize=4)
def _maps(model):
    """(웹앱 이름 -> 원래 이름, 통합 관로 -> 원본 관로 목록 문자열)"""
    stem = Path(MODELS[model]['inp']).with_suffix('')
    back, merged = {}, {}
    p = Path(f'{stem}_name_map.csv')
    if p.exists():
        with open(p, encoding='utf-8-sig') as f:
            back = {r['웹앱이름']: r['원래이름'] for r in csv.DictReader(f)}
    p = Path(f'{stem}_merged.csv')
    if p.exists():
        with open(p, encoding='utf-8-sig') as f:
            merged = {r['통합관로']: r['원본관로'] for r in csv.DictReader(f)}
    return back, merged


def nodes_table(res):
    back, _ = _maps(res.params.model)
    nodes, _ = network(res.params.model)
    xy = node_xy(res.params.model)
    d = res.nodes.merge(nodes[['node', 'lon', 'lat']], on='node', how='left')
    return pd.DataFrame({
        '맨홀': d.node, '원본 이름': [back.get(n, n) for n in d.node],
        '종류': d.type.map({'junction': '맨홀', 'outfall': '방류구', 'storage': '저류지'}).fillna(d.type),
        'X(EPSG:5187)': [round(xy.get(n, (None, None))[0] or 0, 3) for n in d.node],
        'Y(EPSG:5187)': [round(xy.get(n, (None, None))[1] or 0, 3) for n in d.node],
        '경도': d.lon.round(7), '위도': d.lat.round(7),
        '바닥고(m)': d.invert.round(3), '맨홀 깊이(m)': d.depth_full.round(3),
        '지반고(m)': (d.invert + d.depth_full).round(3), '최대수심(m)': d.max_depth.round(3),
        '최대 유입량(㎥/s)': d.peak_inflow.round(4), '월류량(㎥)': d.flood_m3.round(1),
        '월류 시간(h)': d.flood_hr.round(2), '압력(만수) 시간(h)': d.surcharge_hr.round(2),
    }).sort_values('월류량(㎥)', ascending=False)


def links_table(res):
    back, merged = _maps(res.params.model)
    d = res.links
    return pd.DataFrame({
        '관로': d.link, '통합 전 원본 관로': [merged.get(l, back.get(l, l)) for l in d.link],
        '상류 맨홀': d['from'], '하류 맨홀': d['to'], '단면': d['shape'], '관 높이(m)': d.depth_full,
        '최대유량(㎥/s)': d.peak_flow.round(4), '최대유속(m/s)': d.peak_velocity.round(3),
        '최대수심(m)': d.peak_depth.round(3), '최대수심/관높이(%)': (d.depth_ratio * 100).round(1),
        '만관 시간(h)': d.full_hr.round(2), '압력류 시간(h)': d.surcharged_hr.round(2),
    }).sort_values('최대수심/관높이(%)', ascending=False)


def csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8-sig')   # 엑셀에서 한글이 깨지지 않게 BOM 포함


def network_geojson(res):
    """맨홀(점)·관로(선) + 결과 속성. QGIS에서 바로 열 수 있음 (WGS84)."""
    nodes, links = network(res.params.model)
    nt = nodes_table(res).set_index('맨홀')
    lt = links_table(res).set_index('관로')
    feats = []
    for n, r in nt.iterrows():
        if pd.notna(r['경도']):
            props = {'맨홀': n, **{k: (None if pd.isna(v) else v) for k, v in r.items() if k not in ('경도', '위도')}}
            feats.append({'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [r['경도'], r['위도']]},
                          'properties': props})
    for l, r in lt.iterrows():
        if l in links:
            xs, ys = links[l]
            feats.append({'type': 'Feature',
                          'geometry': {'type': 'LineString', 'coordinates': [[round(x, 7), round(y, 7)] for x, y in zip(xs, ys)]},
                          'properties': {'관로': l, **{k: (None if pd.isna(v) else v) for k, v in r.items()}}})
    return json.dumps({'type': 'FeatureCollection', 'features': feats}, ensure_ascii=False).encode('utf-8')


def inund_geojson(res):
    """간이 침수 추정 범위 (수심 구간별 다각형, WGS84). 침수가 없으면 None."""
    if getattr(res, 'inund', None) is None:
        return None
    feats = []
    for layer in to_geojson_layers(res.inund):
        f = dict(layer['source'])
        rgb = layer['color']
        f['properties'] = {'수심구간': _class_name(rgb)}
        feats.append(f)
    if not feats:
        return None
    return json.dumps({'type': 'FeatureCollection', 'features': feats}, ensure_ascii=False).encode('utf-8')


def _class_name(color):
    from .inundation import DEPTH_CLASSES
    for lo, hi, rgb in DEPTH_CLASSES:
        if color == 'rgb(%d,%d,%d)' % rgb:
            return f'{lo:g}~{hi:g} m' if hi < 50 else f'{lo:g} m 이상'
    return ''


def inp_bytes(res):
    p = os.path.join(res.workdir, 'model.inp')
    return open(p, 'rb').read() if os.path.exists(p) else None
