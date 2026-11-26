"""모델 좌표(EPSG:5187, 동부원점) -> 위경도, 관망 지도 데이터."""
import csv
from functools import lru_cache
from pathlib import Path

import pandas as pd
from pyproj import Transformer

from .runner import _template
from .scenarios import MODELS

_TF = Transformer.from_crs('EPSG:5187', 'EPSG:4326', always_xy=True)


@lru_cache(maxsize=4)
def network(model):
    """노드(위경도·종류)와 관로 선형(꼭짓점 포함 위경도 목록)."""
    sec, coords, verts, conduits, kind = None, {}, {}, {}, {}
    for line in _template(model):
        s = line.strip()
        if s.startswith('['):
            sec = s; continue
        t = s.split()
        if not t:
            continue
        if sec == '[COORDINATES]':
            coords[t[0]] = (float(t[1]), float(t[2]))
        elif sec == '[VERTICES]':
            verts.setdefault(t[0], []).append((float(t[1]), float(t[2])))
        elif sec in ('[CONDUITS]', '[PUMPS]'):
            conduits[t[0]] = (t[1], t[2])
        elif sec in ('[JUNCTIONS]', '[OUTFALLS]', '[STORAGE]'):
            kind[t[0]] = sec.strip('[]').lower()[:-1]
    names = list(coords)
    lon, lat = _TF.transform([coords[n][0] for n in names], [coords[n][1] for n in names])
    nodes = pd.DataFrame({'node': names, 'lon': lon, 'lat': lat, 'kind': [kind.get(n, '') for n in names]})
    links = {}
    for l, (a, b) in conduits.items():
        pts = [coords[a]] + verts.get(l, []) + [coords[b]]
        x, y = _TF.transform([p[0] for p in pts], [p[1] for p in pts])
        links[l] = (list(x), list(y))
    return nodes, links


@lru_cache(maxsize=4)
def outfall_tags(model):
    """방류구 -> 하천 측점(원본 TAG). 예: 군위교NO20+25(82.17)"""
    p = Path(MODELS[model]['inp']).with_name(Path(MODELS[model]['inp']).stem + '_tags.csv')
    if not p.exists():
        return {}
    with open(p, encoding='utf-8-sig') as f:
        return {r['웹앱이름']: r['태그'] for r in csv.DictReader(f) if r['구분'] == 'Node'}
