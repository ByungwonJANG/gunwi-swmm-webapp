"""간이 침수 추정: 맨홀 월류량을 지형(DTM) 위에 낮은 곳부터 채워 침수 범위·수심을 추정한다.

1D 모델(SWMM)은 맨홀에서 넘친 물이 지표로 흐르지 않고 사라지므로, 넘친 물 중 지표에 남는 비율(SURFACE_FRACTION)을
XP-SWMM 1D+2D 결과(2023-08-10, 계획홍수위 외수위)로 보정했다. 흐름 경로와 시간은 고려하지 않는 정적 추정이다.
"""
import heapq
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DTM_NPZ = ROOT / 'data' / 'terrain' / 'dtm_2m.npz'
DTM_ASC = ROOT / 'data' / 'terrain' / 'DTM_PCSWMM_2m_EPSG5187.asc'
SURFACE_FRACTION = 0.15   # 넘친 물 중 지표에 남는 비율. 2023-08-10 XP2D 침수면적으로 보정(+8%), 2024-07로 검증(−5%)
XP2D_NPZ = ROOT / 'data' / 'xp2d' / 'xp2d_dmax_on_dtm.npz'
XP2D_LAYERS = {'2023': 'XP-SWMM 1D+2D · 2023-08-10 (외수위 계획홍수위)',
               '2024': 'XP-SWMM 1D+2D · 2024-07-08~10 (외수위 계획홍수위)'}
DEPTH_MIN = 0.1           # 침수로 보는 최소 수심(m), XP2D 결과 집계 기준과 같음


def read_asc(path):
    head = {}
    with open(path) as f:
        for _ in range(6):
            k, v = f.readline().split()
            head[k.lower()] = float(v)
        a = np.loadtxt(f, dtype=np.float32)
    a[a == head['nodata_value']] = np.nan
    return a, head['xllcorner'], head['yllcorner'], head['cellsize']


@lru_cache(maxsize=1)
def dtm():
    """(표고 배열[행=북->남], 왼쪽 x, 위쪽 y, 셀 크기). 처음 한 번 asc를 npz로 바꿔 둔다."""
    if DTM_NPZ.exists():
        z = np.load(DTM_NPZ)
        return z['elev'], float(z['x0']), float(z['ytop']), float(z['cs'])
    a, x0, y0, cs = read_asc(DTM_ASC)
    ytop = y0 + a.shape[0] * cs
    np.savez_compressed(DTM_NPZ, elev=a, x0=x0, ytop=ytop, cs=cs)
    return a, x0, ytop, cs


def _cell(x, y, elev, x0, ytop, cs, search=6):
    """좌표 -> 가장 가까운 유효(건물·영역 밖이 아닌) 셀."""
    r, c = int((ytop - y) // cs), int((x - x0) // cs)
    nr, nc = elev.shape
    best = None
    for d in range(search + 1):
        for i in range(max(0, r - d), min(nr, r + d + 1)):
            for j in range(max(0, c - d), min(nc, c + d + 1)):
                if not np.isnan(elev[i, j]) and (best is None or (i - r) ** 2 + (j - c) ** 2 < best[0]):
                    best = ((i - r) ** 2 + (j - c) ** 2, i, j)
        if best:
            return best[1], best[2]
    return None


def _pool(elev, start, vol, cs, max_cells=60000):
    """start 셀에서 부피 vol(m3)를 낮은 셀부터 채운 웅덩이: (셀 목록, 수위)."""
    area = cs * cs
    nr, nc = elev.shape
    seen = {start}
    heap = [(float(elev[start]), start)]
    cells, z = [], []
    target = vol / area          # 채울 부피를 셀 면적으로 나눈 값 (m)
    n, s, zmax = 0, 0.0, -np.inf
    while heap and n < max_cells:
        e, rc = heapq.heappop(heap)
        if n and e >= zmax and n * e - s >= target:   # 지금 셀 높이까지 채우기 전에 부피가 다 참
            break
        cells.append(rc); z.append(e)
        n, s, zmax = n + 1, s + e, max(zmax, e)
        if n > 1 and n * zmax - s >= target:           # 낮은 곳으로 흘러 들어가 이미 다 참
            break
        r, c = rc
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            i, j = r + dr, c + dc
            if 0 <= i < nr and 0 <= j < nc and (i, j) not in seen and not np.isnan(elev[i, j]):
                seen.add((i, j))
                heapq.heappush(heap, (float(elev[i, j]), (i, j)))
    z = np.array(z)
    lo, hi = z.min(), z.max() + target  # 수위 L: sum(max(0, L - z)) = target 을 이분법으로
    for _ in range(40):
        mid = (lo + hi) / 2
        if np.clip(mid - z, 0, None).sum() < target:
            lo = mid
        else:
            hi = mid
    return cells, hi


def estimate(points, fraction=SURFACE_FRACTION):
    """points: [(x, y, 월류량 m3)] (EPSG:5187). 반환: 수심 격자(m, 마른 곳 0, 영역 밖 nan)."""
    elev, x0, ytop, cs = dtm()
    depth = np.where(np.isnan(elev), np.nan, 0.0).astype(np.float32)
    for x, y, v in sorted(points, key=lambda p: -p[2]):
        vol = v * fraction
        if vol < 1.0:
            continue
        start = _cell(x, y, elev, x0, ytop, cs)
        if start is None:
            continue
        cells, level = _pool(elev, start, vol, cs)
        for (i, j) in cells:
            d = level - elev[i, j]
            if d > depth[i, j]:
                depth[i, j] = d
    return depth


@lru_cache(maxsize=1)
def xp2d_layers():
    """XP2D 최대 침수심(DTM 격자로 옮긴 값) {키: 수심 격자}. tools/xp2d_to_npz.py로 만든 파일."""
    if not XP2D_NPZ.exists():
        return {}
    z = np.load(XP2D_NPZ)
    shape = dtm()[0].shape
    out = {}
    for k in XP2D_LAYERS:
        if f'{k}_idx' in z:
            g = np.zeros(shape, dtype=np.float32)
            g.flat[z[f'{k}_idx']] = z[f'{k}_d'].astype(np.float32)
            out[k] = g
    return out


# 수심 구간과 색 (순차 파랑, 진할수록 깊음)
DEPTH_CLASSES = [(0.1, 0.3, (157, 200, 247)), (0.3, 0.5, (81, 156, 237)),
                 (0.5, 1.0, (35, 112, 205)), (1.0, 99.0, (14, 61, 126))]


def to_overlay(depth, alpha=215):
    """수심 격자 -> (PNG data URI, 네 모서리 [lon, lat] 좌상·우상·우하·좌하). 침수 셀이 없으면 None."""
    import base64
    import io

    from PIL import Image
    from pyproj import Transformer
    wet = np.nan_to_num(depth) >= DEPTH_MIN
    if not wet.any():
        return None
    rows, cols = np.where(wet)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    d = np.nan_to_num(depth[r0:r1, c0:c1])
    img = np.zeros(d.shape + (4,), dtype=np.uint8)
    for lo, hi, rgb in DEPTH_CLASSES:
        m = (d >= lo) & (d < hi)
        img[m] = (*rgb, alpha)
    buf = io.BytesIO()
    Image.fromarray(img, 'RGBA').save(buf, format='PNG', optimize=True)
    _, x0, ytop, cs = dtm()
    xl, xr = x0 + c0 * cs, x0 + c1 * cs
    yt, yb = ytop - r0 * cs, ytop - r1 * cs
    tf = Transformer.from_crs('EPSG:5187', 'EPSG:4326', always_xy=True)
    corners = [list(tf.transform(x, y)) for x, y in ((xl, yt), (xr, yt), (xr, yb), (xl, yb))]
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode(), corners


def to_geojson_layers(depth, opacity=0.8):
    """수심 격자 -> 지도 레이어 목록 (수심 구간마다 GeoJSON 면 하나).

    같은 구간 셀을 한 줄씩 사각형으로 묶은 뒤 다각형 하나로 합친다(내부 경계선이 없어 이음매가 안 보임).
    이미지 레이어보다 브라우저에서 확실히 그려진다."""
    from pyproj import Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform as sh_transform
    from shapely.ops import unary_union
    d = np.nan_to_num(depth)
    if not (d >= DEPTH_MIN).any():
        return []
    _, x0, ytop, cs = dtm()
    tf = Transformer.from_crs('EPSG:5187', 'EPSG:4326', always_xy=True)
    layers = []
    for lo, hi, rgb in DEPTH_CLASSES:
        m = (d >= lo) & (d < hi)
        rects = []
        for r in np.flatnonzero(m.any(axis=1)):
            row = np.r_[False, m[r], False]
            edges = np.flatnonzero(row[1:] != row[:-1])
            for c0, c1 in zip(edges[::2], edges[1::2]):
                rects.append(box(x0 + c0 * cs, ytop - (r + 1) * cs, x0 + c1 * cs, ytop - r * cs))
        if not rects:
            continue
        shape = sh_transform(tf.transform, unary_union(rects).simplify(0.01))
        col = 'rgb(%d,%d,%d)' % rgb
        layers.append(dict(sourcetype='geojson', source={'type': 'Feature', 'geometry': mapping(shape), 'properties': {}},
                           type='fill', color=col, fill=dict(outlinecolor=col), opacity=opacity, below='traces'))
    return layers


def summary(depth, cs=None):
    cs = cs or dtm()[3]
    wet = depth >= DEPTH_MIN
    return {'area_m2': float(wet.sum() * cs * cs),
            'max_depth': float(np.nanmax(depth)) if np.any(depth > 0) else 0.0,
            'mean_depth': float(depth[wet].mean()) if wet.any() else 0.0,
            'volume_m3': float(np.nansum(depth[wet]) * cs * cs)}
