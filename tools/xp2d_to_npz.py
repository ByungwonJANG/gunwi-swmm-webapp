"""XP-SWMM 2D 최대 침수심 격자(.asc, 2.5 m)를 웹앱 DTM 격자(2 m)로 옮겨 압축 저장.

사용법 (프로젝트 폴더에서):  python tools/xp2d_to_npz.py
입력: data/xp2d/Gunwi_Base_RO_BC_{2023,2024}_d_Max.asc  (이전 XP2D 작업 결과 복사본)
출력: data/xp2d/xp2d_dmax_on_dtm.npz  (수심 0.01 m 이상 셀만, 키 '{사상}_idx', '{사상}_d')
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')
from gunwi.inundation import DEPTH_MIN, XP2D_NPZ, dtm, read_asc  # noqa: E402

elev, x0, ytop, cs = dtm()
nr, nc = elev.shape
xc = x0 + (np.arange(nc) + 0.5) * cs
yc = ytop - (np.arange(nr) + 0.5) * cs
out = {}
for key in ('2023', '2024'):
    a, ax0, ay0, acs = read_asc(XP2D_NPZ.parent / f'Gunwi_Base_RO_BC_{key}_d_Max.asc')
    aytop = ay0 + a.shape[0] * acs
    ci = ((xc - ax0) // acs).astype(int)
    ri = ((aytop - yc) // acs).astype(int)
    ok_c, ok_r = (ci >= 0) & (ci < a.shape[1]), (ri >= 0) & (ri < a.shape[0])
    g = np.zeros((nr, nc), dtype=np.float32)
    g[np.ix_(ok_r, ok_c)] = np.nan_to_num(a[np.ix_(ri[ok_r], ci[ok_c])])
    idx = np.flatnonzero(g >= 0.01)
    out[f'{key}_idx'] = idx.astype(np.int32)
    out[f'{key}_d'] = g.flat[idx].astype(np.float16)
    print(f'{key}: 수심 {DEPTH_MIN} m 이상 {(g >= DEPTH_MIN).sum() * cs * cs:,.0f} m2, 최대 {g.max():.2f} m')
np.savez_compressed(XP2D_NPZ, **out)
print('->', XP2D_NPZ, f'{XP2D_NPZ.stat().st_size / 1024:.0f} KB')
