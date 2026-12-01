"""홍수통제소 하천 수위 (위천 군위군(사직리) 수위관측소)."""
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .kma import KmaError, _get

# 대상지에서 1.1 km, 군위읍 서부리 군위체육공원 (위천 본류). 홍수통제소 waterlevel/info 조회값
STATION = {'code': '2008653', 'name': '군위군(사직리)', 'gdt': 72.816, 'pfh': 7.97,
           'attwl': 5.0, 'wrnwl': 6.0, 'lon': 128.56139, 'lat': 36.24}
# 관측소 계획홍수위 표고 = 72.816 + 7.97 = 80.79 m (모델 위천 측점: 위천교 80.44 ~ 서부보 81.25 사이)
_API = 'https://api.hrfco.go.kr/{key}/waterlevel/list/10M/{code}/{t0}/{t1}.json'
CACHE_DIR = Path(__file__).resolve().parent.parent / 'data' / 'hrfco_cache'


def _day(code, day, key):
    """하루(00:00~24:00) 10분 수위 {시각: 수위 m}. 이틀 지난 자료는 파일 캐시."""
    f = CACHE_DIR / f'{code}_{day:%Y%m%d}.json'
    if f.exists():
        return {pd.Timestamp(k): v for k, v in json.loads(f.read_text()).items()}
    if not key:
        raise KmaError('홍수통제소 인증키(HRFCO_KEY)가 없습니다')
    t0 = datetime.combine(day, datetime.min.time())
    url = _API.format(key=key, code=code, t0=f'{t0:%Y%m%d%H%M}', t1=f'{t0 + timedelta(days=1):%Y%m%d%H%M}')
    r = _get(url, params=None)
    try:
        content = r.json().get('content', [])
    except Exception:
        raise KmaError(f'하천 수위 요청 실패 ({r.status_code}): {r.text[:200]}')
    rows = {pd.Timestamp(x['ymdhm']): float(x['wl']) for x in content if str(x.get('wl', '')).strip()}
    if rows and t0 + timedelta(days=1) < datetime.now() - timedelta(days=2):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({k.isoformat(): v for k, v in sorted(rows.items())}))
    return rows


def water_level(start, end, key, code=STATION['code']):
    """start~end 10분 수위(관측소 영점 기준 m) Series."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows, d = {}, start.normalize()
    while d <= end:
        rows.update(_day(code, d.date(), key))
        d += pd.Timedelta(days=1)
    if not rows:  # 관측소 자료가 없는 기간 (예: 2022년 이전)
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    s = pd.Series(rows, dtype=float).sort_index()
    return s[(s.index >= start - pd.Timedelta(hours=1)) & (s.index <= end + pd.Timedelta(hours=1))]


def plan_offset(start, end, key):
    """위천 수위를 계획홍수위 대비 값(m)으로: 수위 - 관측소 계획홍수위. [(시각, m), ...]"""
    s = water_level(start, end, key)
    if s.empty:
        raise KmaError(f"{STATION['name']} 관측소에 {start:%Y-%m-%d} 전후 수위 자료가 없습니다")
    return [(t.to_pydatetime(), v - STATION['pfh']) for t, v in s.items()]
