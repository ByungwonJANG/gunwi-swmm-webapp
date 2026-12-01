"""저장 호우 사상(scenarios.EVENTS)의 AWS 1분 강우와 위천 수위를 국내 PC에서 미리 받아 캐시에 저장.

사용법 (프로젝트 폴더에서):  python tools/prefetch_events.py
홍수통제소 API는 해외 서버에서 막혀 있어, 배포 앱은 여기서 저장한 data/aws_cache, data/hrfco_cache를 쓴다.
"""
import sys
import tomllib
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding='utf-8')
from gunwi.hrfco import STATION, water_level  # noqa: E402
from gunwi.kma import aws_minute_rain  # noqa: E402
from gunwi.scenarios import EVENTS  # noqa: E402

keys = tomllib.load(open(Path(__file__).resolve().parent.parent / '.streamlit' / 'secrets.toml', 'rb'))
for key, label, start, hours in EVENTS:
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(hours=hours) - pd.Timedelta(minutes=1)
    try:
        info = {}
        rain = aws_minute_rain(823, t0.to_pydatetime(), t1.to_pydatetime(), keys['KMA_APIHUB_KEY'], info)
        tot = sum(v for _, v in rain)
        s = pd.Series({t: v for t, v in rain})
        h1 = s.rolling(60).sum().max()
        wl = water_level(t0, t1 + pd.Timedelta(hours=4), keys['HRFCO_KEY'])
        print(f'{label}: 강우 {tot:.1f} mm, 최대 1시간 {h1:.1f} mm, 결측 {info.get("missing_min")}분 | '
              f'위천 최고 {wl.max():.2f} m (계획홍수위 {wl.max() - STATION["pfh"]:+.2f} m) at {wl.idxmax()}', flush=True)
    except Exception as e:
        print(f'{label}: 실패 - {e}', flush=True)
