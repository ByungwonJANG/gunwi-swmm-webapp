"""기상청 자료 연동: AWS 1분 강우(기상청 API허브), 단기예보 강수량(공공데이터포털)."""
import math
import re
from datetime import datetime, timedelta
from pathlib import Path

import requests

# 대상지 주변 방재기상관측(AWS) 지점 (기상청 API허브 stn_inf.php?inf=AWS 조회 결과)
AWS_STATIONS = {
    823: {'name': '군위', 'lon': 128.55577, 'lat': 36.24934, 'addr': '군위읍 내량리 (대상지 내)'},
    807: {'name': '의흥', 'lon': 128.69318, 'lat': 36.17966, 'addr': '의흥면 수서리'},
    847: {'name': '소보', 'lon': 128.46637, 'lat': 36.27623, 'addr': '소보면 위성리'},
}
GUNWI_LONLAT = (128.5728, 36.2425)   # 군위읍 중심
_AWS_MIN = 'https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-aws2_min'
_VILAGE = 'https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst'


class KmaError(RuntimeError):
    pass


def _get(url, params, tries=3, timeout=120):
    """공공 API는 가끔 느리거나 504를 주므로 잠시 쉬었다 다시 시도."""
    import time
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code < 500:
                return r
            last = f'HTTP {r.status_code}'
        except requests.RequestException as e:
            last = type(e).__name__
        time.sleep(2 * (i + 1))
    host = url.split('/')[2]
    who = '홍수통제소' if 'hrfco' in host else '기상청' if 'kma' in host else '공공데이터포털'
    raise KmaError(f'{who} 서버가 응답하지 않습니다 ({host}, {last}). 잠시 후 다시 시도해 주세요.')


CACHE_DIR = Path(__file__).resolve().parent.parent / 'data' / 'aws_cache'


def _aws_block(stn, t0, key):
    """t0부터 6시간(360분) AWS 1분 자료의 일누적강우 {시각: RN-DAY}. 이틀 지난 자료는 파일 캐시."""
    f = CACHE_DIR / f'{stn}_{t0:%Y%m%d%H}.csv'
    if f.exists():
        return {datetime.strptime(a, '%Y%m%d%H%M'): float(b)
                for a, b in (l.split(',') for l in f.read_text().split())}
    if not key:
        raise KmaError('기상청 API허브 인증키(KMA_APIHUB_KEY)가 없습니다')
    t1 = t0 + timedelta(hours=6) - timedelta(minutes=1)
    r = _get(_AWS_MIN, params={
        'tm1': f'{t0:%Y%m%d%H%M}', 'tm2': f'{t1:%Y%m%d%H%M}', 'stn': stn, 'disp': 0, 'help': 0, 'authKey': key})
    if r.status_code != 200 or r.text.lstrip().startswith('{'):
        raise KmaError(f'AWS 자료 요청 실패 ({r.status_code}): {r.text[:200]}')
    rows = {}
    for line in r.text.splitlines():
        p = line.split()
        if len(p) > 13 and not line.startswith('#') and p[0].isdigit():
            rows[datetime.strptime(p[0], '%Y%m%d%H%M')] = float(p[13])
    if rows and t1 < datetime.now() - timedelta(days=2):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text('\n'.join(f'{k:%Y%m%d%H%M},{v}' for k, v in sorted(rows.items())))
    return rows


def aws_minute_rain(stn, start: datetime, end: datetime, key, info=None):
    """AWS 1분 강우량(mm) 목록 [(시각, mm)]. 일누적(RN-DAY)의 증가분으로 계산.

    - 일누적 값이 잠깐 줄었다 다시 오르는 경우가 있어, 그날의 최대 누적값을 넘는 만큼만 강우로 센다.
    - 결측(-99.9 또는 자료 없음) 구간 뒤에 누적값이 뛰면, 그 증가분을 결측 구간에 고르게 나눈다
      (총량은 관측 누적값 그대로, 한 순간에 몰리는 비현실적 강도 방지).
    - API는 한 번에 약 1,000분까지만 주므로 6시간씩 나눠 받고, 지난 자료는 data/aws_cache에 저장한다.
    info(dict)를 주면 {'missing_min': 결측 분, 'filled_mm': 결측 구간에 나눈 강우}를 채운다.
    """
    rows = {}
    # 6시간 단위 블록(00·06·12·18시 시작)으로 받고, 지난 자료는 파일로 저장해 다시 받지 않는다
    t = (start - timedelta(minutes=1)).replace(minute=0, second=0, microsecond=0)   # 1분 전 값을 기준점으로
    t = t.replace(hour=t.hour - t.hour % 6)
    while t <= end:
        rows.update(_aws_block(stn, t, key))
        t += timedelta(hours=6)
    rows = {k: v for k, v in rows.items() if start - timedelta(minutes=1) <= k <= end}
    # 00:00 값은 전날 24:00 누적(전날 총량)이므로 1분 앞 날짜로 묶는다
    times, inc = [], []
    day, top, gap, missing, filled = None, None, [], 0, 0.0
    ts = start - timedelta(minutes=1)
    while ts <= end:
        v, d = rows.get(ts, -1.0), (ts - timedelta(minutes=1)).date()
        if d != day:
            day, top = d, (0.0 if top is not None else None)
        if top is None:               # 첫 값: 기준점만 잡음 (결측이면 0부터)
            top = max(v, 0.0)
        elif v < 0:                   # 결측
            times.append(ts); inc.append(0.0); gap.append(len(inc) - 1); missing += 1
        else:
            dv = max(0.0, v - top)
            top = max(top, v)
            times.append(ts); inc.append(0.0)
            idx = gap + [len(inc) - 1]  # 결측 구간 + 이번 분에 고르게
            for i in idx:
                inc[i] = dv / len(idx)
            if gap and dv > 0:
                filled += dv
            gap = []
        ts += timedelta(minutes=1)
    if info is not None:
        info.update(missing_min=missing, filled_mm=round(filled, 1))
    return [(t, round(x, 3)) for t, x in zip(times, inc) if t >= start]


def latlon_to_grid(lon, lat):
    """기상청 동네예보 격자(Lambert Conformal Conic, 5 km)."""
    RE, GRID, S1, S2, OLON, OLAT, XO, YO = 6371.00877, 5.0, 30.0, 60.0, 126.0, 38.0, 43, 136
    D = math.pi / 180
    re_ = RE / GRID
    s1, s2, ol, oa = S1 * D, S2 * D, OLON * D, OLAT * D
    sn = math.log(math.cos(s1) / math.cos(s2)) / math.log(math.tan(math.pi / 4 + s2 / 2) / math.tan(math.pi / 4 + s1 / 2))
    sf = math.tan(math.pi / 4 + s1 / 2) ** sn * math.cos(s1) / sn
    ro = re_ * sf / math.tan(math.pi / 4 + oa / 2) ** sn
    ra = re_ * sf / math.tan(math.pi / 4 + lat * D / 2) ** sn
    th = lon * D - ol
    th = (th + 2 * math.pi if th < -math.pi else th - 2 * math.pi if th > math.pi else th) * sn
    return int(ra * math.sin(th) + XO + 0.5), int(ro - ra * math.cos(th) + YO + 0.5)


def _pcp(v):
    """단기예보 1시간 강수량 문자열 -> mm. 예: '강수없음', '1mm 미만', '6.0mm', '30.0~50.0mm', '50.0mm 이상'"""
    if '없음' in v:
        return 0.0
    if '미만' in v:
        return 0.5
    nums = [float(x) for x in re.findall(r'[\d.]+', v)]
    if not nums:
        return 0.0
    return sum(nums) / len(nums) if '~' in v else nums[0]


def forecast_rain(key, now: datetime = None):
    """군위읍 격자 단기예보의 1시간 강수량 [(시각, mm)]와 발표시각."""
    if not key:
        raise KmaError('공공데이터포털 인증키(DATA_GO_KR_KEY)가 없습니다')
    now = now or datetime.now()
    # 발표: 02,05,08,11,14,17,20,23시 (+10분 후 제공)
    base = now - timedelta(minutes=15)
    hours = [h for h in (2, 5, 8, 11, 14, 17, 20, 23) if h <= base.hour]
    if hours:
        bt = base.replace(hour=hours[-1], minute=0, second=0, microsecond=0)
    else:
        bt = (base - timedelta(days=1)).replace(hour=23, minute=0, second=0, microsecond=0)
    nx, ny = latlon_to_grid(*GUNWI_LONLAT)
    r = _get(_VILAGE, params={
        'serviceKey': key, 'pageNo': 1, 'numOfRows': 1000, 'dataType': 'JSON',
        'base_date': f'{bt:%Y%m%d}', 'base_time': f'{bt:%H%M}', 'nx': nx, 'ny': ny})
    try:
        body = r.json()['response']
    except Exception:
        raise KmaError(f'예보 요청 실패 ({r.status_code}): {r.text[:200]}')
    if body['header']['resultCode'] != '00':
        raise KmaError(f"예보 요청 실패: {body['header']['resultMsg']}")
    items = body['body']['items']['item']
    out = sorted((datetime.strptime(i['fcstDate'] + i['fcstTime'], '%Y%m%d%H%M'), _pcp(i['fcstValue']))
                 for i in items if i['category'] == 'PCP')
    return out, bt
