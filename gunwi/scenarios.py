"""모델·강우 시나리오 정의."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    'base': {'label': '당초 (현재 관망)', 'inp': ROOT / 'models' / 'gunwi_base.inp'},
    'alt1': {'label': '대책1안 (관로 개량·펌프장)', 'inp': ROOT / 'models' / 'gunwi_alt1.inp'},
}


@dataclass(frozen=True)
class Rain:
    key: str          # inp TIMESERIES 이름
    label: str
    interval: str     # 우량계 기록 간격 (SWMM은 시계열 간격과 같아야 함)
    start: str        # 'MM/DD/YYYY HH:MM:SS'
    end: str
    note: str = ''


_DESIGN = ('12/01/2024 00:00:00', '12/02/2024 00:00:00')
RAINS = {r.key: r for r in [
    Rain('T10', '확률강우 10년 빈도 (24시간)', '00:05', *_DESIGN, '총 165.6 mm · 최대 1시간 49.7 mm'),
    Rain('T20', '확률강우 20년 빈도 (24시간)', '00:05', *_DESIGN, '총 186.7 mm · 최대 1시간 56.0 mm'),
    Rain('T30', '확률강우 30년 빈도 (24시간)', '00:05', *_DESIGN, '총 199.0 mm · 최대 1시간 59.7 mm'),
    Rain('T50', '확률강우 50년 빈도 (24시간)', '00:05', *_DESIGN, '총 214.1 mm · 최대 1시간 64.2 mm'),
    Rain('T80', '확률강우 80년 빈도 (24시간)', '00:05', *_DESIGN, '총 228.0 mm · 최대 1시간 68.4 mm'),
    Rain('T100', '확률강우 100년 빈도 (24시간)', '00:05', *_DESIGN, '총 234.7 mm · 최대 1시간 70.3 mm'),
    Rain('T200', '확률강우 200년 빈도 (24시간)', '00:05', *_DESIGN, '총 255.1 mm · 최대 1시간 76.5 mm'),
    Rain('DESIGN', '원본 모델 설계강우 (24시간)', '00:05', *_DESIGN, '총 213.7 mm · 최대 1시간 65.1 mm'),
    Rain('OBS20230810', '실측 2023-08-10 (군위 AWS)', '00:01',
         '08/10/2023 00:00:00', '08/11/2023 00:00:00', '총 144.5 mm · 최대 1시간 33.0 mm · 모델 검증 사상'),
    Rain('OBS20240708', '실측 2024-07-08~10 (군위 AWS)', '00:01',
         '07/08/2024 03:00:00', '07/10/2024 08:00:00', '총 171.5 mm · 최대 1시간 57.5 mm · 53시간 모의(느림)'),
]}

# 계산 모드: 관로 길이 보정·고정 계산간격(초). 원본(0.5초 가변) 대비 오차는 README 검증표 참고
MODES = {
    'fast': {'label': '빠름 (5초 간격)', 'step': 5},
    'precise': {'label': '정밀 (3초 간격)', 'step': 3},
}
