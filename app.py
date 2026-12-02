"""군위읍 도시침수 시나리오 분석 웹앱 (EPA SWMM 5.2 + PySWMM + Streamlit)."""
import shutil
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gunwi import export as ex
from gunwi.geo import network, outfall_tags
from gunwi.hrfco import STATION as HR_STATION
from gunwi.hrfco import plan_offset as hr_plan_offset
from gunwi.kma import AWS_STATIONS, aws_minute_rain, forecast_rain
from gunwi.outfalls import CLOSED, DRY, OPEN, outfall_series
from gunwi.inundation import DEPTH_CLASSES, XP2D_LAYERS, to_geojson_layers, xp2d_layers
from gunwi.profile import path_through, profile_data
from gunwi.runner import Params, _rain_setup, link_series, node_series, run
from gunwi.scenarios import EVENTS, MODELS, MODES, RAINS, RIVER_MODES, RIVER_REF, RIVERS, STATIONS

st.set_page_config(page_title='군위읍 도시침수 시나리오 분석', page_icon='🌧️', layout='wide')

# 색: 시나리오는 범주형 고정 순서(최대 5개), 관로 상태는 상태 팔레트(라벨과 함께)
SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
LINK_CLASSES = [  # (이름, 색, 선 굵기)
    ('여유 · 최대수심 50% 미만', '#0aac23', 2),
    ('보통 · 50~80%', '#fbb315', 2.5),
    ('주의 · 80% 이상', '#f18a59', 3),
    ('만관 · 압력류 발생', '#dc3c3d', 3.5),
]
FLOOD_COLOR = '#338ced'
MAX_RUNS = 5
BASEMAPS = {
    'Esri 위성영상': ('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
                  'Imagery © Esri, Maxar, Earthstar Geographics'),
    '브이월드 위성영상': ('https://api.vworld.kr/req/wmts/1.0.0/{key}/Satellite/{z}/{y}/{x}.jpeg', '© 국토교통부 브이월드'),
    '일반 지도 (OpenStreetMap)': (None, None),
}

ss = st.session_state
ss.setdefault('runs', {})       # 이름 -> Result
ss.setdefault('colors', {})     # 이름 -> 색 (생성 순서로 고정)
ss.setdefault('active', None)


def secret(name):
    try:
        return st.secrets.get(name, '')
    except Exception:
        return ''


def hours(index):
    return (index - index[0]).total_seconds() / 3600 + (index[1] - index[0]).total_seconds() / 3600


def profile_figure(pf, focus, label='선택 맨홀'):
    """종단면: 관로(관저~관정), 지반선, 최고 수위, 시간별 수위(애니메이션)."""
    x, rim, inv = pf['x'], pf['rim'], pf['invert']
    fig = go.Figure()
    px_, py_ = [], []
    for x0, x1, i0, i1, h, _ in pf['pipes']:
        px_ += [x0, x1, x1, x0, x0, None]; py_ += [i0, i1, i1 + h, i0 + h, i0, None]
    fig.add_trace(go.Scatter(x=px_, y=py_, fill='toself', fillcolor='rgba(140,140,140,0.22)', mode='lines',
                             line=dict(color='#8a8a8a', width=1), name='관로 (관 바닥~윗면)', hoverinfo='skip'))
    mx, my = [], []
    for xi, a, b in zip(x, inv, rim):
        if not pd.isna(b):
            mx += [xi, xi, None]; my += [a, b, None]
    fig.add_trace(go.Scatter(x=mx, y=my, mode='lines', line=dict(color='#b0b0b0', width=1), hoverinfo='skip',
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=rim, mode='lines', line=dict(color='#8c6d46', width=2), name='지반 (맨홀 뚜껑)',
                             hovertemplate='지반 %{y:.2f} m<extra></extra>'))
    mh = list(pf['max_head'][:-1]) + [None] if pd.isna(rim[-1]) else pf['max_head']
    fig.add_trace(go.Scatter(x=x, y=mh, mode='lines', line=dict(color='#1b64be', width=1.5, dash='dash'),
                             name='모의 중 최고 수위', hovertemplate='최고 수위 %{y:.2f} m<extra></extra>'))
    fl = [i for i, (h, r) in enumerate(zip(pf['max_head'], rim)) if not pd.isna(r) and h >= r - 0.01]
    fig.add_trace(go.Scatter(x=x[fl], y=rim[fl], mode='markers', marker=dict(size=11, color='#dc3c3d', symbol='x'),
                             name=f'월류 맨홀 ({len(fl)})', text=[pf['nodes'][i] for i in fl],
                             hovertemplate='월류 맨홀 %{text}<extra></extra>'))
    heads = pf['heads']
    is_of = pd.isna(rim[-1])  # 마지막 노드가 하천 방류구
    cut = (lambda v: list(v[:-1]) + [None]) if is_of else (lambda v: list(v))
    hv = lambda row: [f'{n}<br>수위 {h:.2f} m · 수심 {h - a:.2f} m' for n, h, a in zip(pf['nodes'], row, inv)]
    t_hr = lambda t: (t - pf['t0']).total_seconds() / 3600
    first = heads.iloc[0].values
    if is_of:  # 방류구(하천) 수위는 관 안 수위선과 잇지 않고 따로, 시간에 따라 움직이게 표시
        fig.add_trace(go.Scatter(x=[x[-1]], y=[first[-1]], mode='markers',
                                 marker=dict(size=13, color='#1b64be', symbol='triangle-down'),
                                 name='방류구 수위 (하천 쪽)', hovertemplate='방류구 수위 %{y:.2f} m<extra></extra>'))
    fig.add_trace(go.Scatter(x=x, y=cut(first), mode='lines+markers', line=dict(color='#338ced', width=2.5),
                             marker=dict(size=5), name='수위', text=hv(first), hovertemplate='%{text}<extra></extra>'))
    cur = len(fig.data) - 1
    fig.frames = [go.Frame(data=[go.Scatter(x=x, y=cut(r.values), text=hv(r.values))]
                           + ([go.Scatter(y=[r.values[-1]])] if is_of else []),
                           traces=[cur] + ([cur - 1] if is_of else []), name=f'{t_hr(t):.2f}')
                  for t, r in heads.iterrows()]
    i = pf['nodes'].index(focus)
    fig.add_vline(x=x[i], line=dict(color='#666666', width=1, dash='dot'))
    fig.add_annotation(x=x[i], y=rim[i] if not pd.isna(rim[i]) else inv[i], text=f'{label} {focus}', showarrow=True,
                       arrowhead=0, ay=-30, font=dict(size=12))
    steps = [dict(method='animate', label=f'{t_hr(t):.1f}h',
                  args=[[f'{t_hr(t):.2f}'], dict(mode='immediate', frame=dict(duration=0, redraw=False),
                                                 transition=dict(duration=0))]) for t in heads.index]
    fig.update_layout(
        height=520, margin=dict(l=10, r=10, t=30, b=10), hovermode='closest',
        xaxis_title='상류부터 거리 (m)', yaxis_title='표고 (EL. m)',
        legend=dict(orientation='h', y=1.08, x=0),
        updatemenus=[dict(type='buttons', showactive=False, x=0, y=-0.12, xanchor='left', direction='left', buttons=[
            dict(label='▶ 재생', method='animate',
                 args=[None, dict(frame=dict(duration=120, redraw=False), transition=dict(duration=0), fromcurrent=True)]),
            dict(label='⏸', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0))])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=-0.08, currentvalue=dict(prefix='경과 시간 '), steps=steps)])
    return fig


STATUS_COLOR = {OPEN: '#0aac23', CLOSED: '#dc3c3d', DRY: '#9c9c9c'}


def add_river_to_profile(fig, pf, od, outfall, river_label):
    """방류구 종단면 오른쪽에 하천(수위 면·계획홍수위)과 수문 상태를 붙인다. 프레임도 함께 갱신."""
    x_of = pf['x'][-1]
    L = max(40.0, 0.15 * x_of)
    row = od['table'].set_index('outfall').loc[outfall]
    crown = row.invert + row.height
    rs, stt, fl = od['river_stage'][outfall], od['status'][outfall], od['flow'][outfall]
    heads = pf['heads']
    pick = lambda s: s.reindex(heads.index, method='nearest')
    rs, stt, fl = pick(rs), pick(stt), pick(fl)
    ymin = float(min(pf['invert'].min(), row.invert)) - 0.6
    xr = [x_of, x_of + L, x_of + L, x_of, x_of]

    def river_poly(v):
        return go.Scatter(x=xr, y=[ymin, ymin, v, v, ymin])

    def gate(i):
        k = stt.iloc[i]
        return go.Scatter(x=[x_of], y=[crown + 0.25], text=[f'수문 {k}'],
                          marker=dict(size=18, symbol='square', color=STATUS_COLOR[k], line=dict(color='#ffffff', width=2)),
                          customdata=[[rs.iloc[i], fl.iloc[i]]])

    fig.add_trace(go.Scatter(x=[x_of, x_of + L], y=[row.plan, row.plan], mode='lines+text',
                             line=dict(color='#666666', dash='dash', width=1.5), text=['', f'계획홍수위 {row.plan:.2f}'],
                             textposition='top left', name='계획홍수위 (하천)', hoverinfo='skip'))
    p0 = river_poly(rs.iloc[0])
    fig.add_trace(go.Scatter(x=p0.x, y=p0.y, fill='toself', fillcolor='rgba(51,140,237,0.35)', mode='lines',
                             line=dict(color='#1b64be', width=2), name=f'하천 수위 ({river_label})',
                             hovertemplate='하천 수위 %{y:.2f} m<extra></extra>'))
    g0 = gate(0)
    fig.add_trace(go.Scatter(x=g0.x, y=g0.y, mode='markers+text', text=g0.text, textposition='top center',
                             marker=dict(size=18, symbol='square', color=g0.marker.color, line=dict(color='#ffffff', width=2)),
                             customdata=g0.customdata, name='역류방지 수문',
                             hovertemplate='%{text}<br>하천 수위 %{customdata[0]:.2f} m<br>방류량 %{customdata[1]:.3f} m³/s'
                                           '<extra></extra>'))
    ir, ig = len(fig.data) - 2, len(fig.data) - 1
    fig.frames = [go.Frame(data=list(fr.data) + [river_poly(rs.iloc[i]), gate(i)],
                           traces=list(fr.traces) + [ir, ig], name=fr.name) for i, fr in enumerate(fig.frames)]
    fig.add_annotation(x=x_of + L / 2, y=ymin + 0.3, text='하천', showarrow=False, font=dict(size=13, color='#1b64be'))
    fig.update_layout(xaxis_title='상류 관로 → 방류구 → 하천 (m)', yaxis_range=[ymin, max(row.plan, rs.max(),
                                                                                    np.nanmax(pf['rim'])) + 0.8])


def outfall_figure(od, river_label):
    """하천 종단 방향: 계획홍수위, 하천 수위(시간), 방류구 관, 관 속 수위(수문 상태 색)."""
    g, stn = od['table'], od['stations']
    x, sx = g.chain.values, stn.chain.values
    span = max(sx.max() if len(sx) else 1, 1)
    w = max(span * 0.006, 4)
    ymin = min(g.invert.min(), od['inside'].min().min()) - 0.5
    ymax = max(stn.plan.max(), od['station_stage'].max().max()) + 0.8
    t_hr = lambda t: (t - od['t0']).total_seconds() / 3600
    fig = go.Figure()
    # 방류구 관 (관 바닥 ~ 윗면)
    px_, py_ = [], []
    for xi, a, h in zip(x, g.invert, g.height):
        px_ += [xi - w, xi + w, xi + w, xi - w, xi - w, None]; py_ += [a, a, a + h, a + h, a, None]
    fig.add_trace(go.Scatter(x=px_, y=py_, fill='toself', fillcolor='rgba(140,140,140,0.35)', mode='lines',
                             line=dict(color='#8a8a8a', width=1), name='방류구 관 (바닥~윗면)', hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=sx, y=stn.plan, mode='lines+markers+text', line=dict(color='#666666', dash='dash', width=1.5),
                             marker=dict(size=6, color='#666666'), text=[s.split()[0] for s in stn.station],
                             textposition='top center', name='계획홍수위 (측점)',
                             hovertemplate='%{text} 계획홍수위 %{y:.2f} m<extra></extra>'))
    for s, c in STATUS_COLOR.items():  # 범례용
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=11, color=c),
                                 name=f'관 속 수위 · 수문 {s}'))

    def frame_traces(i):
        stage = od['station_stage'].iloc[i].values
        ins, sts = od['inside'].iloc[i].values, od['status'].iloc[i].values
        rs, fl = od['river_stage'].iloc[i].values, od['flow'].iloc[i].values
        txt = [f'<b>{o}</b> ({s})<br>관 속 수위 {a:.2f} m · 하천 {b:.2f} m<br>방류량 {q:.3f} m³/s · 수문 {k}'
               for o, s, a, b, q, k in zip(g.outfall, g.station, ins, rs, fl, sts)]
        n = {k: int((sts == k).sum()) for k in STATUS_COLOR}
        return [
            go.Scatter(x=list(sx) + list(sx[::-1]), y=list(stage) + [ymin] * len(sx)),
            go.Scatter(x=sx, y=stage),
            go.Scatter(x=x, y=[a if k != DRY else inv_ for a, k, inv_ in zip(ins, sts, g.invert)], text=txt,
                       marker=dict(size=13, color=[STATUS_COLOR[k] for k in sts],
                                   symbol=['circle-open' if k == DRY else 'circle' for k in sts],
                                   line=dict(color='#ffffff', width=2))),
            go.Scatter(text=[f'{t_hr(od["times"][i]):.1f}시간 · 수문 닫힘 {n[CLOSED]}곳 · 열림 {n[OPEN]}곳 · '
                             f'흐름 없음 {n[DRY]}곳']),
        ]

    f0 = frame_traces(0)
    fig.add_trace(go.Scatter(x=f0[0].x, y=f0[0].y, fill='toself', fillcolor='rgba(51,140,237,0.15)', mode='none',
                             hoverinfo='skip', showlegend=False))
    fig.add_trace(go.Scatter(x=f0[1].x, y=f0[1].y, mode='lines', line=dict(color='#1b64be', width=3), name='하천 수위',
                             hovertemplate='하천 수위 %{y:.2f} m<extra></extra>'))
    fig.add_trace(go.Scatter(x=f0[2].x, y=f0[2].y, mode='markers', text=f0[2].text, showlegend=False,
                             marker=dict(size=13, color=f0[2].marker.color, line=dict(color='#ffffff', width=2)),
                             hovertemplate='%{text}<extra></extra>'))
    fig.add_trace(go.Scatter(x=[sx.min() if len(sx) else 0], y=[ymax - 0.3], mode='text', text=f0[3].text,
                             textposition='middle right', textfont=dict(size=14), showlegend=False, hoverinfo='skip'))
    k0 = len(fig.data) - 4
    fig.frames = [go.Frame(data=frame_traces(i), traces=[k0, k0 + 1, k0 + 2, k0 + 3],
                           name=f'{t_hr(t):.2f}') for i, t in enumerate(od['times'])]
    steps = [dict(method='animate', label=f'{t_hr(t):.1f}h',
                  args=[[f'{t_hr(t):.2f}'], dict(mode='immediate', frame=dict(duration=0, redraw=False),
                                                 transition=dict(duration=0))]) for t in od['times']]
    fig.update_layout(
        height=560, margin=dict(l=10, r=10, t=95, b=10), title=dict(text=f'{river_label} · 하류 → 상류', y=0.98),
        xaxis_title='하천 거리 (m, 측점 연결 근사)', yaxis=dict(title='표고 (EL. m)', range=[ymin, ymax]),
        legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0), hovermode='closest',
        updatemenus=[dict(type='buttons', showactive=False, x=0, y=-0.14, xanchor='left', direction='left', buttons=[
            dict(label='▶ 재생', method='animate',
                 args=[None, dict(frame=dict(duration=120, redraw=False), transition=dict(duration=0), fromcurrent=True)]),
            dict(label='⏸', method='animate', args=[[None], dict(mode='immediate', frame=dict(duration=0))])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=-0.1, currentvalue=dict(prefix='경과 시간 '), steps=steps)])
    return fig


def link_class(df):
    c = pd.Series(0, index=df.index)
    c[df.depth_ratio >= 0.5] = 1
    c[df.depth_ratio >= 0.8] = 2
    c[df.surcharged_hr > 0] = 3
    return c


# ---------------------------------------------------------------- 사이드바: 모의조건
SRC_MODEL, SRC_EVENT, SRC_AWS, SRC_FCST = '모델 내장 강우', '저장된 호우 사상 (실측 강우·하천)', '기상청 실측 (AWS 1분)', '기상청 단기예보'
RAIN_SOURCES = [SRC_MODEL, SRC_EVENT, SRC_AWS, SRC_FCST]
with st.sidebar:
    st.header('① 모의조건 설정')
    src = st.radio('강우 자료', RAIN_SOURCES, help='기상청 자료는 실행할 때 API로 받아옵니다.')
    river_opts = [k for k in RIVER_MODES if k != 'observed' or secret('HRFCO_KEY')]
    river_mode = st.radio('하천 수위 조건 (방류구 21곳)', river_opts, format_func=RIVER_MODES.get,
                          help='방류구가 연결된 위천·지천 수위. 하천 수위가 높으면 역류방지 수문이 닫혀 관 속 물이 빠지지 못합니다.')
    with st.form('cond'):
        model = st.radio('관망 모델', list(MODELS), format_func=lambda k: MODELS[k]['label'])
        rain, aws_stn, aws_t0, aws_hours, ev = 'T50', 823, None, 24, None
        go_preview = False
        if src == SRC_MODEL:
            rain = st.selectbox('강우 시나리오', list(RAINS), index=3, format_func=lambda k: RAINS[k].label)
            st.caption(RAINS[rain].note)
        elif src == SRC_EVENT:
            ev = st.selectbox('호우 사상', range(len(EVENTS)), format_func=lambda i: EVENTS[i][1])
            aws_t0 = datetime.fromisoformat(EVENTS[ev][2])
            aws_hours = EVENTS[ev][3]
            st.caption(f'군위 AWS 1분 강우 · {aws_t0:%Y-%m-%d %H:%M}부터 {aws_hours}시간. 강우와 위천 수위가 미리 저장되어 있어 '
                       '하천 조건 "실측 하천 수위"와 함께 바로 실행됩니다.')
            go_preview = st.form_submit_button('🔍 강우 미리보기', width='stretch')
        elif src == SRC_AWS:
            aws_stn = st.selectbox('관측소', list(AWS_STATIONS),
                                   format_func=lambda k: f"{AWS_STATIONS[k]['name']} AWS ({k}) · {AWS_STATIONS[k]['addr']}")
            d1, d2 = st.columns([3, 2])
            aws_day = d1.date_input('시작 날짜', value=date(2023, 8, 10), min_value=date(2010, 1, 1),
                                    max_value=date.today())
            aws_hour = d2.number_input('시작 시', 0, 23, 0, 1)
            aws_hours = st.slider('기간 (시간)', 1, 72, 24, 1,
                                  help='이 기간의 1분 강우를 받아 비가 온 구간만 모의합니다 (비 그친 뒤 3시간 더 계산).')
            aws_t0 = datetime.combine(aws_day, datetime.min.time()) + timedelta(hours=int(aws_hour))
            st.caption(f'{aws_t0:%Y-%m-%d %H:%M} ~ {aws_t0 + timedelta(hours=aws_hours):%Y-%m-%d %H:%M}  ·  '
                       '예: 2023-08-10 (검증 사상), 2024-07-08 03시부터 54시간')
            go_preview = st.form_submit_button('🔍 강우 미리보기', width='stretch')
        else:
            st.caption('군위읍 격자(88, 99)의 최신 단기예보 1시간 강수량으로 향후 최대 3일을 모의합니다.')
        river_base, river_peak, river_lag, sinan_peak, sinan_lag = -3.0, -0.5, 4.0, -0.5, 1.0
        if river_mode == 'synthetic':
            st.markdown('**가상 하천 수문곡선** · 수위는 모두 **계획홍수위 대비 (m)**, 0 = 계획홍수위')
            river_base = st.slider('평상시 수위 (두 하천 공통)', -5.0, 0.0, -3.0, 0.5)
            st.markdown('위천 본류 · 위천교·서부보·못골교 (방류구 7곳)')
            river_peak = st.slider('위천 첨두 수위', -4.0, 1.0, -0.5, 0.1, key='wp')
            river_lag = st.slider('위천 첨두 시각 (강우 첨두 후, 시간)', 0.0, 12.0, 4.0, 0.5, key='wl',
                                  help='유역이 큰 본류는 늦게 첨두에 도달합니다')
            st.markdown('신안천 · 신안교·군위교·봉천교·서부낙차공·동부1교 (방류구 14곳)')
            sinan_peak = st.slider('신안천 첨두 수위', -4.0, 1.0, -0.5, 0.1, key='sp')
            sinan_lag = st.slider('신안천 첨두 시각 (강우 첨두 후, 시간)', 0.0, 12.0, 1.0, 0.5, key='sl',
                                  help='유역이 작은 지천은 빨리 첨두에 도달합니다. 0이면 내수 첨두와 겹치는 최악 조건')
        elif river_mode == 'observed':
            st.markdown(f"**위천 = 실측** · 홍수통제소 {HR_STATION['name']} 수위관측소 10분 수위 "
                        f"(대상지에서 1.1 km, 관측소 계획홍수위 EL. {HR_STATION['gdt'] + HR_STATION['pfh']:.2f} m)")
            st.caption('모델 내장 실측강우(2023-08-10, 2024-07-08~10) 또는 기상청 AWS 실측강우와 함께 쓸 수 있습니다.')
            st.markdown('**신안천 = 가상** (관측소 없음) · 계획홍수위 대비 (m)')
            river_base = st.slider('신안천 평상시 수위', -5.0, 0.0, -3.0, 0.5)
            sinan_peak = st.slider('신안천 첨두 수위', -4.0, 1.0, -0.5, 0.1, key='sp_o')
            sinan_lag = st.slider('신안천 첨두 시각 (강우 첨두 후, 시간)', 0.0, 12.0, 1.0, 0.5, key='sl_o')
        elif river_mode == 'plan':
            st.caption('하천이 모의 내내 계획홍수위에 있다고 가정 (원본 용역 조건, 가장 보수적)')
        elif river_mode == 'free':
            st.caption('하천 수위의 영향이 없다고 가정 (하천 수위가 충분히 낮을 때)')
        rain_factor = st.slider('강우 할증 배율 (기후변화)', 1.0, 2.0, 1.0, 0.05)
        imperv = st.slider('불투수율 변화 (도시화, %p)', -20, 30, 0, 5)
        rough = st.slider('관 조도계수 배율 (관 노후화)', 1.0, 1.5, 1.0, 0.05)
        mode = st.radio('계산 모드', list(MODES), format_func=lambda k: MODES[k]['label'], horizontal=True)
        default_name = f'S{len(ss.runs) + 1}'
        name = st.text_input('시나리오 이름', value=default_name, max_chars=20)
        go_run = st.form_submit_button('▶ 모델 실행', type='primary', width='stretch')
    st.caption(f'결과는 최대 {MAX_RUNS}개까지 저장되어 비교 탭에서 함께 볼 수 있습니다.')
    if river_mode == 'synthetic':
        with st.expander('방류구별 적용 하천 수위 보기'):
            st.caption('방류구 수위 = 측점 계획홍수위 + 계획홍수위 대비 값. 슬라이더를 바꾸고 실행하면 갱신됩니다.')
            st.dataframe(pd.DataFrame([{
                '하천': RIVERS[r], '측점': n, '계획홍수위': s, '평상시': s + river_base,
                '첨두': s + (river_peak if r == 'wicheon' else sinan_peak)} for n, s, r in STATIONS]),
                hide_index=True, width='stretch',
                column_config={c: st.column_config.NumberColumn(format='%.2f') for c in ('계획홍수위', '평상시', '첨두')})

# ---------------------------------------------------------------- 헤더
st.title('군위읍 도시침수 시나리오 분석')
st.caption('경상북도 군위군 군위읍 동·서부지구 우수관망 (EPA SWMM 5.2 동역학파 해석) · '
           '조건을 바꿔 실행하면 서버에서 SWMM 엔진이 바로 다시 계산합니다.')


@st.cache_data(ttl=3600, show_spinner=False)
def cached_aws(stn, t0, hours, key):
    """(1분 강우 목록, 결측 정보)"""
    info = {}
    data = aws_minute_rain(stn, t0, t0 + timedelta(hours=hours) - timedelta(minutes=1), key, info)
    return data, info


def aws_label():
    if src == SRC_EVENT:
        return f'실측 {EVENTS[ev][1]} 군위 AWS'
    return f'실측 {aws_t0:%Y-%m-%d %H시}~{aws_hours}h {AWS_STATIONS[aws_stn]["name"]} AWS'


def fetch_rain():
    """선택한 기상청 자료 -> (강우강도 목록 [(시각, mm/hr)], 이름표). 비가 없으면 None."""
    if src in (SRC_AWS, SRC_EVENT):
        mm, _ = cached_aws(aws_stn, aws_t0, aws_hours, secret('KMA_APIHUB_KEY'))
        wet = [i for i, (_, v) in enumerate(mm) if v > 0]
        if not wet:
            return None, aws_label()
        mm = mm[wet[0]:wet[-1] + 1]
        return [(t, v * 60) for t, v in mm], aws_label()
    fc, bt = forecast_rain(secret('DATA_GO_KR_KEY'))
    wet = [i for i, (_, v) in enumerate(fc) if v > 0]
    if not wet:
        return None, f'단기예보 {bt:%m-%d %H}시 발표'
    fc = fc[wet[0]:wet[-1] + 1]  # 예보 시각 T의 값 = T-1시 ~ T시 강수량
    return [(t - timedelta(hours=1), v) for t, v in fc], f'단기예보 {bt:%m-%d %H}시 발표'


if go_preview:
    with st.spinner('기상청 AWS 1분 자료를 받는 중…'):
        try:
            mm, info = cached_aws(aws_stn, aws_t0, aws_hours, secret('KMA_APIHUB_KEY'))
            ss.preview = {'label': aws_label(), 'data': mm, 'info': info, 'mode': mode}
        except Exception as e:
            st.error(f'기상청 자료를 받지 못했습니다: {e}')

if src in (SRC_AWS, SRC_EVENT) and ss.get('preview'):
    pv = ss.preview
    s = pd.Series({t: v for t, v in pv['data']})
    wet = s[s > 0]
    with st.container(border=True):
        st.markdown(f"**🔍 강우 미리보기 · {pv['label']}**")
        if wet.empty:
            st.warning('이 기간에는 비가 오지 않았습니다. 날짜나 기간을 바꿔 보세요.')
        else:
            dur_h = (wet.index[-1] - wet.index[0]).total_seconds() / 3600 + 3
            est = dur_h * (0.9 if pv['mode'] == 'fast' else 1.35)
            c = st.columns(5)
            c[0].metric('총강우량', f'{s.sum():.1f} mm')
            c[1].metric('최대 10분', f'{s.rolling(10).sum().max():.1f} mm')
            c[2].metric('최대 1시간', f'{s.rolling(60).sum().max():.1f} mm')
            end_fmt = '%H:%M' if wet.index[0].date() == wet.index[-1].date() else '%m-%d %H:%M'
            c[3].metric('강우 기간', f"{wet.index[0]:%m-%d %H:%M} ~ {wet.index[-1].strftime(end_fmt)}")
            c[4].metric('예상 계산 시간', f'약 {est:.0f}초')
            h = s.resample('10min').sum()
            g = go.Figure(go.Bar(x=h.index, y=h.values, marker_color='#519ced',
                                 hovertemplate='%{x|%m-%d %H:%M}<br>%{y:.1f} mm / 10분<extra></extra>'))
            g.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), bargap=0, yaxis_title='mm / 10분')
            st.plotly_chart(g, width='stretch')
            info = pv.get('info', {})
            if info.get('missing_min'):
                st.info(f"관측 결측 {info['missing_min']}분 포함. 결측 뒤 일누적 강우가 늘어난 "
                        f"{info['filled_mm']} mm는 결측 구간에 고르게 나눠 넣었습니다 (총량은 관측 누적값과 동일).")
            st.caption('이대로 모의하려면 사이드바의 **▶ 모델 실행**을 누르세요.')

if go_run:
    p = Params(model=model, rain=rain, rain_factor=rain_factor, imperv_delta=imperv, rough_factor=rough, mode=mode,
               river_mode=river_mode, river_base=river_base, river_peak=river_peak, river_lag=river_lag,
               sinan_peak=sinan_peak, sinan_lag=sinan_lag)
    if src != SRC_MODEL:
        with st.spinner('기상청 자료를 받는 중…'):
            try:
                custom, label = fetch_rain()
            except Exception as e:
                st.error(f'기상청 자료를 받지 못했습니다: {e}')
                st.stop()
        if custom is None:
            st.warning(f'{label}: 이 기간에는 비가 없어 모의할 강우가 없습니다.')
            st.stop()
        p.custom_rain, p.custom_label = custom, label
    if river_mode == 'observed':
        if src == SRC_FCST or (src == SRC_MODEL and not rain.startswith('OBS')):
            st.warning('실측 하천 수위는 실제 날짜가 있는 강우에서만 쓸 수 있습니다. 강우를 실측 2023-08-10·2024-07-08~10 '
                       '또는 "기상청 실측 (AWS 1분)"으로 바꾸거나, 하천 조건을 가상 수문곡선으로 바꾸세요.')
            st.stop()
        w0, w1, *_ = _rain_setup(p)
        with st.spinner(f"홍수통제소 {HR_STATION['name']} 하천 수위를 받는 중…"):
            try:
                p.river_obs = hr_plan_offset(pd.Timestamp(w0), pd.Timestamp(w1), secret('HRFCO_KEY'))
            except Exception as e:
                st.error(f'하천 수위 자료를 받지 못했습니다: {e}')
                st.info('홍수통제소 API는 해외에 있는 배포 서버에서 접속이 막혀 있습니다. 강우 자료에서 '
                        '**"저장된 호우 사상"**을 고르면 미리 저장한 실측 위천 수위로 바로 실행됩니다. '
                        '다른 날짜는 하천 조건을 "가상 하천 수문곡선"으로 바꿔 실행하세요.')
                st.stop()
    name = name.strip() or default_name
    bar = st.progress(0.0, text=f'SWMM 5.2 엔진 실행 중… ({p.describe()})')
    try:
        res = run(p, progress=lambda f: bar.progress(min(f, 1.0), text=f'SWMM 5.2 엔진 실행 중… {f * 100:.0f}%'))
    except Exception as e:
        bar.empty()
        st.error(f'모델 실행 실패: {e}')
        st.stop()
    bar.empty()
    if name in ss.runs:
        shutil.rmtree(ss.runs[name].workdir, ignore_errors=True)
    elif len(ss.runs) >= MAX_RUNS:
        old = next(iter(ss.runs))
        shutil.rmtree(ss.runs.pop(old).workdir, ignore_errors=True)
        ss.colors.pop(old, None)
    ss.runs[name] = res
    if name not in ss.colors:
        used = set(ss.colors.values())
        ss.colors[name] = next(c for c in SERIES if c not in used)
    ss.active = name
    st.toast(f'{name} 완료 · {res.elapsed:.0f}초', icon='✅')

if not ss.runs:
    st.info('왼쪽에서 조건을 고르고 **▶ 모델 실행**을 누르세요. 빠름 모드 기준 30초 안팎이 걸립니다.')
    nodes, links = network('base')
    st.subheader('대상지 관망')
    fig = go.Figure()
    lon, lat = [], []
    for xs, ys in links.values():
        lon += xs + [None]; lat += ys + [None]
    fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode='lines', line=dict(width=2, color='#ffffff'),
                                hoverinfo='skip', name='관로'))
    fig.update_layout(map=dict(style='white-bg', center=dict(lon=nodes.lon.mean(), lat=nodes.lat.mean()), zoom=14.3,
                               layers=[dict(below='traces', sourcetype='raster', source=[BASEMAPS['Esri 위성영상'][0]],
                                            sourceattribution=BASEMAPS['Esri 위성영상'][1])]),
                      margin=dict(l=0, r=0, t=0, b=0), height=560, showlegend=False)
    st.plotly_chart(fig, width='stretch')
    st.stop()

names = list(ss.runs)
active = st.selectbox('볼 시나리오', names, index=names.index(ss.active) if ss.active in names else len(names) - 1,
                      format_func=lambda n: f'{n} — {ss.runs[n].params.describe()}')
ss.active = active
R = ss.runs[active]
K = R.kpi
base_name = names[0]
B = ss.runs[base_name].kpi if active != base_name else None

tab1, tab2, tab_r, tab3, tab4 = st.tabs(['📊 대시보드', '📍 지점별 결과', '🌊 하천·방류구', '⚖️ 시나리오 비교',
                                          'ℹ️ 모델·검증'])

# ---------------------------------------------------------------- 대시보드
with tab1:
    def delta(key, fmt):
        return None if B is None else fmt.format(K[key] - B[key])

    c = st.columns(7)
    c[0].metric('총강우량', f"{K['rain_mm']:.1f} mm", delta(('rain_mm'), '{:+.1f} mm'), delta_color='off')
    c[1].metric('총 월류량', f"{K['flood_m3']:,.0f} m³", delta('flood_m3', '{:+,.0f} m³'), delta_color='inverse')
    c[2].metric('월류 맨홀', f"{K['flood_nodes']}곳", delta('flood_nodes', '{:+d}곳'), delta_color='inverse')
    c[3].metric('방류 첨두유량', f"{K['peak_outflow_cms']:.2f} m³/s", delta('peak_outflow_cms', '{:+.2f}'),
                delta_color='off')
    c[4].metric('만관 관로', f"{K['full_links']} / {K['n_links']}", delta('full_links', '{:+d}'), delta_color='inverse')
    if 'inund_area' in K:
        c[5].metric('추정 침수면적', f"{K['inund_area']:,.0f} m²", delta('inund_area', '{:+,.0f} m²'),
                    delta_color='inverse', help='맨홀 월류량을 지형(DTM 2 m)에 채운 간이 추정, 수심 0.1 m 이상. '
                                                f"추정 최대 침수심 {K['inund_max']:.2f} m")
    c[6].metric('계산 시간', f"{K['elapsed']:.0f}초", help=f"물수지 연속성 오차: 유출 {K['cont_runoff']:.2f}% · "
                                                       f"흐름 {K['cont_flow']:.2f}%")
    if B is not None:
        st.caption(f'▲▼ 증감은 첫 번째 시나리오 **{base_name}** 대비')

    left, right = st.columns([3, 2], gap='large')
    with left:
        h1, h2 = st.columns([3, 2])
        h1.subheader('관로 부하 · 맨홀 월류 · 침수 추정 지도')
        avail = [k for k in BASEMAPS if k != '브이월드 위성영상' or secret('VWORLD_KEY')]
        bm = h2.selectbox('배경지도', avail, label_visibility='collapsed')
        o1, o2 = st.columns([2, 3])
        show_inund = o1.toggle('간이 침수 추정 표시', value=True)
        ref_opts = ['없음'] + list(xp2d_layers())
        ref_key = o2.selectbox('비교 레이어 (XP-SWMM 1D+2D 결과)', ref_opts,
                               format_func=lambda k: '비교 레이어 없음' if k == '없음' else XP2D_LAYERS[k])
        nodes, links = network(R.params.model)
        lk = R.links.set_index('link')
        cls = link_class(R.links).values
        fig = go.Figure()
        for i, (label, color, width) in enumerate(LINK_CLASSES):
            lon, lat, txt = [], [], []
            for row, k in zip(R.links.itertuples(), cls):
                if k != i or row.link not in links:
                    continue
                xs, ys = links[row.link]
                t = (f'<b>관로 {row.link}</b><br>최대유량 {row.peak_flow:.3f} m³/s<br>'
                     f'최대수심/관경 {row.depth_ratio * 100:.0f}%<br>압력류 {row.surcharged_hr:.1f}시간')
                lon += xs + [None]; lat += ys + [None]; txt += [t] * len(xs) + [None]
            fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode='lines', line=dict(width=width, color=color),
                                        name=f'{label} ({int((cls == i).sum())})', text=txt, hoverinfo='text'))
        fl = R.nodes[R.nodes.flood_m3 > 0.5].merge(nodes, on='node')
        if len(fl):
            vmax = fl.flood_m3.max()
            size = 9 + 26 * (fl.flood_m3 / vmax) ** 0.5
            txt = [f'<b>맨홀 {r.node}</b><br>월류량 {r.flood_m3:,.0f} m³<br>월류 지속 {r.flood_hr:.1f}시간'
                   for r in fl.itertuples()]
            fig.add_trace(go.Scattermap(lon=fl.lon, lat=fl.lat, mode='markers', text=txt, hoverinfo='text',
                                        name=f'월류 맨홀 ({len(fl)}) · 원 크기=월류량',
                                        marker=dict(size=size, color=FLOOD_COLOR, opacity=0.9)))
        of = nodes[nodes.kind == 'outfall']
        tags = outfall_tags(R.params.model)
        fig.add_trace(go.Scattermap(lon=of.lon, lat=of.lat, mode='markers', name='방류구 (하천 유출)',
                                    marker=dict(size=8, color='#191919'),
                                    text=[f'<b>방류구 {n}</b><br>{tags.get(n, "")}' for n in of.node], hoverinfo='text'))
        aw = [s for s in AWS_STATIONS.values() if s['name'] == '군위']
        fig.add_trace(go.Scattermap(lon=[s['lon'] for s in aw], lat=[s['lat'] for s in aw], mode='markers+text',
                                    name='기상청 군위 AWS (823)', text=['군위 AWS'], textposition='top right',
                                    textfont=dict(color='#ffffff', size=12),
                                    marker=dict(size=13, color='#6a4ce2'), hoverinfo='name'))
        fig.add_trace(go.Scattermap(lon=[HR_STATION['lon']], lat=[HR_STATION['lat']], mode='markers+text',
                                    name=f"홍수통제소 {HR_STATION['name']} 수위관측소", text=['사직리 수위'],
                                    textposition='bottom right', textfont=dict(color='#ffffff', size=12),
                                    marker=dict(size=13, color='#00b894'), hoverinfo='name'))
        url, attr = BASEMAPS[bm]
        mp = dict(center=dict(lon=nodes.lon.mean(), lat=nodes.lat.mean()), zoom=14.3)
        layers = []
        if url:
            mp.update(style='white-bg')
            layers.append(dict(below='traces', sourcetype='raster', source=[url.replace('{key}', secret('VWORLD_KEY'))],
                               sourceattribution=attr))
        else:
            mp.update(style='open-street-map')
        overlays = []
        if ref_key != '없음':
            overlays += to_geojson_layers(xp2d_layers()[ref_key], opacity=0.55)
        if show_inund and getattr(R, 'inund', None) is not None:
            overlays += to_geojson_layers(R.inund)
        layers += overlays
        if overlays:
            for lo, hi, rgb in DEPTH_CLASSES:
                fig.add_trace(go.Scattermap(lon=[None], lat=[None], mode='markers', hoverinfo='skip',
                                            marker=dict(size=14, color='rgb(%d,%d,%d)' % rgb),
                                            name=f'침수심 {lo:g}~{hi:g} m' if hi < 50 else f'침수심 {lo:g} m 이상'))
        mp.update(layers=layers)
        fig.update_layout(map=mp, margin=dict(l=0, r=0, t=0, b=0), height=600,
                          legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01, bgcolor='rgba(255,255,255,0.85)',
                                      font=dict(color='#191919', size=12)), uirevision=R.params.model)
        st.plotly_chart(fig, width='stretch')
        st.caption('범례 항목을 클릭하면 그 레이어를 켜고 끌 수 있습니다 (더블클릭: 그 항목만 보기). '
                   '관로 색 = 모의 중 최대수심/관 높이 (만관은 압력류가 한 번이라도 발생). '
                   '침수 추정 = 맨홀 월류량의 15%(지표에 남는 비율, XP2D로 보정)를 지형의 낮은 곳부터 채운 간이 추정으로, '
                   '흐름 경로·시간은 고려하지 않아 수심보다 범위를 보는 용도입니다. '
                   '비교 레이어는 같은 사상·계획홍수위 외수위 조건의 XP-SWMM 1D+2D 최대 침수심입니다.')

    with right:
        sysdf = R.system
        x = hours(sysdf.index)
        st.subheader('강우와 유출 반응')
        f1 = go.Figure(go.Bar(x=x, y=sysdf.rain_mmhr, marker_color='#519ced', name='강우강도',
                              hovertemplate='%{x:.1f}시간<br>%{y:.1f} mm/hr<extra></extra>'))
        f1.update_layout(height=200, margin=dict(l=10, r=10, t=30, b=10), title=dict(text='강우강도 (mm/hr)', font_size=13),
                         yaxis=dict(autorange='reversed'), xaxis=dict(showticklabels=False), bargap=0)
        st.plotly_chart(f1, width='stretch')
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=x, y=sysdf.outflow_cms, name='하천 방류량', line=dict(width=2, color=SERIES[0]),
                                hovertemplate='%{y:.2f} m³/s'))
        f2.add_trace(go.Scatter(x=x, y=sysdf.flood_cms, name='맨홀 월류량', line=dict(width=2, color=SERIES[1]),
                                hovertemplate='%{y:.2f} m³/s'))
        f2.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), hovermode='x unified',
                         title=dict(text='유량 (m³/s)', font_size=13), xaxis_title='경과 시간 (시간)',
                         legend=dict(orientation='h', y=1.12, x=0))
        st.plotly_chart(f2, width='stretch')
        riv = getattr(R, 'river', None)
        if riv is None:
            st.caption('하천 수위: 자유방류 (하천 영향 없음)')
        else:
            if isinstance(riv, pd.Series):  # 이전 버전 결과 호환
                riv = pd.DataFrame({r: riv.values for r in RIVERS}, index=riv.index)
            t0 = sysdf.index[0] - pd.Timedelta(minutes=5)
            xr = (riv.index - t0).total_seconds() / 3600
            f3 = go.Figure()
            for i, r in enumerate(RIVERS):
                name_, stage = RIVER_REF[r]
                f3.add_trace(go.Scatter(x=xr, y=riv[r].values, line=dict(width=2, color=SERIES[i]),
                                        name=f'{RIVERS[r]} ({name_} {stage} m)',
                                        customdata=stage + riv[r].values,
                                        hovertemplate='%{x:.1f}시간 · 계획홍수위 %{y:+.2f} m (EL. %{customdata:.2f})'))
            f3.add_hline(y=0, line=dict(color='#666666', dash='dash', width=1),
                         annotation_text='계획홍수위', annotation_position='bottom right')
            f3.update_layout(height=230, margin=dict(l=10, r=10, t=30, b=10), xaxis_title='경과 시간 (시간)',
                             hovermode='x unified', legend=dict(orientation='h', y=-0.35, x=0),
                             title=dict(text='하천 수위 · 계획홍수위 대비 (m)', font_size=13))
            st.plotly_chart(f3, width='stretch')
        st.markdown(f"**물수지** · 강우 {K['rain_mm']:.1f} mm 중 침투 {K['infil_mm']:.1f} mm, "
                    f"표면유출 {K['runoff_mm']:.1f} mm → 하천 방류 {K['outflow_m3']:,.0f} m³, "
                    f"맨홀 월류 {K['flood_m3']:,.0f} m³")
        top = R.nodes.sort_values('flood_m3', ascending=False).head(5)
        top = top[top.flood_m3 > 0.5]
        if len(top):
            st.markdown('**월류량 상위 맨홀**')
            st.dataframe(top[['node', 'flood_m3', 'flood_hr', 'max_depth']].rename(columns={
                'node': '맨홀', 'flood_m3': '월류량 (m³)', 'flood_hr': '월류 시간 (h)', 'max_depth': '최대수심 (m)'}),
                hide_index=True, width='stretch',
                column_config={'월류량 (m³)': st.column_config.NumberColumn(format='%,.0f'),
                               '월류 시간 (h)': st.column_config.NumberColumn(format='%.1f'),
                               '최대수심 (m)': st.column_config.NumberColumn(format='%.2f')})

    st.divider()
    st.subheader(f'결과 내려받기 · {active}')
    st.caption(f'{R.params.describe()} 조건의 결과입니다. CSV는 엑셀에서 바로 열리고, GeoJSON은 QGIS에서 지도로 열 수 있습니다 (좌표 WGS84).')
    d = st.columns(5)
    d[0].download_button('맨홀 결과 (CSV)', ex.csv_bytes(ex.nodes_table(R)), f'{active}_맨홀결과.csv', 'text/csv',
                         width='stretch', help='맨홀별 지반고·최대수심·월류량·월류 시간, 원본 이름과 좌표 포함')
    d[1].download_button('관로 결과 (CSV)', ex.csv_bytes(ex.links_table(R)), f'{active}_관로결과.csv', 'text/csv',
                         width='stretch', help='관로별 최대유량·유속·최대수심비·압력류 시간, 통합 전 원본 관로 번호 포함')
    d[2].download_button('관망 결과 지도 (GeoJSON)', ex.network_geojson(R), f'{active}_관망결과.geojson',
                         'application/geo+json', width='stretch', help='맨홀(점)·관로(선)에 결과 속성을 붙인 지도 파일')
    ig = ex.inund_geojson(R)
    d[3].download_button('침수 추정 범위 (GeoJSON)', ig or b'', f'{active}_침수추정.geojson', 'application/geo+json',
                         width='stretch', disabled=ig is None, help='간이 침수 추정 수심 구간별 다각형 (침수가 없으면 비활성)')
    ib = ex.inp_bytes(R)
    d[4].download_button('SWMM 입력파일 (.inp)', ib or b'', f'{active}_model.inp', 'text/plain', width='stretch',
                         disabled=ib is None, help='이 시나리오 조건(강우·하천 수위·불투수·조도)이 반영된 경량 모델 입력파일')

# ---------------------------------------------------------------- 지점별 결과
with tab2:
    a, b = st.columns([1, 3])
    kind = a.radio('대상', ['맨홀(노드)', '관로'], horizontal=True)
    if kind == '맨홀(노드)':
        opts = R.nodes.sort_values('flood_m3', ascending=False).node.tolist()
        el = a.selectbox('맨홀 (월류량 순)', opts)
        info = R.nodes.set_index('node').loc[el]
        a.metric('월류량', f'{info.flood_m3:,.0f} m³')
        a.metric('최대수심', f'{info.max_depth:.2f} m', help=f'맨홀 깊이 {info.depth_full:.2f} m')
        a.metric('최대 유입량', f'{info.peak_inflow:.3f} m³/s')
        df = node_series(R, el)
        x = hours(df.index)
        g = go.Figure(go.Scatter(x=x, y=df.depth_m, line=dict(width=2, color=SERIES[0]), name='수심',
                                 hovertemplate='%{x:.1f}시간 · %{y:.2f} m<extra></extra>'))
        g.add_hline(y=info.depth_full, line=dict(color='#666666', dash='dash', width=1),
                    annotation_text=f'지반 (맨홀 깊이 {info.depth_full:.2f} m)', annotation_position='top left')
        g.update_layout(height=280, title='맨홀 수심 (m)', margin=dict(l=10, r=10, t=40, b=10))
        b.plotly_chart(g, width='stretch')
        g = go.Figure()
        g.add_trace(go.Scatter(x=x, y=df.inflow_cms, name='유입량', line=dict(width=2, color=SERIES[0])))
        g.add_trace(go.Scatter(x=x, y=df.flood_cms, name='월류량', line=dict(width=2, color=SERIES[1])))
        g.update_layout(height=280, title='유입·월류 (m³/s)', xaxis_title='경과 시간 (시간)', hovermode='x unified',
                        margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation='h', y=1.15, x=0.6))
        b.plotly_chart(g, width='stretch')

        st.divider()
        st.subheader(f'수심 종단면도 · 맨홀 {el}을 지나는 관로')
        s1, s2 = st.columns(2)
        up_m = s1.slider('상류 거리 (m)', 0, 1500, 300, 50, help='가장 큰 유입관을 따라 상류로')
        down_m = s2.slider('하류 거리 (m)', 0, 3000, 800, 100, help='유출관을 따라 하천 방류구 방향으로')
        node_seq, link_seq = path_through(R.params.model, el, up_m, down_m)
        if len(node_seq) < 2:
            st.info('이 맨홀에는 연결된 관로가 없습니다.')
        else:
            st.plotly_chart(profile_figure(profile_data(R, R.params.model, node_seq, link_seq), el), width='stretch')
            st.caption('▶ 재생 또는 아래 슬라이더로 시간에 따른 수위 변화를 볼 수 있습니다. 수위가 지반선에 닿은 맨홀에서 월류가 발생합니다. '
                       f'경로: {node_seq[0]} → {node_seq[-1]} ({len(link_seq)}개 관로)')
    else:
        opts = R.links.sort_values('surcharged_hr', ascending=False).link.tolist()
        el = a.selectbox('관로 (압력류 시간 순)', opts)
        info = R.links.set_index('link').loc[el]
        a.metric('최대유량', f'{info.peak_flow:.3f} m³/s')
        a.metric('최대유속', f'{info.peak_velocity:.2f} m/s')
        a.metric('최대수심/관 높이', f'{info.depth_ratio * 100:.0f}%', help=f'{info["shape"]} · 높이 {info.depth_full} m')
        df = link_series(R, el)
        x = hours(df.index)
        g = go.Figure(go.Scatter(x=x, y=df.flow_cms, line=dict(width=2, color=SERIES[0]),
                                 hovertemplate='%{x:.1f}시간 · %{y:.3f} m³/s<extra></extra>'))
        g.update_layout(height=280, title='유량 (m³/s)', margin=dict(l=10, r=10, t=40, b=10))
        b.plotly_chart(g, width='stretch')
        g = go.Figure(go.Scatter(x=x, y=df.capacity * 100, line=dict(width=2, color=SERIES[2]),
                                 hovertemplate='%{x:.1f}시간 · %{y:.0f}%<extra></extra>'))
        g.add_hline(y=100, line=dict(color='#666666', dash='dash', width=1), annotation_text='만관')
        g.update_layout(height=280, title='수심/관 높이 (%)', xaxis_title='경과 시간 (시간)',
                        margin=dict(l=10, r=10, t=40, b=10))
        b.plotly_chart(g, width='stretch')

# ---------------------------------------------------------------- 하천·방류구
with tab_r:
    st.markdown('방류구에는 **역류방지 수문**이 달려 있습니다. 관 속 수위가 하천 수위보다 높으면 수문이 열려 물이 빠지고, '
                '하천 수위가 더 높으면 수문이 닫혀 관 속에 물이 갇힙니다. ▶ 재생으로 시간에 따른 변화를 보세요.')
    if R.params.river_mode == 'free':
        st.info('이 시나리오는 **자유방류**(하천 영향 없음) 조건이라 하천 수위가 없습니다. '
                '다른 하천 수위 조건으로 실행하면 방류구와 하천 수위의 관계를 볼 수 있습니다.')
    else:
        ods = {rv: outfall_series(R, rv) for rv in RIVERS}
        rows = []
        for rv, od in ods.items():
            dt_h = (od['times'][1] - od['times'][0]).total_seconds() / 3600
            for r in od['table'].itertuples():
                rows.append({'방류구': r.outfall, '하천': RIVERS[rv], '측점': r.station, '관 바닥 (EL.m)': r.invert,
                             '관 윗면 (EL.m)': r.invert + r.height,
                             '수문 닫힌 시간 (h)': (od['status'][r.outfall] == CLOSED).sum() * dt_h,
                             '최대 방류량 (m³/s)': od['flow'][r.outfall].max(), '_river': rv})
        summ = pd.DataFrame(rows).sort_values('수문 닫힌 시간 (h)', ascending=False)
        a, b = st.columns([3, 2])
        sel_of = a.selectbox('방류구 (수문 닫힌 시간이 긴 순)', summ['방류구'].tolist(), format_func=lambda o: (
            lambda r: f"{o} · {r['하천']} {r['측점'].split()[0]} · 관 {r['관 바닥 (EL.m)']:.2f}~{r['관 윗면 (EL.m)']:.2f} m"
                      f" · 닫힘 {r['수문 닫힌 시간 (h)']:.1f}h")(summ.set_index('방류구').loc[o]))
        up_m2 = b.slider('상류 관로 거리 (m)', 50, 1500, 400, 50, key='of_up')
        rv = summ.set_index('방류구').loc[sel_of, '_river']
        node_seq, link_seq = path_through(R.params.model, sel_of, up_m2, 0)
        if len(node_seq) < 2:
            st.info('이 방류구에 연결된 관로를 찾지 못했습니다.')
        else:
            pf = profile_data(R, R.params.model, node_seq, link_seq)
            fig = profile_figure(pf, sel_of, '방류구')
            add_river_to_profile(fig, pf, ods[rv], sel_of, RIVERS[rv])
            st.plotly_chart(fig, width='stretch')
            st.caption('▶ 재생: 하천 수위(오른쪽 파란 면)가 관 속 수위보다 높아지면 수문이 닫히고(🔴), 관 속 물이 상류로 차오릅니다. '
                       '수문 상태는 SWMM이 계산한 방류관 유량으로 판정합니다 (유량이 있으면 열림).')
        st.markdown('**방류구별 요약**')
        st.dataframe(summ.drop(columns='_river'), hide_index=True, width='stretch', column_config={
            c: st.column_config.NumberColumn(format='%.2f') for c in summ.columns[3:7]})
        with st.expander('하천 전체 방류구 한눈에 보기 (하천 종단 방향)'):
            rv2 = st.radio('하천', list(RIVERS), format_func=RIVERS.get, horizontal=True)
            st.plotly_chart(outfall_figure(ods[rv2], RIVERS[rv2]), width='stretch')
            st.caption('가로축은 측점 위치를 하천을 따라 이은 근사 거리입니다 (하상고 자료가 없어 하천 바닥은 그리지 않음). '
                       '점 = 방류구 앞 맨홀의 수위, 물이 없으면 방류구 관 바닥에 빈 원으로 표시.')

# ---------------------------------------------------------------- 시나리오 비교
with tab3:
    if len(ss.runs) < 2:
        st.info('시나리오를 2개 이상 실행하면 여기서 비교할 수 있습니다. 예: 당초 vs 대책1안, 50년 vs 100년 빈도.')
    sel = st.multiselect('비교할 시나리오', names, default=names)
    if sel:
        rows = []
        for n in sel:
            r = ss.runs[n]; k = r.kpi
            rows.append({'시나리오': n, '조건': r.params.describe(), '총강우량 (mm)': k['rain_mm'],
                         '총 월류량 (m³)': k['flood_m3'], '월류 맨홀': k['flood_nodes'], '추정 침수면적 (m²)': k.get('inund_area', float('nan')),
                         '방류 첨두유량 (m³/s)': k['peak_outflow_cms'], '만관 관로': k['full_links'],
                         '계산 시간 (초)': k['elapsed']})
        tbl = pd.DataFrame(rows)
        st.dataframe(tbl, hide_index=True, width='stretch', column_config={
            '총강우량 (mm)': st.column_config.NumberColumn(format='%.1f'),
            '총 월류량 (m³)': st.column_config.NumberColumn(format='%,.0f'),
            '추정 침수면적 (m²)': st.column_config.NumberColumn(format='%,.0f'),
            '방류 첨두유량 (m³/s)': st.column_config.NumberColumn(format='%.2f'),
            '계산 시간 (초)': st.column_config.NumberColumn(format='%.0f')})
        c1, c2 = st.columns(2)
        g = go.Figure(go.Bar(y=tbl['시나리오'], x=tbl['총 월류량 (m³)'], orientation='h',
                             marker_color=[ss.colors[n] for n in sel],
                             text=[f'{v:,.0f}' for v in tbl['총 월류량 (m³)']], textposition='outside',
                             hovertemplate='%{y}: %{x:,.0f} m³<extra></extra>'))
        g.update_layout(height=80 + 50 * len(sel), title='총 월류량 (m³)', margin=dict(l=10, r=40, t=40, b=10),
                        yaxis=dict(autorange='reversed'))
        c1.plotly_chart(g, width='stretch')
        g = go.Figure()
        for n in sel:
            s = ss.runs[n].system
            g.add_trace(go.Scatter(x=hours(s.index), y=s.outflow_cms, name=n, line=dict(width=2, color=ss.colors[n])))
        g.update_layout(height=320, title='하천 방류 수문곡선 (m³/s)', xaxis_title='경과 시간 (시간)',
                        hovermode='x unified', margin=dict(l=10, r=10, t=40, b=10))
        c2.plotly_chart(g, width='stretch')
        g = go.Figure()
        for n in sel:
            s = ss.runs[n].system
            g.add_trace(go.Scatter(x=hours(s.index), y=s.flood_cms, name=n, line=dict(width=2, color=ss.colors[n])))
        g.update_layout(height=320, title='맨홀 월류량 합계 (m³/s)', xaxis_title='경과 시간 (시간)',
                        hovermode='x unified', margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(g, width='stretch')
        with_river = [n for n in sel if getattr(ss.runs[n], 'river', None) is not None]
        if with_river:
            cols = st.columns(len(RIVERS))
            for col, r in zip(cols, RIVERS):
                g = go.Figure()
                for n in with_river:
                    rr = ss.runs[n]
                    rv = rr.river if isinstance(rr.river, pd.DataFrame) else rr.river.to_frame(r)
                    t0 = rr.system.index[0] - pd.Timedelta(minutes=5)
                    g.add_trace(go.Scatter(x=(rv.index - t0).total_seconds() / 3600, y=rv[r].values,
                                           name=n, line=dict(width=2, color=ss.colors[n])))
                g.add_hline(y=0, line=dict(color='#666666', dash='dash', width=1), annotation_text='계획홍수위')
                g.update_layout(height=280, title=f'{RIVERS[r]} 수위 · 계획홍수위 대비 (m)',
                                xaxis_title='경과 시간 (시간)', hovermode='x unified', margin=dict(l=10, r=10, t=40, b=10))
                col.plotly_chart(g, width='stretch')
            free = [n for n in sel if n not in with_river]
            if free:
                st.caption(f"자유방류 시나리오({', '.join(free)})는 하천 수위 영향이 없어 그래프에서 빠집니다.")
        if len(sel) == 2:
            a_, b_ = (ss.runs[n].nodes.set_index('node').flood_m3 for n in sel)
            d = (b_.reindex(a_.index.union(b_.index), fill_value=0) - a_.reindex(a_.index.union(b_.index), fill_value=0))
            d = d[d.abs() > 1].sort_values()
            st.markdown(f'**맨홀별 월류량 변화** ({sel[0]} → {sel[1]}) · 감소 {int((d < 0).sum())}곳, 증가 {int((d > 0).sum())}곳')
            st.dataframe(d.rename('월류량 변화 (m³)').reset_index().rename(columns={'index': '맨홀', 'node': '맨홀'}),
                         hide_index=True, width='stretch', height=240,
                         column_config={'월류량 변화 (m³)': st.column_config.NumberColumn(format='%+,.0f')})

# ---------------------------------------------------------------- 모델·검증
with tab4:
    st.markdown('''
### 모델 개요
- **대상지**: 경상북도 군위군 군위읍 동·서부지구 (124 ha, 위천 좌우안 시가지)
- **원본 모델**: 「군위읍 동·서부지구 하수도정비대책 수립용역」 PCSWMM 7.6 모델 (당초·대책1안)
- **해석 엔진**: EPA SWMM 5.2 (PySWMM으로 웹 서버에서 직접 실행), 동역학파(Dynamic Wave) 흐름추적, Horton 침투
- **방류 조건**: 방류구 24개, 위천·지천 하천 계획홍수위 고정수위 + 역류방지 수문(Flap gate)

### 웹 실행을 위한 경량화
원본(관로 1,930개, 계산간격 0.5초)은 한 번 실행에 약 10분이 걸려 웹에서 바로 쓰기 어렵습니다.
1. **관로 통합**: PCSWMM이 20 m 간격으로 나눈 관 중 단면·조도가 같고 관저고가 직선에서 5 cm 이내인 구간을 하나로 합침
   → 관로 1,930개 → 929개 (총연장 33,562 m 변화 없음)
2. **남기는 노드**: 하수도대장 맨홀 588개, 원본 모델에서 50 m³ 이상 월류한 노드 62개
   (설계·200년·2023 실측 3개 강우, 원본 월류량의 98% 이상 포함), 5 ha 이상 산지 소유역의 유입 노드 3개
3. **소유역 4,178개는 그대로 유지**. 출구가 지워진 소유역은 통합관 끝 노드로 재연결(방류구로는 연결하지 않음)
4. **계산간격**: 짧은 관 길이 보정(Lengthening) + 고정 간격 5초(빠름) / 3초(정밀)
''')
    st.markdown('### 원본 모델(0.5초 가변간격) 대비 검증')
    st.dataframe(pd.DataFrame([
        ['2023-08-10 실측 (144.5 mm)', '59,358 m³ · 626초', '58,300 m³ (−1.8%) · 30초', '57,200 m³ (−3.6%) · 22초'],
        ['원본 설계강우 (213.7 mm)', '104,925 m³ · 581초', '104,716 m³ (−0.2%) · 33초', '103,434 m³ (−1.4%) · 20초'],
        ['200년 빈도 (255.1 mm)', '129,965 m³ · 1,006초', '130,489 m³ (+0.4%) · 32초', '128,946 m³ (−0.8%) · 22초'],
    ], columns=['강우', '원본 총 월류량 · 계산시간', '정밀 모드 (3초)', '빠름 모드 (5초)']), hide_index=True, width='stretch')
    st.markdown('2023-08-10 사상의 방류구 첨두유량 합: 원본 1.769 m³/s → 정밀 1.779 (+0.6%) · 빠름 1.752 (−1.0%). '
                '흐름 연속성 오차는 정밀 1.6%, 빠름 3.0% 이내 (계산 시간은 개발 PC 기준).')
    st.markdown('''
### 사용한 공공데이터
| 자료 | 출처 | 웹앱에서의 역할 |
|---|---|---|
| AWS 1분 강우 (군위 823 등) | 기상청 API허브 | 날짜를 골라 실측강우로 바로 모의. 2023-08-10 자료가 원본 모델 강우와 1분 단위로 일치함을 확인 |
| 단기예보 1시간 강수량 | 공공데이터포털 (기상청 단기예보 조회서비스) | 향후 3일 예보 강우로 모의 |
| 하천 수위 10분 자료 (위천 군위군(사직리), 대상지에서 1.1 km) | 홍수통제소 오픈API | 실측 강우와 같은 기간의 위천 수위를 방류구 경계조건으로 사용. 관측소 계획홍수위 EL. 80.79 m가 모델 위천 측점(80.44~81.25 m) 사이에 위치 |
| 위성영상 배경지도 | Esri World Imagery / 국토교통부 브이월드 | 관망·월류 지도 배경 |

### 하천 수위 조건의 영향
방류구 24곳 중 21곳은 위천·지천에 역류방지 수문(Flap gate)으로 연결됩니다. 원본 용역은 하천이 모의 내내
**계획홍수위**에 있다고 가정했는데, 이 가정이 월류량을 크게 좌우합니다 (당초 관망, 빠름 모드).

| 강우 | 계획홍수위 고정 | 자유방류 | 가상 (두 하천 첨두 −0.5 m, 강우 2시간 뒤) | 가상 (두 하천 첨두 +0.3 m, 강우와 동시) |
|---|---|---|---|---|
| 50년 빈도 | 102,758 m³ | 8,429 m³ (−92%) | 72,671 m³ (−29%) | 94,076 m³ (−8%) |
| 2023-08-10 실측 | 57,202 m³ | 1,879 m³ (−97%) | 33,290 m³ (−42%) | 52,468 m³ (−8%) |

→ 군위읍 월류의 대부분은 **하천 배수위로 수문이 닫혀 관 속 물이 빠지지 못해** 생깁니다.

**실측 하천 수위로 본 2023-08-10**: 위천(사직리)은 강우 첨두 약 2시간 뒤인 14:30에 수위 7.36 m(EL. 80.18 m, 계획홍수위 −0.61 m)까지 올랐습니다. 이 실측 위천 수위(+ 신안천 가상)로 모의하면 총 월류량은 **19,395 m³**로, 계획홍수위 고정 가정(57,202 m³)의 약 1/3입니다 (−66%).
하천은 **위천 본류**(위천교·서부보·못골교, 방류구 7곳)와 **신안천**(신안교·군위교·봉천교·서부낙차공·동부1교, 14곳)으로 나눠 첨두 수위와 시각을 따로 줍니다. 방류구 수위 = 측점 계획홍수위 + 하천별 계획홍수위 대비 값이므로 수면 기울기는 계획홍수위를 따릅니다.

### 간이 침수 추정과 검증
1D 모델에서 맨홀로 넘친 물 중 **15%가 지표에 남는다**고 보고, 그 부피를 원본 PCSWMM 2D 셀로 만든 2 m 지형(DTM)의
낮은 곳부터 채워 침수 범위를 추정합니다 (건물 자리는 물이 들어가지 않음, 계산 0.1초).
15%는 2023-08-10 XP-SWMM 1D+2D 결과로 보정했고, 2024-07 사상으로 검증했습니다 (당초, 외수위 계획홍수위, 수심 0.1 m 이상).

| 사상 | XP-SWMM 1D+2D 침수면적 | 간이 추정 침수면적 | XP2D 침수 중 추정이 맞춘 비율 |
|---|---|---|---|
| 2023-08-10 (보정) | 15,512 m² | 16,824 m² (+8%) | 72% |
| 2024-07-08~10 (검증) | 27,340 m² | 25,884 m² (−5%) | 64% |

흐름 경로와 시간을 고려하지 않아 오목한 곳에 깊게 고이므로(추정 최대 1.9 m, XP2D 0.96 m), **수심보다 침수 범위**를 보는 용도입니다.
지도에서 같은 사상의 XP2D 결과를 비교 레이어로 겹쳐 볼 수 있습니다.

### 한계
- 1D 관망 해석이라 맨홀에서 넘친 물은 지표면으로 흐르지 않고 손실로 계산됩니다 (원본 용역은 2D 지표 해석 병행).
  맨홀 `L-936S`(지천 SR0364 합류부)는 원본에서도 월류량이 가장 큰 지점입니다.
- 신안천에는 수위관측소가 없어 실측 모드에서도 가상 수문곡선을 씁니다. 하천 수위는 측점 계획홍수위 기울기로 평행이동한 근사입니다.
''')
