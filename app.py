"""군위읍 도시침수 시나리오 분석 웹앱 (EPA SWMM 5.2 + PySWMM + Streamlit)."""
import shutil
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gunwi.geo import network, outfall_tags
from gunwi.kma import AWS_STATIONS, aws_minute_rain, forecast_rain
from gunwi.profile import path_through, profile_data
from gunwi.runner import Params, link_series, node_series, run
from gunwi.scenarios import MODELS, MODES, RAINS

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


def profile_figure(pf, focus):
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
    if is_of:  # 하천 수위는 관 안 수위선과 잇지 않고 따로 표시 (역류방지 수문으로 분리)
        fig.add_trace(go.Scatter(x=[x[-1]], y=[pf['max_head'][-1]], mode='markers',
                                 marker=dict(size=12, color='#1b64be', symbol='triangle-down'),
                                 name='하천 수위 (방류구 외수위)', hovertemplate='하천 수위 %{y:.2f} m<extra></extra>'))
    cut = (lambda v: list(v[:-1]) + [None]) if is_of else (lambda v: list(v))
    hv = lambda row: [f'{n}<br>수위 {h:.2f} m · 수심 {h - a:.2f} m' for n, h, a in zip(pf['nodes'], row, inv)]
    t_hr = lambda t: (t - pf['t0']).total_seconds() / 3600
    first = heads.iloc[0].values
    fig.add_trace(go.Scatter(x=x, y=cut(first), mode='lines+markers', line=dict(color='#338ced', width=2.5),
                             marker=dict(size=5), name='수위', text=hv(first), hovertemplate='%{text}<extra></extra>'))
    cur = len(fig.data) - 1
    fig.frames = [go.Frame(data=[go.Scatter(x=x, y=cut(r.values), text=hv(r.values))], traces=[cur],
                           name=f'{t_hr(t):.2f}') for t, r in heads.iterrows()]
    i = pf['nodes'].index(focus)
    fig.add_vline(x=x[i], line=dict(color='#666666', width=1, dash='dot'))
    fig.add_annotation(x=x[i], y=rim[i] if not pd.isna(rim[i]) else inv[i], text=f'선택 맨홀 {focus}', showarrow=True,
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


def link_class(df):
    c = pd.Series(0, index=df.index)
    c[df.depth_ratio >= 0.5] = 1
    c[df.depth_ratio >= 0.8] = 2
    c[df.surcharged_hr > 0] = 3
    return c


# ---------------------------------------------------------------- 사이드바: 모의조건
RAIN_SOURCES = ['모델 내장 강우', '기상청 실측 (AWS 1분)', '기상청 단기예보']
with st.sidebar:
    st.header('① 모의조건 설정')
    src = st.radio('강우 자료', RAIN_SOURCES, help='기상청 자료는 실행할 때 API로 받아옵니다.')
    with st.form('cond'):
        model = st.radio('관망 모델', list(MODELS), format_func=lambda k: MODELS[k]['label'])
        rain, aws_stn, aws_t0, aws_hours = 'T50', 823, None, 24
        go_preview = False
        if src == RAIN_SOURCES[0]:
            rain = st.selectbox('강우 시나리오', list(RAINS), index=3, format_func=lambda k: RAINS[k].label)
            st.caption(RAINS[rain].note)
        elif src == RAIN_SOURCES[1]:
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
        rain_factor = st.slider('강우 할증 배율 (기후변화)', 1.0, 2.0, 1.0, 0.05)
        imperv = st.slider('불투수율 변화 (도시화, %p)', -20, 30, 0, 5)
        rough = st.slider('관 조도계수 배율 (관 노후화)', 1.0, 1.5, 1.0, 0.05)
        mode = st.radio('계산 모드', list(MODES), format_func=lambda k: MODES[k]['label'], horizontal=True)
        default_name = f'S{len(ss.runs) + 1}'
        name = st.text_input('시나리오 이름', value=default_name, max_chars=20)
        go_run = st.form_submit_button('▶ 모델 실행', type='primary', width='stretch')
    st.caption(f'결과는 최대 {MAX_RUNS}개까지 저장되어 비교 탭에서 함께 볼 수 있습니다.')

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
    return f'실측 {aws_t0:%Y-%m-%d %H시}~{aws_hours}h {AWS_STATIONS[aws_stn]["name"]} AWS'


def fetch_rain():
    """선택한 기상청 자료 -> (강우강도 목록 [(시각, mm/hr)], 이름표). 비가 없으면 None."""
    if src == RAIN_SOURCES[1]:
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

if src == RAIN_SOURCES[1] and ss.get('preview'):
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
    p = Params(model=model, rain=rain, rain_factor=rain_factor, imperv_delta=imperv, rough_factor=rough, mode=mode)
    if src != RAIN_SOURCES[0]:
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

tab1, tab2, tab3, tab4 = st.tabs(['📊 대시보드', '📍 지점별 결과', '⚖️ 시나리오 비교', 'ℹ️ 모델·검증'])

# ---------------------------------------------------------------- 대시보드
with tab1:
    def delta(key, fmt):
        return None if B is None else fmt.format(K[key] - B[key])

    c = st.columns(6)
    c[0].metric('총강우량', f"{K['rain_mm']:.1f} mm", delta(('rain_mm'), '{:+.1f} mm'), delta_color='off')
    c[1].metric('총 월류량', f"{K['flood_m3']:,.0f} m³", delta('flood_m3', '{:+,.0f} m³'), delta_color='inverse')
    c[2].metric('월류 맨홀', f"{K['flood_nodes']}곳", delta('flood_nodes', '{:+d}곳'), delta_color='inverse')
    c[3].metric('방류 첨두유량', f"{K['peak_outflow_cms']:.2f} m³/s", delta('peak_outflow_cms', '{:+.2f}'),
                delta_color='off')
    c[4].metric('만관 관로', f"{K['full_links']} / {K['n_links']}", delta('full_links', '{:+d}'), delta_color='inverse')
    c[5].metric('계산 시간', f"{K['elapsed']:.0f}초", help=f"물수지 연속성 오차: 유출 {K['cont_runoff']:.2f}% · "
                                                       f"흐름 {K['cont_flow']:.2f}%")
    if B is not None:
        st.caption(f'▲▼ 증감은 첫 번째 시나리오 **{base_name}** 대비')

    left, right = st.columns([3, 2], gap='large')
    with left:
        h1, h2 = st.columns([3, 2])
        h1.subheader('관로 부하 · 맨홀 월류 지도')
        avail = [k for k in BASEMAPS if k != '브이월드 위성영상' or secret('VWORLD_KEY')]
        bm = h2.selectbox('배경지도', avail, label_visibility='collapsed')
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
            fig.add_trace(go.Scattermap(lon=fl.lon, lat=fl.lat, mode='markers', hoverinfo='skip', showlegend=False,
                                        marker=dict(size=size + 4, color='#ffffff')))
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
        url, attr = BASEMAPS[bm]
        mp = dict(center=dict(lon=nodes.lon.mean(), lat=nodes.lat.mean()), zoom=14.3)
        if url:
            mp.update(style='white-bg', layers=[dict(below='traces', sourcetype='raster',
                                                     source=[url.replace('{key}', secret('VWORLD_KEY'))],
                                                     sourceattribution=attr)])
        else:
            mp.update(style='open-street-map')
        fig.update_layout(map=mp, margin=dict(l=0, r=0, t=0, b=0), height=600,
                          legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01, bgcolor='rgba(255,255,255,0.85)',
                                      font=dict(color='#191919', size=12)), uirevision=R.params.model)
        st.plotly_chart(fig, width='stretch')
        st.caption('관로 색 = 모의 중 최대수심/관 높이 (만관은 압력류가 한 번이라도 발생). '
                   '1D 해석이라 맨홀에서 넘친 물은 지표로 흘러가지 않고 손실로 계산됩니다.')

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
                         '총 월류량 (m³)': k['flood_m3'], '월류 맨홀': k['flood_nodes'],
                         '방류 첨두유량 (m³/s)': k['peak_outflow_cms'], '만관 관로': k['full_links'],
                         '계산 시간 (초)': k['elapsed']})
        tbl = pd.DataFrame(rows)
        st.dataframe(tbl, hide_index=True, width='stretch', column_config={
            '총강우량 (mm)': st.column_config.NumberColumn(format='%.1f'),
            '총 월류량 (m³)': st.column_config.NumberColumn(format='%,.0f'),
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
| 위성영상 배경지도 | Esri World Imagery / 국토교통부 브이월드 | 관망·월류 지도 배경 |

### 한계
- 1D 관망 해석이라 맨홀에서 넘친 물은 지표면으로 흐르지 않고 손실로 계산됩니다 (원본 용역은 2D 지표 해석 병행).
  맨홀 `L-936S`(지천 SR0364 합류부)는 원본에서도 월류량이 가장 큰 지점입니다.
- 방류구 하천 수위는 계획홍수위 고정값입니다.
''')
