from pathlib import Path
import time

import folium
import numpy as np
import pandas as pd
import geopandas as gpd
import streamlit as st
from branca.colormap import linear
from streamlit_folium import st_folium

st.set_page_config(page_title="FARM119 | 스마트 농경지 관리", page_icon="🌱", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
/* FARM119 / editorial agricultural dashboard */
.stApp { background: #F7F8F4; color: #1F332C; }
.block-container { max-width: 1400px; padding-top: 2.2rem; padding-bottom: 3.5rem; }
h1, h2, h3 { font-family: "Pretendard", "Noto Sans KR", sans-serif; color: #1D3D30; letter-spacing: -.035em; }
h2 { font-size: 1.35rem !important; }
h3 { font-size: 1.12rem !important; }
[data-testid="stSidebar"] { background: #EDF1EA; border-right: 1px solid #DCE5DA; }
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
[data-testid="stMetric"] { background: #FFFFFF; padding: 21px 23px; border-radius: 15px; border: 1px solid #E3E9E1; box-shadow: none; min-height: 126px; }
[data-testid="stMetricLabel"] { color: #738578; font-size: .86rem; }
[data-testid="stMetricValue"] { color: #214C38; font-size: 1.65rem; letter-spacing: -.04em; }
[data-testid="stAlert"] { border-radius: 12px; }
.stButton button { border-radius: 10px; font-weight: 600; }
.stButton button[kind="primary"] { background: #24553D; border: 1px solid #24553D; color: white; }
.stButton button[kind="primary"]:hover { background: #31704F; border-color: #31704F; }
button[data-baseweb="tab"] { font-size: .93rem; font-weight: 600; padding: 12px 16px; color: #627668; }
button[data-baseweb="tab"][aria-selected="true"] { color: #234E3A; border-bottom-color: #234E3A; }
[data-baseweb="select"] > div { border-radius: 9px; border-color: #D8E3D7; }
.hero { background: #244A39; border: 1px solid #244A39; padding: 34px 38px; border-radius: 16px; margin-bottom: 21px; color: #F3F6F0; }
.hero h1 { color: #FFFFFF !important; font-size: 2.4rem; font-weight: 800; letter-spacing: -.045em; margin: 0 0 7px; }
.hero p { color: #D6E8D9; margin: 0; line-height: 1.6; font-size: 1rem; }
.hero .eyebrow { color: #AAC9B2; font-size: .73rem; font-weight: 700; letter-spacing: .16em; margin-bottom: 12px; }
.small-note { color: #687F70; font-size: .88rem; }
/* Prevent folium legend from cramming against map edges */
.folium-map { border-radius: 12px; }
@media (max-width: 768px) {
 .block-container { padding-top: 1.1rem; }
 .hero { padding: 26px 22px; }
 .hero h1 { font-size: 1.9rem; }
 [data-testid="stMetric"] { padding: 14px; min-height: 100px; }
}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"
DAILY = OUTPUT / "farm119_soil_moisture_2018_ai_daily.csv"
FULL = OUTPUT / "farm119_soil_moisture_2018_full.csv"
OLD = OUTPUT / "farm119_soil_moisture_201806.csv"
GEO = OUTPUT / "farm119_buyeo_3km_grid.geojson"
AI = OUTPUT / "farm119_ai_anomaly_2018.csv"

@st.cache_data(show_spinner=False)
def load_data():
    if not GEO.exists():
        raise FileNotFoundError(f"격자 파일을 찾을 수 없습니다: {GEO}")
    source = next((p for p in (DAILY, FULL, OLD) if p.exists()), None)
    if source is None:
        raise FileNotFoundError("토양수분 CSV가 없습니다. output 폴더를 확인하세요.")
    soil = pd.read_csv(source)
    grid = gpd.read_file(GEO).to_crs(epsg=4326)
    soil["date"] = pd.to_datetime(soil["date"], errors="coerce")
    soil["soil_moisture"] = pd.to_numeric(soil["soil_moisture"], errors="coerce")
    soil["qa"] = pd.to_numeric(soil["qa"], errors="coerce")
    soil = soil.dropna(subset=["date", "grid_id"])
    ai = pd.DataFrame(columns=["date", "grid_id", "anomaly_label", "anomaly_score", "ai_status"])
    if AI.exists():
        ai = pd.read_csv(AI)
        ai["date"] = pd.to_datetime(ai["date"], errors="coerce")
    return soil, grid, ai, source.name

try:
    soil, grid, ai, source_file = load_data()
except Exception as ex:
    st.error(f"데이터 로딩 오류: {ex}")
    st.info("FARM 119/output 폴더에 GeoJSON과 2018년 토양수분 CSV가 있는지 확인해 주세요.")
    st.stop()

# 웹 표시를 위해 같은 날짜·격자의 대표 레코드를 보장한다.
# 일별 대표 관측 CSV가 없는 경우에만 임시적으로 중복을 1행으로 줄여 표시한다.
soil = soil.sort_values(["date", "grid_id", "source_file"] if "source_file" in soil.columns else ["date", "grid_id"])
removed_duplicates = int(soil.duplicated(["date", "grid_id"]).sum())
if removed_duplicates:
    soil = soil.drop_duplicates(["date", "grid_id"], keep="first").copy()

# AI 결과도 일별 대표 데이터여야 한다.
if not ai.empty:
    ai = ai.dropna(subset=["date", "grid_id"])
    ai = ai.drop_duplicates(["date", "grid_id"], keep="first")

dates = sorted(soil["date"].dt.date.unique())
ids = sorted(grid["grid_id"].dropna().astype(str).unique().tolist())
if not dates or not ids:
    st.error("날짜 또는 격자 정보가 비어 있습니다.")
    st.stop()

if st.session_state.get("current_grid") not in ids:
    st.session_state["current_grid"] = ids[0]

CROPS = {
    "감자": ("🥔", "봄감자: 3–4월 심기, 6–7월 수확(대략)", "괴경 형성·비대기에 수분 변동을 줄이고 배수 상태를 확인하세요."),
    "고구마": ("🍠", "5–6월 삽식, 9–10월 수확(대략)", "삽식 후 활착기에는 건조를 피하고 장기간 과습에도 주의하세요."),
    "고추": ("🌶️", "4–5월 정식, 7–10월 수확(대략)", "개화·착과기에 급격한 건습 변화를 줄이고 배수를 관리하세요."),
    "양파": ("🧅", "가을 파종·정식, 이듬해 봄~초여름 수확(대략)", "생육 재개기와 구 비대기에 건조·과습을 함께 확인하세요."),
    "마늘": ("🧄", "가을 파종, 이듬해 5–6월 수확(대략)", "봄철 생육 재개기와 구 비대기에는 수분과 배수 상태를 확인하세요."),
}

with st.sidebar:
    st.markdown("## 🌱 FARM119")
    st.caption("농경지 토양수분 분석 · 시연용")
    selected_date = st.selectbox("📅 관측 날짜", dates, index=len(dates)-1, format_func=lambda d: d.strftime("%Y년 %m월 %d일"))
    selected_crop = st.selectbox("🌾 재배 작물", list(CROPS))
    map_view = st.radio("🗺️ 지도 범위", ["부여군 확대", "대한민국 전체"], horizontal=False)
    map_mode = st.radio("🎨 지도 표시", ["토양수분", "AI 이상탐지"])
    st.markdown("---")
    st.caption(f"위성자료: SMAP–Sentinel-1 3 km\n\n기준: 2018년 과거 관측자료\n\n자료: {source_file}")

soil_day = soil.loc[soil["date"].dt.date == selected_date].copy()
ai_day = ai.loc[ai["date"].dt.date == selected_date].copy() if not ai.empty else ai.copy()
map_data = grid.merge(soil_day[["grid_id", "soil_moisture", "qa"]], on="grid_id", how="left", validate="one_to_one")
if not ai_day.empty:
    map_data = map_data.merge(ai_day[["grid_id", "anomaly_label", "anomaly_score"]], on="grid_id", how="left", validate="one_to_one")
else:
    map_data["anomaly_label"] = np.nan
    map_data["anomaly_score"] = np.nan

st.markdown("""
<div class="hero">
  <div class="eyebrow">SOIL MOISTURE INTELLIGENCE · BU YEO, KOREA</div>
  <h1>FARM119</h1>
  <p>농경지 수분 상태를 읽고, 관리의 다음 단계를 설계합니다.<br>
  위성 토양수분 모니터링 · AI 이상 패턴 분석 · 현재·미래 가상 관개</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("농경지 포함 격자", f"{len(grid)}개")
c2.metric("해당 날짜 관측 격자", f"{soil_day['grid_id'].nunique()}개")
c3.metric("관측 격자 평균", f"{soil_day['soil_moisture'].mean():.3f} m³/m³" if len(soil_day) else "자료 없음")
c4.metric("해당 날짜 이상탐지", f"{int((ai_day['anomaly_label']==-1).sum())}개" if not ai_day.empty else "자료 없음")

if removed_duplicates:
    st.warning(f"웹 표시를 위해 동일 날짜·격자 중복 {removed_duplicates}행을 임시 제외했습니다. 공식 분석에는 일별 대표 관측 CSV를 사용하세요.")
st.caption("⚠️ NASA 품질 미충족 관측이 포함된 탐색적 분석입니다. 3 km 격자값을 개별 밭의 실제 수분이나 실시간 값으로 해석하지 마세요.")

# FARM119 HOME DASHBOARD START (STEP52)
# This panel is a compact introduction; it intentionally does not infer
# crop water deficit from satellite QA/AI anomaly results.
import html as _farm119_html

_fm_grid = str(st.session_state.get("current_grid", "미선택"))
_fm_rows = map_data.loc[map_data["grid_id"].astype(str).eq(_fm_grid)]
_fm_sm = _fm_rows.iloc[0].get("soil_moisture") if not _fm_rows.empty else None
_fm_ai_label = _fm_rows.iloc[0].get("anomaly_label") if not _fm_rows.empty else None
if pd.notna(_fm_ai_label):
    try:
        _fm_ai_n = int(_fm_ai_label)
    except (ValueError, TypeError):
        _fm_ai_n = None
else:
    _fm_ai_n = None
if _fm_ai_n == -1:
    _fm_ai_text = "이상 패턴"
    _fm_ai_badge = "fm119-warn"
elif _fm_ai_n == 1:
    _fm_ai_text = "일반 패턴"
    _fm_ai_badge = "fm119-good"
else:
    _fm_ai_text = "분석값 없음"
    _fm_ai_badge = "fm119-neutral"

_fm_sm_text = (f"{float(_fm_sm):.3f} m³/m³" if pd.notna(_fm_sm) else "관측 없음")
_fm_day = selected_date.strftime("%Y.%m.%d") if hasattr(selected_date, "strftime") else str(selected_date)
_fm_grid_html = _farm119_html.escape(_fm_grid)
_fm_crop_html = _farm119_html.escape(str(selected_crop))
_fm_ai_html = _farm119_html.escape(_fm_ai_text)
_fm_sm_html = _farm119_html.escape(_fm_sm_text)
_fm_day_html = _farm119_html.escape(_fm_day)

st.markdown("""
<style>
/* STEP52: standalone FARM119 home-journey cards; no effect on charts or models */
.fm119-journey {background:#fff; border:1px solid #dfe8dd; border-radius:18px;
    padding:22px 24px 23px; margin:12px 0 23px; box-shadow:0 7px 28px rgba(30,68,47,.045);}
.fm119-journey-head {display:flex; flex-wrap:wrap; align-items:center;
    justify-content:space-between; gap:12px; margin-bottom:18px;}
.fm119-kicker {font-size:11px; letter-spacing:.13em; font-weight:800; color:#58846d;}
.fm119-journey-title {font-size:20px; letter-spacing:-.04em; font-weight:850;
    color:#214b36; margin:4px 0 0;}
.fm119-hint {color:#6b8574; font-size:12px; background:#f0f6ef;
    border:1px solid #e1eddf; border-radius:30px; padding:8px 11px;}
.fm119-steps {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:11px;}
.fm119-step {min-width:0; background:#f8faf6; border:1px solid #e7eee4;
    border-radius:12px; padding:15px 15px 13px;}
.fm119-step:first-child {background:#eef7ef; border-color:#d5e9d7;}
.fm119-step-n {color:#769380; font-size:11px; font-weight:750; margin-bottom:8px;}
.fm119-step-title {font-size:14px; color:#315a45; font-weight:800; margin-bottom:6px;}
.fm119-step-value {color:#173e2c; font-size:17px; letter-spacing:-.025em;
    font-weight:800; overflow-wrap:anywhere; line-height:1.3;}
.fm119-step-sub {font-size:11px; color:#738779; margin-top:7px; line-height:1.45;}
.fm119-status {display:inline-block; border-radius:50px; font-size:14px;
    padding:4px 10px; line-height:1.6;}
.fm119-warn {background:#fff0e7; color:#a74e22;}
.fm119-good {background:#e5f3e8; color:#235c38;}
.fm119-neutral {background:#edf0ed; color:#607369;}
.fm119-footnote {margin-top:13px; color:#7b8e80; font-size:11px;
    line-height:1.55;}
@media(max-width:920px) {.fm119-steps{grid-template-columns:repeat(2,minmax(0,1fr));}}
@media(max-width:540px) {.fm119-journey{padding:17px 14px;}
    .fm119-steps{grid-template-columns:1fr;} .fm119-journey-title{font-size:18px;}}
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<section class="fm119-journey" aria-label="FARM119 서비스 이용 흐름">
  <div class="fm119-journey-head">
    <div><div class="fm119-kicker">FARM119 · SERVICE FLOW</div>
      <div class="fm119-journey-title">농경지 진단부터 미래 관개까지, 한눈에</div></div>
    <div class="fm119-hint">아래 메뉴에서 각 단계를 자세히 확인하세요 ↘</div>
  </div>
  <div class="fm119-steps">
    <div class="fm119-step">
      <div class="fm119-step-n">STEP 01 · 🗺️ 농경지 지도</div>
      <div class="fm119-step-title">분석 격자 선택</div>
      <div class="fm119-step-value">{_fm_grid_html}</div>
      <div class="fm119-step-sub">{_fm_day_html} · 토양수분 {_fm_sm_html}</div>
    </div>
    <div class="fm119-step">
      <div class="fm119-step-n">STEP 02 · 🧠 AI 분석</div>
      <div class="fm119-step-title">관측 패턴 확인</div>
      <div class="fm119-step-value"><span class="fm119-status {_fm_ai_badge}">{_fm_ai_html}</span></div>
      <div class="fm119-step-sub">통계적 이상탐지 · 가뭄 확정 아님</div>
    </div>
    <div class="fm119-step">
      <div class="fm119-step-n">STEP 03 · 🌾 작물 가이드</div>
      <div class="fm119-step-title">작물별 관리 기준</div>
      <div class="fm119-step-value">{_fm_crop_html}</div>
      <div class="fm119-step-sub">토양·작물 조건을 가정해 시뮬레이션</div>
    </div>
    <div class="fm119-step">
      <div class="fm119-step-n">STEP 04 · 🌦️ 미래 관개</div>
      <div class="fm119-step-title">관개 계획 시뮬레이션</div>
      <div class="fm119-step-value">현재 + 향후 5일</div>
      <div class="fm119-step-sub">기상예보 기반 가상 관개 시나리오</div>
    </div>
  </div>
  <div class="fm119-footnote">※ 2018년 위성 관측값과 현재 기상예보는 서로 다른 시점의 자료입니다. 미래 관개는 가정한 초기 근권 수분을 이용한 연구·시연용 계산입니다.</div>
</section>
""", unsafe_allow_html=True)
# FARM119 HOME DASHBOARD END (STEP52)

tab_map, tab_ai, tab_crop, tab_water, tab_forecast, tab_data = st.tabs(
    [
        "🗺️ 농경지 지도",
        "🧠 AI 분석",
        "🌾 작물 가이드",
        "🚿 가상 관개",
        "🌦️ 미래 관개",
        "📊 데이터 분석",
    ]
)

with tab_map:
    st.subheader("부여군 3 km 토양수분 분포")
    center = grid.geometry.union_all().centroid
    if map_view == "대한민국 전체":
        m = folium.Map(location=[36.4, 127.8], zoom_start=7, tiles="OpenStreetMap", control_scale=True)
    else:
        m = folium.Map(location=[center.y, center.x], zoom_start=11, tiles="OpenStreetMap", control_scale=True)
    folium.Marker([center.y, center.x], tooltip="부여군 분석 대상지 중심", icon=folium.Icon(color="red", icon="info-sign")).add_to(m)
    cmap = linear.YlGnBu_09.scale(0, 0.6)
    cmap.caption = "체적토양수분 (m³/m³)"

    def style(feature):
        p = feature["properties"]
        sm = p.get("soil_moisture")
        label = p.get("anomaly_label")
        if map_mode == "AI 이상탐지":
            if label is None or pd.isna(label):
                color = "#cbd5d1"
            elif int(label) == -1:
                color = "#f97316"
            else:
                color = "#36ad77"
        else:
            color = "#cbd5d1" if sm is None or pd.isna(sm) else cmap(float(sm))
        return {"fillColor": color, "color": "#42564c", "weight": 1, "fillOpacity": 0.78}

    geojson = folium.GeoJson(map_data.to_json(), name="SMAP 3 km", style_function=style,
        tooltip=folium.GeoJsonTooltip(fields=['grid_id', 'soil_moisture', 'farm_ratio'],
        aliases=['격자 ID', '토양수분 (m³/m³)', '밭 포함 면적비 (%)'], localize=True))
    geojson.add_to(m)
    if map_mode == "토양수분":
        cmap.add_to(m)
    if map_view == "부여군 확대":
        b = grid.total_bounds
        m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    else:
        st.caption("전국 보기에서는 부여군이 작게 표시됩니다. 부여군 확대를 선택하면 격자를 자세히 볼 수 있습니다.")
    st.caption("🟢 정상 패턴 · 🟠 AI 이상탐지 · 회색: 관측/분석자료 없음" if map_mode == "AI 이상탐지" else "색상은 토양수분 값이며, 작물의 적정 수분 판정은 아닙니다.")
    result = st_folium(m, height=470, use_container_width=True, returned_objects=["last_active_drawing"], key="farm119_map")
    if result and isinstance(result.get("last_active_drawing"), dict):
        clicked_id = result["last_active_drawing"].get("properties", {}).get("grid_id")
        if clicked_id in ids and clicked_id != st.session_state.get("last_map_click"):
            st.session_state["last_map_click"] = clicked_id
            st.session_state["current_grid"] = clicked_id
            st.rerun()
    current = st.selectbox("🔎 상세정보를 확인할 격자", ids, index=ids.index(st.session_state["current_grid"]))
    st.session_state["current_grid"] = current
    selected_grid = st.session_state["current_grid"]
    row = map_data.loc[map_data["grid_id"] == selected_grid].iloc[0]
    cols = st.columns(4)
    cols[0].metric("격자 ID", selected_grid)
    cols[1].metric("토양수분", f"{row['soil_moisture']:.3f} m³/m³" if pd.notna(row['soil_moisture']) else "관측 없음")
    cols[2].metric("밭 면적 비율", f"{row['farm_ratio']:.2f}%")
    cols[3].metric("관측 상태", "관측 있음" if pd.notna(row["soil_moisture"]) else "미관측")

# 모든 탭에 공통으로 사용될 선택 격자
selected_grid = st.session_state["current_grid"]
selected_row = map_data.loc[map_data["grid_id"] == selected_grid].iloc[0]
sm = selected_row["soil_moisture"]
qa = selected_row["qa"]

with tab_ai:
    st.subheader('🧠 Isolation Forest 이상탐지')
    st.caption("2018년 3,959개 날짜별 대표 관측 레코드로 학습한 탐색적 결과 · contamination=0.05 설정")
    if ai_day.empty:
        st.info("이 날짜의 AI 분석 결과가 없습니다.")
    else:
        a1, a2, a3 = st.columns(3)
        a1.metric("정상 패턴", int((ai_day['anomaly_label'] == 1).sum()))
        a2.metric("이상탐지", int((ai_day['anomaly_label'] == -1).sum()))
        a3.metric("분석 격자 수", ai_day["grid_id"].nunique())
        matched = ai_day.loc[ai_day["grid_id"] == selected_grid]
        if matched.empty:
            st.info(f"{selected_grid}의 해당 날짜 AI 결과가 없습니다.")
        else:
            a = matched.iloc[0]
            if int(a["anomaly_label"]) == -1:
                st.warning(f"🟠 {selected_grid} : 일반적인 관측 패턴에서 벗어난 값")
            else:
                st.success(f"🟢 {selected_grid} : 모델상 정상 패턴")
            st.metric("AI 이상점수 (낮을수록 이상에 가까움)", f"{a['anomaly_score']:.4f}")
    st.info("AI 이상탐지는 가뭄 판정이나 관개 필요성 예측이 아닙니다. 모델의 독립 검증은 아직 수행하지 않았습니다.")
    # FARM119 STEP40 model A/B/C holdout panel
    from farm119_ai_comparison_panel import render_ai_comparison_panel
    render_ai_comparison_panel(selected_grid=selected_grid, selected_date=selected_date)
    # FARM119 STEP41 separate AI / scenario dryness / QA
    from farm119_status_panel import render_status_panel
    render_status_panel(
        selected_grid=selected_grid, selected_date=selected_date,
        selected_crop=selected_crop, soil_moisture=sm,
        qa=qa, ai_label=selected_row.get('anomaly_label', None)
    )

with tab_crop:
    st.subheader("🌾 작물별 생육 및 수분 관리")
    emoji, season, note = CROPS[selected_crop]
    st.markdown(f"### {emoji} {selected_crop}")
    st.info(f"**대략적 재배 시기(중부 노지 예시)**: {season}")
    st.write(f"**수분 관리 관찰 포인트:** {note}")
    st.write("작물별 적정 체적토양수분은 토양의 포장용수량·영구위조점, 뿌리깊이, 생육단계에 따라 달라집니다.")
    st.caption("재배 시기는 품종·기상·재배형태에 따라 다릅니다. 여기에는 검증되지 않은 작물별 토양수분 수치를 입력하지 않았습니다.")

with tab_water:
    # FARM119 STEP44 linked diagnosis-to-irrigation demo
    from farm119_guided_flow_panel import render_guided_flow_panel
    render_guided_flow_panel(
        selected_grid=selected_grid, selected_date=selected_date,
        selected_crop=selected_crop, soil_moisture=sm, qa=qa,
        ai_label=selected_row.get('anomaly_label', None)
    )
    st.subheader("🚿 스마트 스프링클러 — 가상 관개 실험")
    st.caption(f"대상: {selected_grid} · {selected_crop} · {selected_date} | 실제 장치 제어 없음")
    if pd.isna(sm):
        st.warning("선택한 날짜·격자에 위성 토양수분 값이 없어 시뮬레이션을 실행할 수 없습니다.")
    else:
        s1, s2, s3 = st.columns(3)
        with s1:
            fc = st.number_input("포장용수량 FC (m³/m³)", 0.01, 0.80, 0.30, 0.01)
        with s2:
            pwp = st.number_input("영구위조점 PWP (m³/m³)", 0.0, 0.70, 0.10, 0.01)
        with s3:
            threshold = st.slider("시연용 수분 관리 기준 (%)", 10, 90, 50, 5)
        s4, s5, s6 = st.columns(3)
        with s4:
            mm = st.slider("관개량 (mm)", 1, 50, 10)
        with s5:
            efficiency = st.slider("유효 저장 비율 (%)", 30, 100, 80, 5)
        with s6:
            depth = st.slider("가정 토양층 깊이 (m)", 0.10, 1.00, 0.30, 0.05)
        if fc <= pwp:
            st.error("포장용수량은 영구위조점보다 커야 합니다.")
        else:
            available = (float(sm) - pwp) / (fc - pwp) * 100
            status = "관리 기준 미달" if available < threshold else "관리 기준 충족"
            if float(sm) >= fc:
                status = "FC 이상 (추가 저장 없음)"
            st.metric("현재 위성 토양수분", f"{float(sm):.3f} m³/m³")
            st.metric("가정한 유효수분 잔여 비율", f"{available:.1f}%")
            if available < threshold:
                st.warning(status)
            else:
                st.success(status)
            delta = mm * efficiency / 100 / (1000 * depth)
            final = max(float(sm), min(fc, float(sm) + delta))
            actual = final - float(sm)
            sim_key = (selected_grid, str(selected_date), selected_crop, float(sm), fc, pwp, threshold, mm, efficiency, depth)
            if st.session_state.get("sim_key") != sim_key:
                st.session_state["sim_key"] = sim_key
                st.session_state["sim_done"] = False
            if st.button("🚿 스프링클러 가상 작동", type="primary", use_container_width=True):
                if actual <= 0:
                    st.info("현재 설정에서는 추가 저장 가능한 수분량이 0입니다.")
                else:
                    bar = st.progress(0)
                    dynamic = st.empty()
                    for step in range(21):
                        p = step / 20
                        bar.progress(p)
                        dynamic.metric("가상 관개 진행 토양수분", f"{float(sm) + actual*p:.3f} m³/m³")
                        time.sleep(0.025)
                    st.session_state["sim_done"] = True
            if st.session_state.get("sim_done"):
                r1, r2, r3 = st.columns(3)
                r1.metric("관개 전", f"{float(sm):.3f} m³/m³")
                r2.metric("관개 후 (계산)", f"{final:.3f} m³/m³", delta=f"+{actual:.3f}")
                r3.metric("토양 저장량 (계산)", f"{actual*depth*1000:.1f} mm")
                st.bar_chart(pd.DataFrame({"토양수분 (m³/m³)": [float(sm), final]}, index=["관개 전", "관개 후"]))
                final_available = (final-pwp)/(fc-pwp)*100
                if final_available >= threshold:
                    st.success("계산상 기준 충족")
                else:
                    st.warning("계산상 기준 미달")
    st.warning("위성 격자의 표층 토양수분을 가정한 토양층 전체에 동일하게 적용하는 단순 시연입니다. 침투·증발산·배수 등을 반영하지 않으며 실제 관개 권고가 아닙니다.")
    # FARM119 STEP28 RAIN IRRIGATION

    st.divider()

    st.markdown(
        "### 강수량을 고려한 가상 관개 시나리오"
    )

    st.caption(
        "앞으로 내릴 비의 양을 가정하여 "
        "관개 전후 토양수분을 비교합니다."
    )

    st.info(
        "예상 강수량은 기상청 예보가 아니라 "
        "사용자가 직접 설정하는 가상 조건입니다."
    )

    if pd.notna(sm):

        # 이 탭의 기존 관개 설정값 활용
        if fc > pwp:

            expected_rain = st.slider(
                "가정한 향후 강수량 (mm)",
                min_value=0,
                max_value=50,
                value=10,
                step=1,
                key="step28_expected_rain"
            )

            rain_storage = st.slider(
                "가정한 강수 유효 저장 비율 (%)",
                min_value=0,
                max_value=100,
                value=70,
                step=5,
                key="step28_rain_storage"
            )

            # 관개만 적용한 경우
            initial = float(sm)

            irrigation_delta = (
                mm * (efficiency / 100)
            ) / (1000 * depth)

            irrigation_only = max(
                initial,
                min(fc, initial + irrigation_delta)
            )

            # 가정한 강수량에 따른 수분 증가
            rain_delta = (
                expected_rain * (rain_storage / 100)
            ) / (1000 * depth)

            rain_only = max(
                initial,
                min(fc, initial + rain_delta)
            )

            # 가상 강수 + 관개
            combined = max(
                initial,
                min(
                    fc,
                    initial + irrigation_delta + rain_delta
                )
            )

            st.markdown("#### 시나리오별 토양수분")

            sim1, sim2, sim3 = st.columns(3)

            sim1.metric(
                "현재 토양수분",
                f"{initial:.3f} m³/m³"
            )

            sim2.metric(
                "관개만 적용",
                f"{irrigation_only:.3f} m³/m³"
            )

            sim3.metric(
                "가상 강수 + 관개",
                f"{combined:.3f} m³/m³"
            )

            comparison = pd.DataFrame({
                "시나리오": [
                    "현재",
                    "가상 강수만",
                    "관개만",
                    "가상 강수 + 관개"
                ],
                "토양수분": [
                    initial,
                    rain_only,
                    irrigation_only,
                    combined
                ]
            })

            st.bar_chart(
                comparison.set_index("시나리오"),
                y="토양수분",
                y_label="체적토양수분 (m³/m³)"
            )

            st.markdown("#### 시뮬레이션 결과")

            # 관리 기준 토양수분
            target_sm = pwp + (
                threshold / 100
            ) * (fc - pwp)

            # 예상 강수만 적용한 상태에서
            # 관리 기준까지 필요한 저장 수분
            deficit = max(
                0.0,
                target_sm - rain_only
            )

            # 필요한 관개량 계산
            # 단순 물수지 가정
            if efficiency > 0:

                estimated_mm = (
                    deficit * 1000 * depth
                ) / (efficiency / 100)

                if estimated_mm <= 0:

                    st.success(
                        "가정한 강수만으로도 "
                        "설정한 수분 관리 기준에 도달합니다."
                    )

                else:

                    st.metric(
                        "가정 조건에서 기준 도달에 필요한 관개량",
                        f"{estimated_mm:.1f} mm"
                    )

                    st.caption(
                        "설정한 관리 기준까지의 부족분을 "
                        "단순 물수지로 환산한 값입니다."
                    )

            st.warning(
                "본 계산은 가상 시나리오입니다. "
                "실제 강수 예보, 침투, 유출, 배수, "
                "증발산 및 토양의 공간적 차이를 "
                "반영하지 않습니다. "
                "실제 관개 권고에 사용하지 마세요."
            )

        else:

            st.error(
                "FC는 PWP보다 커야 합니다."
            )

    else:

        st.info(
            "선택한 날짜와 격자에 "
            "토양수분 관측값이 없습니다."
        )
    # FARM119 STEP39 crop irrigation panel (v1)
    from farm119_irrigation_panel import render_irrigation_panel
    render_irrigation_panel(
        initial_sm=sm, selected_crop=selected_crop,
        selected_date=selected_date, selected_grid=selected_grid
    )



# FARM119 STEP 51-2: 미래 관개 플래너

with tab_forecast:
    from farm119_forecast_irrigation_panel import render_forecast_irrigation_panel

    render_forecast_irrigation_panel(
        selected_crop=selected_crop,
        selected_grid=selected_grid
    )


with tab_data:
    # FARM119 STEP45-2 UNIFIED DATA VIEW
    # FARM119 STEP45-2 UNIFIED DATA VIEW
    _farm119_data_mode = st.radio(
        '분석 화면', ['📈 통합 분석', '🔬 상세 연구자료'],
        horizontal=True, key='farm119_step452_data_mode',
        label_visibility='collapsed'
    )
    if _farm119_data_mode == '📈 통합 분석':
        from farm119_unified_data_panel import render_unified_data_panel
        render_unified_data_panel(soil=soil, selected_grid=selected_grid, selected_date=selected_date)
    else:

        import altair as alt

        st.subheader("농경지 토양수분 및 기상 분석")

        st.caption(
            "2018년 NASA 위성 토양수분과 "
            "기상청 부여 관측소 강수량·기온 비교"
        )

        # ======================================
        # 1. 기상자료 불러오기
        # ======================================

        weather_file = (
            Path(__file__).resolve().parent
            / "output"
            / "buyeo_weather_2018_clean.csv"
        )

        weather = pd.read_csv(
            weather_file,
            parse_dates=["date"]
        )

        weather["rainfall_mm"] = pd.to_numeric(
            weather["rainfall_mm"],
            errors="coerce"
        )

        weather["temperature_c"] = pd.to_numeric(
            weather["temperature_c"],
            errors="coerce"
        )

        # 선택 격자의 토양수분 자료
        hist = soil.loc[
            soil["grid_id"] == selected_grid
        ].copy()

        hist = hist.sort_values("date")

        # ======================================
        # 2. 날짜별 기상정보
        # ======================================

        st.markdown("### 선택 날짜의 관측 현황")

        selected_weather = weather.loc[
            weather["date"].dt.date == selected_date
        ]

        selected_soil = hist.loc[
            hist["date"].dt.date == selected_date
        ]

        def show_number(value, unit, digits=1):
            if pd.isna(value):
                return "자료 없음"
            return f"{float(value):.{digits}f} {unit}"

        if selected_weather.empty:
            rain_value = float("nan")
            temp_value = float("nan")
        else:
            rain_value = selected_weather.iloc[0]["rainfall_mm"]
            temp_value = selected_weather.iloc[0]["temperature_c"]

        if selected_soil.empty:
            soil_value = float("nan")
        else:
            soil_value = selected_soil.iloc[0]["soil_moisture"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "위성 토양수분",
            show_number(soil_value, "m³/m³", 3)
        )

        c2.metric(
            "부여 관측소 일강수량",
            show_number(rain_value, "mm")
        )

        c3.metric(
            "부여 관측소 평균기온",
            show_number(temp_value, "℃")
        )

        st.caption(
            "강수량 자료가 없는 날짜는 0mm가 아닌 "
            "'자료 없음'으로 표시합니다."
        )

        # ======================================
        # 3. 토양수분·강수량 통합 그래프
        # ======================================

        st.markdown("### 토양수분과 강수량 변화")

        st.write(
            "위성 관측일의 토양수분 변화와 "
            "부여 관측소의 일강수량을 비교합니다."
        )

        if hist.empty:

            st.info(
                "선택한 격자의 토양수분 자료가 없습니다."
            )

        else:

            # 토양수분 선그래프
            soil_chart = (
                alt.Chart(hist)
                .mark_line(
                    color="#26745D",
                    point=True
                )
                .encode(
                    x=alt.X(
                        "date:T",
                        title="날짜"
                    ),
                    y=alt.Y(
                        "soil_moisture:Q",
                        title="토양수분 (m³/m³)",
                        scale=alt.Scale(zero=False)
                    ),
                    tooltip=[
                        alt.Tooltip(
                            "date:T",
                            title="날짜",
                            format="%Y-%m-%d"
                        ),
                        alt.Tooltip(
                            "soil_moisture:Q",
                            title="토양수분",
                            format=".4f"
                        )
                    ]
                )
                .properties(height=250)
            )

            # 강수량 막대그래프
            rain_chart = (
                alt.Chart(
                    weather.dropna(
                        subset=["rainfall_mm"]
                    )
                )
                .mark_bar(
                    color="#78AEDA",
                    size=4
                )
                .encode(
                    x=alt.X(
                        "date:T",
                        title="날짜"
                    ),
                    y=alt.Y(
                        "rainfall_mm:Q",
                        title="일강수량 (mm)"
                    ),
                    tooltip=[
                        alt.Tooltip(
                            "date:T",
                            title="날짜",
                            format="%Y-%m-%d"
                        ),
                        alt.Tooltip(
                            "rainfall_mm:Q",
                            title="강수량",
                            format=".1f"
                        )
                    ]
                )
                .properties(height=180)
            )

            combined_chart = (
                alt.vconcat(
                    soil_chart,
                    rain_chart
                )
                .resolve_scale(
                    x="shared"
                )
            )

            st.altair_chart(
                combined_chart,
                use_container_width=True
            )

            st.caption(
                "상단: SMAP–Sentinel-1 3 km 토양수분 | "
                "하단: 기상청 부여 ASOS 일강수량. "
                "관측되지 않은 토양수분 날짜는 "
                "임의로 보간하지 않았습니다. "
                "강수량 결측일은 막대를 표시하지 않습니다."
            )

        # ======================================
        # 4. 평균기온 그래프
        # ======================================

        st.markdown("### 2018년 평균기온 변화")

        temp_chart = (
            alt.Chart(
                weather.dropna(
                    subset=["temperature_c"]
                )
            )
            .mark_line(
                color="#D68A59"
            )
            .encode(
                x=alt.X(
                    "date:T",
                    title="날짜"
                ),
                y=alt.Y(
                    "temperature_c:Q",
                    title="평균기온 (℃)"
                ),
                tooltip=[
                    alt.Tooltip(
                        "date:T",
                        title="날짜",
                        format="%Y-%m-%d"
                    ),
                    alt.Tooltip(
                        "temperature_c:Q",
                        title="평균기온",
                        format=".1f"
                    )
                ]
            )
            .properties(height=230)
        )

        st.altair_chart(
            temp_chart,
            use_container_width=True
        )

        # ======================================
        # 5. 선택 격자의 관측자료 표
        # ======================================

        st.markdown("### 선택 격자 관측자료")

        if not hist.empty:

            display_df = pd.DataFrame({
                "관측 날짜": hist["date"].dt.strftime(
                    "%Y-%m-%d"
                ),
                "토양수분 (m³/m³)":
                    hist["soil_moisture"].round(4)
            })

            # 저장된 관측시간이 있으면 표시
            if "observation_time" in hist.columns:

                display_df.insert(
                    1,
                    "관측 장면 시작시간 (UTC)",
                    pd.to_datetime(
                        hist["observation_time"],
                        errors="coerce",
                        utc=True
                    ).dt.strftime("%H:%M:%S")
                )

            st.dataframe(
                display_df,
                hide_index=True,
                use_container_width=True
            )

            # 원본 CSV는 품질정보 보존
            st.download_button(
                "선택 격자 원본 CSV 다운로드",
                hist.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name=(
                    f"FARM119_{selected_grid}_2018.csv"
                ),
                mime="text/csv"
            )

        # ======================================
        # 6. 품질 및 자료 안내
        # ======================================

        with st.expander("자료 출처 및 품질 안내"):

            st.write(
                "토양수분: NASA SMAP–Sentinel-1 "
                "3 km 위성자료"
            )

            st.write(
                "강수량·평균기온: 기상청 부여 "
                "종관기상관측소(236)"
            )

            st.write(
                "위성자료에는 권장 품질 기준을 "
                "충족하지 못하는 관측값이 포함되어 "
                "있습니다. 결과 해석에 주의가 필요합니다."
            )

            st.write(
                "부여 관측소의 강수량은 개별 3 km "
                "격자의 실제 강수량과 다를 수 있습니다."
            )

            st.write(
                "강수량과 토양수분의 변화가 함께 "
                "나타나더라도 강수만을 변화 원인으로 "
                "단정할 수 없습니다."
            )

        st.caption(
            "FARM119 · 2018년 과거 관측자료 기반 "
            "연구 및 시연용 서비스"
        )
        # FARM119 STEP28 RAIN ANALYSIS

        import pandas as pd

        st.divider()
        st.markdown("### 강수 전후 토양수분 변화 분석")

        st.caption(
            "기상청 부여 ASOS 관측소의 강수량과 "
            "선택 격자의 위성 토양수분 변화를 비교합니다."
        )

        step28_weather_path = (
            Path(__file__).resolve().parent
            / "output"
            / "buyeo_weather_2018_clean.csv"
        )

        step28_weather = pd.read_csv(
            step28_weather_path,
            parse_dates=["date"]
        )

        step28_weather["rainfall_mm"] = pd.to_numeric(
            step28_weather["rainfall_mm"],
            errors="coerce"
        )

        step28_weather["temperature_c"] = pd.to_numeric(
            step28_weather["temperature_c"],
            errors="coerce"
        )

        step28_weather["date"] = (
            step28_weather["date"].dt.normalize()
        )

        # 선택 격자 자료
        step28_hist = soil.loc[
            soil["grid_id"] == selected_grid,
            ["date", "soil_moisture"]
        ].copy()

        step28_hist["date"] = pd.to_datetime(
            step28_hist["date"]
        )

        step28_hist = (
            step28_hist
            .sort_values("date")
            .reset_index(drop=True)
        )

        # 선택 날짜 이전 자료만 확인
        step28_previous = step28_hist.loc[
            step28_hist["date"].dt.date < selected_date
        ]

        step28_current = step28_hist.loc[
            step28_hist["date"].dt.date == selected_date
        ]

        if step28_current.empty or step28_previous.empty:

            st.info(
                "선택한 날짜 또는 이전 관측일의 "
                "토양수분 자료가 부족합니다."
            )

        else:

            previous_row = step28_previous.iloc[-1]
            current_row = step28_current.iloc[0]

            previous_date = previous_row["date"]
            current_date = current_row["date"]

            previous_sm = float(
                previous_row["soil_moisture"]
            )

            current_sm = float(
                current_row["soil_moisture"]
            )

            change_sm = current_sm - previous_sm

            st.markdown("#### 이전 관측일과 현재 비교")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "이전 관측 토양수분",
                f"{previous_sm:.3f} m³/m³"
            )

            c2.metric(
                "현재 토양수분",
                f"{current_sm:.3f} m³/m³"
            )

            c3.metric(
                "토양수분 변화량",
                f"{change_sm:+.3f} m³/m³"
            )

            st.caption(
                f"비교 기간: "
                f"{previous_date:%Y-%m-%d} ~ "
                f"{current_date:%Y-%m-%d}"
            )

            # 이전 관측 다음 날부터 현재까지
            interval_dates = pd.date_range(
                previous_date.normalize()
                + pd.Timedelta(days=1),
                current_date.normalize(),
                freq="D"
            )

            interval_weather = (
                step28_weather
                .set_index("date")
                .reindex(interval_dates)
            )

            recorded_days = int(
                interval_weather["rainfall_mm"]
                .notna()
                .sum()
            )

            total_days = len(interval_dates)

            # 모든 날짜에 강수량 값이 있을 때만 합산
            if total_days > 0 and recorded_days == total_days:

                interval_rain = (
                    interval_weather["rainfall_mm"].sum()
                )

                st.metric(
                    "관측 간격 누적강수량",
                    f"{interval_rain:.1f} mm"
                )

            else:

                st.info(
                    "관측 간격의 강수량 기록이 "
                    "모두 확보되지 않아 누적강수량을 "
                    "확정할 수 없습니다."
                )

                st.write(
                    f"강수량 기록이 있는 날짜: "
                    f"{recorded_days}/{total_days}일"
                )

            if change_sm > 0:

                st.success(
                    "이전 위성 관측일보다 "
                    "토양수분이 증가했습니다."
                )

            elif change_sm < 0:

                st.warning(
                    "이전 위성 관측일보다 "
                    "토양수분이 감소했습니다."
                )

            else:

                st.info(
                    "이전 위성 관측일과 "
                    "토양수분이 동일합니다."
                )

            st.caption(
                "토양수분 변화는 강수 외에도 "
                "관개, 배수, 증발산, 관측 조건의 "
                "영향을 받을 수 있습니다."
            )

        # 최근 강수량 확인
        st.markdown("#### 선택 날짜의 선행 강수량")

        step28_selected_ts = pd.Timestamp(selected_date)

        step28_rain_metrics = []

        for window in [3, 7]:

            window_dates = pd.date_range(
                end=step28_selected_ts,
                periods=window,
                freq="D"
            )

            window_data = (
                step28_weather
                .set_index("date")
                .reindex(window_dates)["rainfall_mm"]
            )

            if window_data.notna().all():

                step28_rain_metrics.append(
                    f"{window_data.sum():.1f} mm"
                )

            else:

                step28_rain_metrics.append(
                    "자료 불충분"
                )

        rc1, rc2 = st.columns(2)

        rc1.metric(
            "최근 3일 누적강수량",
            step28_rain_metrics[0]
        )

        rc2.metric(
            "최근 7일 누적강수량",
            step28_rain_metrics[1]
        )

        st.caption(
            "선택 날짜 포함 누적강수량입니다. "
            "강수량이 비어 있는 날짜가 있으면 "
            "합계를 표시하지 않습니다."
        )
        # FARM119 STEP42 rain soil AI exploratory panel
        from farm119_rain_soil_panel import render_rain_soil_panel
        render_rain_soil_panel(soil=soil, selected_grid=selected_grid, selected_date=selected_date)
        # FARM119 STEP43 quality and farm coverage panel
        from farm119_qa_farmratio_panel import render_qa_farmratio_panel
        render_qa_farmratio_panel(soil=soil, grid=grid, ai=ai, selected_grid=selected_grid, selected_date=selected_date)

st.divider()
st.caption("FARM119 | 충남 부여군 밭 팜맵 및 NASA SMAP–Sentinel-1 3 km 자료 기반 연구 시연 · 실시간 서비스 아님")



# ==========================================
# FARM119 MODERN DESIGN
# ==========================================

st.markdown(
    '''
    <style>

    /* 전체 배경 */
    .stApp {
        background-color: #F8F9F6;
        color: #253B32;
    }

    /* 메인 화면 */
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* 제목 */
    h1, h2, h3 {
        color: #234B3B !important;
        font-weight: 700;
        letter-spacing: -0.03em;
    }

    /* 사이드바 */
    [data-testid="stSidebar"] {
        background-color: #F0F4EE;
        border-right: 1px solid #E1E8DF;
    }

    /* 지표 카드 */
    [data-testid="stMetric"] {
        background: white;
        padding: 22px;
        border-radius: 16px;
        border: 1px solid #E6EBE5;
        box-shadow: 0 3px 16px rgba(35,75,59,0.04);
    }

    [data-testid="stMetricLabel"] {
        color: #77877D;
        font-size: 0.85rem;
    }

    [data-testid="stMetricValue"] {
        color: #234B3B;
        font-weight: 700;
    }

    /* 탭 */
    button[data-baseweb="tab"] {
        font-weight: 600;
        color: #61776A;
        padding: 12px 18px;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #234B3B;
        border-bottom-color: #234B3B;
    }

    /* 버튼 */
    div.stButton > button {
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    div.stButton > button[kind="primary"] {
        background-color: #234B3B;
        border: 1px solid #234B3B;
        color: white;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #356650;
        border-color: #356650;
    }

    /* 입력창 */
    div[data-baseweb="select"] > div {
        border-radius: 10px;
        border-color: #E1E8DF;
    }

    /* 안내 메시지 */
    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    /* 구분선 */
    hr {
        border-color: #E3E9E1;
    }

    </style>
    ''',
    unsafe_allow_html=True
)


# FARM119 DESIGN FINAL OVERRIDES
st.markdown("""
<style>
/* FARM119 / editorial agricultural dashboard */
.stApp { background: #F7F8F4; color: #1F332C; }
.block-container { max-width: 1400px; padding-top: 2.2rem; padding-bottom: 3.5rem; }
h1, h2, h3 { font-family: "Pretendard", "Noto Sans KR", sans-serif; color: #1D3D30; letter-spacing: -.035em; }
h2 { font-size: 1.35rem !important; }
h3 { font-size: 1.12rem !important; }
[data-testid="stSidebar"] { background: #EDF1EA; border-right: 1px solid #DCE5DA; }
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
[data-testid="stMetric"] { background: #FFFFFF; padding: 21px 23px; border-radius: 15px; border: 1px solid #E3E9E1; box-shadow: none; min-height: 126px; }
[data-testid="stMetricLabel"] { color: #738578; font-size: .86rem; }
[data-testid="stMetricValue"] { color: #214C38; font-size: 1.65rem; letter-spacing: -.04em; }
[data-testid="stAlert"] { border-radius: 12px; }
.stButton button { border-radius: 10px; font-weight: 600; }
.stButton button[kind="primary"] { background: #24553D; border: 1px solid #24553D; color: white; }
.stButton button[kind="primary"]:hover { background: #31704F; border-color: #31704F; }
button[data-baseweb="tab"] { font-size: .93rem; font-weight: 600; padding: 12px 16px; color: #627668; }
button[data-baseweb="tab"][aria-selected="true"] { color: #234E3A; border-bottom-color: #234E3A; }
[data-baseweb="select"] > div { border-radius: 9px; border-color: #D8E3D7; }
.hero { background: #244A39; border: 1px solid #244A39; padding: 34px 38px; border-radius: 16px; margin-bottom: 21px; color: #F3F6F0; }
.hero h1 { color: #FFFFFF !important; font-size: 2.4rem; font-weight: 800; letter-spacing: -.045em; margin: 0 0 7px; }
.hero p { color: #D6E8D9; margin: 0; line-height: 1.6; font-size: 1rem; }
.hero .eyebrow { color: #AAC9B2; font-size: .73rem; font-weight: 700; letter-spacing: .16em; margin-bottom: 12px; }
.small-note { color: #687F70; font-size: .88rem; }
/* Prevent folium legend from cramming against map edges */
.folium-map { border-radius: 12px; }
@media (max-width: 768px) {
 .block-container { padding-top: 1.1rem; }
 .hero { padding: 26px 22px; }
 .hero h1 { font-size: 1.9rem; }
 [data-testid="stMetric"] { padding: 14px; min-height: 100px; }
}
</style>
""", unsafe_allow_html=True)

# >>> FARM119 STEP45 STYLE LOADER >>>
from pathlib import Path as _farm119_Path
_farm119_css_path = _farm119_Path(__file__).resolve().parent / "farm119_theme.css"
if _farm119_css_path.is_file():
    st.markdown("<style>" + _farm119_css_path.read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)
# <<< FARM119 STEP45 STYLE LOADER <<<
