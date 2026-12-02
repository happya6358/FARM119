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
.stApp {background: #f6f9f7; color: #16302a;}
.block-container {padding-top: 1.4rem; max-width: 1500px;}
h1, h2, h3 {color: #164b3d; letter-spacing: -.02em;}
[data-testid="stMetric"] {background: white; padding: 16px 18px; border-radius: 13px; border: 1px solid #e3eee8; box-shadow: 0 2px 10px #173d3020;}
[data-testid="stMetricLabel"] {color: #4a6d5e;}
[data-testid="stSidebar"] {background: #eaf4ee;}
div.stButton > button[kind="primary"] {background-color: #167a53; border-color: #167a53;}
.hero {background: linear-gradient(110deg,#0c654b,#25966f); padding: 23px 28px; border-radius: 17px; color:white; margin-bottom: 18px;}
.hero h1 {color:white; margin:0; font-size:2rem;}
.hero p {color:#e1f8e8; margin:7px 0 0;}
.small-note {color:#567368; font-size:.88rem;}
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
    "감자": ("🥔", "봄감자: 3~4월 심기, 6~7월 수확(대략)", "괴경 형성·비대기에 수분 변동을 줄이고 배수 상태를 확인하세요."),
    "고구마": ("🍠", "5~6월 삽식, 9~10월 수확(대략)", "삽식 후 활착기에는 건조를 피하고 장기간 과습에도 주의하세요."),
    "고추": ("🌶️", "4~5월 정식, 7~10월 수확(대략)", "개화·착과기에 급격한 건습 변화를 줄이고 배수를 관리하세요."),
    "양파": ("🧅", "가을 파종·정식, 이듬해 봄~초여름 수확(대략)", "생육 재개기와 구 비대기에 건조·과습을 함께 확인하세요."),
    "마늘": ("🧄", "가을 파종, 이듬해 5~6월 수확(대략)", "봄철 생육 재개기와 구 비대기에는 수분과 배수 상태를 확인하세요."),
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

st.markdown("<div class='hero'><h1>🌱 FARM119</h1><p>위성 · AI 기반 농경지 토양수분 모니터링 & 가상 관개 실험</p></div>", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("🗺️ 농경지 포함 격자", f"{len(grid)}개")
c2.metric("🛰️ 해당 날짜 관측 격자", f"{soil_day['grid_id'].nunique()}개")
c3.metric("💧 관측 격자 평균", f"{soil_day['soil_moisture'].mean():.3f} m³/m³" if len(soil_day) else "자료 없음")
c4.metric("🤖 해당 날짜 이상탐지", f"{int((ai_day['anomaly_label']==-1).sum())}개" if not ai_day.empty else "자료 없음")

if removed_duplicates:
    st.warning(f"웹 표시를 위해 동일 날짜·격자 중복 {removed_duplicates}행을 임시 제외했습니다. 공식 분석에는 일별 대표 관측 CSV를 사용하세요.")
st.caption("⚠️ NASA 품질 미충족 관측이 포함된 탐색적 분석입니다. 3 km 격자값을 개별 밭의 실제 수분이나 실시간 값으로 해석하지 마세요.")

tab_map, tab_ai, tab_crop, tab_water, tab_data = st.tabs(["🗺️ 농경지 지도", "🤖 AI 분석", "🌾 작물 가이드", "🚿 가상 관개", "📊 데이터 분석"])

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
        tooltip=folium.GeoJsonTooltip(fields=["grid_id", "soil_moisture", "qa", "farm_ratio"],
        aliases=["격자 ID", "토양수분 (m³/m³)", "NASA QA", "밭 포함 면적비 (%)"], localize=True))
    geojson.add_to(m)
    if map_mode == "토양수분":
        cmap.add_to(m)
    if map_view == "부여군 확대":
        b = grid.total_bounds
        m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    else:
        st.caption("전국 보기에서는 부여군이 작게 표시됩니다. 부여군 확대를 선택하면 격자를 자세히 볼 수 있습니다.")
    st.caption("🟢 정상 패턴 · 🟠 AI 이상탐지 · 회색: 관측/분석자료 없음" if map_mode == "AI 이상탐지" else "색상은 토양수분 값이며, 작물의 적정 수분 판정은 아닙니다.")
    result = st_folium(m, height=520, use_container_width=True, returned_objects=["last_active_drawing"], key="farm119_map")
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
    cols[3].metric("원본 QA", str(int(row['qa'])) if pd.notna(row['qa']) else "없음")

# 모든 탭에 공통으로 사용될 선택 격자
selected_grid = st.session_state["current_grid"]
selected_row = map_data.loc[map_data["grid_id"] == selected_grid].iloc[0]
sm = selected_row["soil_moisture"]
qa = selected_row["qa"]

with tab_ai:
    st.subheader("🤖 Isolation Forest 이상탐지")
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

with tab_crop:
    st.subheader("🌾 작물별 생육 및 수분 관리")
    emoji, season, note = CROPS[selected_crop]
    st.markdown(f"### {emoji} {selected_crop}")
    st.info(f"**대략적 재배 시기(중부 노지 예시)**: {season}")
    st.write(f"**수분 관리 관찰 포인트:** {note}")
    st.write("작물별 적정 체적토양수분은 토양의 포장용수량·영구위조점, 뿌리깊이, 생육단계에 따라 달라집니다.")
    st.caption("재배 시기는 품종·기상·재배형태에 따라 다릅니다. 여기에는 검증되지 않은 작물별 토양수분 수치를 입력하지 않았습니다.")

with tab_water:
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
            st.warning(status) if available < threshold else st.success(status)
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
                st.success("계산상 기준 충족") if final_available >= threshold else st.warning("계산상 기준 미달")
    st.warning("위성 격자의 표층 토양수분을 가정한 토양층 전체에 동일하게 적용하는 단순 시연입니다. 침투·증발산·배수 등을 반영하지 않으며 실제 관개 권고가 아닙니다.")

with tab_data:
    st.subheader("📊 선택 격자의 관측 시계열")
    hist = soil.loc[soil["grid_id"] == selected_grid].sort_values("date")
    if hist.empty:
        st.info("해당 격자의 관측자료가 없습니다.")
    else:
        st.line_chart(hist.set_index("date")[["soil_moisture"]], y_label="체적토양수분 (m³/m³)")
        st.dataframe(hist[["date", "soil_moisture", "qa"]], hide_index=True, use_container_width=True)
        st.download_button("📥 선택 격자 CSV", hist.to_csv(index=False).encode("utf-8-sig"), file_name=f"FARM119_{selected_grid}_2018.csv", mime="text/csv")
    st.caption(f"자료 파일: {source_file} | 2018년 관측 47일(기존 분석 기준), 관측 간격 불규칙. 미관측 날짜는 보간하지 않았습니다.")

st.divider()
st.caption("FARM119 | 충남 부여군 밭 팜맵 및 NASA SMAP–Sentinel-1 3 km 자료 기반 연구 시연 · 실시간 서비스 아님")
