# -*- coding: utf-8 -*-
"""FARM119 STEP51 | 5-day forecast irrigation planner (research demonstration).

Data: Open-Meteo daily forecast, Asia/Seoul local time; next FIVE FULL dates
(tomorrow through day +5). NOT an observation or satellite soil-moisture forecast.
Initial root-zone moisture and management parameters are user assumptions.
No physical irrigation device is controlled. The simple bucket water balance
omits runoff, water-stress ET reduction, capillary rise and detailed drainage.
"""

from __future__ import annotations

from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json
import math

import pandas as pd

SEOUL_TZ = ZoneInfo("Asia/Seoul")
OPEN_METEO_ENDPOINT = "https://api.open-meteo.com/v1/forecast"
# These are user-adjustable demonstration assumptions, NOT validated site Kc values.
CROP_KC_EXAMPLES = {"감자": 0.90, "고구마": 0.85, "고추": 0.95, "양파": 0.90, "마늘": 0.85}
DEFAULT_CROP_CONDITIONS = {"감자": (0.50, 0.35), "고구마": (1.20, 0.65), "고추": (0.70, 0.30), "양파": (0.45, 0.30), "마늘": (0.40, 0.30)}
WEATHER_COLUMNS = (
    "precipitation_sum", "et0_fao_evapotranspiration",
    "temperature_2m_max", "temperature_2m_min",
)


def fetch_open_meteo(latitude: float, longitude: float) -> dict:
    """Query published Open-Meteo data; only built-in stdlib is required."""
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("위도·경도의 범위를 확인해 주세요.")
    params = {
        "latitude": round(float(latitude), 5),
        "longitude": round(float(longitude), 5),
        "daily": ",".join(WEATHER_COLUMNS),
        "timezone": "Asia/Seoul",
        "forecast_days": 7,  # includes today; five dates start tomorrow
    }
    req = Request(
        OPEN_METEO_ENDPOINT + "?" + urlencode(params),
        headers={"User-Agent": "FARM119-university-research-demo/1.0", "Accept": "application/json"},
    )
    with urlopen(req, timeout=12) as res:
        payload = json.load(res)
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError(str(payload.get("reason", "기상예보 응답 형식 오류")))
    payload["_fetched_at_kst"] = datetime.now(SEOUL_TZ).strftime("%Y-%m-%d %H:%M KST")
    return payload


def parse_next_5_days(payload: dict, today: date | None = None) -> pd.DataFrame:
    """Read tomorrow..+5 local dates; NEVER fill missing forecasts with 0."""
    today = today or datetime.now(SEOUL_TZ).date()
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise ValueError("기상예보의 daily 자료가 없습니다.")
    required = ("time",) + WEATHER_COLUMNS
    if any(k not in daily for k in required):
        raise ValueError("예보 필수 변수 누락: " + ", ".join(k for k in required if k not in daily))
    n = len(daily["time"])
    if any(len(daily[k]) != n for k in required):
        raise ValueError("기상예보 날짜와 변수의 길이가 일치하지 않습니다.")
    df = pd.DataFrame({
        "date": pd.to_datetime(daily["time"], errors="coerce").date,
        "rain_mm": pd.to_numeric(daily["precipitation_sum"], errors="coerce"),
        "eto_mm": pd.to_numeric(daily["et0_fao_evapotranspiration"], errors="coerce"),
        "tmax_c": pd.to_numeric(daily["temperature_2m_max"], errors="coerce"),
        "tmin_c": pd.to_numeric(daily["temperature_2m_min"], errors="coerce"),
    })
    day_begin, day_end = today + timedelta(days=1), today + timedelta(days=5)
    df = df.loc[df["date"].between(day_begin, day_end)].sort_values("date").copy()
    if len(df) != 5 or df["date"].nunique() != 5:
        raise ValueError("내일부터 5일간의 완전한 날짜가 확보되지 않았습니다.")
    if df[["rain_mm", "eto_mm", "tmax_c", "tmin_c"]].isna().any().any():
        raise ValueError("예보값에 결측이 있습니다. 값을 임의로 채우지 않습니다.")
    if (df[["rain_mm", "eto_mm"]] < 0).any().any():
        raise ValueError("강수량·ET₀에 음수값이 있어 계산하지 않았습니다.")
    return df.reset_index(drop=True)


def example_weather(today: date | None = None) -> pd.DataFrame:
    """Clearly labelled fixed DEMONSTRATION values, never represented as forecasts."""
    today = today or datetime.now(SEOUL_TZ).date()
    return pd.DataFrame({
        "date": [today + timedelta(days=i) for i in range(1, 6)],
        "rain_mm": [0.0, 2.0, 16.0, 3.0, 0.0],
        "eto_mm": [3.1, 3.3, 2.6, 2.9, 3.2],
        "tmax_c": [12.0, 13.0, 11.0, 14.0, 15.0],
        "tmin_c": [2.0, 3.0, 4.0, 5.0, 3.0],
    })


def simulate_five_days(
    weather: pd.DataFrame,
    *, fc: float, pwp: float, theta: float, zr: float, p: float,
    kc: float, rain_capture: float, application_efficiency: float,
    plot_area_m2: float, target_raw_fraction: float = 0.30,
    forecast_rain_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Simulate independent trajectories with and without planned irrigation.

    Daily order: forecast effective precipitation -> ETc -> end-day decision;
    if Dr>=RAW, *simulated* net irrigation replenishes up to target Dr.
    All water depth values are mm; 1 mm * 1 m² = 1 litre.
    """
    finite_vals = [fc, pwp, theta, zr, p, kc, rain_capture,
                   application_efficiency, plot_area_m2, target_raw_fraction,
                   forecast_rain_multiplier]
    if not all(math.isfinite(float(v)) for v in finite_vals):
        raise ValueError("모든 설정값은 유한한 숫자여야 합니다.")
    if not (0 <= pwp < fc <= 1 and pwp <= theta <= fc):
        raise ValueError("수분 조건: 0 ≤ PWP < FC ≤ 1, PWP ≤ 초기 뿌리층 수분 ≤ FC가 필요합니다.")
    if not (0 < zr <= 3 and 0 < p <= 1 and 0 < kc <= 2 and 0 <= rain_capture <= 1
            and 0 < application_efficiency <= 1 and plot_area_m2 > 0
            and 0 <= target_raw_fraction <= 1 and 0 <= forecast_rain_multiplier <= 2):
        raise ValueError("뿌리깊이, Kc, 효율, 대상 면적 등의 설정범위를 확인해 주세요.")
    if len(weather) != 5:
        raise ValueError("5일 예보만 계산할 수 있습니다.")
    for col in ("date", "rain_mm", "eto_mm"):
        if col not in weather.columns:
            raise ValueError(f"예보자료에 {col} 열이 없습니다.")
    if weather[["rain_mm", "eto_mm"]].isna().any().any():
        raise ValueError("강수량 또는 ET₀의 결측자료가 있습니다.")
    if (weather[["rain_mm", "eto_mm"]] < 0).any().any():
        raise ValueError("강수량 또는 ET₀는 음수가 될 수 없습니다.")

    taw = 1000.0 * (fc - pwp) * zr
    raw = p * taw
    target_dr = raw * target_raw_fraction
    depletion_initial = min(taw, max(0.0, (fc - theta) * zr * 1000.0))
    no_irrig_dr, planned_dr = depletion_initial, depletion_initial
    rows = []
    for _, w in weather.sort_values("date").iterrows():
        rain = float(w["rain_mm"]) * forecast_rain_multiplier
        pe = rain * rain_capture  # user-controlled effective-rain assumption
        eto = float(w["eto_mm"])
        etc = kc * eto  # potential crop ET; stress reduction is NOT modelled
        no_irrig_dr = min(taw, max(0.0, no_irrig_dr + etc - pe))
        provisional = min(taw, max(0.0, planned_dr + etc - pe))
        # These are hypothetical same-day actions after daily rain and ET; not a live prescription.
        net = max(0.0, provisional - target_dr) if provisional >= raw else 0.0
        planned_dr = max(0.0, provisional - net)
        gross = net / application_efficiency
        rows.append({
            "date": pd.Timestamp(w["date"]),
            "forecast_rain_mm": float(w["rain_mm"]),
            "rain_mm": rain,
            "eto_mm": eto,
            "etc_mm": etc,
            "effective_rain_mm": pe,
            "tmax_c": float(w.get("tmax_c", float("nan"))),
            "tmin_c": float(w.get("tmin_c", float("nan"))),
            "depletion_no_irrig_mm": no_irrig_dr,
            "depletion_planned_mm": planned_dr,
            "theta_no_irrig": fc - no_irrig_dr / (1000.0 * zr),
            "theta_planned": fc - planned_dr / (1000.0 * zr),
            "net_irrig_mm": net,
            "gross_irrig_mm": gross,
            "water_litres": gross * plot_area_m2,
            "action": "가상 관개 계산" if net > 0 else "예측상 추가 관개 없음",
        })
    result = pd.DataFrame(rows)
    meta = {
        "taw_mm": taw,
        "raw_mm": raw,
        "initial_dr_mm": depletion_initial,
        "target_dr_mm": target_dr,
        "total_gross_mm": float(result["gross_irrig_mm"].sum()),
        "total_net_mm": float(result["net_irrig_mm"].sum()),
        "total_water_litres": float(result["water_litres"].sum()),
        "irrigation_days": int((result["net_irrig_mm"] > 0).sum()),
    }
    return result, meta


def render_forecast_irrigation_panel(selected_crop="감자", selected_grid=""):
    """Streamlit UI; import heavy optional dependencies only in the web runtime."""
    import streamlit as st
    import altair as alt

    st.markdown("### 🌦️ 5일 미래 관개 플래너")
    st.caption(
        "선택한 기상자료와 초기 뿌리층 수분을 이용한 5일 수분 모의 기능입니다."
    )
    mode = st.radio(
        "기상자료 모드", ["🌤️ 최신 기상예보", "🧪 시연용 예시 데이터"],
        key="step51_mode", horizontal=True,
    )
    with st.expander("예보 기준 지점", expanded=False):
        st.caption("부여군 대표 좌표의 근사값입니다. 필지별 정밀 예보는 아니며, 사용자가 수정할 수 있습니다.")
        col_lat, col_lon = st.columns(2)
        with col_lat:
            latitude = st.number_input("위도 (°N)", min_value=33.0, max_value=39.0, value=36.28, step=0.01, key="step51_lat")
        with col_lon:
            longitude = st.number_input("경도 (°E)", min_value=125.0, max_value=131.0, value=126.91, step=0.01, key="step51_lon")

    today = datetime.now(SEOUL_TZ).date()
    if mode.startswith("🌤️"):
        @st.cache_data(ttl=1800, show_spinner=False)
        def _cached_weather(lat, lon):
            return fetch_open_meteo(lat, lon)

        # Streamlit evaluates tab/expander contents even when not selected.
        # Therefore fetch ONLY after an explicit click, never on ordinary page loads.
        clicked = st.button("☁️ 최신 5일 기상예보 불러오기", key="step51_fetch_weather")
        location_key = (round(float(latitude), 5), round(float(longitude), 5))
        if clicked:
            try:
                fetched = _cached_weather(*location_key)
                st.session_state["step51_fetched_forecast"] = fetched
                st.session_state["step51_fetched_location"] = location_key
            except Exception as exc:
                st.error("실시간 기상예보를 받아오지 못했습니다. 예보값을 임의 생성하지 않습니다.")
                st.caption(f"오류: {type(exc).__name__}: {exc}")
                return
        if (st.session_state.get("step51_fetched_location") != location_key
                or not st.session_state.get("step51_fetched_forecast")):
            st.info("현재 예보를 보려면 위 '기상예보 불러오기'를 눌러주세요. 기존 2018년 위성자료는 사용하지 않습니다.")
            return
        payload = st.session_state["step51_fetched_forecast"]
        try:
            weather = parse_next_5_days(payload, today=today)
        except Exception as exc:
            st.error("5일 예보를 확인할 수 없습니다. 데이터를 다시 받아와야 합니다.")
            st.caption(f"오류: {exc}")
            return
        st.success("Open-Meteo 예보 연결 완료 · " + str(payload.get("_fetched_at_kst", "수신 시각 미상")))
        st.caption("출처: Open-Meteo Forecast API, Asia/Seoul 현지 일별 예보 · 지역 대표 지점 · 예보는 변경될 수 있음")
    else:
        weather = example_weather(today=today)
        st.warning("지금 표시된 강수량·기온·ET₀는 **시연용 가상 값**입니다. 실제 일기예보가 아닙니다.")

    # STEP54: 기상 입력의 출처와 모형 초기조건의 출처를 화면에서 분리 표시.
    # 계산식/기상 API/위젯 설정 키는 STEP53과 동일하게 유지한다.
    is_live_weather = mode.startswith("🌤️")
    a, b, c = st.columns(3)
    start = weather.iloc[0]["date"]
    end = weather.iloc[-1]["date"]
    period = f"{start.month}/{start.day}–{end.month}/{end.day}"
    if end.year != start.year:
        period = f"{start.month}/{start.day}–{end.year}년 {end.month}/{end.day}"
    a.metric(f"{start.year}년 예측 기간" if is_live_weather else f"{start.year}년 시연용 기간", period)
    a.caption(f"한국 시간 오늘({today.month}월 {today.day}일) 기준 · 내일부터 5일" if is_live_weather
              else "예시 기상자료로 계산한 5일")
    b.metric("5일 예보 강수 합계" if is_live_weather else "5일 가상 강수 합계",
             f"{weather['rain_mm'].sum():.1f} mm")
    c.metric("5일 기준증발산량 합계" if is_live_weather else "5일 가상 기준증발산량 합계",
             f"{weather['eto_mm'].sum():.1f} mm")

    c.caption("기준증발산량은 기준 작물과 토양에서 대기로 이동하는 물의 양입니다.")

    zr_default, p_default = DEFAULT_CROP_CONDITIONS.get(str(selected_crop), (0.5, 0.35))
    kc_default = CROP_KC_EXAMPLES.get(str(selected_crop), 0.90)
    st.markdown(f"#### 🌱 {selected_crop} | 뿌리층 수분 설정")
    st.caption(f"선택한 격자 {selected_grid or '지정 없음'} · 시작 수분과 작물·토양 조건은 사용자가 조정하는 예시 값입니다.")
    with st.expander("토양·작물·관개 조건 설정", expanded=True):
        x1, x2, x3 = st.columns(3)
        with x1:
            fc = st.number_input("물이 빠진 뒤 흙이 머금는 수분 FC (m³/m³)", 0.05, 0.70, 0.30, 0.01, key="step51_fc")
        with x2:
            pwp = st.number_input("작물이 물을 흡수하기 어려운 수분 PWP (m³/m³)", 0.01, 0.65, 0.10, 0.01, key="step51_pwp")
        with x3:
            # Explicit independent root-zone assumption: no satellite initialisation.
            default_theta = st.session_state.get("step41_root_theta", 0.22)
            try:
                default_theta = float(default_theta)
            except (ValueError, TypeError):
                default_theta = 0.22
            default_theta = round(min(0.7, max(0.0, default_theta)), 3)
            theta = st.number_input("초기 뿌리층 수분 (m³/m³)", 0.0, 0.70,
                                    default_theta, 0.005, format="%.3f", key=f"step51_theta_{selected_crop}")
        y1, y2, y3 = st.columns(3)
        with y1:
            zr = st.number_input("뿌리깊이 Zr (m)", 0.10, 2.00, float(zr_default), 0.05, key=f"step51_zr_{selected_crop}")
        with y2:
            p_pct = st.slider("물이 얼마나 줄면 관개를 검토할지 p (%)", 10, 85, int(round(p_default * 100)), 5, key=f"step51_p_{selected_crop}")
        with y3:
            kc = st.number_input("작물계수 Kc", 0.10, 1.80, float(kc_default), 0.05, key=f"step51_kc_{selected_crop}")
        z1, z2, z3 = st.columns(3)
        with z1:
            rain_capture_pct = st.slider("강수 유효 반영률 (%)", 0, 100, 75, 5, key="step51_rain_capture")
        with z2:
            efficiency_pct = st.slider("관개 이용효율 (%)", 30, 100, 80, 5, key="step51_eff")
        with z3:
            area_m2 = st.number_input("필지 면적 (m²)", 1, 1000000, 1000, 100, key="step51_area_m2")
        k1, k2 = st.columns(2)
        with k1:
            target_raw_pct = st.slider("관개 후 목표 고갈량 (RAW의 %)", 0, 95, 30, 5, key="step51_target_raw")
        with k2:
            rain_mult_pct = st.slider("강수예보 적용 비율 (%)", 0, 150, 100, 25, key="step51_rain_multiplier")
        st.caption("유효강수율·Kc·효율·관리 기준은 가정에 따른 민감도 설정입니다. 지역별 토양 및 작물 생육단계 검증을 수행하지 않았습니다.")

    if fc <= pwp or not (pwp <= theta <= fc):
        st.error("FC > PWP이고, 초기 뿌리층 수분은 PWP 이상·FC 이하로 입력해야 합니다. 이전 위성값을 그대로 사용하지 마세요.")
        return

    try:
        plan, summary = simulate_five_days(
            weather, fc=float(fc), pwp=float(pwp), theta=float(theta),
            zr=float(zr), p=p_pct / 100, kc=float(kc),
            rain_capture=rain_capture_pct / 100,
            application_efficiency=efficiency_pct / 100,
            plot_area_m2=float(area_m2), target_raw_fraction=target_raw_pct / 100,
            forecast_rain_multiplier=rain_mult_pct / 100,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("총 이용가능수분(TAW)", f"{summary['taw_mm']:.1f} mm")
    s2.metric("쉽게 이용가능수분(RAW)", f"{summary['raw_mm']:.1f} mm")
    s3.metric("뿌리층 물 부족량(Dr)", f"{summary['irrigation_days']}일")
    s4.metric("뿌리층 물 부족량(Dr) (mm)", f"{summary['total_water_litres']:,.0f} L")

    if summary["initial_dr_mm"] >= summary["raw_mm"]:
        st.warning(
            f"시작 시점의 뿌리층 물 부족량은 {summary['initial_dr_mm']:.1f} mm로 "
            f"RAW 관리 기준 {summary['raw_mm']:.1f} mm 이상입니다. "
            "관개 일정은 각 예보일의 강우·증발산을 먼저 계산한 뒤 결정하므로, "
            "첫날 비가 많으면 관개량이 0으로 계산될 수 있습니다. "
            "현재 시점의 실제 관개 필요성을 판정한 결과가 아닙니다."
        )
    if summary["irrigation_days"] == 0 and weather["rain_mm"].sum() > 0:
        st.caption(
            "🔎 현재 설정에서는 예보 강수량 및 유효강수율을 적용하면 5일간 추가 관개가 계산되지 않습니다. "
            "비가 적게 오는 조건과 비교하려면 ‘강수예보 적용 비율’을 낮춰 보세요."
        )

    # STEP53: 날짜별 뿌리층 수분 전망 (기존 수분수지 계산값을 시각화)
    st.markdown("#### 📅 날짜별 미래 관개 결과 확인")
    days_available = plan["date"].dt.date.tolist()
    chosen_date = st.selectbox(
        "확인할 예보 날짜 (내일부터 5일 이내)",
        options=days_available,
        format_func=lambda d: f"{d:%Y-%m-%d} ({'월화수목금토일'[d.weekday()]})",
        key="step53_forecast_selected_day",
    )
    chosen_row = plan.loc[plan["date"].dt.date == chosen_date].iloc[0]

    day_col1, day_col2, day_col3, day_col4 = st.columns(4)
    day_col1.metric("물을 주지 않을 때 예상 수분", f"{chosen_row['theta_no_irrig']:.3f} m³/m³")
    day_col2.metric("물을 줄 때 예상 수분", f"{chosen_row['theta_planned']:.3f} m³/m³")
    day_col3.metric("선택 날짜 시나리오 강수", f"{chosen_row['rain_mm']:.1f} mm")
    day_col4.metric("선택 날짜 가상 물 공급량", f"{chosen_row['water_litres']:,.0f} L")
    st.caption(
        f"{'원래 예보' if is_live_weather else '시연용 입력'} 강수 {chosen_row['forecast_rain_mm']:.1f} mm · "
        f"작물 증발산량 {chosen_row['etc_mm']:.1f} mm · "
        f"예상 관개량 {chosen_row['gross_irrig_mm']:.1f} mm"
    )
    if float(chosen_row["net_irrig_mm"]) > 0:
        st.info("🌱 선택 날짜의 일말 수분수지 계산에서 가상 관개가 적용되었습니다. 실제 관개 지시는 아닙니다.")
    elif float(chosen_row["depletion_no_irrig_mm"]) >= float(summary["raw_mm"]):
        st.warning("⚠️ 선택 날짜는 가정한 RAW 관리 기준 이상입니다. 실제 관개 필요성은 현장 확인이 필요합니다.")
    else:
        st.success("💧 선택 날짜는 모형상 RAW 관리 기준 미만으로 계산되었습니다. 현장 관측 결과를 의미하지 않습니다.")

    st.markdown("#### 🌦️ 향후 5일 강수예보와 예상 토양수분 변화")
    st.caption(
        "**위:** 예보/가상 기상자료에 시나리오 적용 비율을 반영한 강수량 — 0 mm가 위쪽, 강수량이 클수록 아래로 내려오는 강우주상도. "
        "**아래:** 뿌리층 토양수분 — 값이 클수록 상대적으로 수분이 많은 상태. "
        "두 자료는 같은 5일 날짜축을 사용합니다."
    )
    chart_df = plan.copy()
    chart_df["date_label"] = chart_df["date"].dt.strftime("%m/%d")
    date_order = chart_df["date_label"].tolist()

    max_rain = max(10.0, math.ceil(float(chart_df["rain_mm"].max()) / 5.0) * 5)
    rain_bar = alt.Chart(chart_df).mark_bar(color="#83C4E4", size=36).encode(
        x=alt.X("date_label:N", sort=date_order,
                axis=alt.Axis(title=None, labelAngle=0, labelOverlap=False)),
        y=alt.Y("rain_mm:Q",
                scale=alt.Scale(domain=[0, max_rain], reverse=True, nice=False),
                axis=alt.Axis(title="예상 강수량 (mm)")),
        tooltip=[
            alt.Tooltip("date:T", title="날짜", format="%Y-%m-%d"),
            alt.Tooltip("forecast_rain_mm:Q", title=("원래 예보 강수량 (mm)" if is_live_weather else "시연용 강수량 (mm)"), format=".1f"),
            alt.Tooltip("rain_mm:Q", title="시나리오 강수량 (mm)", format=".1f"),
        ],
    ).properties(height=140)

    # 기존 모형이 계산한 theta 변수를 그대로 사용; 추가 예측 모형은 학습하지 않음.
    soil_long = chart_df[
        ["date", "date_label", "theta_no_irrig", "theta_planned"]
    ].rename(columns={
        "theta_no_irrig": "관개하지 않음",
        "theta_planned": "가상 관개 적용",
    }).melt(id_vars=["date", "date_label"], var_name="관리 시나리오", value_name="예상수분")

    soil_lines = alt.Chart(soil_long).mark_line(point=True, strokeWidth=3).encode(
        x=alt.X("date_label:N", sort=date_order,
                axis=alt.Axis(title="날짜", labelAngle=0, labelOverlap=False)),
        y=alt.Y("예상수분:Q",
                scale=alt.Scale(domain=[float(pwp), float(fc)], nice=False),
                axis=alt.Axis(title="뿌리층 토양수분 (m³/m³)", format=".2f")),
        color=alt.Color(
            "관리 시나리오:N",
            scale=alt.Scale(domain=["관개하지 않음", "가상 관개 적용"],
                            range=["#D47754", "#187C5C"]),
            legend=alt.Legend(title="관리 시나리오", orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("date:T", title="날짜", format="%Y-%m-%d"),
            alt.Tooltip("관리 시나리오:N"),
            alt.Tooltip("예상수분:Q", title="토양수분", format=".3f"),
        ],
    )
    # RAW를 토양수분 기준으로 환산: theta_RAW = FC - RAW/(1000*Zr)
    theta_raw = float(fc) - float(summary["raw_mm"]) / (1000.0 * float(zr))
    management_line = alt.Chart(pd.DataFrame({"theta_raw": [theta_raw]})).mark_rule(
        strokeDash=[6, 4], color="#C49C37", strokeWidth=2
    ).encode(y="theta_raw:Q")
    soil_plot = alt.layer(soil_lines, management_line).properties(height=265)
    st.altair_chart(
        alt.vconcat(rain_bar, soil_plot, spacing=12).resolve_scale(x="shared"),
        use_container_width=True,
    )
    st.caption(
        f"🟠 관개하지 않음  |  🟢 가상 관개 적용  |  "
        f"🟡 관리 기준(점선): 약 {theta_raw:.3f} m³/m³ · "
        "관리 기준은 설정한 FC·PWP·뿌리깊이·p로 계산한 설정값입니다."
    )
    st.caption(
        "미래 토양수분은 설정 조건에 따른 모의값이며 실제 위성 관측값이 아닙니다."
    )

    with st.expander("🔬 상세 수문학 분석 · 뿌리층 수분 고갈량(Dr)과 RAW", expanded=False):
        st.markdown(
            "**뿌리층 수분 고갈량(Dr)**은 포장용수량에 비해 뿌리 영역에서 부족한 수분의 두께(mm)입니다. "
            "**값이 작을수록 수분이 충분**하고, **값이 클수록 건조**합니다. "
            "점선 RAW는 작물이 수분 스트레스를 받을 가능성을 검토하기 위한 관리 기준입니다."
        )
        d1, d2, d3 = st.columns(3)
        d1.metric("선택 날짜 · 무관개 Dr", f"{chosen_row['depletion_no_irrig_mm']:.1f} mm")
        d2.metric("선택 날짜 · 계획 후 Dr", f"{chosen_row['depletion_planned_mm']:.1f} mm")
        d3.metric("RAW 관리 기준", f"{summary['raw_mm']:.1f} mm")
        dr_long = chart_df[
            ["date", "date_label", "depletion_no_irrig_mm", "depletion_planned_mm"]
        ].rename(columns={
            "depletion_no_irrig_mm": "관개하지 않음",
            "depletion_planned_mm": "가상 관개 적용",
        }).melt(id_vars=["date", "date_label"], var_name="관리 시나리오", value_name="고갈량")
        dr_lines = alt.Chart(dr_long).mark_line(point=True, strokeWidth=2.6).encode(
            x=alt.X("date_label:N", sort=date_order,
                    axis=alt.Axis(title="날짜", labelAngle=0, labelOverlap=False)),
            y=alt.Y("고갈량:Q", scale=alt.Scale(domain=[0, summary["taw_mm"]]),
                    axis=alt.Axis(title="뿌리층 수분 고갈량 Dr (mm)")),
            color=alt.Color(
                "관리 시나리오:N",
                scale=alt.Scale(domain=["관개하지 않음", "가상 관개 적용"],
                                range=["#D47754", "#187C5C"]),
                legend=alt.Legend(title="관리 시나리오", orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="날짜", format="%Y-%m-%d"),
                alt.Tooltip("관리 시나리오:N"),
                alt.Tooltip("고갈량:Q", title="뿌리층 물 부족량 (mm)", format=".1f"),
            ],
        )
        raw_rule = alt.Chart(pd.DataFrame({"raw": [summary["raw_mm"]]})).mark_rule(
            strokeDash=[6, 4], color="#C49C37", strokeWidth=2
        ).encode(y="raw:Q")
        st.altair_chart(alt.layer(dr_lines, raw_rule).properties(height=220),
                        use_container_width=True)
        st.caption(
            "산식: Dr = 1000 × (FC − 뿌리층 토양수분) × Zr. "
            "당일 강수·증발산을 먼저 반영한 뒤 가상 관개 여부를 판정하는 일말 모형입니다."
        )

    st.markdown("#### 📅 날짜별 가상 관개 일정")
    view = plan[["date", "forecast_rain_mm", "rain_mm", "eto_mm", "etc_mm",
                 "theta_no_irrig", "theta_planned", "depletion_no_irrig_mm",
                 "depletion_planned_mm", "gross_irrig_mm", "water_litres", "action"]].copy()
    view["date"] = view["date"].dt.strftime("%m-%d")
    base_rain_label = "원래 예보 강수(mm)" if is_live_weather else "시연용 입력 강수(mm)"
    view.columns = ["날짜", base_rain_label, "시나리오 강수(mm)", "ET₀(mm)", "ETc(mm)",
                    "예상 토양수분·무관개(m³/m³)", "예상 토양수분·계획(m³/m³)",
                    "무관개 고갈(mm)", "계획 후 고갈(mm)", "가상 공급량(mm)", "가상 물 사용량(L)", "판정"]
    for col in (base_rain_label, "시나리오 강수(mm)", "ET₀(mm)", "ETc(mm)", "무관개 고갈(mm)",
                "계획 후 고갈(mm)", "가상 공급량(mm)"):
        view[col] = view[col].round(1)
    for col in ("예상 토양수분·무관개(m³/m³)", "예상 토양수분·계획(m³/m³)"):
        view[col] = view[col].round(3)
    view["가상 물 사용량(L)"] = view["가상 물 사용량(L)"].round(0).astype(int)
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("📥 5일 관개 시나리오 CSV", plan.to_csv(index=False).encode("utf-8-sig"),
                       file_name="farm119_5day_irrigation_scenario.csv", mime="text/csv",
                       key="step51_download")

    with st.expander("📖 FAO-56 계산식 및 모형의 한계", expanded=False):
        st.markdown(
            "**TAW** = 1000 × (FC − PWP) × Zr\n\n"
            "**RAW** = p × TAW\n\n"
            "**ETc** = Kc × ET₀\n\n"
            "**Dr(다음)** = Dr(이전) + ETc − 유효강수 − 가상 순관개량 "
            "(0~TAW 제한)\n\n"
            "**공급량(mm)** = 순관개량 / 관개효율\n\n"
            "**물 사용량(L)** = 공급량(mm) × 면적(m²)"
        )

        st.caption(
            "같은 날 강수와 증발산을 먼저 계산한 뒤 "
            "관개 여부를 판단하는 단순화된 일말 모형입니다."
        )

        st.write(
            "기상예보 오차, 강수 시각, 침투·유출, 심층침투, "
            "수분 스트레스 및 작물 생육단계 변화는 "
            "충분히 모형화되지 않았습니다."
        )

    st.caption(
        "연구·시연용 계산 결과이며 실제 관개 지시나 자동제어 기능이 아닙니다."
    )
    st.caption("자료: Open-Meteo Forecast API(https://open-meteo.com/en/docs) · 계산 개념: FAO-56 Ch.8, Allen et al. (1998)")

