# -*- coding: utf-8 -*-
"""FARM119 - Unified 2018 soil moisture, rainfall and temperature view.

This is descriptive retrospective visualization. It does not calculate real
root-zone moisture, irrigation demand or drought forecasts.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
POWER = ROOT / "output" / "research_v2" / "nasa_power_buyeo_rainfall_2018.csv"
ASOS = ROOT / "output" / "buyeo_weather_2018_clean.csv"
MODEL = ROOT / "output" / "research_v2" / "farm119_v3_hydromet_predictions_2018.csv"


@st.cache_data(show_spinner=False)
def _read_power(path, modified):
    _ = modified
    v = pd.read_csv(path, low_memory=False)
    if not {"date", "rainfall_mm"}.issubset(v.columns):
        raise ValueError("NASA POWER CSV에서 date, rainfall_mm 열을 찾지 못했습니다.")
    v["date"] = pd.to_datetime(v["date"], errors="coerce").dt.normalize()
    v["rainfall_mm"] = pd.to_numeric(v["rainfall_mm"], errors="coerce")
    v.loc[v["rainfall_mm"] < 0, "rainfall_mm"] = np.nan
    if v["date"].isna().any() or v["date"].duplicated().any():
        raise ValueError("NASA POWER 날짜가 중복되었거나 해석되지 않습니다.")
    return v[["date", "rainfall_mm"]].sort_values("date")


@st.cache_data(show_spinner=False)
def _read_asos(path, modified):
    _ = modified
    v = pd.read_csv(path, low_memory=False)
    if "date" not in v:
        raise ValueError("기상청 정제 CSV에 date 열이 없습니다.")
    v["date"] = pd.to_datetime(v["date"], errors="coerce").dt.normalize()
    if v["date"].isna().any() or v["date"].duplicated().any():
        raise ValueError("기상청 정제 CSV의 날짜가 잘못되거나 중복되어 있습니다.")
    for name in ("rainfall_mm", "temperature_c"):
        if name not in v.columns:
            v[name] = np.nan
        v[name] = pd.to_numeric(v[name], errors="coerce")
    v.loc[v["rainfall_mm"] < 0, "rainfall_mm"] = np.nan
    return v[["date", "rainfall_mm", "temperature_c"]].sort_values("date")


@st.cache_data(show_spinner=False)
def _read_model(path, modified):
    _ = modified
    v = pd.read_csv(path, low_memory=False)
    req = {"date", "grid_id", "hydromet_label"}
    if not req.issubset(v.columns):
        raise ValueError("AI 평가 CSV에 date/grid_id/hydromet_label 열이 없습니다.")
    v["date"] = pd.to_datetime(v["date"], errors="coerce").dt.normalize()
    v["grid_id"] = v["grid_id"].astype(str)
    v["hydromet_label"] = pd.to_numeric(v["hydromet_label"], errors="coerce")
    if v.duplicated(["date", "grid_id"]).any():
        raise ValueError("AI 결과에 같은 날짜/격자가 중복됩니다.")
    return v[["date", "grid_id", "hydromet_label"]]


def _prepare_soil(soil, selected_grid):
    needed = {"date", "grid_id", "soil_moisture"}
    if not needed.issubset(soil.columns):
        raise ValueError("토양수분 CSV에 필요한 열이 부족합니다.")
    v = soil.loc[soil["grid_id"].astype(str) == str(selected_grid)].copy()
    v["date"] = pd.to_datetime(v["date"], errors="coerce").dt.normalize()
    v["soil_moisture"] = pd.to_numeric(v["soil_moisture"], errors="coerce")
    v = v.dropna(subset=["date", "soil_moisture"])
    v = v.sort_values("date").drop_duplicates("date", keep="first")
    if "observation_time" not in v:
        v["observation_time"] = ""
    v["observation_time"] = v["observation_time"].fillna("").astype(str)
    return v[["date", "soil_moisture", "observation_time"]].reset_index(drop=True)


def render_unified_data_panel(soil, selected_grid, selected_date=None):
    st.subheader("📊 강수 · 토양수분 한눈에 보기")
    st.caption("2018년 부여군 연구자료를 선택 격자별로 모아 표시합니다. 토양수분은 위성 관측일에만 존재합니다.")
    if not POWER.is_file():
        st.warning("NASA POWER 자료를 찾지 못했습니다: output/research_v2/nasa_power_buyeo_rainfall_2018.csv")
        return
    try:
        obs = _prepare_soil(soil, selected_grid)
        power = _read_power(str(POWER), POWER.stat().st_mtime_ns)
        asos = _read_asos(str(ASOS), ASOS.stat().st_mtime_ns) if ASOS.is_file() else None
        model = _read_model(str(MODEL), MODEL.stat().st_mtime_ns) if MODEL.is_file() else None
    except (ValueError, KeyError, OSError, pd.errors.ParserError) as e:
        st.error("통합 분석 데이터를 구성하지 못했습니다: " + str(e))
        return
    if obs.empty:
        st.info("선택한 격자에는 유효한 토양수분 관측자료가 없습니다.")
        return

    st.markdown(f"**선택 격자** · `{selected_grid}`")
    rain_choices = ["NASA POWER · 광역 일강수량"]
    if asos is not None and asos["rainfall_mm"].notna().any():
        rain_choices.append("기상청 부여 · 관측값 있는 날짜만")
    source = st.radio("강수자료 선택", rain_choices, horizontal=True, key="farm119_452_rain_source")
    period = st.radio("그래프 기간", ["2018년 전체", "선택일 전후 30일", "선택일 전후 60일"],
                      horizontal=True, key="farm119_452_period")

    try:
        focus = pd.to_datetime(selected_date).normalize()
        if pd.isna(focus):
            focus = obs["date"].iloc[-1]
    except (TypeError, ValueError, OverflowError):
        focus = obs["date"].iloc[-1]
    if period == "2018년 전체":
        start, end = pd.Timestamp("2018-01-01"), pd.Timestamp("2018-12-31")
    else:
        half = 30 if "30일" in period else 60
        start, end = focus - pd.Timedelta(days=half), focus + pd.Timedelta(days=half)

    source_rain = (power if source.startswith("NASA") else asos).copy()
    source_rain = source_rain.loc[source_rain["date"].dt.year == 2018, ["date", "rainfall_mm"]]
    rv = source_rain.loc[source_rain["date"].between(start, end)].copy()
    ov = obs.loc[obs["date"].between(start, end)].copy()
    if rv.empty and ov.empty:
        st.info("선택 기간에 표시할 관측자료가 없습니다.")
        return

    if model is not None:
        m = model.loc[model["grid_id"] == str(selected_grid), ["date", "hydromet_label"]].copy()
        obs = obs.merge(m, on="date", how="left", validate="one_to_one")
    else:
        obs["hydromet_label"] = np.nan
    obs["AI 상태"] = obs["hydromet_label"].map({-1: "평소와 다름", 1: "평소와 비슷"}).fillna("분석 결과 없음")
    ov = obs.loc[obs["date"].between(start, end)].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("위성 관측일", f"{len(ov)}일")
    total_rain = rv["rainfall_mm"].sum(min_count=1) if not rv.empty else np.nan
    c2.metric("선택 기간 강수량 합계", f"{total_rain:.1f} mm" if pd.notna(total_rain) else "자료 없음")
    c3.metric("AI 평가 결과가 있는 관측", f"{int(ov['hydromet_label'].notna().sum())}일")

    if source.startswith("기상청"):
        n_missing = int(rv["rainfall_mm"].isna().sum())
        st.caption(f"기상청 강수량: 결측/무강수 미구분 {n_missing}일. 합계는 **기록된 수치만** 더한 값이며 기간 전체 누적값이 아닐 수 있습니다.")
    else:
        st.caption("강수량: NASA POWER PRECTOTCORR (광역 보조자료, LST 날짜). 기상청 지점 실측값과 같지 않습니다.")

    # FARM119 hydrology-style hyetograph: rainfall on top with an INVERTED Y axis.
    # 0 mm is at the TOP, and bars extend DOWN as rainfall increases.
    # Soil moisture stays on a separate, normally oriented Y axis below.
    import altair as alt

    # Shared date scale; show date labels on the bottom panel only.
    x_rain = alt.X(
        "date:T", title=None,
        axis=alt.Axis(format="%m/%d", labels=False, ticks=False, grid=False, title=None),
    )
    x_soil = alt.X(
        "date:T", title="관측 날짜",
        axis=alt.Axis(format="%m/%d", labelAngle=0, tickCount=12),
    )

    valid_rain = pd.to_numeric(rv["rainfall_mm"], errors="coerce")
    peak_rain = valid_rain.max()
    rain_ceiling = (
        max(10.0, float(np.ceil(float(peak_rain) / 10.0) * 10.0))
        if pd.notna(peak_rain) else 10.0
    )
    rain_bars = (
        alt.Chart(rv)
        .mark_bar(color="#82B9D6", opacity=0.85, size=3)
        .encode(
            x=x_rain,
            y=alt.Y(
                "rainfall_mm:Q",
                title="일강수량 (mm) · 역축",
                scale=alt.Scale(domain=[0, rain_ceiling], reverse=True, nice=False),
                axis=alt.Axis(orient="left", titleColor="#4A91B7", tickCount=5),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="강수 날짜", format="%Y-%m-%d"),
                alt.Tooltip("rainfall_mm:Q", title="일강수량 (mm)", format=".2f"),
            ],
        )
        .properties(height=145)
    )

    soil_line = alt.Chart(ov).mark_line(
        color="#136746", point=True, strokeWidth=2.6
    ).encode(
        x=x_soil,
        y=alt.Y(
            "soil_moisture:Q", title="표층 토양수분 (m³/m³)",
            scale=alt.Scale(zero=False),
            axis=alt.Axis(orient="left", titleColor="#136746"),
        ),
        tooltip=[
            alt.Tooltip("date:T", title="위성 관측일", format="%Y-%m-%d"),
            alt.Tooltip("soil_moisture:Q", title="토양수분 (m³/m³)", format=".3f"),
            alt.Tooltip("AI 상태:N", title="Model C 평가"),
        ],
    )

    anomalous = ov.loc[ov["hydromet_label"].eq(-1)]
    soil_plot = soil_line
    if not anomalous.empty:
        dots = alt.Chart(anomalous).mark_point(
            shape="circle", size=180, filled=False,
            stroke="#D6653B", strokeWidth=2.7,
        ).encode(
            x=x_soil,
            y=alt.Y("soil_moisture:Q", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("date:T", title="위성 관측일", format="%Y-%m-%d"),
                alt.Tooltip("AI 상태:N", title="Model C 판정"),
            ],
        )
        soil_plot = alt.layer(soil_line, dots)

    # Vertical composition keeps the time axis aligned but avoids overlapping
    # soil-moisture and precipitation measurements (different units).
    plot = alt.vconcat(
        rain_bars,
        soil_plot.properties(height=260),
        spacing=8,
    ).resolve_scale(x="shared")
    st.altair_chart(plot, use_container_width=True)
    st.caption(
        "🌧️ 위쪽 파란 막대: 일강수량(역축, 0 mm가 위쪽이며 아래로 길어짐) · "
        "💧 아래쪽 녹색 선: 위성 토양수분 · "
        "주황 테두리 · 모델 C가 평소와 다르다고 분류한 관측(평가일만)."
    )
    st.caption(
        "토양수분 점 사이 선은 관측일을 이은 것으로, 일별 관측이나 보간값이 아닙니다. "
        "강수와 토양수분의 동시 변화만으로 인과관계를 단정할 수 없습니다."
    )

    # POWER 3/7 day precipitation: complete preceding local-solar days.
    p = power.set_index("date")["rainfall_mm"].sort_index().asfreq("D")
    for n in (3, 7):
        roll = p.rolling(n, min_periods=n).sum()
        if obs["observation_time"].astype(str).str.strip().ne("").any():
            utc = pd.to_datetime(obs["observation_time"], errors="coerce", utc=True)
            # Approximate local solar date near Buyeo = UTC + 08h30.
            ref = (utc.dt.tz_convert(None) + pd.Timedelta(hours=8, minutes=30)).dt.normalize() - pd.Timedelta(days=1)
        else:
            ref = obs["date"] - pd.Timedelta(days=1)
        ref = ref.fillna(obs["date"] - pd.Timedelta(days=1))
        obs[f"POWER {n}일 강수(mm)"] = roll.reindex(ref).to_numpy()

    # Include daily rainfall from the selected source in the same summary table.
    obs = obs.merge(source_rain.rename(columns={"rainfall_mm": "선택 자료 일강수(mm)"}),
                    on="date", how="left", validate="one_to_one")
    if asos is not None:
        obs = obs.merge(asos[["date", "temperature_c"]], on="date", how="left", validate="one_to_one")
    else:
        obs["temperature_c"] = np.nan
    out = obs.loc[obs["date"].between(start, end)].copy()
    out = out.rename(columns={"date": "위성 관측일", "soil_moisture": "토양수분 (m³/m³)",
                              "temperature_c": "부여 평균기온 (℃)", "observation_time": "관측 시각 (원본)"})
    table_cols = ["위성 관측일", "토양수분 (m³/m³)", "선택 자료 일강수(mm)",
                  "POWER 3일 강수(mm)", "POWER 7일 강수(mm)", "부여 평균기온 (℃)",
                  "AI 상태", "관측 시각 (원본)"]
    out = out[table_cols].sort_values("위성 관측일", ascending=False)
    out["위성 관측일"] = out["위성 관측일"].dt.strftime("%Y-%m-%d")
    st.markdown("#### 📋 위성 관측일별 종합자료")
    st.caption("날짜·토양수분·선택한 출처의 당일 강수·POWER 선행강수·기온·AI 판정을 **한 표로 통합**했습니다. 기상자료와 위성의 날짜 경계가 다를 수 있으며, 결측은 0이 아닌 빈칸입니다.")
    cols = st.columns([1, 2])
    with cols[0]:
        show_all = st.checkbox("관측 시각 포함", value=False, key="farm119_452_raw_obs_time")
    shown_cols = table_cols if show_all else table_cols[:-1]
    st.dataframe(
        out[shown_cols].style.format({
            "토양수분 (m³/m³)": "{:.3f}",
            "선택 자료 일강수(mm)": "{:.1f}",
            "POWER 3일 강수(mm)": "{:.1f}",
            "POWER 7일 강수(mm)": "{:.1f}",
            "부여 평균기온 (℃)": "{:.1f}",
        }, na_rep="—"),
        hide_index=True, use_container_width=True, height=365
    )
    st.caption("AI 상태 · 평소와 비슷 = 흔히 관측된 패턴 · 평소와 다름 = 드물게 관측된 패턴 · 분석 결과 없음 = 해당 날짜·격자의 모델 C 결과가 없음")
    st.download_button("📥 통합 분석표 CSV", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"FARM119_{selected_grid}_integrated_2018.csv", mime="text/csv",
                       key="farm119_452_export")

    if asos is not None and asos["temperature_c"].notna().any():
        with st.expander("🌡️ 부여 관측소 평균기온 추이 (보조 정보)", expanded=False):
            tv = asos.loc[asos["date"].between(start, end), ["date", "temperature_c"]].dropna()
            temp_chart = alt.Chart(tv).mark_line(color="#D9874B", strokeWidth=2).encode(
                x=alt.X("date:T", title="날짜"),
                y=alt.Y("temperature_c:Q", title="평균기온 (℃)"),
                tooltip=[alt.Tooltip("date:T", title="날짜", format="%Y-%m-%d"),
                         alt.Tooltip("temperature_c:Q", title="평균기온", format=".1f")]
            ).properties(height=210)
            st.altair_chart(temp_chart, use_container_width=True)
    st.caption("연구용 시연 · 위성 표층 토양수분과 뿌리층 수분은 다릅니다. NASA POWER 강수량은 실제 필지 강수 관측이나 예보가 아닙니다.")
