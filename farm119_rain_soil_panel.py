# -*- coding: utf-8 -*-
"""FARM119 STEP42: 2018 rain, satellite surface soil moisture, held-out Model C.

This is retrospective exploratory visualization, not rainfall-driven soil
moisture attribution, drought prediction, or irrigation advice.
"""
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RAIN_FILE = ROOT / "output" / "research_v2" / "nasa_power_buyeo_rainfall_2018.csv"
HOLDOUT_FILE = ROOT / "output" / "research_v2" / "farm119_v3_hydromet_predictions_2018.csv"


@st.cache_data(show_spinner=False)
def _load_rain_and_holdout(rain_path, holdout_path, rain_mtime, holdout_mtime):
    # mtime included solely to refresh cached values after file replacement
    _ = (rain_mtime, holdout_mtime)
    rain = pd.read_csv(rain_path, low_memory=False)
    required_rain = {"date", "rainfall_mm"}
    if not required_rain.issubset(rain.columns):
        raise ValueError("강수자료의 필수 열이 없습니다: date, rainfall_mm")
    rain["date"] = pd.to_datetime(rain["date"], errors="coerce").dt.normalize()
    rain["rainfall_mm"] = pd.to_numeric(rain["rainfall_mm"], errors="coerce")
    rain.loc[rain["rainfall_mm"] < 0, "rainfall_mm"] = float("nan")
    if rain["date"].isna().any() or rain.duplicated("date").any():
        raise ValueError("POWER 자료에 유효하지 않거나 중복된 날짜가 있습니다.")
    rain = rain.sort_values("date")

    holdout = pd.read_csv(holdout_path, low_memory=False)
    needed = {"date", "grid_id", "hydromet_label"}
    if not needed.issubset(holdout.columns):
        raise ValueError("AI 평가자료에 필수 열이 없습니다: date, grid_id, hydromet_label")
    holdout["date"] = pd.to_datetime(holdout["date"], errors="coerce").dt.normalize()
    holdout["grid_id"] = holdout["grid_id"].astype(str)
    holdout["hydromet_label"] = pd.to_numeric(holdout["hydromet_label"], errors="coerce")
    if holdout["date"].isna().any() or holdout.duplicated(["date", "grid_id"]).any():
        raise ValueError("AI 평가자료에 유효하지 않거나 중복된 날짜/격자가 있습니다.")
    if not holdout["hydromet_label"].isin([-1, 1]).all():
        raise ValueError("AI 평가자료의 hydromet_label은 -1 또는 1이어야 합니다.")
    return rain, holdout


def _prepare_grid_records(soil_all, rain, holdout, grid_id):
    """Pure data preparation. Preserve missing rain instead of filling with 0."""
    required = {"date", "grid_id", "soil_moisture"}
    if not required.issubset(soil_all.columns):
        raise ValueError("토양수분 자료의 필수 열이 없습니다: date, grid_id, soil_moisture")
    obs = soil_all.loc[soil_all["grid_id"].astype(str) == str(grid_id)].copy()
    if obs.empty:
        return obs, 0
    obs["date"] = pd.to_datetime(obs["date"], errors="coerce").dt.normalize()
    obs["soil_moisture"] = pd.to_numeric(obs["soil_moisture"], errors="coerce")
    obs = obs.dropna(subset=["date", "soil_moisture"]).sort_values("date")
    obs = obs.drop_duplicates("date", keep="first")
    if obs.empty:
        return obs, 0

    # Match the time-handling assumption in STEP38: NASA source scene
    # observation_time is UTC; approximate POWER LST as UTC+08:30 for Buyeo.
    # Previous *completed* POWER local-solar day avoids future rainfall leakage.
    if "observation_time" in obs.columns:
        observed_utc = pd.to_datetime(obs["observation_time"], errors="coerce", utc=True)
        observed_lst_naive = observed_utc.dt.tz_convert(None) + pd.Timedelta(hours=8, minutes=30)
        reference = observed_lst_naive.dt.normalize() - pd.Timedelta(days=1)
    else:
        reference = pd.Series(pd.NaT, index=obs.index, dtype="datetime64[ns]")
    fallback = reference.isna()
    fallback_count = int(fallback.sum())
    if fallback_count:
        # Approximation is flagged to the user, never represented as accurate alignment.
        reference.loc[fallback] = obs.loc[fallback, "date"] - pd.Timedelta(days=1)
    obs["rain_reference_date"] = reference

    daily_rain = (rain.set_index("date")["rainfall_mm"].sort_index().asfreq("D"))
    for period in (3, 7, 14):
        totals = daily_rain.rolling(window=period, min_periods=period).sum()
        obs[f"rain_{period}d_mm"] = totals.reindex(obs["rain_reference_date"]).to_numpy()
    obs["previous_sm"] = obs["soil_moisture"].shift(1)
    obs["days_since_previous_observation"] = obs["date"].diff().dt.days
    obs["sm_change"] = obs["soil_moisture"] - obs["previous_sm"]

    h = holdout.loc[holdout["grid_id"] == str(grid_id), ["date", "hydromet_label"]].copy()
    h["date"] = pd.to_datetime(h["date"], errors="coerce").dt.normalize()
    obs = obs.merge(h, on="date", how="left", validate="one_to_one")
    obs["ai_evaluation"] = obs["hydromet_label"].map({
        -1: "C: 평소와 다름", 1: "C: 평소와 비슷"
    }).fillna("C: 분석 결과 없음")
    return obs.sort_values("date").reset_index(drop=True), fallback_count


def render_rain_soil_panel(soil, selected_grid, selected_date=None):
    st.divider()
    st.subheader("🌧️ 강수량 · 토양수분 · AI 판정 통합 분석")
    st.caption(
        "2018년 과거자료 비교: NASA POWER 일강수량(부여 부근 광역자료) + "
        "SMAP–Sentinel-1 3 km 격자 토양수분. Model C 판정은 별도로 보류한 "
        "**10개 평가 관측일**에만 표시합니다."
    )

    if not RAIN_FILE.is_file() or not HOLDOUT_FILE.is_file():
        missing = [str(p.relative_to(ROOT)) for p in (RAIN_FILE, HOLDOUT_FILE) if not p.is_file()]
        st.info("시각화에 필요한 자료가 없습니다: " + ", ".join(missing))
        return
    try:
        rain, holdout = _load_rain_and_holdout(
            str(RAIN_FILE), str(HOLDOUT_FILE),
            RAIN_FILE.stat().st_mtime_ns, HOLDOUT_FILE.stat().st_mtime_ns
        )
        obs, fallback_count = _prepare_grid_records(soil, rain, holdout, selected_grid)
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error("통합 분석자료를 준비하지 못했습니다: " + str(exc))
        return
    if obs.empty:
        st.info("선택한 격자의 유효한 토양수분 관측값이 없습니다.")
        return

    import altair as alt  # Altair is a Streamlit dependency.
    yr_rain = rain.loc[rain["date"].dt.year == 2018, ["date", "rainfall_mm"]].copy()
    if yr_rain.empty:
        st.warning("2018년 NASA POWER 강수량이 없습니다.")
        return

    st.markdown("#### 2018년 관측 시계열 비교")
    view_mode = st.radio(
        "표시 기간", ["2018년 전체", "선택 날짜 전후 30일", "선택 날짜 전후 60일"],
        horizontal=True, key="farm119_step42_view"
    )
    dates = sorted(obs["date"].dt.date.unique())
    try:
        desired = pd.to_datetime(selected_date).date()
    except (ValueError, TypeError, OverflowError):
        desired = dates[-1]
    default_day = desired if desired in dates else dates[-1]
    focus_day = st.selectbox(
        "상세 분석할 위성 관측일", dates, index=dates.index(default_day),
        format_func=lambda d: d.strftime("%Y년 %m월 %d일"),
        key="farm119_step42_date"
    )
    if view_mode == "2018년 전체":
        xmin, xmax = pd.Timestamp("2018-01-01"), pd.Timestamp("2019-01-01")
    else:
        distance = 30 if "30일" in view_mode else 60
        xmin = pd.Timestamp(focus_day) - pd.Timedelta(days=distance)
        xmax = pd.Timestamp(focus_day) + pd.Timedelta(days=distance + 1)

    r_view = yr_rain.loc[(yr_rain["date"] >= xmin) & (yr_rain["date"] < xmax)].copy()
    o_view = obs.loc[(obs["date"] >= xmin) & (obs["date"] < xmax)].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("선택 기간 POWER 강수량 합계", f"{r_view['rainfall_mm'].sum(min_count=1):.1f} mm" if r_view["rainfall_mm"].notna().all() else "결측 포함")
    c2.metric("선택 기간 위성 관측일", f"{o_view['date'].nunique()}일")
    c3.metric("기간 내 Model C 평가 레코드", f"{o_view['hydromet_label'].notna().sum()}개")

    rain_chart = alt.Chart(r_view).mark_bar(color="#73afd0", opacity=0.82).encode(
        x=alt.X("date:T", title=None, scale=alt.Scale(domain=[xmin.isoformat(), xmax.isoformat()])),
        y=alt.Y("rainfall_mm:Q", title="일강수량 (mm)"),
        tooltip=[alt.Tooltip("date:T", title="POWER LST 날짜", format="%Y-%m-%d"),
                 alt.Tooltip("rainfall_mm:Q", title="강수량 (mm)", format=".2f")]
    ).properties(height=165, title="NASA POWER 일강수량 (광역 보조자료)")

    status_domain = ["C: 평소와 다름", "C: 평소와 비슷", "C: 분석 결과 없음"]
    status_colors = ["#df823c", "#218b69", "#708391"]
    soil_chart = alt.Chart(o_view).mark_circle(size=85, opacity=0.92).encode(
        x=alt.X("date:T", title="2018년 날짜", scale=alt.Scale(domain=[xmin.isoformat(), xmax.isoformat()])),
        y=alt.Y("soil_moisture:Q", title="3 km 표층 토양수분 (m³/m³)", scale=alt.Scale(zero=False)),
        color=alt.Color("ai_evaluation:N", title="Model C 평가", scale=alt.Scale(domain=status_domain, range=status_colors)),
        tooltip=[alt.Tooltip("date:T", title="위성 날짜(UTC)", format="%Y-%m-%d"),
                 alt.Tooltip("soil_moisture:Q", title="토양수분", format=".3f"),
                 alt.Tooltip("ai_evaluation:N", title="Model C 판정")]
    ).properties(height=220, title=f"선택 격자 {selected_grid}: 위성 관측값 (미관측일 보간 없음)")

    st.altair_chart(alt.vconcat(rain_chart, soil_chart).resolve_scale(x="shared"), use_container_width=True)
    st.caption(
        "강수량은 일별 자료, 토양수분은 실제 위성 관측값만 표시합니다. "
        "회색은 Model C의 분석 결과가 없는 관측입니다."
    )

    st.markdown("#### 선택 관측일 전후 수분 변화와 선행강수")
    current = obs.loc[obs["date"].dt.date == focus_day].iloc[0]
    prev_value = current["previous_sm"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("선택일 토양수분", f"{current['soil_moisture']:.3f} m³/m³")
    m2.metric("이전 관측 대비 변화", f"{current['sm_change']:+.3f} m³/m³" if pd.notna(prev_value) else "첫 관측")
    m3.metric("선행 7일 POWER 강수", f"{current['rain_7d_mm']:.1f} mm" if pd.notna(current['rain_7d_mm']) else "자료 부족")
    m4.metric("Model C 판정", str(current["ai_evaluation"]))
    st.caption(
        f"직전 위성 관측까지의 간격: "
        f"{int(current['days_since_previous_observation'])}일" if pd.notna(current["days_since_previous_observation"])
        else "이 격자에서 2018년 첫 위성 관측입니다."
    )
    st.write(
        "참고 선행강수량: "
        f"3일 {current['rain_3d_mm']:.1f} mm" if pd.notna(current["rain_3d_mm"]) else "참고 선행강수량: 3일 자료 부족",
        f"/ 14일 {current['rain_14d_mm']:.1f} mm" if pd.notna(current["rain_14d_mm"]) else "/ 14일 자료 부족"
    )

    with st.expander("🔎 위성 관측일별 상세 자료 및 CSV 다운로드"):
        fields = ["date", "soil_moisture", "sm_change", "days_since_previous_observation",
                  "rain_3d_mm", "rain_7d_mm", "rain_14d_mm", "ai_evaluation"]
        view = obs[fields].copy().rename(columns={
            "date": "위성 관측일", "soil_moisture": "표층 토양수분 (m³/m³)",
            "sm_change": "이전 관측 대비 변화 (m³/m³)",
            "days_since_previous_observation": "관측 간격 (일)",
            "rain_3d_mm": "선행 3일 POWER 강수 (mm)",
            "rain_7d_mm": "선행 7일 POWER 강수 (mm)",
            "rain_14d_mm": "선행 14일 POWER 강수 (mm)",
            "ai_evaluation": "Model C 판정"
        })
        st.dataframe(view, hide_index=True, use_container_width=True, height=295)
        st.download_button(
            "📥 선택 격자 강수·토양수분 분석 CSV",
            data=obs.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"FARM119_rain_SM_{selected_grid}_2018.csv",
            mime="text/csv", key="farm119_step42_download"
        )

    if fallback_count:
        st.warning(
            f"위성 관측시간을 확인할 수 없는 관측이 {fallback_count}개 있어 "
            "선행강수 기준일을 위성 날짜 하루 전으로 **근사**했습니다. "
            "해당 관측의 선행강수 해석에 주의하세요."
        )
    with st.expander("📖 강수자료 시간 기준 및 분석 방법", expanded=False):
        st.write(
            "NASA POWER 일강수량은 지방태양시(LST) 기준의 "
            "광역 격자자료이며 위성 관측 날짜는 UTC 기준입니다."
        )

        st.write(
            "부여 지역의 지방태양시를 UTC+08:30으로 근사하여 "
            "위성 관측 전 완료된 날까지의 선행강수량을 집계했습니다."
        )

        st.caption(
            "위성 미관측일은 보간하지 않았으며, "
            "관개·증발산·토양 특성은 별도로 반영하지 않았습니다."
        )

        st.caption(
            "Model C는 연구용 품질 선별 후 날짜별로 분리한 "
            "평가자료의 판정 결과이며 현장 검증 결과가 아닙니다."
        )

    st.caption(
        "강수량과 토양수분의 동시 변화만으로 인과관계를 단정할 수 없습니다."
    )
