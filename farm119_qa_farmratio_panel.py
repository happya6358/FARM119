# -*- coding: utf-8 -*-
"""NASA QA and per-grid farmland overlap analysis for FARM119 (retrospective)."""

import numpy as np
import pandas as pd
import streamlit as st


def _quality_group(series):
    """Apply the SAME research-only mask (bits 2 and 7) used in STEP33.

    Not a NASA recommended-quality test. The QA integer is a bit field.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    finite = numeric.notna() & np.isfinite(numeric) & numeric.ge(0) & numeric.eq(np.floor(numeric.fillna(0)))
    codes = numeric.where(finite, 0).astype("int64")
    group = pd.Series("QA 정보 없음", index=series.index, dtype="object")
    group.loc[finite] = "연구 선별조건 내 (권장품질 보증 아님)"
    group.loc[finite & ((codes & (4 | 128)) != 0)] = "연구 선별조건 제외"
    return group


def _prepare_tables(soil, grid, ai):
    if not {"grid_id", "date", "qa"}.issubset(soil.columns):
        raise ValueError("위성 CSV에서 grid_id, date, qa 열을 확인해야 합니다.")
    if not {"grid_id", "farm_ratio"}.issubset(grid.columns):
        raise ValueError("격자 GeoJSON에서 grid_id, farm_ratio 열을 확인해야 합니다.")

    g = grid[["grid_id", "farm_ratio"] + (["farm_area_km2"] if "farm_area_km2" in grid.columns else [])].copy()
    g["grid_id"] = g["grid_id"].astype(str)
    if g["grid_id"].duplicated().any():
        raise ValueError("격자 파일에 grid_id 중복이 있습니다.")
    g["farm_ratio"] = pd.to_numeric(g["farm_ratio"], errors="coerce")
    # farm_ratio is displayed as percent in the existing FARM119 app.
    # Do not silently convert ambiguous values; expose raw units to the user.
    g = g.rename(columns={"farm_ratio": "farmland_percent_raw"})

    s = soil[["grid_id", "date", "qa"]].copy()
    s["grid_id"] = s["grid_id"].astype(str)
    s["date"] = pd.to_datetime(s["date"], errors="coerce").dt.normalize()
    s = s.dropna(subset=["grid_id", "date"]).sort_values(["date", "grid_id"])
    # Site already uses representative date-grid records; keep one per pair.
    s = s.drop_duplicates(["date", "grid_id"], keep="first")
    s["qa_group"] = _quality_group(s["qa"])
    s = s.merge(g, on="grid_id", how="left", validate="many_to_one")

    if ai is not None and {"grid_id", "date", "anomaly_label"}.issubset(ai.columns):
        a = ai[["grid_id", "date", "anomaly_label"]].copy()
        a["grid_id"] = a["grid_id"].astype(str)
        a["date"] = pd.to_datetime(a["date"], errors="coerce").dt.normalize()
        a = a.dropna(subset=["date", "grid_id"]).drop_duplicates(["date", "grid_id"])
        a["anomaly_label"] = pd.to_numeric(a["anomaly_label"], errors="coerce")
        s = s.merge(a, on=["date", "grid_id"], how="left", validate="one_to_one")
    else:
        s["anomaly_label"] = float("nan")

    # If the percent/fraction encoding cannot be determined, do NOT scale it.
    v = g["farmland_percent_raw"].dropna()
    flag = "ok" if v.empty or (v.between(0, 100).all()) else "range_warning"
    fraction_possible = bool(len(v) and v.between(0, 1).all())
    return s, g, flag, fraction_possible


def render_qa_farmratio_panel(soil, grid, ai=None, selected_grid=None, selected_date=None):
    st.divider()
    st.subheader("🛰️ 위성자료 품질과 농경지 격자 대표성")
    st.caption(
        "2018년 3 km 격자 기반 탐색적 진단. QA 플래그와 밭 중첩 면적비를 함께 표시합니다. "
        "밭 포함 비율이 높아도 위성의 실제 농경지 관측 정확도가 검증되는 것은 아닙니다."
    )
    try:
        s, g, range_warning, fraction_possible = _prepare_tables(soil, grid, ai)
    except (ValueError, KeyError, TypeError) as ex:
        st.error(f"품질·대표성 자료 구성 실패: {ex}")
        return
    if s.empty:
        st.info("분석할 관측값이 없습니다.")
        return

    if range_warning != "ok":
        st.warning("farm_ratio가 0~100% 범위를 벗어납니다. GeoJSON 자료와 단위를 재확인해 주세요.")
    if fraction_possible:
        st.warning(
            "격자 farm_ratio 값이 모두 0~1 사이입니다. 0~1 비율인지, 0~1%인지 구분하기 어렵습니다. "
            "아래 '비율 단위'를 원자료 정의에 맞춰 선택해 주세요."
        )
        interpretation = st.radio(
            "farm_ratio 원자료 단위", ["% 값 (그대로 사용)", "0~1 비율 (×100 변환)"],
            index=0, horizontal=True, key="farm119_step43_ratio_unit"
        )
        scale = 100.0 if interpretation.startswith("0~1") else 1.0
    else:
        scale = 1.0

    s["farm_percent"] = s["farmland_percent_raw"] * scale
    g["farm_percent"] = g["farmland_percent_raw"] * scale

    all_n = len(s)
    retained = int((s["qa_group"] == "연구 선별조건 내 (권장품질 보증 아님)").sum())
    rejected = int((s["qa_group"] == "연구 선별조건 제외").sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("격자 수", f"{g['grid_id'].nunique():,}개")
    m2.metric("대표 날짜·격자 레코드", f"{all_n:,}개")
    m3.metric("QA 선별조건 내", f"{retained:,}개")
    m4.metric("QA 선별조건 제외", f"{rejected:,}개")

    st.markdown("#### 원본 QA 분포")
    qa_counts = (s.assign(qa_code=pd.to_numeric(s["qa"], errors="coerce"))
                 .groupby(["qa_code", "qa_group"], dropna=False).size()
                 .reset_index(name="관측값 수")
                 .rename(columns={"qa_code": "원본 QA", "qa_group": "연구 선별조건"}))
    st.dataframe(qa_counts, hide_index=True, use_container_width=True)
    st.caption(
        "STEP33과 동일하게 `(QA & (4 | 128)) == 0`인 값을 '연구 선별조건 내'로 분류했습니다. "
        "이는 **NASA 권장품질 충족**을 뜻하지 않습니다. QA는 여러 비트를 함께 담은 정수입니다. "
        "공식 품질 판단에는 제품 버전별 QA 정의를 확인해야 합니다."
    )

    st.markdown("#### 밭 포함 면적비와 관측자료 구성")
    cutoff = st.slider(
        "밭 포함 면적비 기준(탐색용, 모델에 적용되지 않음)", 0, 100, 10, 5,
        key="farm119_step43_coverage_cutoff"
    )
    selected_g = g[g["farm_percent"] >= cutoff]
    selected_ids = set(selected_g["grid_id"])
    subset = s[s["grid_id"].isin(selected_ids)]
    c1, c2, c3 = st.columns(3)
    c1.metric("기준 이상 격자", f"{len(selected_g)} / {len(g)}개")
    c2.metric("해당 격자 관측값", f"{len(subset):,}개")
    c3.metric("해당 격자의 QA 선별조건 제외", f"{int((subset['qa_group'] == '연구 선별조건 제외').sum()):,}개")

    group = (s.groupby("grid_id").agg(
        관측_레코드=("qa_group", "size"),
        연구_선별조건_내=("qa_group", lambda x: int((x == "연구 선별조건 내 (권장품질 보증 아님)").sum())),
        연구_선별조건_제외=("qa_group", lambda x: int((x == "연구 선별조건 제외").sum())),
        평소와_다른_관측=("anomaly_label", lambda x: int((x == -1).sum())),
        AI_판정_있는_레코드=("anomaly_label", lambda x: int(x.isin([-1, 1]).sum()))
    ).reset_index())
    group = g[["grid_id", "farm_percent"]].merge(group, on="grid_id", how="left")
    for col in ("관측_레코드", "연구_선별조건_내", "연구_선별조건_제외", "평소와_다른_관측", "AI_판정_있는_레코드"):
        group[col] = group[col].fillna(0).astype(int)
    group["평소와 다른 관측 비율 (%)"] = (group["평소와_다른_관측"] / group["AI_판정_있는_레코드"].replace(0, np.nan) * 100).round(1)
    group["QA 제외 비율 (%)"] = (group["연구_선별조건_제외"] / group["관측_레코드"].replace(0, np.nan) * 100).round(1)
    st.dataframe(group.rename(columns={"grid_id": "격자 ID", "farm_percent": "밭 포함 면적비 (%)"})
                 .sort_values("밭 포함 면적비 (%)", ascending=False),
                 hide_index=True, use_container_width=True, height=330)

    if g["farm_percent"].notna().any():
        import altair as alt
        plot = group.dropna(subset=["farm_percent"])
        plot = plot.loc[plot["관측_레코드"] > 0]
        if not plot.empty:
            chart = (alt.Chart(plot).mark_circle(opacity=0.75, size=70).encode(
                x=alt.X("farm_percent:Q", title="밭 포함 면적비 (%)"),
                y=alt.Y("QA 제외 비율 (%):Q", title="연구 선별조건 제외 비율 (%)"),
                tooltip=[alt.Tooltip("grid_id:N", title="격자"),
                         alt.Tooltip("farm_percent:Q", title="밭 포함 (%)", format=".2f"),
                         alt.Tooltip("관측_레코드:Q", title="관측값"),
                         alt.Tooltip("QA 제외 비율 (%):Q", title="QA 제외 비율", format=".1f")]
            ).properties(height=240))
            st.altair_chart(chart, use_container_width=True)
    
    st.info(
        "📊 **그래프 읽는 방법**\n\n"
        "🔵 점 하나는 3 km 위성 격자 하나를 의미합니다.\n\n"
        "**가로축:** 격자 내 밭이 차지하는 면적 비율(%)\n\n"
        "**세로축:** 전체 관측자료 중 연구용 품질 기준에 따라 제외된 자료의 비율(%)\n\n"
        "**분석 결과:** 밭 면적 비율이 비슷한 격자에서도 "
        "관측자료의 제외 비율은 다르게 나타납니다. "
        "따라서 밭 면적 비율뿐만 아니라 위성자료의 품질도 "
        "함께 고려해야 합니다."
    )

    st.caption(
        "품질 선별 제외 비율은 실제 토양수분 관측의 오차율을 의미하지 않으며, "
        "이 그래프만으로 두 변수의 인과관계를 판단할 수 없습니다."
    )

    st.markdown("#### 선택 격자·날짜 확인")
    ids = sorted(g["grid_id"].tolist())
    index = ids.index(str(selected_grid)) if str(selected_grid) in ids else 0
    gid = st.selectbox("확인할 격자", ids, index=index, key="farm119_step43_grid")
    one = s[s["grid_id"] == gid].sort_values("date")
    gmatch = g[g["grid_id"] == gid]
    v = gmatch["farm_percent"].iloc[0] if not gmatch.empty else float("nan")
    st.metric("선택 격자 밭 포함 면적비", f"{v:.2f}%" if pd.notna(v) else "자료 없음")
    if len(one):
        obs_dates = sorted(one["date"].dt.date.unique())
        try:
            d = pd.to_datetime(selected_date).date()
        except (TypeError, ValueError, OverflowError):
            d = obs_dates[-1]
        selected = d if d in obs_dates else obs_dates[-1]
        day = st.selectbox("위성 관측일", obs_dates,
                           index=obs_dates.index(selected),
                           format_func=lambda x: x.strftime("%Y-%m-%d"),
                           key="farm119_step43_date")
        record = one.loc[one["date"].dt.date == day].iloc[0]
        qa_raw = record["qa"]
        st.write(f"**QA 원본값:** {int(qa_raw) if pd.notna(qa_raw) else '정보 없음'}")
        st.write(f"**연구 기준 분류:** {record['qa_group']}")
        if pd.notna(record["anomaly_label"]):
            st.write("**기존 AI 분석:** " + ("평소와 다름" if record["anomaly_label"] == -1 else "평소와 비슷"))
        else:
            st.write("**기존 AI 분석:** 판정 자료 없음")
    else:
        st.info("이 격자에는 2018년 위성 관측값이 없습니다.")

    with st.expander("📥 분석용 격자별 결과 내려받기"):
        st.download_button("격자별 품질·농경지 대표성 CSV",
                           data=group.to_csv(index=False).encode("utf-8-sig"),
                           file_name="FARM119_grid_QA_farmcoverage_2018.csv",
                           mime="text/csv", key="farm119_step43_export")
    st.info(
        "**해석 유의:** 밭 중첩 면적비는 격자 내 밭이 차지하는 공간 비율이지, "
        "토양수분의 필지 수준 정확도나 실제 농업 관개 가능성을 뜻하지 않습니다. "
        "QA 선별조건은 연구용이며 NASA 권장 품질 통과 여부를 보증하지 않습니다."
    )
