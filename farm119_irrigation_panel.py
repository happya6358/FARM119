# -*- coding: utf-8 -*-
"""FARM119 STEP39: illustrative FAO56-style root-zone water scenario.

Research/demo only: satellite surface soil moisture is NOT directly equivalent
 to field-level root zone volumetric moisture. Not an irrigation prescription.
"""

from pathlib import Path
import math

import pandas as pd
import streamlit as st
from farm119_chart_style import comparison_bars

# Examples based on FAO-56 Table 22, not local field measurements. For Korean
# hot pepper we provisionally refer to the FAO sweet-pepper entry.
CROP_EXAMPLES = {
    "감자": (0.50, 0.35, "FAO-56 Potato"),
    "고구마": (1.20, 0.65, "FAO-56 Sweet Potato"),
    "고추": (0.70, 0.30, "FAO-56 Sweet Peppers — 참고용 대체값"),
    "양파": (0.45, 0.30, "FAO-56 Onions, dry"),
    "마늘": (0.40, 0.30, "FAO-56 Garlic"),
}


def render_irrigation_panel(initial_sm, selected_crop, selected_date, selected_grid):
    st.divider()
    st.markdown("### 🌿 작물별 토양수분·관개량 시나리오")
    st.caption(
        "FAO-56의 TAW/RAW 개념을 적용한 연구·시연용 단순 계산입니다. "
        "위성 3 km 표층 토양수분을 근권 초기 수분으로 가정하며 실제 관개 지시가 아닙니다."
    )

    try:
        obs_theta = float(initial_sm)
    except (TypeError, ValueError):
        obs_theta = float("nan")
    if not math.isfinite(obs_theta) or not (0 <= obs_theta <= 1):
        st.info("선택한 격자·날짜에 유효한 위성 토양수분 값이 없습니다.")
        return

    zr0, p0, ref = CROP_EXAMPLES.get(str(selected_crop), (0.50, 0.50, "임의 가정"))
    st.caption(f"격자: {selected_grid} | 작물: {selected_crop} | 위성 관측일: {selected_date}")

    # Optional reference — historical NASA POWER rainfall, not a forecast.
    power_file = Path(__file__).resolve().parent / "output" / "research_v2" / "nasa_power_buyeo_rainfall_2018.csv"
    if power_file.exists():
        try:
            power = pd.read_csv(power_file, usecols=["date", "rainfall_mm"])
            power["date"] = pd.to_datetime(power["date"], errors="coerce").dt.date
            matched = power.loc[power["date"] == pd.to_datetime(selected_date).date(), "rainfall_mm"]
            if not matched.empty and pd.notna(matched.iloc[0]):
                st.caption(f"참고: 선택 날짜 NASA POWER 일강수량 {float(matched.iloc[0]):.1f} mm (LST 기준·광역 자료, 향후 강수 예보 아님)")
        except (ValueError, KeyError, OSError):
            pass

    with st.expander("작물·토양 가정값 설정 (실제 필지값 아님)", expanded=True):
        a, b, c = st.columns(3)
        with a:
            fc = st.number_input("포장용수량 FC (m³/m³)", min_value=0.05, max_value=0.75, value=0.30, step=0.01, key="step39_fc")
        with b:
            pwp = st.number_input("영구위조점 PWP (m³/m³)", min_value=0.01, max_value=0.65, value=0.10, step=0.01, key="step39_pwp")
        with c:
            theta = st.number_input("가정 초기 근권 토양수분 (m³/m³)", min_value=0.0, max_value=0.80, value=round(min(0.8, max(0.0, obs_theta)), 3), step=0.005, format="%.3f", key=f"step39_theta_{selected_grid}_{selected_date}")
        x, y, z = st.columns(3)
        with x:
            zr = st.number_input("가정 뿌리깊이 Zr (m)", min_value=0.10, max_value=2.00, value=zr0, step=0.05, key=f"step39_zr_{selected_crop}")
        with y:
            p = st.slider("무스트레스 허용 고갈률 p (%)", min_value=10, max_value=85, value=int(round(p0*100)), step=5, key=f"step39_p_{selected_crop}")/100.0
        with z:
            eff = st.slider("가정 관개 이용효율 (%)", min_value=30, max_value=100, value=80, step=5, key="step39_eff")/100.0
        st.caption(f"작물 기본값 출처/대응: {ref}. 뿌리깊이와 p는 생육단계·지역·토양상태에 따라 바뀌므로 직접 조정 가능.")

    if fc <= pwp:
        st.error("FC는 PWP보다 커야 합니다. 설정값을 수정해 주세요.")
        return

    # FAO56 root-zone quantities [mm]. The measured 'theta' is *only assumed*
    # to describe the whole root zone for this illustrative calculation.
    taw = (fc - pwp) * zr * 1000.0
    raw = p * taw
    depletion = max(0.0, (fc-theta) * zr * 1000.0)
    trigger = depletion >= raw
    theta_trigger = fc - p*(fc-pwp)

    if theta < pwp:
        st.warning("가정 초기 수분이 PWP보다 낮습니다. 위성 표층 수분을 근권 전체에 그대로 적용한 가정이 부적절할 수 있습니다. 수치는 검증된 관개량이 아닙니다.")
    if theta > fc:
        st.info("초기 수분이 FC보다 높아 계산상 근권 수분 부족분을 0으로 둡니다.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("총 이용가능수분 TAW", f"{taw:.1f} mm")
    m2.metric("쉽게 이용가능수분 RAW", f"{raw:.1f} mm")
    m3.metric("가정 수분 고갈량 Dr", f"{depletion:.1f} mm")
    m4.metric("가정 관리 기준 수분", f"{theta_trigger:.3f} m³/m³")
    if trigger:
        st.warning("시나리오상 Dr ≥ RAW: 관개 검토 조건")
    else:
        st.success("시나리오상 Dr < RAW: 즉시 관개 검토 조건은 아님")

    st.markdown("#### ☔ 가상 강수조건에 따른 관개량 비교")
    k1, k2, k3 = st.columns(3)
    with k1:
        rain_mm = st.slider("가정한 향후 강수량 (mm)", 0, 100, 15, 5, key="step39_rain")
    with k2:
        retain = st.slider("가정 강수 유효 저장률 (%)", 0, 100, 70, 5, key="step39_retain")/100.0
    with k3:
        field_area = st.number_input("시연용 밭 면적 (m²)", 100, 100000, 1000, 100, key="step39_area")

    # Irrigation scheduling rule for demo: only irrigate when Dr >= RAW;
    # if irrigating, refill to FC. Rain is applied before the decision.
    available_capacity = max(0.0, (fc-theta)*zr*1000.0)
    baseline_net = available_capacity if trigger else 0.0
    baseline_gross = baseline_net/eff

    effective_rain = max(0.0, min(available_capacity, rain_mm*retain))
    depletion_after_rain = max(0.0, depletion-effective_rain)
    rain_trigger = depletion_after_rain >= raw
    after_net = depletion_after_rain if rain_trigger else 0.0
    after_gross = after_net/eff
    difference = max(0.0, baseline_gross-after_gross)
    savings_pct = (difference/baseline_gross*100.0) if baseline_gross > 0 else 0.0

    t1, t2, t3 = st.columns(3)
    t1.metric("강수 미반영 가상 관개량", f"{baseline_gross:.1f} mm")
    t2.metric("강수 반영 가상 관개량", f"{after_gross:.1f} mm")
    t3.metric("시나리오상 관개량 차이", f"{difference:.1f} mm", delta=f"{savings_pct:.1f}% (가정)")
    st.caption(f"가정 면적 {int(field_area):,} m² 적용 시, 관개 공급량 차이 ≈ {difference*field_area/1000.0:.1f} m³ (계산상 값)")
    comparison_bars(pd.DataFrame({"관개량(mm)": [baseline_gross, after_gross]}, index=["강수 고려 전", "가상 강수 고려 후"]), "가상 관개량 (mm)", ".1f")

    with st.expander("📖 계산 기준과 한계 확인"):
        st.markdown(
            "**TAW = 1000 × (FC − PWP) × Zr**, **RAW = p × TAW**, "
            "**Dr = 1000 × max(0, FC − θ) × Zr**입니다. "
            "Dr ≥ RAW이면 시연상 관개를 검토하고, 관개를 시행할 때 FC까지 채운다고 가정합니다. "
            "가상 강수 유효량은 `강수량 × 저장률`로 단순 계산하고, 관개 전 먼저 적용합니다. "
            "총 관개량은 `순 필요량 / 이용효율`입니다."
        )
        st.caption(
            "자료 근거: FAO Irrigation and Drainage Paper 56, Chapter 8, Table 22. "
            "이 화면은 3 km 표층 위성 토양수분을 근권 수분으로 가정해 계산하므로 실제 생육·절수량·관개시점의 검증 결과가 아닙니다. "
            "강수 예보, 일별 증발산·배수·유출, 토양도, 생육단계는 반영하지 않았습니다."
        )

