# -*- coding: utf-8 -*-
"""FARM119 STEP41 status panel: independent AI, QA, and *assumed* root-zone state."""

import math
import streamlit as st

# STEP39와 같은 참고값을 사용하며, 실제 필지의 생육단계/토양 실측값이 아님.
try:
    from farm119_irrigation_panel import CROP_EXAMPLES
except ImportError:
    CROP_EXAMPLES = {
        "감자": (0.50, 0.35, "예시"),
        "고구마": (1.20, 0.65, "예시"),
        "고추": (0.70, 0.30, "예시"),
        "양파": (0.45, 0.30, "예시"),
        "마늘": (0.40, 0.30, "예시"),
    }


def _number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def _ai_state(label):
    n = _number(label)
    if n is None:
        return "판정 자료 없음", "해당 날짜·격자의 AI 예측값이 없습니다."
    if int(n) == -1:
        return "이상 패턴", "모델 분포에서 벗어난 패턴입니다. 건조 또는 가뭄 확정이 아닙니다."
    if int(n) == 1:
        return "정상 패턴", "학습된 모델 관점의 정상 패턴입니다. 수분 부족이 없다는 뜻은 아닙니다."
    return "판정 확인 필요", "-1 / 1 이외의 결과입니다."


def _qa_state(raw):
    n = _number(raw)
    if n is None:
        return "QA 자료 없음", "자료 품질을 판별할 수 없습니다."
    if n < 0 or not n.is_integer():
        return "QA 확인 필요", "원본 품질 플래그 값이 예상 형식이 아닙니다."
    q = int(n)
    # STEP33에서 사용한 선별 규칙을 그대로 표시. 이 규칙은 NASA 권장품질 보증이 아님.
    if (q & (4 | 128)) != 0:
        return "추가 검토 대상", "연구에서 적용한 품질 플래그 제외 조건에 해당합니다. 원자료를 재확인해야 합니다."
    return "탐색적 사용", (
        "연구용 Bit 2·7 제외 조건에는 해당하지 않습니다. "
        "다만 NASA 권장품질을 충족했다고 단정할 수는 없습니다."
    )


def render_status_panel(selected_grid, selected_date, selected_crop,
                        soil_moisture, qa, ai_label):
    st.divider()
    st.subheader("🌱 농경지 상태 한눈에 보기 | 판정 구분")
    st.caption(
        "세 가지는 서로 다른 정보입니다: **AI의 이상 패턴**, **가정한 근권 수분 관리 기준**, "
        "**위성 관측자료 품질**. AI 이상을 관개 필요로 자동 해석하지 않습니다."
    )

    sm = _number(soil_moisture)
    ai_title, ai_explain = _ai_state(ai_label)
    qa_title, qa_explain = _qa_state(qa)

    st.write(f"**선택 관측:** {selected_date} · {selected_grid} · 작물 {selected_crop}")
    cards = st.columns(3)
    with cards[0]:
        st.metric("🤖 AI 분석", ai_title)
        st.caption(ai_explain)
    with cards[1]:
        st.metric("🛰️ 위성 표층 토양수분", f"{sm:.3f} m³/m³" if sm is not None else "관측 없음")
        st.caption("SMAP–Sentinel-1 3 km 격자 대표값. 근권·필지 실측값이 아닙니다.")
    with cards[2]:
        st.metric("⚠️ 자료 품질", qa_title)
        st.caption(qa_explain)

    with st.expander("🔍 원본 위성자료 품질 정보 (연구 참고용)"):
        st.write(f"원본 QA 플래그: {int(float(qa))}" if _number(qa) is not None else "QA 자료 없음")
        st.caption("Bit 2·7 제외는 FARM119 연구상 선별 규칙이며 NASA 권장 품질 인증이 아닙니다.")

    st.markdown("#### 💧 작물별 근권 수분 상태 — 가정 시나리오")
    st.caption(
        "위성 토양수분만으로는 작물의 실제 뿌리층 부족 상태를 판정할 수 없어요. "
        "아래는 사용자가 정한 가정값으로 **TAW·RAW 관리 기준**을 계산하는 체험 기능입니다."
    )

    zr_default, p_default, ref = CROP_EXAMPLES.get(str(selected_crop), (0.50, 0.50, "가정값"))
    c1, c2, c3 = st.columns(3)
    with c1:
        fc = st.number_input("가정 FC (m³/m³)", 0.05, 0.75, 0.30, 0.01, key="step41_fc")
    with c2:
        pwp = st.number_input("가정 PWP (m³/m³)", 0.01, 0.65, 0.10, 0.01, key="step41_pwp")
    with c3:
        root_theta = st.number_input(
            "가정 근권 토양수분 (m³/m³)", 0.0, 0.80, 0.22, 0.01,
            key="step41_root_theta",
            help="현장 실측값이 아닌 사용자 가정값입니다. 표층 위성 관측값과 자동 연결하지 않습니다."
        )

    c4, c5 = st.columns(2)
    with c4:
        zr = st.number_input(
            "가정 뿌리 깊이 (m)", min_value=0.10, max_value=2.00,
            value=float(zr_default), step=0.05,
            key=f"step41_zr_{selected_crop}"
        )
    with c5:
        p_pct = st.slider(
            "허용 수분 고갈률 p (%)", 10, 85,
            int(round(p_default * 100)), 5,
            key=f"step41_p_{selected_crop}"
        )
    st.caption(f"작물별 초기 예시값: {ref}. 실제 작물·토양·생육단계 자료로 검증하지 않은 시연 설정입니다.")

    if fc <= pwp:
        st.error("FC는 PWP보다 커야 합니다. 가정 조건을 수정해 주세요.")
        return

    taw = (fc - pwp) * zr * 1000
    raw = p_pct / 100 * taw
    dr = (fc - root_theta) * zr * 1000
    dr_capped = max(0.0, min(taw, dr))
    threshold_theta = fc - (p_pct / 100) * (fc - pwp)

    if root_theta < pwp:
        st.warning("가정 근권 토양수분이 PWP보다 낮습니다. Dr는 TAW 범위로 제한해 표시합니다.")
    if root_theta > fc:
        st.info("가정 수분이 FC보다 높아 고갈량을 0으로 계산했습니다.")

    b1, b2, b3 = st.columns(3)
    with b1:
        st.metric("총 이용가능수분 TAW", f"{taw:.1f} mm")
    with b2:
        st.metric("쉽게 이용가능수분 RAW", f"{raw:.1f} mm")
    with b3:
        st.metric("가정 고갈량 Dr", f"{dr_capped:.1f} mm")

    if dr_capped >= raw:
        st.warning(
            f"🔶 가정 시나리오에서는 수분 관리 기준에 도달했습니다 "
            f"(가정 수분 {root_theta:.3f}, 기준 {threshold_theta:.3f} m³/m³)."
        )
    else:
        st.success(
            f"🟢 가정 시나리오에서는 수분 관리 기준 미도달입니다 "
            f"(가정 수분 {root_theta:.3f}, 기준 {threshold_theta:.3f} m³/m³)."
        )

    st.info(
        "✅ 결과 해석: **AI 이상 여부**, **가상 수분 관리 결과**, **원본 자료 품질**을 "
        "각각 확인하세요. 관개량은 상단 **🚿 가상 관개** 탭에서 조건을 조절할 수 있습니다. "
        "여기서 실제 관개를 자동 권고하거나 장치를 제어하지 않습니다."
    )
