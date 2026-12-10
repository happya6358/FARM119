# -*- coding: utf-8 -*-
"""FARM119 STEP44: guided diagnosis -> scenario transfer within the Water tab.

The labels are three independent interpretations; no real irrigation decision
or irrigation hardware control. A 3 km satellite surface SM is not measured
root-zone water content. The transfer uses *user assumptions* from Step41.
"""

import math
import streamlit as st

from farm119_irrigation_panel import CROP_EXAMPLES


def _num(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _ai_label(value):
    label = _num(value)
    if label is None:
        return "분석 결과 없음", "기존 Isolation Forest 판정값이 없습니다."
    if label == -1:
        return "평소와 다름", "학습 자료에서 드물게 보인 패턴입니다. 수분 부족 여부는 현장에서 확인해야 합니다."
    if label == 1:
        return "평소와 비슷", "학습 자료에서 흔히 보인 패턴입니다. 적정 관개 상태라는 뜻은 아닙니다."
    return "확인 필요", "예상하지 않은 AI 판정 코드입니다."


def _qa_label(value):
    number = _num(value)
    if number is None or not number.is_integer() or number < 0:
        return "확인 필요", "품질 플래그를 확인할 수 없습니다."
    q = int(number)
    if q & (4 | 128):
        return "추가 검토", f"원본 QA={q}. 연구용 Bit 2·7 제외 조건에 해당합니다."
    return "탐색적 사용", (
        f"원본 QA={q}. 연구용 Bit 2·7 제외 조건에는 해당하지 않지만 "
        "NASA 권장 품질을 인증하는 것은 아닙니다."
    )


def render_guided_flow_panel(selected_grid, selected_date, selected_crop,
                             soil_moisture, qa, ai_label):
    st.subheader("🌿 FARM119 · 농경지 진단에서 가상 관개까지")
    st.caption(
        "① 위성 관측과 AI 확인 → ② 작물별 뿌리층 수분 계산 → "
        "③ 설정값을 아래 관개 시뮬레이션으로 전달하는 시연 흐름"
    )
    st.write(f"**선택:** {selected_grid} · {selected_date} · {selected_crop}")

    sm = _num(soil_moisture)
    ai_text, ai_info = _ai_label(ai_label)
    qa_text, qa_info = _qa_label(qa)

    a, b, c = st.columns(3)
    with a:
        st.metric("🤖 기존 AI 판정", ai_text)
        st.caption(ai_info)
    with b:
        st.metric("🛰️ 위성 표층 토양수분", f"{sm:.3f} m³/m³" if sm is not None else "관측 없음")
        st.caption("3 km 격자 대표값 · 필지 근권 실측값 아님")
    with c:
        st.metric("⚠️ 자료 품질", qa_text)
        if qa_text == "탐색적 사용":
            st.caption(
                "연구용 품질 선별 기준을 통과한 자료로, "
                "관측 경향 파악에 활용할 수 있습니다. "
                "단, NASA 권장 품질을 보장하지 않습니다."
            )
        else:
            st.caption("세부 내용은 아래 품질 정보에서 확인")

    with st.expander("🔍 원본 위성자료 품질 정보", expanded=False):
        st.write(qa_info)
    # Step41 widgets are evaluated before tab_water because tab_ai is first.
    # Only use user-assumed root-zone theta to avoid silently equating satellite
    # surface soil moisture with a measured root-zone water content.
    zr_default, p_default, crop_ref = CROP_EXAMPLES.get(
        str(selected_crop), (0.50, 0.50, "기본값")
    )
    fc = _num(st.session_state.get("step41_fc", 0.30))
    pwp = _num(st.session_state.get("step41_pwp", 0.10))
    root_theta = _num(st.session_state.get("step41_root_theta", 0.22))
    zr = _num(st.session_state.get(f"step41_zr_{selected_crop}", zr_default))
    p_percent = _num(st.session_state.get(f"step41_p_{selected_crop}", round(p_default * 100)))

    st.markdown("#### 💧 설정한 뿌리층 수분 관리 상태")
    st.caption(
        "AI 판정과 별도로, 설정한 토양·작물 조건을 이용해 수분 상태를 계산합니다."
    )
    valid = (None not in (fc, pwp, root_theta, zr, p_percent)
             and 0 <= root_theta <= 0.8 and 0 < pwp < fc and zr > 0
             and 0 < p_percent <= 100)
    if valid:
        taw = 1000 * (fc - pwp) * zr
        raw = taw * p_percent / 100
        dr = min(taw, max(0.0, (fc - root_theta) * zr * 1000))
        threshold_theta = fc - (p_percent / 100) * (fc - pwp)
        x, y, z = st.columns(3)
        x.metric("작물이 쓸 수 있는 물 (TAW)", f"{taw:.1f} mm")
        y.metric("관개 검토 기준량 (RAW)", f"{raw:.1f} mm")
        z.metric("뿌리층 물 부족량 (Dr)", f"{dr:.1f} mm")
        if dr >= raw:
            st.warning(f"현재 설정에서 관개 검토 기준 도달 (θ={root_theta:.3f}, 기준 θ={threshold_theta:.3f} m³/m³)")
        else:
            st.success(f"현재 설정에서 관개 검토 기준 미도달 (θ={root_theta:.3f}, 기준 θ={threshold_theta:.3f} m³/m³)")
        if root_theta < pwp:
            st.warning("뿌리층 수분이 PWP보다 낮습니다. 고갈량은 TAW 이내로 제한해 표시합니다.")
    else:
        st.error("설정값이 유효하지 않습니다. AI 분석 탭에서 FC>PWP 등 입력 조건을 확인해 주세요.")

    # Transfer Step41 user assumptions to the widgets in the Step39 panel,
    # which is rendered *after* this panel in the same Streamlit script run.
    can_transfer = valid and sm is not None and 0 <= sm <= 1
    if st.button(
        "🚿 현재 설정값을 아래 '작물별 관개량 시나리오'에 적용",
        type="primary", use_container_width=True,
        disabled=not can_transfer, key="step44_apply_settings",
    ):
        st.session_state["step39_fc"] = round(fc, 2)
        st.session_state["step39_pwp"] = round(pwp, 2)
        st.session_state[f"step39_theta_{selected_grid}_{selected_date}"] = round(root_theta, 3)
        st.session_state[f"step39_zr_{selected_crop}"] = round(zr, 2)
        st.session_state[f"step39_p_{selected_crop}"] = int(round(p_percent / 5) * 5)
        st.success("설정값을 복사했어요. 아래 '작물별 토양수분·관개량 시나리오'에서 가상 강수량과 면적을 변경해 보세요.")

    st.caption(
        f"작물 참고값: {crop_ref}. "
        "AI 모델별 판정 결과는 AI 분석 탭에서 확인할 수 있습니다."
    )
    st.divider()
