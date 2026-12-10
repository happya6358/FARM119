# -*- coding: utf-8 -*-
"""FARM119 STEP40: 연구용 AI 모델 A/B/C 날짜별 홀드아웃 비교 화면.
기존 실시간/운영용 AI를 변경하지 않음. 정확도 평가가 아님.
"""

from pathlib import Path
import pandas as pd
import streamlit as st
from farm119_chart_style import comparison_bars

ROOT = Path(__file__).resolve().parent
RESULT_DIR = ROOT / "output" / "research_v2"
PREDICTIONS = RESULT_DIR / "farm119_v3_hydromet_predictions_2018.csv"
SUMMARY = RESULT_DIR / "farm119_v3_model_summary_2018.csv"
LABEL_COLS = {
    "A · 기존 입력": "baseline_label",
    "B · 계절성 고려": "seasonal_label",
    "C · 강수조건 추가": "hydromet_label",
}

@st.cache_data(show_spinner=False)
def _load_step40(pred_path, summary_path, pred_mtime, summary_mtime):
    # 수정 시간은 Streamlit 캐시 무효화용 매개변수
    _ = (pred_mtime, summary_mtime)
    pred = pd.read_csv(pred_path, low_memory=False)
    summary = pd.read_csv(summary_path, low_memory=False)
    required = {"date", "grid_id", "soil_moisture", *LABEL_COLS.values()}
    missing = sorted(required - set(pred.columns))
    if missing:
        raise ValueError("결과 CSV의 필수 열이 없습니다: " + ", ".join(missing))
    pred["date"] = pd.to_datetime(pred["date"], errors="coerce").dt.normalize()
    if pred["date"].isna().any():
        raise ValueError("결과 CSV에 인식할 수 없는 날짜가 있습니다.")
    pred["grid_id"] = pred["grid_id"].astype(str)
    if pred.duplicated(["date", "grid_id"]).any():
        raise ValueError("날짜+격자 중복 레코드가 존재합니다.")
    for column in LABEL_COLS.values():
        pred[column] = pd.to_numeric(pred[column], errors="coerce")
        if not pred[column].isin([-1, 1]).all():
            raise ValueError(f"{column}에 -1/1 이외의 값이 있습니다.")
    return pred, summary


def _text_label(value):
    return "평소와 다름" if int(value) == -1 else "평소와 비슷"


def render_ai_comparison_panel(selected_grid=None, selected_date=None):
    st.divider()
    st.subheader("🧪 연구 결과 | AI 모델 A·B·C 비교")
    st.caption(
        "2018년 자료를 날짜별로 분리하여 학습·평가한 모델 비교 결과입니다."
    )

    if not PREDICTIONS.is_file() or not SUMMARY.is_file():
        st.info(
            "AI 비교용 결과 파일이 아직 로컬 웹사이트 폴더에 없습니다. "
            "`output/research_v2/`에서 "
            "`farm119_v3_hydromet_predictions_2018.csv` 및 "
            "`farm119_v3_model_summary_2018.csv`를 확인해 주세요."
        )
        return

    try:
        df, summary = _load_step40(
            str(PREDICTIONS), str(SUMMARY),
            PREDICTIONS.stat().st_mtime_ns, SUMMARY.stat().st_mtime_ns
        )
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"비교 자료를 불러오지 못했습니다: {exc}")
        return

    if df.empty:
        st.warning("날짜별 평가 결과가 비어 있습니다.")
        return

    count = len(df)
    test_days = int(df["date"].nunique())
    st.info(
        f"평가 대상: {count:,}개 관측값 / {test_days}개 관측일"
    )

    with st.expander("학습·평가 자료 구성 및 분석 방법", expanded=False):
        st.write("학습자료: 37개 관측일, 2,439개 관측값")
        st.write(f"평가자료: {test_days}개 관측일, {count:,}개 관측값")
        st.write(
            "동일 날짜의 격자가 학습과 평가에 동시에 포함되지 않도록 "
            "날짜 단위로 자료를 분리했습니다."
        )
        st.caption("현장 자료를 이용한 판정 정확도 검증은 수행하지 않았습니다.")

    count_by_model = {
        name: int(df[col].eq(-1).sum())
        for name, col in LABEL_COLS.items()
    }
    cols = st.columns(3)

    for col_ui, (name, number) in zip(cols, count_by_model.items()):
        with col_ui:
            st.metric(name, f"{number:,}개")
            st.caption(
                f"🟠 평소와 다른 관측 비율: **{number / count * 100:.2f}%**"
            )

    st.caption(
        "Model A: 토양수분·격자 기준 편차 등 / "
        "Model B: 계절성 기준 편차 / "
        "Model C: B의 변수 + NASA POWER 선행강수량"
    )

    st.info(
        "📊 **결과 해석**\n\n"
        "전체 평가자료 중 각 모델이 '평소와 다름'으로 "
        "판정한 비율입니다. 비율이 높을수록 평소와 다른 "
        "패턴으로 판정한 관측자료가 많다는 의미이며, "
        "모델의 정확도가 높다는 뜻은 아닙니다.\n\n"
        "※ 관측자료 1건은 특정 관측일의 3 km 격자 "
        "하나에 해당합니다."
    )

    chart = pd.DataFrame({
        "모델": list(count_by_model),
        "평소와 다른 관측(개)": list(count_by_model.values()),
    }).set_index("모델")
    comparison_bars(chart, "평소와 다른 관측 건수 (개)", ",.0f")

   
    # 정확히 동일한 평가 관측행에서 Model B vs C 비교
    b = df["seasonal_label"].eq(-1)
    c = df["hydromet_label"].eq(-1)
    both = int((b & c).sum())
    b_only = int((b & ~c).sum())
    c_only = int((~b & c).sum())
    neither = int((~b & ~c).sum())

    st.markdown("#### 🔎 계절성 모델(B)과 강수조건 모델(C)의 판정 비교")

    overlaps = pd.DataFrame({
        "구분": [
            "두 모델 모두 평소와 다름",
            "모델 B만 평소와 다름",
            "모델 C만 평소와 다름",
            "두 모델 모두 평소와 비슷"
        ],
        "관측 건수 (개)": [both, b_only, c_only, neither],
    })

    _ = st.dataframe(overlaps, hide_index=True, use_container_width=True)

    st.caption(
        "동일한 평가자료를 대상으로 선행강수량 추가 여부에 "
        "따른 두 AI 모델의 관측 패턴 판정 결과를 비교한 표입니다."
    )

    st.markdown("#### 📅 관측일·격자별 상세 비교")

    choices = sorted(df["date"].dt.date.unique())
    preferred_date = None
    try:
        parsed = pd.to_datetime(selected_date).date()
        if parsed in choices:
            preferred_date = parsed
    except (TypeError, ValueError, OverflowError):
        pass
    default_date = preferred_date if preferred_date is not None else choices[-1]
    day = st.selectbox(
        "연구 평가에 포함된 관측일 선택",
        choices, index=choices.index(default_date),
        format_func=lambda v: v.strftime("%Y년 %m월 %d일"),
        key="farm119_step40_holdout_date"
    )
    by_day = df.loc[df["date"].dt.date == day].copy()
    grids = sorted(by_day["grid_id"].unique().tolist())
    preferred_grid = str(selected_grid) if selected_grid is not None else ""
    default_grid = preferred_grid if preferred_grid in grids else grids[0]
    grid = st.selectbox(
        "격자 선택 (기존 지도 격자와 별도로 조회)",
        grids, index=grids.index(default_grid), key="farm119_step40_holdout_grid"
    )
    row = by_day.loc[by_day["grid_id"] == grid].iloc[0]
    left, right = st.columns([1, 2])
    with left:
        value = pd.to_numeric(pd.Series([row["soil_moisture"]]), errors="coerce").iloc[0]
        sm_text = f"{value:.3f} m³/m³" if pd.notna(value) else "자료 없음"
        st.metric("해당 관측값의 위성 토양수분", sm_text)
        if "rain_7d_mm" in row.index and pd.notna(row["rain_7d_mm"]):
            st.metric("이전 7일 누적강수량 (POWER)", f"{float(row['rain_7d_mm']):.1f} mm")
    with right:
        verdict = pd.DataFrame({
            "모델": list(LABEL_COLS),
            "판정": [_text_label(row[col]) for col in LABEL_COLS.values()],
        })
        _ = st.dataframe(verdict, hide_index=True, use_container_width=True)

    show_only_changes = st.checkbox("이 날짜의 B·C 판정이 다른 격자만 표시", key="farm119_step40_changed_only")
    show_df = by_day.loc[by_day["seasonal_label"] != by_day["hydromet_label"]] if show_only_changes else by_day
    view_cols = ["grid_id", "soil_moisture", "rain_7d_mm", "baseline_label", "seasonal_label", "hydromet_label"]
    view_cols = [col for col in view_cols if col in show_df.columns]
    renamed = show_df[view_cols].copy().rename(columns={
        "grid_id": "격자", "soil_moisture": "토양수분 (m³/m³)",
        "rain_7d_mm": "이전 7일 강수량 (mm)",
        "baseline_label": "모델 A", "seasonal_label": "모델 B", "hydromet_label": "모델 C",
    })
    for model in ("모델 A", "모델 B", "모델 C"):
        if model in renamed.columns:
            renamed[model] = renamed[model].map({-1: "평소와 다름", 1: "평소와 비슷"})
    _ = st.dataframe(renamed, hide_index=True, use_container_width=True, height=270)

    with st.expander("📚 분석조건·자료 한계 및 연구 결과 다운로드"):
        st.write(
            "학습·평가는 **날짜 단위 분리**로 수행했습니다. "
            "NASA POWER PRECTOTCORR은 부여 부근의 **광역 기상 보조자료**이며 "
            "3 km 격자별 강수 관측값이 아닙니다. "
            "POWER 일강수의 지방태양시(LST)와 한국표준시(KST) 차이가 있고, "
            "AI 관측 패턴 판정은 가뭄·관개 필요성 판단이 아닙니다. "
            "2018년 1개 연도, 정답 라벨 부재로 정확도 향상을 주장할 수 없습니다."
        )
        if not summary.empty:
            _ = st.dataframe(summary, hide_index=True, use_container_width=True)
        st.download_button(
            "📥 세 모델 평가자료 CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="FARM119_AI_ABC_heldout_2018.csv",
            mime="text/csv", key="farm119_step40_download"
        )

