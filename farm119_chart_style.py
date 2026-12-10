import altair as alt
import streamlit as st


def comparison_bars(frame, unit, number_format, palette=None):
    data = frame.iloc[:, :1].copy()
    data.columns = ["value"]
    data.insert(0, "category", frame.index.astype(str))
    labels = data["category"].tolist()
    palette = palette or ["#315E49", "#458179", "#72945E", "#476D53"]
    peak = data["value"].max()
    base = alt.Chart(data).encode(
        y=alt.Y("category:N", sort=labels, title=None,
                axis=alt.Axis(labelAngle=0, labelLimit=165, labelPadding=9,
                              ticks=False, domain=False)),
        x=alt.X("value:Q", title=None,
                scale=alt.Scale(domain=[0, float(peak) * 1.35 if peak > 0 else 1]),
                axis=alt.Axis(tickCount=4, grid=True, domain=False, ticks=False,
                              format=number_format)),
        tooltip=[alt.Tooltip("category:N", title="항목"),
                 alt.Tooltip("value:Q", title=unit, format=number_format)],
    )
    bars = base.mark_bar(size=19, cornerRadiusEnd=5).encode(
        color=alt.Color("category:N", legend=None,
                        scale=alt.Scale(domain=labels, range=palette[:len(labels)])))
    values = base.mark_text(align="left", dx=6, fontWeight="bold",
                            fontSize=13, color="#254D39").encode(
        text=alt.Text("value:Q", format=number_format))
    chart = (bars + values).properties(title=unit, height=42 * len(labels) + 12
    ).configure_title(anchor="start", color="#254D39", fontSize=14, offset=12
    ).configure_axis(labelColor="#395746", labelFontSize=12, gridColor="#E3EBE4"
    ).configure_view(stroke=None)
    st.altair_chart(chart, use_container_width=True, theme=None)
