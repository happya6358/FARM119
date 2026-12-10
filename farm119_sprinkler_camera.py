from base64 import b64encode
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components


@st.cache_data(show_spinner=False)
def _video_source(path, modified):
    return b64encode(Path(path).read_bytes()).decode("ascii")


def show_camera(before, after, run):
    path = Path(__file__).with_name("sprinkler_scene.webm")
    if not path.is_file():
        st.caption("가상 CCTV 영상 파일을 찾을 수 없습니다. 아래에서 관개 계산 결과를 확인하세요.")
        return
    before, after = float(before), float(after)
    source = _video_source(str(path), path.stat().st_mtime_ns)
    components.html(f"""
<!doctype html><html lang="ko"><meta charset="utf-8">
<style>
*{{box-sizing:border-box}}body{{margin:0;color:white;font:14px system-ui,sans-serif}}
figure{{height:292px;margin:0;overflow:hidden;position:relative;background:#192b22;border-radius:14px}}
video{{width:100%;height:100%;object-fit:contain}}
figcaption,output,button{{background:rgba(14,34,25,.85);border:1px solid #82978a;color:white;border-radius:7px}}
figcaption,output{{position:absolute;left:12px;padding:8px 11px}}
figcaption{{top:12px;font-size:12px}}output{{bottom:14px;font-size:13px}}
strong{{display:block;font:600 23px monospace;margin-top:3px}}
button{{position:absolute;right:12px;bottom:14px;padding:9px;cursor:pointer}}
progress{{width:100%;position:absolute;bottom:0;left:0;height:4px;appearance:none;border:0;background:#adc2ad}}
progress::-webkit-progress-bar{{background:#adc2ad}}progress::-webkit-progress-value{{background:#3a8158}}
</style><figure data-run="{run}">
<video muted playsinline preload="auto" aria-label="감자밭에 스프링클러가 물을 뿌리는 가상 장면" src="data:video/webm;base64,{source}"></video>
<figcaption>가상 CCTV · 감자밭 예시 장면</figcaption>
<output aria-live="off">예상 토양수분<strong><span>{before:.3f}</span> m³/m³</strong></output>
<button type="button">재생</button><progress max="1" value="0" aria-label="가상 관개 진행률"></progress></figure>
<script>
const video=document.querySelector("video"), button=document.querySelector("button");
function update(){{
  const t=video.duration ? Math.min(1,video.currentTime/video.duration) : 0;
  const wet=Math.max(0,Math.min(1,(t-0.10)/0.80));
  document.querySelector("span").textContent=({before!r}+({after!r}-{before!r})*wet).toFixed(3);
  document.querySelector("progress").value=t;
}}
video.ontimeupdate=update;
video.onplay=()=>button.textContent="일시정지";
video.onpause=()=>button.textContent=video.ended?"다시 보기":"이어서 보기";
video.onended=()=>{{update();button.textContent="다시 보기"}};
button.onclick=()=>{{if(video.ended)video.currentTime=0;if(video.paused)video.play();else video.pause()}};
if(!matchMedia("(prefers-reduced-motion: reduce)").matches)video.play().catch(()=>{{}});
</script></html>""", height=294)
    st.caption("AI로 만든 감자밭 예시 영상입니다. 화면의 수치는 선택한 조건에서 계산한 관개 전후 값을 연결해 보여줍니다.")
