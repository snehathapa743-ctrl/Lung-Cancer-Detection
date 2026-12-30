import base64
import json
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from preprocess import prepare
from gradcam import gradcam
from report import make_pdf
from pathlib import Path

st.set_page_config(page_title="LLung Cancer Detection", page_icon="🫁", layout="centered")

CSS = """<style>
.stApp{background:linear-gradient(-45deg,#050816,#0b1533,#12102e,#04201f);background-size:400% 400%;animation:bg 16s ease infinite;color:#e8ecff}
header[data-testid="stHeader"]{background:transparent}
@keyframes bg{0%,100%{background-position:0 50%}50%{background-position:100% 50%}}
.hero{text-align:center;animation:up .8s ease both}
.hero h1{font-size:3rem;background:linear-gradient(90deg,#22d3ee,#a78bfa,#f472b6,#22d3ee);background-size:300%;-webkit-background-clip:text;-webkit-text-fill-color:transparent;animation:shine 6s linear infinite}
.hero p{opacity:.7}
@keyframes shine{to{background-position:300%}}
@keyframes up{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:none}}
[data-testid="stFileUploaderDropzone"]{background:#ffffff0d;border:2px dashed #22d3ee88;border-radius:18px;transition:.3s}
[data-testid="stFileUploaderDropzone"]:hover{transform:translateY(-3px);box-shadow:0 0 30px #22d3ee55}
.card{background:#ffffff0f;border:1px solid #ffffff22;border-radius:20px;padding:20px;margin:16px 0;animation:up .7s ease both}
.verdict{font-size:2rem;font-weight:800;color:var(--c)}
.bar{height:12px;border-radius:9px;background:#ffffff1a;overflow:hidden}
.bar i{display:block;height:100%;width:var(--w);background:var(--c);box-shadow:0 0 18px var(--c);animation:fill 1.4s cubic-bezier(.2,.8,.2,1) both}
@keyframes fill{from{width:0}}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.scan{position:relative;overflow:hidden;border-radius:18px;animation:up .9s ease both}
.scan img{width:100%;display:block}
.scan::after{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:#22d3ee;box-shadow:0 0 22px 8px #22d3ee88;animation:beam 2.4s ease-in-out 2 both}
@keyframes beam{0%{top:0;opacity:1}90%{opacity:1}100%{top:100%;opacity:0}}
.cap{text-align:center;opacity:.65;font-size:.85rem;margin-top:6px}
@media(prefers-reduced-motion:reduce){*,*::after{animation:none!important;transition:none!important}.scan::after{display:none}}
</style>"""

@st.cache_resource
def get_model():
    with open("config.json") as f:
        threshold = json.load(f)["threshold"]
    return tf.keras.models.load_model("model.keras"), threshold

def panel(img, caption):
    data = base64.b64encode(cv2.imencode(".png", img)[1]).decode()
    return f'<div><div class="scan"><img src="data:image/png;base64,{data}" alt="{caption}"></div><div class="cap">{caption}</div></div>'

st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🫁 Lung Cancer Detection</h1><p>CT slice classification with Grad-CAM explanations</p></div>', unsafe_allow_html=True)
st.caption("Educational project only. Not for medical diagnosis.")

files = st.file_uploader("Upload CT slices from one patient", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
if files:
    model, threshold = get_model()
    results = []
    with st.spinner("Scanning..."):
        for f in files:
            gray = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                st.warning(f"Could not read {f.name}")
                continue
            prob, base, overlay = gradcam(model, prepare(gray))
            results.append((prob, f.name, base, overlay))
    if not results:
        st.stop()
    results.sort(key=lambda r: r[0], reverse=True)
    overall = float(np.mean([r[0] for r in results]))
    if abs(overall - threshold) < 0.1:
        label, color = "Uncertain", "#fbbf24"
    elif overall >= threshold:
        label, color = "Cancer pattern detected", "#fb7185"
    else:
        label, color = "Looks normal", "#34d399"
    st.markdown(f'<div class="card" style="--c:{color};--w:{overall:.0%}"><div class="verdict">{label}</div><p>Average cancer score over {len(results)} slice(s): {overall:.2f} (threshold {threshold:.2f})</p><div class="bar"><i></i></div></div>', unsafe_allow_html=True)
    st.subheader("Most suspicious slices")
    for prob, name, base, overlay in results[:3]:
        st.write(f"{name}: {prob:.2f}")
        st.markdown(f'<div class="grid">{panel(base, "Model input")}{panel(overlay, "Grad-CAM focus")}</div>', unsafe_allow_html=True)
    if Path("model3.keras").exists():
        three = tf.keras.models.load_model("model3.keras")
        p = three.predict(cv2.resize(results[0][2][..., 0], (224, 224)).astype("float32")[None, ..., None], verbose=0)[0]
        st.info(f"Experimental 3-class view of the top slice: normal {p[0]:.0%}, malignant {p[1]:.0%}, benign {p[2]:.0%}")
    st.download_button("Download PDF report", make_pdf(results, overall, threshold), "lungscan_report.pdf", "application/pdf")
