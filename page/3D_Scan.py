import re
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from preprocess import prepare
from gradcam import gradcam

st.set_page_config(page_title="3D Scan", page_icon="🧊", layout="wide")
st.title("🧊 3D Scan Explorer")
st.caption("Educational only. Glow shows model attention, not a confirmed tumor. Slice spacing is illustrative.")

@st.cache_resource
def get_model():
    return tf.keras.models.load_model("model.keras")

def natural(f):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", f.name)]

files = st.file_uploader("Upload many slices from ONE patient", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True)
if len(files or []) < 3:
    st.info("Upload at least 3 slices.")
    st.stop()

files = sorted(files, key=natural)
if len(files) > 30:
    files = [files[i] for i in np.linspace(0, len(files) - 1, 30).astype(int)]

fig = go.Figure()
scores, names = [], []
# 0-0.5 is grey anatomy, 0.5-1 is glowing attention
colors = [[0, "#02030a"], [0.499, "#bfe9ff"], [0.5, "#7c3aed"], [0.75, "#fb2c6b"], [1, "#fff200"]]
bar = st.progress(0.0, "Building your scan...")
for i, f in enumerate(files):
    gray = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        continue
    prob, base, overlay = gradcam(get_model(), prepare(gray))
    scores.append(prob)
    names.append(f.name)
    g = cv2.resize(base[..., 0], (112, 112)).astype(float)
    heat = cv2.resize(cv2.absdiff(overlay, base).mean(axis=2), (112, 112))
    value = np.where(heat > 25, 0.5 + np.clip(heat / 150, 0, 1) * 0.5, g / 255 * 0.499)
    z = np.where(g > 10, float(i), np.nan)  # hide the empty background
    fig.add_trace(go.Surface(z=z, surfacecolor=value, cmin=0, cmax=1, colorscale=colors,
                             showscale=False, opacity=0.55, name=f.name, hoverinfo="name"))
    bar.progress((i + 1) / len(files), "Building your scan...")
bar.empty()

frames = [go.Frame(layout=dict(scene_camera_eye=dict(x=1.7 * np.cos(a), y=1.7 * np.sin(a), z=0.9)))
          for a in np.linspace(0, 2 * np.pi, 90)]
fig.frames = frames
hidden = dict(visible=False)
fig.update_layout(
    height=750, paper_bgcolor="#02030a", margin=dict(l=0, r=0, t=0, b=0),
    scene=dict(xaxis=hidden, yaxis=dict(visible=False, autorange="reversed"), zaxis=hidden,
               aspectratio=dict(x=1, y=1, z=0.9), bgcolor="#02030a"),
    updatemenus=[dict(type="buttons", x=0.05, y=0.95, buttons=[dict(
        label="▶ Spin", method="animate",
        args=[None, dict(frame=dict(duration=60, redraw=True), transition=dict(duration=0))])])])
st.plotly_chart(fig, use_container_width=True)
if scores:
    st.subheader("Cancer score across slices")
    st.line_chart(scores)
    top = int(np.argmax(scores))
    st.write(f"Highest score: {names[top]} ({scores[top]:.2f})")
