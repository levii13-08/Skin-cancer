import base64
import io
import logging
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

# Community Cloud starts the entrypoint in this subdirectory.
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import LOC_COLS, SEX_COLS


def clear_result():
    st.session_state.pop("result", None)


def reset():
    clear_result()
    for key in ("age", "sex", "site"):
        st.session_state[key] = None
    # A new uploader key also clears the browser's file selection.
    st.session_state.upload_id += 1


def prepare_image(upload):
    if upload.size > 10 * 1024 * 1024:
        raise ValueError
    upload.seek(0)
    with Image.open(upload, formats=["JPEG", "PNG"]) as source:
        # Pillow exposes n_frames only for formats that support multiple frames.
        if source.width * source.height > 16_000_000 or getattr(source, "n_frames", 1) != 1:
            raise ValueError
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1200, 1200))
        return image


def show_results(result):
    scores = sorted(zip(result["classes"], result["probabilities"]),
                    key=lambda pair: pair[1], reverse=True)
    ranking, overlay = st.columns(2, gap="large")
    with ranking:
        st.caption("Top prediction")
        st.subheader(f"{result['top_prediction']} · {result['top_confidence']:.1%}", anchor=False)
        if result["is_uncertain"]:
            st.warning("Uncertain prediction. The two highest scores are less than 15 percentage points apart.")
        for label, score in scores:
            st.progress(score, text=f"{label} **{score:.1%}**")
    with overlay:
        st.markdown("**Grad-CAM heatmap**")
        jpeg = base64.b64decode(result["gradcam_base64"].split(",", 1)[1])
        st.image(jpeg, width=300)
        if result["has_activation"]:
            st.caption("Warmer colors highlight regions that contributed more to the top prediction.")
        else:
            st.caption("No positive activation for this class.")


st.set_page_config(page_title="DermaLens | Skin lesion analysis", page_icon="🟣", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width:1140px; padding-top:3.5rem; padding-bottom:2rem}
.brand {display:flex; align-items:center; gap:12px; padding:8px 0 18px;
        border-bottom:1px solid #e3e2ee; font-size:23px; font-weight:700; letter-spacing:-.8px}
.brand::before {content:""; width:34px; height:34px; border-radius:50% 45% 48% 38%;
    background:repeating-radial-gradient(circle at 42% 42%,#7149de 0 4px,white 4.5px 6px,#7149de 6.5px 9px);
    transform:rotate(-25deg)}
.brand small {margin-left:auto; color:#63459a; background:#f0ebff; font-size:13px;
              font-weight:600; padding:6px 12px; border-radius:22px; letter-spacing:0}
.stMain h1 {font-size:clamp(1.6rem,3vw,2.15rem); letter-spacing:-.04em; padding:0}
.stMain h2 {font-size:1.22rem; letter-spacing:-.02em; padding:0 0 .5rem}
.stMain [data-testid="stColumn"]:has(> div > div h2), .st-key-results {
    background:light-dark(white,#1c1c28); border-radius:18px; padding:20px}
.stMain [data-testid="stFileUploaderDropzone"] {border:1.5px dashed #b6a4ef; min-height:220px;
    background:light-dark(#faf9ff,#282437); flex-direction:column; justify-content:center;
    align-items:center; gap:16px}
.stMain [data-testid="stFileUploaderDropzoneInstructions"] > div > span::before {content:"Up to "}
.stMain [data-testid="stBaseButton-primary"] {min-height:46px; font-weight:600;
    background:linear-gradient(105deg,#7953e3,#6136c9); border:0}
.stMain [data-testid="stBaseButton-primary"]:hover {filter:brightness(1.1)}
.awaiting {text-align:center; opacity:.8; padding:24px 8px}
.awaiting strong {display:block; margin-bottom:5px}
@media(max-width:640px){.brand small{font-size:11px}.brand{font-size:19px;gap:6px}}
</style>
<div class="brand">DermaLens <small>Research use only</small></div>
""")
st.session_state.setdefault("upload_id", 0)
title, controls = st.columns([5, 1], vertical_alignment="center")
title.title("Skin lesion analysis", anchor=False)
controls.button("Reset", icon=":material/restart_alt:", on_click=reset, width="stretch")

photo, details = st.columns(2, border=True)
with photo:
    st.header(":violet[:material/image:] Lesion image", anchor=False)
    upload = st.file_uploader("Upload a lesion image", type=["jpg", "jpeg", "png"],
                              max_upload_size=10, label_visibility="collapsed",
                              key=f"image_{st.session_state.upload_id}", on_change=clear_result)
    image = None
    if upload is not None:
        try:
            image = prepare_image(upload)
        except (ValueError, OSError, SyntaxError, IndexError, Image.DecompressionBombError):
            st.error("Choose a valid single-frame JPG or PNG up to 10 MB and 16 megapixels.")
        else:
            st.image(image, width=230)
    else:
        st.caption("JPG or PNG · Up to 10 MB and 16 megapixels")

with details:
    st.header(":violet[:material/person:] Patient details", anchor=False)
    age_col, sex_col = st.columns(2)
    age = age_col.number_input("Age", 0, 120, value=None, step=1, placeholder="Years",
                               key="age", on_change=clear_result)
    sex = sex_col.selectbox("Sex", [s.removeprefix("sex_") for s in SEX_COLS],
                            format_func=str.capitalize, index=None, placeholder="Select sex",
                            key="sex", on_change=clear_result)
    site = st.selectbox("Lesion location", [s.removeprefix("localization_") for s in LOC_COLS],
                        format_func=str.capitalize, index=None, placeholder="Select body site",
                        key="site", on_change=clear_result)
    analyze = st.button("Analyze lesion", type="primary", icon=":material/auto_awesome:", width="stretch")

with st.container(border=True, key="results"):
    st.header(":violet[:material/bar_chart:] Analysis results", anchor=False)
    if analyze:
        clear_result()
        if upload is None:
            st.error("Upload a lesion image first.")
        elif image is None:
            st.error("Replace the invalid image before analyzing.")
        elif age is None or sex is None or site is None:
            st.error("Enter age in years and select sex and lesion location.")
        else:
            with st.spinner("Loading the model and calculating scores and Grad-CAM…"):
                try:
                    # Python loads the shared model once, on the first analysis.
                    from inference import run_inference

                    buffer = io.BytesIO()
                    image.save(buffer, "PNG")
                    buffer.seek(0)
                    st.session_state.result = run_inference(buffer, age, sex, site)
                except Exception:
                    logging.exception("Inference failed")
                    st.error("Analysis failed. Please retry or check the server log.")
    if "result" in st.session_state:
        show_results(st.session_state.result)
    elif not analyze:
        st.html('<div class="awaiting"><strong>Awaiting analysis</strong>Upload an image and complete the patient details to see the prediction and heatmap.</div>')

st.caption("For research and education only. Use de-identified images. Consult a qualified clinician for diagnosis.")
