"""Image Quality Enhancer: Streamlit UI for the Real-ESRGAN demo.

The enhancement logic lives in enhancer.py. This file is only the UI:
upload, options, side-by-side display, download.
"""
import os

import cv2
import streamlit as st
from PIL import Image

from enhancer import (
    DEFAULT_OUTSCALE,
    MAX_SIDE,
    bgr_to_png_bytes,
    enhance_faces,
    enhance_image,
    pil_to_bgr,
)

HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Image Quality Enhancer", layout="wide")
st.title("Image Quality Enhancer")
st.write(
    "Upload a photo and get an upscaled, enhanced version back, "
    "powered by Real-ESRGAN."
)

st.info(
    "About this project: this app uses the pretrained RealESRGAN_x4plus "
    "model from Real-ESRGAN (xinntao and co-authors, arXiv 2107.10833). "
    "The model itself was not trained by Summaira; her project is this "
    "demo app around it. Face enhancement, when switched on, uses the "
    "pretrained GFPGAN model (TencentARC)."
)

uploaded = st.file_uploader(
    "Upload an image (JPG or PNG)", type=["jpg", "jpeg", "png"]
)
use_sample = st.button("Use the sample image instead")

# Persist the chosen image in session state: Streamlit reruns the
# whole script on every button click, and a plain button is only True
# in the rerun it was clicked in. Without this, clicking "Enhance
# image" after "Use the sample image instead" loses the sample image
# and the app silently resets to its initial state.
if "pil_img" not in st.session_state:
    st.session_state.pil_img = None
    st.session_state.file_name = "enhanced.png"
if uploaded is not None:
    st.session_state.pil_img = Image.open(uploaded)
    st.session_state.file_name = (
        os.path.splitext(uploaded.name)[0] + "_enhanced.png"
    )
elif use_sample:
    sample_path = os.path.join(HERE, "test_input.png")
    st.session_state.pil_img = Image.open(sample_path)
    st.session_state.file_name = "sample_enhanced.png"

pil_img = st.session_state.pil_img
file_name = st.session_state.file_name

outscale = st.slider(
    "Output scale", min_value=1.0, max_value=4.0, value=DEFAULT_OUTSCALE,
    step=0.5,
    help="3.5 is the value used in the original notebook. 4.0 is the "
    "model's native scale.",
)
face_enhance = st.checkbox(
    "Enhance faces too (GFPGAN)",
    value=False,
    help="Runs the pretrained GFPGAN face model after Real-ESRGAN. "
    "Needs a GPU, or a machine with much more than 6 GB of RAM: on the "
    "CPU box used for testing it ran out of memory on an 896x896 image. "
    "If it fails, the app still shows the Real-ESRGAN result. "
    "On first use it downloads about 350 MB of GFPGAN weights plus face "
    "detection models.",
)

if pil_img is not None:
    w, h = pil_img.size
    st.write(f"Input: {w} x {h} pixels")
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        new_size = (int(round(w * scale)), int(round(h * scale)))
        st.warning(
            f"Input is larger than {MAX_SIDE} pixels on its longest side, "
            f"so it was resized to {new_size[0]} x {new_size[1]} for this "
            "CPU demo. The output is still sharper than the resized input."
        )
        pil_img = pil_img.resize(new_size, Image.LANCZOS)

    if st.button("Enhance image"):
        img_bgr = pil_to_bgr(pil_img)
        with st.spinner("Enhancing on CPU, this takes about 25 seconds for a 256 pixel image..."):
            try:
                output_bgr, seconds = enhance_image(img_bgr, outscale)
            except Exception as exc:  # noqa: BLE001 - show the real error
                st.error(f"Enhancement failed: {exc}")
                st.stop()
        st.success(f"Done in {seconds:.1f} seconds.")
        if face_enhance:
            with st.spinner("Enhancing faces with GFPGAN..."):
                try:
                    output_bgr = enhance_faces(output_bgr, outscale)
                    st.success("Face enhancement done.")
                except Exception as exc:  # noqa: BLE001 - keep the good result
                    st.warning(
                        "Face enhancement failed on this machine "
                        f"({exc}), so the Real-ESRGAN result below is "
                        "shown instead. Face enhancement needs a GPU or "
                        "much more RAM."
                    )
        out_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
        oh, ow = output_bgr.shape[:2]
        st.write(f"Output: {ow} x {oh} pixels ({outscale}x)")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Input")
            st.image(pil_img, use_container_width=True)
        with col2:
            st.subheader("Enhanced")
            st.image(out_rgb, use_container_width=True)
        st.download_button(
            "Download enhanced image (PNG)",
            data=bgr_to_png_bytes(output_bgr),
            file_name=file_name,
            mime="image/png",
        )

st.markdown("---")
st.subheader("How it works")
st.write(
    "- Your image is read in and, if needed, resized so its longest side "
    f"is {MAX_SIDE} pixels.\n"
    "- The pretrained RealESRGAN_x4plus model upscales it and removes "
    "blur and compression artefacts.\n"
    "- If face enhancement is on, the pretrained GFPGAN model restores "
    "faces in the upscaled image and pastes them back.\n"
    "- You can download the result as a PNG."
)
st.subheader("Limits")
st.write(
    "- CPU only here, so enhancement is slow: about 25 seconds for a "
    "256x256 image, longer for larger ones.\n"
    "- Input is limited to 512 pixels on the longest side.\n"
    "- Real-ESRGAN can still fail on heavy damage, small text, or faces "
    "without the face step, as the Real-ESRGAN paper itself notes.\n"
    "- This is a demo, not a photo restoration service. Results are "
    "for showing the model, not for professional use."
)
st.write(
    "Model credit: Real-ESRGAN, Wang and co-authors, "
    "arXiv 2107.10833, github.com/xinntao/Real-ESRGAN. "
    "GFPGAN, Wang and co-authors, github.com/TencentARC/GFPGAN."
)
