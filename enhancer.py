"""Image Quality Enhancer: a Streamlit demo app for Real-ESRGAN.

Upload a photo and get a 3.5x upscaled, enhanced version back.

This app uses the pretrained RealESRGAN_x4plus model from Real-ESRGAN
(xinntao and co-authors, arXiv 2107.10833). The model was not trained by
Summaira; her project is this demo around it, based on her Colab notebooks
that ran the same pretrained model with outscale 3.5 and face enhance.
Face enhancement is optional and uses the pretrained GFPGAN model
(TencentARC, GFPGANv1.3) on top of the Real-ESRGAN output.

Runs on CPU. A 256x256 image takes about 25 seconds on this machine.
Keep uploads small: the longest side is limited to 512 pixels.
"""
import os
import time
import urllib.request

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

torch.set_num_threads(min(4, os.cpu_count() or 2))

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
ESRGAN_MODEL_PATH = os.path.join(MODEL_DIR, "RealESRGAN_x4plus.pth")
ESRGAN_MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
    "RealESRGAN_x4plus.pth"
)
GFPGAN_MODEL_PATH = os.path.join(MODEL_DIR, "GFPGANv1.3.pth")
GFPGAN_MODEL_URL = (
    "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/"
    "GFPGANv1.3.pth"
)

MAX_SIDE = 512
DEFAULT_OUTSCALE = 3.5


def ensure_model(path, url, label):
    """Download a pretrained weight file on first use, if it is missing."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with st.spinner(f"Downloading {label} (first use only)..."):
        urllib.request.urlretrieve(url, path)
    return path


@st.cache_resource
def get_upsampler():
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer

    ensure_model(ESRGAN_MODEL_PATH, ESRGAN_MODEL_URL, "RealESRGAN_x4plus weights")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                    num_grow_ch=32, scale=4)
    return RealESRGANer(
        scale=4,
        model_path=ESRGAN_MODEL_PATH,
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=False,
        device="cpu",
    )


def enhance_image(img_bgr, outscale, face_enhance):
    """Run Real-ESRGAN on a BGR numpy image. Returns (output_bgr, seconds)."""
    upsampler = get_upsampler()
    h, w = img_bgr.shape[:2]
    # Tile large inputs so CPU memory stays bounded.
    upsampler.tile = 400 if max(h, w) > 256 else 0
    t0 = time.time()
    output, _ = upsampler.enhance(img_bgr, outscale=outscale)
    if face_enhance:
        from gfpgan import GFPGANer

        ensure_model(GFPGAN_MODEL_PATH, GFPGAN_MODEL_URL, "GFPGANv1.3 weights")
        face_enhancer = GFPGANer(
            model_path=GFPGAN_MODEL_PATH,
            upscale=outscale,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=upsampler,
            device="cpu",
        )
        _, _, output = face_enhancer.enhance(
            output, has_aligned=False, only_center_face=False, paste_back=True
        )
    return output, time.time() - t0


def pil_to_bgr(pil_img):
    img = pil_img.convert("RGB")
    arr = np.array(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_png_bytes(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Could not encode the enhanced image as PNG.")
    return buf.tobytes()


