<div align="center">

<h1>Image Quality Enhancer</h1>

**Turn a small, soft photo into a sharp 3.5 times larger one.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Real-ESRGAN](https://img.shields.io/badge/Real--ESRGAN-x4plus-6d28d9) [![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-0891b2)](https://image-quality-enhancer.streamlit.app/)

[Live Demo](https://image-quality-enhancer.streamlit.app/) · [How it works](#how-it-works) · [How to run it](#how-to-run-it)

</div>

> **Try it:** upload a photo at the [live demo](https://image-quality-enhancer.streamlit.app/) and compare before and after, side by side.

### Sample input

![Sample input, test_input.png](test_input.png)

*The real sample file in this repo, `test_input.png`, 256 by 256 px. The test run turned it into an 896 by 896 px enhanced image.*

Live demo: https://image-quality-enhancer.streamlit.app/

## What it does

- Upload a photo.
- Get a 3.5x upscaled and enhanced version back.
- Compare before and after, side by side.
- Download the result.

It is a Streamlit web app built around Real-ESRGAN.

- Real-ESRGAN is a ready made model that sharpens and upscales photos.
- Streamlit is a tool that turns a Python script into a web app.

## How it works

![Architecture](architecture.svg)

- Upload a photo, a JPG or PNG, up to 512 px on the longest side, in the Streamlit app.
- The app resizes it if needed, then sends it to Real-ESRGAN, a ready made model that sharpens photos.
- The model in enhancer.py is RealESRGAN_x4plus, and it upscales the image by 3.5 times.
- Face enhancement, if you turn it on, uses the pretrained GFPGAN model as well.
- You compare the before and after side by side, then download the result as a PNG.
- In the test run, the model loaded in 0.6 s and enhanced a 256 by 256 image in 26.2 s on CPU.

## Honest credit

- This app uses the pretrained RealESRGAN_x4plus model from Real-ESRGAN (Wang and co-authors, arXiv 2107.10833, github.com/xinntao/Real-ESRGAN).
- Pretrained means the model was trained by someone else, and this app reuses it.
- The model was not trained by Summaira.
- Her work is this demo around it.
- Face enhancement uses the pretrained GFPGAN model (TencentARC, github.com/TencentARC/GFPGAN).

## How to run it

### Run it locally

```bash
python -m venv .venv-iqe
source .venv-iqe/bin/activate
```

Install CPU torch first, then the rest. Use a TMPDIR on disk, not /tmp:

```bash
mkdir -p .tmp
TMPDIR=$PWD/.tmp pip install --no-build-isolation -r requirements.txt
```

Apply the basicsr compatibility patch (same patch as in the notebook):

```bash
python patch_basicsr.py
```

Run the app:

```bash
streamlit run app.py
```

### First run

- The first enhancement downloads the RealESRGAN weights (64 MB) into `models/`.
- The first face enhancement also downloads the GFPGAN weights (about 350 MB) plus face detection models.

## Files

| File | Job |
|---|---|
| `app.py` | The Streamlit UI (upload, options, side by side view, download) |
| `enhancer.py` | Model loading and enhancement logic |
| `requirements.txt` | Pinned versions that install together |
| `patch_basicsr.py` | One line patch basicsr 1.4.2 needs (see install) |
| `test_input.png` | A small sample image made for testing |
| `test_enhance.py` | CPU test, runs Real-ESRGAN on the sample image |
| `test_face.py` | CPU test for the face enhance path |
| `models/` | Weight files, downloaded on first run, not committed |

Weight files:

- `RealESRGAN_x4plus.pth`, 64 MB.
- `GFPGANv1.3.pth`, 333 MB, only when face enhancement is used.

## Results

Tested on CPU, 2026-12-05.

| Test | Input | Output | Time | Result |
|---|---|---|---|---|
| `test_enhance.py` | 256x256 sample, outscale 3.5, no face enhance | 896x896, correct size | Model load 0.6 s, enhance 26.2 s | Passed. Output is visibly different from a plain bicubic upscale (mean abs difference 5.25) |
| `test_face.py` | Same image, face enhancement on | n/a | n/a | Code path runs end to end. The image has no real face, so this only checks the code runs |
| Streamlit page | n/a | n/a | n/a | Page loads with HTTP 200 |

## Limits

- CPU only, so it is slow: about 25 seconds for a 256x256 image, longer for larger ones.
- On a GPU it is seconds.
- Input is limited to 512 pixels on the longest side in the app.
- Real-ESRGAN can still fail on heavy damage, small text, or faces without the face step, as the Real-ESRGAN paper itself notes.
- Face enhancement is much slower on CPU and downloads extra weights on first use.

## Where it came from

- This app is built from Summaira's Colab notebooks (`Project_REALESRGAN_Improved.ipynb` and `Real_ESRGAN_Inference_Demo.ipynb`).
- The notebooks cloned the Real-ESRGAN repo, installed basicsr, facexlib and gfpgan, downloaded the pretrained `RealESRGAN_x4plus` model, and ran inference with outscale 3.5 and face enhance.
- This app does the same thing as a proper web app: no Colab, no `google.colab` imports, just upload, enhance, compare, download.
