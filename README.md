# Image Quality Enhancer
Live demo: https://image-quality-enhancer.streamlit.app/

A Streamlit demo app that enhances photos with Real-ESRGAN. Upload a
photo, get a 3.5x upscaled and enhanced version back, and download it.

## What this project is

This app is built from Summaira's Colab notebooks
(`Project_REALESRGAN_Improved.ipynb` and
`Real_ESRGAN_Inference_Demo.ipynb`). The notebooks cloned the Real-ESRGAN
repo, installed basicsr, facexlib and gfpgan, downloaded the pretrained
`RealESRGAN_x4plus` model, and ran inference with outscale 3.5 and face
enhance. This app does the same thing as a proper web app: no Colab, no
`google.colab` imports, just upload, enhance, compare, download.

## Honest credit

This app uses the **pretrained RealESRGAN_x4plus model** from Real-ESRGAN
(Wang and co-authors, arXiv 2107.10833,
github.com/xinntao/Real-ESRGAN). The model was **not trained by Summaira**.
Her work is this demo around it. Face enhancement uses the pretrained
GFPGAN model (TencentARC, github.com/TencentARC/GFPGAN).

## Files

- `app.py`: the Streamlit UI (upload, options, side-by-side view, download)
- `enhancer.py`: model loading and enhancement logic
- `requirements.txt`: pinned versions that install together
- `patch_basicsr.py`: one-line patch basicsr 1.4.2 needs (see install)
- `test_input.png`: a small sample image made for testing
- `test_enhance.py`: CPU test, runs Real-ESRGAN on the sample image
- `test_face.py`: CPU test for the face-enhance path
- `models/`: weight files, downloaded on first run, not committed
  (`RealESRGAN_x4plus.pth` 64 MB, `GFPGANv1.3.pth` 333 MB, only when
  face enhancement is used)

## How to run locally

```bash
python -m venv .venv-iqe
source .venv-iqe/bin/activate

# Install CPU torch first, then the rest. Use a TMPDIR on disk, not /tmp:
# on this machine /tmp is a 512 MB tmpfs and the basicsr build runs out
# of space there.
mkdir -p .tmp
TMPDIR=$PWD/.tmp pip install --no-build-isolation -r requirements.txt

# Apply the basicsr compatibility patch (same patch as in the notebook):
python patch_basicsr.py

# Run the app:
streamlit run app.py
```

The first enhancement downloads the RealESRGAN weights (64 MB) into
`models/`. The first face enhancement also downloads the GFPGAN weights
(about 350 MB) plus face detection models.

## Test results (CPU, this machine, 2026-12-05)

- `test_enhance.py`: 256x256 sample image, outscale 3.5, no face enhance.
  Output 896x896, correct size, visibly different from a plain bicubic
  upscale (mean abs difference 5.25). Model load 0.6 s, enhance 26.2 s.
  Test passed.
- `test_face.py`: same image with face enhancement on. See the test
  output in the run notes; the image has no real face, so this only
  checks the GFPGAN code path runs end to end.
- Streamlit page loads with HTTP 200 (see run notes).

## Limits

- CPU only, so it is slow: about 25 seconds for a 256x256 image, longer
  for larger ones. On a GPU it is seconds.
- Input is limited to 512 pixels on the longest side in the app.
- Real-ESRGAN can still fail on heavy damage, small text, or faces
  without the face step, as the Real-ESRGAN paper itself notes.
- Face enhancement is much slower on CPU and downloads extra weights
  on first use.
