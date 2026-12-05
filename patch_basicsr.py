"""Apply the one-line compatibility patch that basicsr 1.4.2 needs with
modern torchvision.

basicsr 1.4.2 imports rgb_to_grayscale from
torchvision.transforms.functional_tensor, which was removed from
torchvision. The fixed import is torchvision.transforms.functional.
This is the same patch Summaira's own Colab notebook applied to the
installed basicsr package.

Run after installing requirements:
    python patch_basicsr.py
"""
import glob
import os
import site
import sys


def main():
    candidates = []
    for sp in site.getsitepackages():
        candidates += glob.glob(
            os.path.join(sp, "basicsr", "data", "degradations.py"))
    if not candidates:
        print("basicsr degradations.py not found, is basicsr installed?")
        return 1
    for path in candidates:
        with open(path, "r") as f:
            content = f.read()
        old = ("from torchvision.transforms.functional_tensor "
               "import rgb_to_grayscale")
        new = ("from torchvision.transforms.functional "
               "import rgb_to_grayscale")
        if old in content:
            content = content.replace(old, new)
            with open(path, "w") as f:
                f.write(content)
            print(f"Patched: {path}")
        elif new in content:
            print(f"Already patched: {path}")
        else:
            print(f"Import line not found in: {path}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
