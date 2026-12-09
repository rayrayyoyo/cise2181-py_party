"""Extract the three MVTec AD categories used in this project and resize them to 256x256.

Usage:
    python prepare_data.py carpet.tar.xz transistor.tar.xz screw.tar.xz --out data

The per-category archives come from the official MVTec AD download page
(https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads).
Images are resized with bilinear interpolation, ground-truth masks with nearest neighbour.
Grayscale categories (screw) are stored as 3-channel RGB so every image fits the ImageNet backbone.
"""
import argparse
import io
import os
import tarfile

from PIL import Image

SIZE = 256


def prepare(archive, out):
    n = 0
    with tarfile.open(archive, 'r:xz') as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith('.png'):
                continue
            rel = m.name.lstrip('./')
            img = Image.open(io.BytesIO(tf.extractfile(m).read()))
            if '/ground_truth/' in rel:
                img = img.convert('L').resize((SIZE, SIZE), Image.NEAREST)
            else:
                img = img.convert('RGB').resize((SIZE, SIZE), Image.BILINEAR)
            path = os.path.join(out, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            img.save(path)
            n += 1
    return n


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('archives', nargs='+')
    ap.add_argument('--out', default='data')
    args = ap.parse_args()
    for a in args.archives:
        print(a, prepare(a, args.out), 'images')
