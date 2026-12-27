# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""End-to-end check on synthetic data: paint the same white-line watermark on random photos, learn it, remove it.

Run:  python tests/test_synthetic.py        (or: pytest)
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_wm import WatermarkRemover, learn  # noqa: E402

H, W = 360, 480
rng = np.random.default_rng(1)


def make_scene(seed):
    r = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.float32)
    # smooth colour gradient + a few blobs so photos differ from each other
    for c in range(3):
        gx, gy = r.uniform(40, 200), r.uniform(40, 200)
        img[..., c] = gx * np.linspace(0, 1, W)[None, :] + gy * np.linspace(0, 1, H)[:, None] + r.uniform(0, 60)
    for _ in range(8):
        cv2.circle(img, (int(r.integers(0, W)), int(r.integers(0, H))), int(r.integers(15, 60)),
                   [float(v) for v in r.uniform(10, 220, 3)], -1)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 3), 0, 200).astype(np.uint8)


def watermark_alpha():
    a = np.zeros((H, W), np.float32)
    for x in range(-H, W, 90):
        cv2.line(a, (x, 0), (x + H, H), 0.8, 2)
    for x in range(0, W + H, 90):
        cv2.line(a, (x, 0), (x - H, H), 0.8, 2)
    return a


def main():
    alpha = watermark_alpha()
    with tempfile.TemporaryDirectory() as tmp:
        scenes = [make_scene(s) for s in range(30)]
        for i, s in enumerate(scenes):
            marked = (s * (1 - alpha[..., None]) + 255 * alpha[..., None]).astype(np.uint8)
            cv2.imwrite(os.path.join(tmp, 'p%02d.png' % i), marked)
        model = os.path.join(tmp, 'wm.npz')
        learn(tmp, model)
        remover = WatermarkRemover(model, fill='opencv')
        test = cv2.imread(os.path.join(tmp, 'p00.png'))
        cleaned = remover.clean(test)
        zone = alpha > 0.05
        before = np.abs(test.astype(int) - scenes[0].astype(int))[zone].mean()
        after = np.abs(cleaned.astype(int) - scenes[0].astype(int))[zone].mean()
        print('mean error on watermark pixels: before %.1f  after %.1f' % (before, after))
        assert after < before / 4, 'watermark was not removed well enough'
    print('OK')


def test_synthetic():
    main()


if __name__ == '__main__':
    main()
