# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""One-photo mode on made-up data: a faint diagonal line-grid watermark is measured from a single photo and removed.

Run:  python tests/test_single.py        (or: pytest)
"""
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'examples'))
from hybrid_wm import WatermarkRemover  # noqa: E402
from hybrid_wm.single import learn_single  # noqa: E402
from make_example import H, W, scene  # noqa: E402


def grid_alpha(period=340.0, width=5, alpha=0.5):
    """45/135 degree lines, evenly spaced, like a diamond overlay"""
    a = np.zeros((H, W), np.float32)
    s2 = np.sqrt(2.0)
    for k in range(-3, 8):
        c = k * period * s2 + 120                     # offsets along x for the '\\' family
        cv2.line(a, (int(c - H), -2), (int(c + H), H + 2), alpha, width)
        cv2.line(a, (int(c + H), -2), (int(c - H), H + 2), alpha, width)
    return a


def main():
    truth = scene(5)
    alpha = grid_alpha()
    marked = (truth * (1 - alpha[..., None]) + 255 * alpha[..., None]).astype(np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        img_path, model = os.path.join(tmp, 'marked.png'), os.path.join(tmp, 'wm.npz')
        cv2.imwrite(img_path, marked)
        learn_single(img_path, model)
        cleaned = WatermarkRemover(model, fill='opencv').clean(marked)
    zone = alpha > 0.05
    before = np.abs(marked.astype(int) - truth.astype(int))[zone].mean()
    after = np.abs(cleaned.astype(int) - truth.astype(int))[zone].mean()
    print('mean error on watermark pixels: before %.1f  after %.1f' % (before, after))
    assert after < before / 3, 'one-photo mode did not remove the grid well enough'
    print('OK')


def test_single():
    main()


if __name__ == '__main__':
    main()
