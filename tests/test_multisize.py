# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Two image sizes with two DIFFERENT watermarks in one folder: `learn` makes one model per size, `clean` picks the right one.

Run:  python tests/test_multisize.py        (or: pytest)
"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hybrid_wm import MultiSizeRemover, learn  # noqa: E402


def scene(h, w, seed):
    r = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = r.uniform(40, 200) * np.linspace(0, 1, w)[None, :] + r.uniform(40, 200) * np.linspace(0, 1, h)[:, None] + r.uniform(0, 50)
    for _ in range(8):
        cv2.circle(img, (int(r.integers(0, w)), int(r.integers(0, h))), int(r.integers(15, 60)), [float(v) for v in r.uniform(10, 200, 3)], -1)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 3), 0, 200).astype(np.uint8)


def wm(h, w, kind):
    a = np.zeros((h, w), np.float32)
    if kind == 'diagonals':
        for x in range(-h, w, 80):
            cv2.line(a, (x, 0), (x + h, h), 0.8, 2)
    else:                                              # horizontal bars + a box
        for y in range(40, h, 70):
            cv2.line(a, (0, y), (w, y), 0.7, 3)
        cv2.rectangle(a, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), 0.7, 3)
    return a


def main():
    specs = [((360, 480), 'diagonals'), ((480, 360), 'boxes')]
    truths = {}
    with tempfile.TemporaryDirectory() as tmp:
        for (h, w), kind in specs:
            a = wm(h, w, kind)
            for i in range(16):
                s = scene(h, w, 1000 * h + i)
                if i == 0:
                    truths[(h, w)] = (s, a, (s * (1 - a[..., None]) + 255 * a[..., None]).astype(np.uint8))
                cv2.imwrite(os.path.join(tmp, '%dx%d_%02d.png' % (w, h, i)), (s * (1 - a[..., None]) + 255 * a[..., None]).astype(np.uint8))
        models = os.path.join(tmp, 'models')
        learn(tmp, models)
        remover = MultiSizeRemover(models, fill='opencv')
        print('models for sizes:', remover.sizes())
        assert len(remover.sizes()) == 2
        for (h, w), (truth, a, marked) in truths.items():
            assert remover.has(marked)
            cleaned = remover.clean(marked)
            zone = a > 0.05
            before = np.abs(marked.astype(int) - truth.astype(int))[zone].mean()
            after = np.abs(cleaned.astype(int) - truth.astype(int))[zone].mean()
            print('%dx%d: error before %.1f after %.1f' % (w, h, before, after))
            assert after < before / 4
    print('OK')


def test_multisize():
    main()


if __name__ == '__main__':
    main()
