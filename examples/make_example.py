# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Reproducible demo on MADE-UP photos (no real people, no real watermark).

It generates synthetic scenes, stamps them with an invented lattice + "Sample preview" watermark, learns the
watermark from 40 of them, and removes it from a held-out scene. Because the clean original of a made-up photo is
known, the error can be measured exactly.

    python examples/make_example.py                       # OpenCV fill only
    python examples/make_example.py --lama path/to/lama_fp32.onnx   # also compare the optional LaMa fill
"""
import argparse
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hybrid_wm import WatermarkRemover, learn  # noqa: E402

H, W = 1280, 853


def scene(seed):
    r = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.float32)
    top = r.uniform(120, 230, 3); bottom = r.uniform(180, 250, 3)            # sky gradient (BGR)
    for c in range(3):
        img[..., c] = np.linspace(top[c], bottom[c], H)[:, None]
    for _ in range(r.integers(4, 8)):                                         # buildings with window grids
        x0, y0 = int(r.integers(-50, W - 100)), int(r.integers(150, 700))
        w, h = int(r.integers(140, 420)), int(r.integers(200, 700))
        col = r.uniform(70, 200, 3)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), [float(v) for v in col], -1)
        for gx in range(x0 + 12, x0 + w - 8, 26):
            for gy in range(y0 + 12, y0 + h - 8, 34):
                cv2.rectangle(img, (gx, gy), (gx + 12, gy + 18), [float(v) for v in col * r.uniform(0.45, 1.25)], -1)
    for _ in range(r.integers(5, 12)):                                        # soft foliage blobs
        cv2.circle(img, (int(r.integers(0, W)), int(r.integers(450, 900))), int(r.integers(40, 120)),
                   [float(v) for v in r.uniform(20, 110, 3) * np.array([0.8, 1.2, 0.7])], -1)
    y = 930                                                                   # stairs
    shade = r.uniform(150, 200)
    while y < H:
        step = int(r.integers(22, 34))
        cv2.rectangle(img, (0, y), (W, y + step), [shade * 0.92] * 3, -1)
        cv2.rectangle(img, (0, y), (W, y + 3), [min(shade * 1.1, 255)] * 3, -1)
        y += step
    img = cv2.GaussianBlur(img, (0, 0), 1.2) + r.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def watermark_alpha():
    a = np.zeros((H, W), np.float32)
    for off in range(-700, 900, 190):                                         # diamond lattice
        cv2.line(a, (0, 360 + off), (W, 360 + off + int(W * 0.66)), 0.85, 2)
        cv2.line(a, (0, 920 - off), (W, 920 - off - int(W * 0.66)), 0.85, 2)
    a[:350] = 0; a[930:] = 0
    txt8 = np.zeros((34, 220), np.uint8)
    cv2.putText(txt8, 'Sample preview', (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2, cv2.LINE_AA)
    txt = txt8.astype(np.float32) / 255 * 0.9
    rot = cv2.warpAffine(txt, cv2.getRotationMatrix2D((110, 17), 34, 1.0), (220, 140))
    for cx, cy in [(160, 470), (450, 470), (740, 470), (300, 650), (590, 650), (160, 830), (450, 830), (740, 830)]:
        x0, y0 = cx - 110, cy - 70
        x0c, y0c = max(x0, 0), max(y0, 0)
        part = rot[y0c - y0:, x0c - x0:]
        part = part[:min(H - y0c, part.shape[0]), :min(W - x0c, part.shape[1])]
        a[y0c:y0c + part.shape[0], x0c:x0c + part.shape[1]] = np.maximum(a[y0c:y0c + part.shape[0], x0c:x0c + part.shape[1]], part)
    return a


def stamp(img, alpha):
    return (img * (1 - alpha[..., None]) + 255 * alpha[..., None]).astype(np.uint8)


def label(im, text):
    im = im.copy()
    cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(im, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lama', default=None, help='path to lama_fp32.onnx to also compare the LaMa fill')
    ap.add_argument('--out', default=os.path.join(ROOT, 'docs'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    alpha = watermark_alpha()
    truth = scene(0)                                   # held-out photo, never used for learning
    marked = stamp(truth, alpha)
    with tempfile.TemporaryDirectory() as tmp:
        for s in range(1, 41):
            cv2.imwrite(os.path.join(tmp, 'p%02d.png' % s), stamp(scene(s), alpha))
        model = os.path.join(tmp, 'wm.npz')
        learn(tmp, model)
        results = {'OpenCV fill': WatermarkRemover(model, fill='opencv').clean(marked)}
        if args.lama:
            results['LaMa fill'] = WatermarkRemover(model, fill='lama', lama_model=args.lama).clean(marked)

    zone = alpha > 0.05
    def mae(x): return float(np.abs(x.astype(int) - truth.astype(int))[zone].mean())
    def psnr(x):
        mse = float(((x.astype(float) - truth.astype(float)) ** 2)[zone].mean())
        return 10 * np.log10(255.0 ** 2 / mse)
    lines = ['| image | mean abs error on watermark pixels | PSNR on watermark pixels |', '|---|---|---|',
             '| watermarked (before) | %.1f | %.1f dB |' % (mae(marked), psnr(marked))]
    for k, v in results.items():
        lines.append('| cleaned, %s | %.1f | %.1f dB |' % (k, mae(v), psnr(v)))
    table = '\n'.join(lines)
    print(table)
    open(os.path.join(args.out, 'example_metrics.md'), 'w').write(table + '\n')

    panels = [label(marked, 'watermarked')] + [label(v, 'cleaned: ' + k) for k, v in results.items()] + [label(truth, 'original (ground truth)')]
    cv2.imwrite(os.path.join(args.out, 'example_synthetic.jpg'), cv2.resize(np.hstack(panels), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    y0, y1, x0, x1 = 440, 700, 100, 520                # zoom on a text/line crossing
    zoom = [label(cv2.resize(p[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), t)
            for p, t in [(marked, 'watermarked')] + [(v, 'cleaned: ' + k) for k, v in results.items()] + [(truth, 'ground truth')]]
    cv2.imwrite(os.path.join(args.out, 'example_synthetic_zoom.jpg'), np.hstack(zoom), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('saved examples to', args.out)


if __name__ == '__main__':
    main()
