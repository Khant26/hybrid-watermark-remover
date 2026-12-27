# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""The hybrid remover: exact subtraction where possible, a fill model only where it is not."""
import cv2
import numpy as np

from .fill import make_fill


class WatermarkRemover:
    def __init__(self, model_path, fill='auto', lama_model=None, hard_threshold=0.6):
        data = np.load(model_path)
        self.alpha = np.clip(data['alpha'], 0, 0.97)
        self.mask = data['mask']
        self.shape = tuple(int(v) for v in data['shape'])
        self.hard_threshold = hard_threshold
        self.fill = make_fill(fill, lama_model)
        known = ((self.alpha > 0.02) | (self.mask > 0)).astype(np.uint8)
        self.zone = cv2.dilate(known, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    def clean(self, image):
        if image.shape[:2] != self.shape:
            raise ValueError('image is %dx%d but this watermark model was learned for %dx%d'
                             % (image.shape[1], image.shape[0], self.shape[1], self.shape[0]))
        alpha, zone = self.alpha, self.zone

        # 1) exact subtraction:  real = (watermarked - 255*alpha) / (1 - alpha)
        a = np.where(alpha > 0.02, alpha, 0)[..., None]
        sub = np.clip(np.where(a > 0, (image.astype(np.float32) - 255 * a) / (1 - a), image), 0, 255).astype(np.uint8)

        # JPEG smears the white lines into colour dots: take colour from a 5x5 median, luma from a 3x3 median
        smooth_fill = cv2.inpaint(image, zone * 255, 3, cv2.INPAINT_TELEA)
        ycc, ycc_fill = cv2.cvtColor(sub, cv2.COLOR_BGR2YCrCb), cv2.cvtColor(smooth_fill, cv2.COLOR_BGR2YCrCb)
        out = ycc.copy()
        for c in (1, 2):
            out[..., c] = np.where(zone > 0, cv2.medianBlur(ycc[..., c], 5), ycc[..., c])
        out[..., 0] = np.where(zone > 0, cv2.medianBlur(ycc[..., 0], 3), ycc[..., 0])
        near_white = (ycc_fill[..., 0] > 222) & (zone > 0)      # subtraction is ill-conditioned on near-white scenes
        for c in range(3):
            out[..., c] = np.where(near_white, ycc_fill[..., c], out[..., c])
        base = np.where(zone[..., None] > 0, cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR), image)

        # 2) pixels where the watermark is almost solid white cannot be recovered: use the fill model
        hard = ((alpha >= self.hard_threshold) & (zone > 0)).astype(np.uint8)
        hard = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        filled = self.fill(base, hard)

        # 3) blend each filled patch into its surroundings so its colour matches the edge pixels
        return _blend(base, filled, hard)


class MultiSizeRemover:
    """Holds one WatermarkRemover per image size and picks the right one for each photo."""

    def __init__(self, path, fill='auto', lama_model=None):
        import glob
        import os
        files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, '*.npz')))
        if not files:
            raise SystemExit('no watermark model (.npz) found in %s' % path)
        self.removers = {}
        for f in files:
            r = WatermarkRemover(f, fill=fill, lama_model=lama_model)
            self.removers[r.shape] = r

    def sizes(self):
        return ['%dx%d' % (s[1], s[0]) for s in self.removers]

    def has(self, image):
        return image.shape[:2] in self.removers

    def clean(self, image):
        return self.removers[image.shape[:2]].clean(image)


def _blend(base, filled, hard):
    result = base.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hard, connectivity=8)
    H, W = hard.shape
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4:
            continue
        pad = 6
        xa, ya, xb, yb = max(x - pad, 0), max(y - pad, 0), min(x + w + pad, W), min(y + h + pad, H)
        patch = ((labels[ya:yb, xa:xb] == i) * 255).astype(np.uint8)
        if patch.shape[0] < 5 or patch.shape[1] < 5:
            continue
        patch = cv2.copyMakeBorder(patch, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
        src = cv2.copyMakeBorder(filled[ya:yb, xa:xb], 3, 3, 3, 3, cv2.BORDER_REPLICATE)
        dst = cv2.copyMakeBorder(result[ya:yb, xa:xb], 3, 3, 3, 3, cv2.BORDER_REPLICATE)
        centre = (patch.shape[1] // 2, patch.shape[0] // 2)
        try:
            blended = cv2.seamlessClone(src, dst, patch, centre, cv2.NORMAL_CLONE)[3:-3, 3:-3]
        except cv2.error:
            blended = filled[ya:yb, xa:xb]
        region = result[ya:yb, xa:xb]
        result[ya:yb, xa:xb] = np.where(patch[3:-3, 3:-3, None] > 0, blended, region)
    return result
