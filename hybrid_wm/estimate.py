# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Learn a repeating watermark from a folder of photos that all carry the same watermark.

Photo content changes from photo to photo, the watermark does not. The per-pixel median over many
photos therefore isolates the watermark, and the per-pixel transparency (alpha) can be measured.

Model:  watermarked = real * (1 - alpha) + 255 * alpha      (white watermark)
"""
import glob
import os

import cv2
import numpy as np

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def list_images(folder):
    files = [f for f in sorted(glob.glob(os.path.join(folder, '*'))) if f.lower().endswith(IMG_EXT)]
    if not files:
        raise SystemExit('no images found in %s' % folder)
    return files


def _learn_group(group, shape, out_path, mask_threshold, min_background, min_valid, max_photos):
    same_size = len(group)
    if len(group) > max_photos:
        step = len(group) / max_photos
        group = [group[int(i * step)] for i in range(max_photos)]
    print('size %dx%d: learning from %d of %d photos' % (shape[1], shape[0], len(group), same_size))

    # 1) where is the watermark? median of the thin-bright-structure map across photos
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    tophats = []
    for f in group:
        gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        tophats.append(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel))
    med = np.median(np.stack(tophats), axis=0)
    del tophats
    mask = cv2.dilate((med > mask_threshold).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        print('  no consistent watermark found for this size (are all photos watermarked the same way?)')
        return None
    print('  watermark covers %.1f%% of the frame' % (100.0 * len(ys) / mask.size))

    # 2) how see-through is it? compare each photo with a rebuilt background under the mask
    estimates = []
    for f in group:
        im = cv2.imread(f)
        bg = cv2.inpaint(im, mask * 255, 3, cv2.INPAINT_TELEA).astype(np.float32)
        room = (255.0 - bg).mean(2)[ys, xs]
        a = ((im.astype(np.float32) - bg) / np.maximum(255.0 - bg, 1)).mean(2)[ys, xs]
        estimates.append(np.where(room > min_background, a, np.nan).astype(np.float32))
    est = np.stack(estimates)
    valid = (~np.isnan(est)).sum(0)
    alpha_vals = np.nanmedian(est, axis=0)
    alpha = np.zeros(mask.shape, np.float32)
    alpha[ys, xs] = np.where(valid >= min_valid, alpha_vals, 0)
    np.savez_compressed(out_path, alpha=alpha, mask=mask, shape=np.array(shape))
    print('  saved %s' % out_path)
    return out_path


def learn(folder, out_path, mask_threshold=8, min_background=90, min_valid=8, max_photos=150, min_photos=12):
    """Measure the watermark(s) from the photos in `folder`.

    * out_path ending in .npz  -> learn ONLY the most common image size, save one model file.
    * otherwise (a folder)     -> learn EVERY image size that has at least `min_photos` photos and save one model
                                  per size as <WIDTH>x<HEIGHT>.npz. `clean` picks the right one automatically.
    A watermark layout belongs to one image size, so photos of different sizes are learned separately.
    """
    files = list_images(folder)
    sizes = {}
    for f in files:
        im = cv2.imread(f)
        if im is not None:
            sizes.setdefault(im.shape[:2], []).append(f)
    summary = ', '.join('%dx%d: %d photos' % (s[1], s[0], len(g)) for s, g in sorted(sizes.items(), key=lambda kv: -len(kv[1])))
    print('image sizes found -> %s' % summary)
    if out_path.lower().endswith('.npz'):
        shape, group = max(sizes.items(), key=lambda kv: len(kv[1]))
        if len(group) < min_photos:
            print('warning: only %d photos share the size %dx%d; 30+ gives a much cleaner estimate' % (len(group), shape[1], shape[0]))
        done = _learn_group(group, shape, out_path, mask_threshold, min_background, min_valid, max_photos)
        if done is None:
            raise SystemExit('no consistent watermark found')
        return out_path
    os.makedirs(out_path, exist_ok=True)
    learned, skipped = [], []
    for shape, group in sorted(sizes.items(), key=lambda kv: -len(kv[1])):
        if len(group) < min_photos:
            skipped.append('%dx%d (%d photos)' % (shape[1], shape[0], len(group)))
            continue
        dst = os.path.join(out_path, '%dx%d.npz' % (shape[1], shape[0]))
        if _learn_group(group, shape, dst, mask_threshold, min_background, min_valid, max_photos):
            learned.append('%dx%d' % (shape[1], shape[0]))
    print('learned sizes: %s' % (', '.join(learned) or 'none'))
    if skipped:
        print('not enough photos to learn (need %d+): %s' % (min_photos, ', '.join(skipped)))
    return out_path
