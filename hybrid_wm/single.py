# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Learn a watermark made of long straight lines from ONE photo.

Use this when you only have a single watermarked image (no folder of examples). It only works for watermarks
that are straight lines of roughly constant transparency (for example a faint diamond/grid overlay); text or logos
need the many-photo `learn` mode.

Idea: along each line the true background changes but the watermark's alpha profile across the line does not.
For every position along a line, the background under the line is read from its two flanks, and the line's
transparency is the median of (observed - background) / (255 - background) over the whole length.
"""
import cv2
import numpy as np

OFFSETS = np.arange(-6.0, 6.01, 0.5)


def _sample(img, p, v, n, o, ts):
    xs = (p[0] + ts * v[0] + o * n[0]).astype(np.float32).reshape(1, -1)
    ys = (p[1] + ts * v[1] + o * n[1]).astype(np.float32).reshape(1, -1)
    return cv2.remap(img, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]


def _find_lines(gray):
    """Projection (Radon-style) line finder: along a family of parallel lines every bright pixel shares the same
    offset d = -x*sin(a) + y*cos(a), so at the right angle the offsets pile up into sharp peaks."""
    H, W = gray.shape
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    ys, xs = np.nonzero(th > 8)
    wt = th[ys, xs].astype(np.float64)
    xs = xs.astype(np.float64); ys = ys.astype(np.float64)
    diag = int(np.hypot(H, W)) + 4

    def hist(angle_deg):
        r = np.radians(angle_deg)
        d = np.round(-xs * np.sin(r) + ys * np.cos(r)).astype(int) + diag
        return np.bincount(d, weights=wt, minlength=2 * diag + 1)

    def sharp(angle_deg):
        h = hist(angle_deg)
        return float((h ** 2).sum())

    coarse = np.arange(0, 180, 1.0)
    scores = np.array([sharp(a) for a in coarse])
    fams = []
    s2 = scores.copy()
    for _ in range(2):
        a0 = float(coarse[s2.argmax()])
        fine = np.arange(a0 - 1.0, a0 + 1.001, 0.1)
        a = float(fine[np.argmax([sharp(f) for f in fine])]) % 180
        fams.append(a)
        for k in range(-10, 11):
            s2[int(round(a0 + k)) % 180] = 0
    lines = []
    for a in fams:
        r = np.radians(a)
        v = np.array([np.cos(r), np.sin(r)]); n = np.array([-np.sin(r), np.cos(r)])
        h = hist(a)
        sm = np.convolve(h, np.ones(5) / 5.0, mode='same')
        thr = max(sm.mean() + 3 * sm.std(), sm.max() * 0.08)
        found = []
        for i in range(2, len(sm) - 2):
            if sm[i] >= thr and sm[i] == sm[i - 6:i + 7].max():
                sel = np.abs(-xs * np.sin(r) + ys * np.cos(r) - (i - diag)) < 3
                if sel.sum() < 40:
                    continue
                dd = -xs[sel] * np.sin(r) + ys[sel] * np.cos(r)
                found.append(float((dd * wt[sel]).sum() / wt[sel].sum()))
        found.sort()
        offs = list(found)
        # watermark lattices are evenly spaced. Find the period that best explains ALL detected lines (outliers such as
        # fur or edges that happen to line up get little vote), then lay a regular grid so that faint lines that sit
        # on bright areas are still included.
        if len(found) >= 3:
            strengths = np.array([sm[int(round(f)) + diag] for f in found])
            fa = np.array(found)
            cands = set()
            for i in range(len(fa)):
                for j in range(i + 1, len(fa)):
                    for m in (1, 2, 3, 4):
                        p = (fa[j] - fa[i]) / m
                        if 120 <= p <= 900:
                            cands.add(round(float(p), 1))

            def fit(p):  # how well do all line pairs sit on a grid of spacing p (outliers vote little)
                tot = 0.0
                for i in range(len(fa)):
                    for j in range(i + 1, len(fa)):
                        g = fa[j] - fa[i]
                        err = (g / p - round(g / p)) * p
                        tot += strengths[i] * strengths[j] * np.exp(-err * err / (2 * 4.0 ** 2))
                return tot
            scored = sorted(((fit(p), p) for p in cands), reverse=True)
            top = scored[0][0]
            period = max(p for sc, p in scored if sc >= 0.95 * top)      # sub-multiples fit as well: take the largest
            z = (strengths * np.exp(2j * np.pi * fa / period)).sum()
            d0 = float(np.angle(z) * period / (2 * np.pi))
            corners = [(0, 0), (W, 0), (0, H), (W, H)]
            dvals = [-x * np.sin(r) + y * np.cos(r) for x, y in corners]
            k0, k1 = int(np.floor((min(dvals) - d0) / period)) - 1, int(np.ceil((max(dvals) - d0) / period)) + 1
            offs = []
            for k in range(k0, k1 + 1):
                g = d0 + k * period
                if not (min(dvals) - 2 <= g <= max(dvals) + 2):
                    continue
                near = [f for f in found if abs(f - g) < 5]          # use the measured centre if the line was detected
                offs.append(near[0] if near else g)
            print('family %.1f deg: spacing %.1f px, %d lines (%d detected)' % (a, period, len(offs), len([o for o in offs if o in found])))
        for d_ref in sorted(offs):
            # clip the infinite line to the image rectangle to get its extent along the line
            ts = []
            for x_ in (0, W):
                if abs(v[0]) > 1e-9:
                    # point on line with x = x_
                    t = (x_ - d_ref * n[0]) / v[0]
                    y_ = d_ref * n[1] + t * v[1]
                    if -1 <= y_ <= H + 1:
                        ts.append(t)
            for y_ in (0, H):
                if abs(v[1]) > 1e-9:
                    t = (y_ - d_ref * n[1]) / v[1]
                    x_ = d_ref * n[0] + t * v[0]
                    if -1 <= x_ <= W + 1:
                        ts.append(t)
            if len(ts) < 2:
                continue
            lo, hi = min(ts), max(ts)
            if hi - lo < 40:
                continue
            lines.append((d_ref * n + 0.5 * (lo + hi) * v, v, float(lo), float(hi)))
    return lines


def learn_single(image_path, out_path):
    img = cv2.imread(image_path)
    if img is None:
        raise SystemExit('cannot read %s' % image_path)
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lines = _find_lines(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if not lines:
        raise SystemExit('no watermark lines found')
    print('found %d lines' % len(lines))

    # fine-tune every line's position with the centre of mass of its cross-section (a line several pixels wide has a
    # flat top, so its single brightest pixel is an unreliable centre)
    wide = np.arange(-14.0, 14.01, 0.5)
    refined = []
    for mu, v, t0, t1 in lines:
        n = np.array([-v[1], v[0]])
        base = mu - (mu @ v) * v
        ts = np.arange(t0, t1, 2.0)
        rows = np.stack([_sample(gray, base, v, n, o, ts) for o in wide])
        bg = 0.5 * (rows[:4].mean(0) + rows[-4:].mean(0))                   # flanks at +-12..14 px, outside the line
        ok = (255.0 - bg) > 40
        if ok.sum() < 10:
            refined.append((mu, v, t0, t1, 0.0)); continue
        med = np.array([np.median(((rows[i] - bg) / np.maximum(255.0 - bg, 1))[ok]) for i in range(len(wide))])
        med[(np.abs(wide) > 10)] = 0
        pk = int(med.argmax())
        keep = med > 0.5 * med[pk]
        lo_i = pk
        while lo_i > 0 and keep[lo_i - 1]: lo_i -= 1
        hi_i = pk
        while hi_i < len(wide) - 1 and keep[hi_i + 1]: hi_i += 1
        w_ = med[lo_i:hi_i + 1]
        centre = float((wide[lo_i:hi_i + 1] * w_).sum() / w_.sum())
        refined.append((mu + centre * n, v, t0, t1, float(med[pk])))
    print('line contrast after alignment: ' + ', '.join('%.2f' % r[4] for r in refined))
    lines = [(mu, v, t0, t1) for mu, v, t0, t1, c in refined if c > 0.08]      # drop grid lines with no watermark on them
    print('kept %d lines' % len(lines))

    # alpha profile across the line, from every line, every position
    samples = [[] for _ in OFFSETS]
    for mu, v, t0, t1 in lines:
        n = np.array([-v[1], v[0]])
        base = mu - (mu @ v) * v                       # point on the line with along-coordinate 0
        ts = np.arange(t0, t1, 2.0)
        rows = np.stack([_sample(gray, base, v, n, o, ts) for o in OFFSETS])   # (offsets, positions)
        bg = 0.5 * (rows[:3].mean(0) + rows[-3:].mean(0))                      # flanks at +-5..6 px
        room = 255.0 - bg
        ok = room > 40
        for i in range(len(OFFSETS)):
            samples[i].append(((rows[i] - bg) / np.maximum(room, 1))[ok])
    prof = np.array([np.median(np.concatenate(s)) if s and sum(len(a) for a in s) > 20 else 0 for s in samples])
    prof = np.clip(prof, 0, 0.97)
    prof[np.abs(OFFSETS) >= 5] = 0                                              # flanks carry no watermark
    print('alpha profile peak %.2f' % prof.max())

    alpha = np.zeros((H, W), np.float32)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    for mu, v, t0, t1 in lines:
        n = np.array([-v[1], v[0]])
        d = (xs - mu[0]) * n[0] + (ys - mu[1]) * n[1]
        s = (xs - mu[0]) * v[0] + (ys - mu[1]) * v[1] + (mu @ v)
        sel = (np.abs(d) <= 6) & (s >= t0 - 8) & (s <= t1 + 8)
        alpha[sel] = np.maximum(alpha[sel], np.interp(d[sel], OFFSETS, prof).astype(np.float32))
    alpha = np.where(alpha > 0.04, alpha, 0).astype(np.float32)
    mask = cv2.dilate((alpha > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    np.savez_compressed(out_path, alpha=alpha, mask=mask, shape=np.array((H, W)))
    print('saved watermark model to %s' % out_path)
    return out_path
