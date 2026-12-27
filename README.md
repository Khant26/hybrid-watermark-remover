<!--
SPDX-FileCopyrightText: 2026 Khant

SPDX-License-Identifier: MIT
-->

# Hybrid Watermark Remover

Removes a **repeating visible watermark** (white lines / text overlays, e.g. "preview" stamps) from photos,
for people who lost the un-watermarked originals of **their own** photos.

It learns the watermark from many photos that carry the same one, subtracts it with exact maths wherever that is
possible, and only uses a fill model for the few pixels that are almost solid white.
Free and open source. Runs locally on the CPU; your photos never leave your computer.

> **Intended use:** photos you own, or have permission to restore. Do not use it to strip protection from
> other people's work.

## Why "hybrid"

| Method alone | Problem |
|---|---|
| AI fill only (LaMa, diffusion, etc.) | Guesses every pixel. Smooths fine detail, can invent texture or alter faces |
| Subtraction only | Exact where the watermark is see-through, but leaves a grey haze where it is almost solid white |
| **Both (this repo)** | Subtraction restores the real pixels; the fill model touches only the hopeless few; the fill is blended so its colour matches its surroundings |

## Example (made-up photo, held-out scene)

![watermarked, cleaned with each fill, and ground truth](docs/example_synthetic.jpg)

| image | mean abs error on watermark pixels | PSNR on watermark pixels |
|---|---|---|
| watermarked (before) | 91.9 | 7.9 dB |
| cleaned, OpenCV fill (no model needed) | 3.1 | 35.7 dB |
| cleaned, LaMa fill (optional) | 2.8 | 36.6 dB |

**One real photo, one-photo mode** (a kitten photo with a faint diamond-grid watermark; the watermark was measured from
that single photo, nothing else):

![kitten: watermarked and cleaned](docs/example_cat.jpg)

Close-up of the same photo (fur detail is the original pixels, not repainted):

![close-up before and after](docs/example_cat_zoom.jpg)

More tests, real-world notes and known weak spots: [`docs/RESULTS.md`](docs/RESULTS.md). Reproduce with
`python examples/make_example.py`.

## How it works

A watermarked pixel is a mix of the real photo and white:

```
watermarked = real * (1 - alpha) + 255 * alpha
```

1. **Learn** (`hybrid_wm learn`): the photo content differs from photo to photo but the watermark does not, so a
   per-pixel median over many photos shows *where* the watermark is, and a per-pixel comparison with a rebuilt
   background measures its transparency `alpha`.
2. **Subtract** (`hybrid_wm clean`): solve `real = (watermarked - 255*alpha) / (1 - alpha)`. JPEG colour smearing
   is cleaned with small median filters.
3. **Fill the hard pixels**: where `alpha` is very high the real pixel is unrecoverable. A fill model repaints
   only those pixels (OpenCV built in, or optional LaMa), then they are blended into their surroundings
   (Poisson blending) so colours match.

The multi-image idea comes from Dekel et al., *On the Effectiveness of Visible Watermarks* (CVPR 2017). This is an
independent, simplified implementation.

## Install

```bash
git clone <this repo>
cd hybrid-watermark-remover
pip install -r requirements.txt
python tests/test_synthetic.py        # many-photo mode, should print OK
python tests/test_single.py           # one-photo mode, should print OK
python tests/test_multisize.py        # several image sizes at once, should print OK
```

Optional, for the best fill quality on thick letters (about 208 MB, read the licence note below first):

```bash
python scripts/download_lama.py
```

## Use

```bash
# 1. learn the watermark(s) from a folder of photos that carry them (30+ photos per size works best)
#    photos of DIFFERENT sizes can be mixed in the same folder: one model is learned per size
python -m hybrid_wm learn path/to/watermarked_photos -o models

# 2. clean one photo or a whole folder; the right model is picked from each photo's size
python -m hybrid_wm clean models path/to/photos -o cleaned
python -m hybrid_wm clean models photo.jpg -o cleaned --fill opencv   # no model download needed
```

**Only one photo?** If the watermark is a grid of straight lines of constant transparency (for example a faint
diamond overlay), the watermark can be measured from that single photo instead:

```bash
python -m hybrid_wm learn-single photo.jpg -o watermark.npz
python -m hybrid_wm clean watermark.npz photo.jpg -o cleaned
```

It finds the two line directions, the even spacing of the grid (so faint lines over bright areas are still
included), aligns every line to the centre of its cross-section, and measures the transparency along the lines.
Text, logos and irregular watermarks need the many-photo `learn` mode.

Or from Python:

```python
import cv2
from hybrid_wm import MultiSizeRemover

remover = MultiSizeRemover('models', fill='auto')            # a folder from `learn`, or one .npz file
# fill: 'lama' | 'opencv' | 'auto'
img = cv2.imread('photo.jpg')
if remover.has(img):
    cv2.imwrite('clean.jpg', remover.clean(img))
```

## Limits (please read)

* **One watermark per image size.** `learn` handles several sizes in one folder (one model each), but within one
  size every photo must carry the *same* watermark in the same place. A size with too few photos (under 12) is skipped.
* **It is not magic for "any" watermark.** It works for watermarks that repeat identically (any size, learned per
  size) and, with `learn-single`, for straight-line grids on one photo. A one-off logo or text on a single photo is
  not covered: with no second example there is nothing to subtract, only to guess.
* **Needs many examples.** About 30+ photos is workable; 200+ gives the cleanest result. With only a handful the
  faint parts in bright areas are missed.
* **White watermarks only** (the model assumes `255` as the overlay colour).
* **Thick letters over faces or fine detail** are filled by a model, so those few pixels are a best guess
  (for example an eye partly hidden by a letter can come out soft).
* **Near-white scenes** are hard: the watermark barely differs from the background there.
* The result keeps the original resolution; it cannot add detail that a low-resolution preview does not contain.

## Responsible use and legal notes

* **Use it on photos you own or have permission to restore.** Removing a watermark that someone else applied to
  protect their work may infringe their rights, and in many countries circumventing such protection is itself
  restricted. You are responsible for how you use this software; the authors are not.
* **No warranty.** The software is provided "as is" under the MIT licence (see `LICENSE`).
* **Your photos stay on your computer.** Nothing is uploaded anywhere; the only network access is the optional one-time
  model download (`scripts/download_lama.py`).
* **No legal advice.** This section describes the intent of the project; it is not legal advice. If you plan to use
  the tool in a business, check the licences in `THIRD_PARTY_NOTICES.md` and ask a lawyer.
* **Rights holders:** if you believe something in this repository infringes your rights, please open an issue.
* Licensing is machine-checkable: `pip install reuse && reuse lint` should report the project as compliant.

## Third-party work and licences

This repo is MIT-licensed (`LICENSE`). It depends on OpenCV (Apache-2.0), NumPy (BSD-3-Clause) and, optionally,
onnxruntime (MIT) and the LaMa inpainting model (code Apache-2.0, ONNX port by Carve). Full details, credits and
a note about the LaMa weights are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

**LaMa note:** the LaMa model is optional and is **not** included. Its repository states Apache-2.0 for the code but
no separate terms for the pretrained weights or the Places2 data they were trained on. For personal,
non-commercial use this is unlikely to matter; check the terms yourself for anything else, or use `--fill opencv`.

## Credits

* Dekel, Rubinstein, Liu, Freeman: *On the Effectiveness of Visible Watermarks*, CVPR 2017 (the multi-image idea).
* Suvorov et al.: *Resolution-robust Large Mask Inpainting with Fourier Convolutions* (LaMa), WACV 2022.
* Carve: ONNX port of LaMa. OpenCV, NumPy and onnxruntime contributors.
