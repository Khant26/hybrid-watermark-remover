<!--
SPDX-FileCopyrightText: 2026 Khant

SPDX-License-Identifier: MIT
-->

# Tested results

All numbers and images below can be regenerated with the commands shown. Environment: Windows 11, Python 3.13,
OpenCV 5.1, NumPy 2.5, onnxruntime 1.32, CPU only (12 threads).

## 1. Unit self-test (`tests/test_synthetic.py`)

30 made-up 480x360 photos with an invented white-line watermark; the watermark is learned and removed from one of them.

| | mean absolute error on the watermark pixels |
|---|---|
| before | 94.6 |
| after | **2.2** |

```
python tests/test_synthetic.py
```

## 2. Example on made-up photos (`examples/make_example.py`)

Synthetic 853x1280 scenes (buildings, foliage, stairs, sensor-like noise) stamped with an invented lattice and
"Sample preview" text. The watermark is learned from 40 scenes and removed from a **held-out** 41st scene. Because the
clean original is known, the error is exact. No real people or real client photos are used.

| image | mean abs error on watermark pixels | PSNR on watermark pixels |
|---|---|---|
| watermarked (before) | 91.9 | 7.9 dB |
| cleaned, OpenCV fill (no model needed) | 3.1 | 35.7 dB |
| cleaned, LaMa fill (optional) | 2.8 | 36.6 dB |

![made-up photo: watermarked, cleaned with each fill, and ground truth](example_synthetic.jpg)

Zoom on a line/text crossing:

![zoom on the watermark crossing](example_synthetic_zoom.jpg)

```
python examples/make_example.py                                  # OpenCV fill
python examples/make_example.py --lama models/lama_fp32.onnx     # also LaMa
```

## 3. Real-world run (private photos, images not published)

The method was also run on a private set of real watermarked event photos (the watermark's owner is the author of this repo):

* 238 photos of the same size were cleaned with **0 failures**, about 19 s per photo with the LaMa fill on a laptop CPU.
* The lines and "preview" text are gone and faces, fabric and jewellery keep their original pixels.
* Against AI-fill-only approaches tried on the same photos, this hybrid kept faces and fine detail; the AI-fill-only
  results smoothed fine detail and in some cases altered faces. A commercial web remover looked cleaner at normal
  viewing size, but it re-draws the whole image (faces and details can change), whereas this tool only touches
  watermark pixels.
* Photos of a second size/layout could not be learned reliably from the few examples available (37) and were left out.

Real photos are not shown here because they contain identifiable people.

## 4. One real photo, one-photo mode (`learn-single`)

A kitten photo (960x1280) with a faint 45°/135° diamond-grid watermark, about 5 px wide lines at roughly 0.55
transparency and 340 px spacing. The watermark was measured from that single photo (`learn-single`: 2 line
directions found, 8 lines aligned, line contrast 0.56-0.58 on every line) and removed with the LaMa fill.
There is no ground-truth original, so this is judged by eye:

![kitten before and after](example_cat.jpg)
![close-up](example_cat_zoom.jpg)

* The lines are gone, and the fur, whiskers and the plush toy keep their original pixels.
* A few very faint diagonal traces remain on the white plush at the top right (the watermark barely differs from a
  near-white background there).
* A first version that aligned each line by its single brightest pixel left a dark trace next to one line; aligning by
  the centre of mass of the line's cross-section fixed it.

## Known weak spots

* Where a thick letter crosses fine detail (an eye, a dark gown, a metal ceiling) the few unrecoverable pixels are a
  fill model's best guess and can look slightly soft.
* Near-white scenes are hard: the watermark barely differs from the background.
* The synthetic scenes are simpler than real photos, so the numbers in section 2 are an upper bound, not a promise.
* A watermark needs enough example photos of the same size and layout to be learned (30+ workable, 200+ best).
