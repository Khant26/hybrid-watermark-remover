<!--
SPDX-FileCopyrightText: 2026 Khant

SPDX-License-Identifier: MIT
-->

# Third-party notices

This repository's own code is MIT-licensed (see `LICENSE`). It uses the following third-party work.
Nothing below is copied into this repository; dependencies are installed from PyPI and the optional model is
downloaded by the user.

| Component | Used for | Licence | Source |
|---|---|---|---|
| OpenCV (`opencv-python-headless`) | image processing, built-in fallback fill | Apache-2.0 | https://opencv.org |
| NumPy | array maths | BSD-3-Clause | https://numpy.org |
| onnxruntime | runs the optional LaMa model | MIT | https://github.com/microsoft/onnxruntime |
| LaMa (code) | the optional fill model's origin | Apache-2.0, Copyright 2021 Samsung Research | https://github.com/advimman/lama |
| LaMa-ONNX (weights, ONNX port by Carve) | optional, downloaded by `scripts/download_lama.py` | tagged `apache-2.0` on its model page | https://huggingface.co/Carve/LaMa-ONNX |

## Notes on dependencies
* `opencv-python-headless` wheels bundle further libraries (for example FFmpeg, libpng, libjpeg, libwebp, zlib) under their
  own licences, listed in the wheel's `LICENSE-3RD-PARTY.txt`. This repository does not redistribute those wheels; pip
  installs them for you. If you redistribute a bundled application, follow those licences.
* NumPy is distributed under BSD-3-Clause (and other permissive licences for bundled parts); onnxruntime under MIT.

## Notes on the optional LaMa model
* The model file is **not** distributed with this repository.
* The LaMa repository publishes an Apache-2.0 licence for its code but no separate licence text for the
  pretrained weights or for the training data (Places2). Sources disagree on the Places2 dataset terms
  (one record lists CC BY-NC-SA). If you plan anything beyond personal, non-commercial use, check these terms yourself.
* This tool works without LaMa (`--fill opencv`), with no such question.

## Ideas and papers
* The multi-image idea (estimate a repeating watermark from many images that carry it) was published in:
  Tali Dekel, Michael Rubinstein, Ce Liu, William T. Freeman, *On the Effectiveness of Visible Watermarks*, CVPR 2017.
  This repository is an independent, from-scratch implementation of a simplified version. It contains no code from the paper's authors.
* LaMa: Roman Suvorov et al., *Resolution-robust Large Mask Inpainting with Fourier Convolutions*, WACV 2022 (arXiv:2109.07161).
