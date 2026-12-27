# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Fill backends: they repaint the few pixels where the watermark is too opaque for exact subtraction."""
import os

import cv2
import numpy as np

DEFAULT_LAMA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'lama_fp32.onnx')


def fill_opencv(image, hard_mask):
    """Built-in fallback (OpenCV, no extra download)."""
    return cv2.inpaint(image, hard_mask * 255, 3, cv2.INPAINT_TELEA)


class LamaFill:
    """Optional, higher-quality fill using the LaMa inpainting model exported to ONNX (512x512 input)."""

    def __init__(self, model_path=None):
        import onnxruntime as ort
        model_path = model_path or DEFAULT_LAMA
        if not os.path.exists(model_path):
            raise SystemExit('LaMa model not found at %s\nrun: python scripts/download_lama.py' % model_path)
        self.session = ort.InferenceSession(model_path)

    @staticmethod
    def _starts(length):
        s = list(range(0, max(length - 511, 1), 256))
        if s[-1] != length - 512:
            s.append(length - 512)
        return s

    def __call__(self, image, hard_mask):
        h, w = hard_mask.shape
        pad_y, pad_x = max(512 - h, 0), max(512 - w, 0)
        if pad_y or pad_x:  # model needs at least one full 512x512 tile
            image = cv2.copyMakeBorder(image, 0, pad_y, 0, pad_x, cv2.BORDER_REFLECT)
            hard_mask = cv2.copyMakeBorder(hard_mask, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT, value=0)
        cur = image.copy()
        H, W = hard_mask.shape
        for y0 in self._starts(H):
            for x0 in self._starts(W):
                mk = hard_mask[y0:y0 + 512, x0:x0 + 512]
                if mk.sum() == 0:
                    continue
                tile = cur[y0:y0 + 512, x0:x0 + 512][:, :, ::-1].astype(np.float32) / 255
                out = self.session.run(None, {'image': tile.transpose(2, 0, 1)[None],
                                              'mask': mk[None, None].astype(np.float32)})[0][0]
                if out.max() <= 1.5:
                    out = out * 255
                out = np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)[:, :, ::-1]
                cur[y0:y0 + 512, x0:x0 + 512][mk > 0] = out[mk > 0]
        return cur[:h, :w]


def make_fill(kind, lama_model=None):
    if kind == 'opencv':
        return fill_opencv
    if kind == 'lama':
        return LamaFill(lama_model)
    # auto: LaMa if the model file is present, otherwise the built-in fallback
    if os.path.exists(lama_model or DEFAULT_LAMA):
        try:
            return LamaFill(lama_model)
        except ImportError:
            print('onnxruntime not installed; using the OpenCV fallback fill')
    return fill_opencv
