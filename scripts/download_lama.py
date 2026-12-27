# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Download the optional LaMa ONNX model (about 208 MB) into ./models.

The model is NOT part of this repository. It is published by the Carve project on Hugging Face as a port of
the original LaMa 'big-lama' weights:
    https://huggingface.co/Carve/LaMa-ONNX
Its model page tags it apache-2.0. The upstream LaMa code is Apache-2.0 too (https://github.com/advimman/lama),
but no licence text is published for the weights or for the data they were trained on (Places2), so check the
terms yourself before any use beyond personal / non-commercial.
"""
import os
import sys
import urllib.request

URL = 'https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx'
DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'lama_fp32.onnx')


def main():
    if os.path.exists(DEST):
        print('already downloaded: %s' % DEST)
        return
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    print(__doc__)
    print('downloading %s' % URL)

    def progress(blocks, size, total):
        if total > 0:
            sys.stdout.write('\r%3d%%' % min(100, blocks * size * 100 // total))
            sys.stdout.flush()

    urllib.request.urlretrieve(URL, DEST + '.part', progress)
    os.replace(DEST + '.part', DEST)
    print('\nsaved %s (%.0f MB)' % (DEST, os.path.getsize(DEST) / 1e6))


if __name__ == '__main__':
    main()
