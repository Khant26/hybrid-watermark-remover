# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Command line:

    python -m hybrid_wm learn <folder-of-watermarked-photos> -o models/      (one model per image size)
    python -m hybrid_wm learn <folder-of-watermarked-photos> -o watermark.npz (most common size only)
    python -m hybrid_wm learn-single <one-photo-with-a-line-grid-watermark> -o watermark.npz
    python -m hybrid_wm clean watermark.npz <photo-or-folder> -o <output-folder> [--fill opencv|lama|auto]
"""
import argparse
import os

import cv2

from .estimate import IMG_EXT, learn


def _inputs(path):
    if os.path.isdir(path):
        return [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.lower().endswith(IMG_EXT)]
    return [path]


def main():
    ap = argparse.ArgumentParser(prog='hybrid_wm', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('learn', help='measure the watermark from many photos that carry it')
    p.add_argument('folder')
    p.add_argument('-o', '--out', default='models', help='a folder (one model per size) or a .npz file (most common size only)')
    p.add_argument('--max-photos', type=int, default=150)

    p = sub.add_parser('learn-single', help='measure a straight-line grid watermark from ONE photo')
    p.add_argument('image')
    p.add_argument('-o', '--out', default='watermark.npz')

    p = sub.add_parser('clean', help='remove the learned watermark from photos')
    p.add_argument('model', help='a watermark .npz file, or the folder written by `learn`')
    p.add_argument('input', help='a photo or a folder of photos')
    p.add_argument('-o', '--out', default='cleaned')
    p.add_argument('--fill', choices=['auto', 'opencv', 'lama'], default='auto')
    p.add_argument('--lama-model', default=None)
    p.add_argument('--quality', type=int, default=97, help='JPEG quality of the output')

    args = ap.parse_args()
    if args.cmd == 'learn':
        learn(args.folder, args.out, max_photos=args.max_photos)
        return

    if args.cmd == 'learn-single':
        from .single import learn_single
        learn_single(args.image, args.out)
        return

    from .clean import MultiSizeRemover
    remover = MultiSizeRemover(args.model, fill=args.fill, lama_model=args.lama_model)
    print('watermark models for sizes: %s' % ', '.join(remover.sizes()))
    os.makedirs(args.out, exist_ok=True)
    files = _inputs(args.input)
    for i, f in enumerate(files, 1):
        img = cv2.imread(f)
        if img is None or not remover.has(img):
            print('[%d/%d] skipped (unreadable, or no model for its size): %s' % (i, len(files), f))
            continue
        dst = os.path.join(args.out, os.path.splitext(os.path.basename(f))[0] + '_clean.jpg')
        cv2.imwrite(dst, remover.clean(img), [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        print('[%d/%d] %s' % (i, len(files), dst))


if __name__ == '__main__':
    main()
