# SPDX-FileCopyrightText: 2026 Khant
#
# SPDX-License-Identifier: MIT

"""Hybrid watermark remover: exact subtraction of a learned watermark + a fill model for the hard pixels."""
from .estimate import learn
from .clean import MultiSizeRemover, WatermarkRemover

__all__ = ['learn', 'WatermarkRemover', 'MultiSizeRemover']
__version__ = '0.1.0'
