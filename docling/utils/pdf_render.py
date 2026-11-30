# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Owned PDF rasterization shared by PDF, Office and LaTeX conversion."""

from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from docling.utils.locks import pymupdf_lock

if TYPE_CHECKING:
    import pymupdf


def render_page(
    page: "pymupdf.Page", *, scale: float, clip: "pymupdf.Rect | None" = None
) -> Image.Image:
    import pymupdf

    if not isfinite(scale) or scale <= 0:
        raise ValueError("PDF rendering scale must be positive")
    with pymupdf_lock:
        rect = (clip & page.rect) if clip is not None else page.rect
        size = (round(rect.width * scale), round(rect.height * scale))
        if rect.is_empty or min(size) <= 0:
            raise ValueError("PDF rendering clip must intersect the page at this scale")
        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            clip=clip,
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        # Integer pixel envelopes can add a pixel for fractional clip origins.
        return image if image.size == size else image.resize(size)


def render_pdf_page(path: Path, *, scale: float) -> Image.Image:
    import pymupdf

    with pymupdf_lock, pymupdf.open(path) as document:
        return render_page(document[0], scale=scale)
