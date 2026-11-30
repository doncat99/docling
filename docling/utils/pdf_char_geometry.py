# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Read visible character baselines and drawn sizes with PyMuPDF."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from docling_core.types.doc import Size

from docling.utils.locks import pymupdf_lock

if TYPE_CHECKING:
    import pymupdf

# Characters rotated by more than this (radians) are not horizontal text.
_MAX_HORIZONTAL_ANGLE = 0.01


@dataclass(frozen=True)
class PdfChar:
    """One character, in the unrotated crop frame (bottom-left origin)."""

    text: str
    # Box from the font metrics, so its height does not depend on the glyph's shape.
    left: float
    bottom: float
    right: float
    top: float
    baseline: float
    # Font size scaled by the text matrix: many PDFs set size 1 and scale the matrix.
    size: float
    horizontal: bool


@dataclass(frozen=True)
class PdfPageChars:
    """The characters of one page, with what is needed to map them onto Docling's page."""

    chars: list[PdfChar]
    rotation: int
    display_size: Size
    origin: tuple[float, float]

    def to_display_frame(
        self, box: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        left, bottom, right, top = box
        width, height = self.display_size.width, self.display_size.height
        if self.rotation == 90:
            return bottom, height - right, top, height - left
        if self.rotation == 180:
            return width - right, height - top, width - left, height - bottom
        if self.rotation == 270:
            return width - top, left, width - bottom, right
        return box


def pymupdf_available() -> bool:
    """Tell whether the PDF rendering extra is installed."""
    return importlib.util.find_spec("pymupdf") is not None


@contextmanager
def open_pdf(
    path_or_stream: Union[Path, BytesIO], password: Optional[str] = None
) -> Iterator[pymupdf.Document]:
    import pymupdf

    with pymupdf_lock:
        pdf = (
            pymupdf.open(stream=path_or_stream.getvalue(), filetype="pdf")
            if isinstance(path_or_stream, BytesIO)
            else pymupdf.open(path_or_stream)
        )
        if pdf.needs_pass and not pdf.authenticate(password or ""):
            pdf.close()
            raise ValueError("PDF password is missing or incorrect")
    try:
        yield pdf
    finally:
        with pymupdf_lock:
            pdf.close()


def read_page_chars(pdf: pymupdf.Document, page_index: int) -> PdfPageChars:
    """Return unrotated baselines; transform only boxes used for provenance."""
    import pymupdf

    chars = []
    with pymupdf_lock:
        page = pdf[page_index]
        height = page.cropbox.height
        for span in page.get_texttrace():
            if span["type"] == 3 or span["opacity"] == 0:
                continue
            horizontal = (
                abs(span["dir"][1]) < _MAX_HORIZONTAL_ANGLE and span["dir"][0] > 0
            )
            for code, glyph, baseline, bounds in span["chars"]:
                rect = pymupdf.Rect(bounds)
                point = pymupdf.Point(baseline)
                chars.append(
                    PdfChar(
                        text=chr(code),
                        left=rect.x0,
                        right=rect.x1,
                        top=height - rect.y0,
                        bottom=height - rect.y1,
                        baseline=height - point.y,
                        size=span["size"],
                        horizontal=horizontal,
                    )
                )
        return PdfPageChars(
            chars=chars,
            rotation=page.rotation,
            display_size=Size(width=page.rect.width, height=page.rect.height),
            origin=(0, 0),
        )
