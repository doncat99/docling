# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Native PDF outlines from PyMuPDF or docling-parse, without eager reader imports."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel

from docling.utils.locks import pymupdf_lock

if TYPE_CHECKING:
    import pymupdf
    from docling_parse.pdf_parser import PdfTableOfContents

_log = logging.getLogger(__name__)


class _PdfOutlineItem(BaseModel):
    """A single PDF bookmark / table-of-contents entry (internal).

    Internal data-passing structure between a PDF backend's ``get_document_outline()`` and the
    heading-hierarchy stage; not part of the public datamodel or the serialized output. The list
    is kept flat and in document order; each entry carries its own ``level`` so no tree structure
    is needed for matching.
    """

    title: str
    # 0-based depth as reported by the PDF outline; compressed to contiguous levels downstream.
    level: int
    # 1-based target page; None when the entry has no resolvable page.
    page_no: int | None = None
    # Top-left-origin vertical position of the target, when derivable from the destination view.
    y_top: float | None = None


def extract_outline_from_pymupdf(pdoc: pymupdf.Document) -> list[_PdfOutlineItem]:
    """Read native bookmarks and their top-left display destinations."""
    items = []
    with pymupdf_lock:
        for level, title, page_no, destination in pdoc.get_toc(simple=False):
            if not title.strip():
                continue
            point = destination.get("to")
            items.append(
                _PdfOutlineItem(
                    title=title.strip(),
                    level=level - 1,
                    page_no=page_no if page_no > 0 else None,
                    y_top=point.y if point is not None else None,
                )
            )
    return items


def extract_outline_from_docling_parse(
    toc: PdfTableOfContents | None,
) -> list[_PdfOutlineItem]:
    """Flatten docling-parse's native table-of-contents into ordered ``_PdfOutlineItem``\\ s.

    The native iterator supplies each node's 0-based depth. Destination coordinates are
    normalized to top-left origin to match document-item provenance. ``None`` represents a PDF
    without an embedded outline.
    """
    if toc is None:
        return []

    items: list[_PdfOutlineItem] = []
    for level, node in toc.iterate():
        title = (node.text or node.orig or "").strip()
        if title:
            destination = node.destination
            page_no = destination.page_no if destination is not None else None
            y_top: float | None = None
            if destination is not None:
                top_left_destination = destination.to_top_left_origin()
                if top_left_destination.point is not None:
                    y_top = top_left_destination.point.y
            items.append(
                _PdfOutlineItem(
                    title=title,
                    level=level,
                    page_no=page_no,
                    y_top=y_top,
                )
            )

    return items
