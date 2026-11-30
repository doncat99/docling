# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

from io import BytesIO

import pymupdf
import pytest
from docling_core.types.doc import BoundingBox

from docling.backend.pymupdf_backend import PyMuPdfDocumentBackend
from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import InputDocument


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_render_crop_text_and_outline_share_display_frame(rotation):
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=500)
        page.insert_text((90, 120), "ESG Report", fontsize=20)
        page.draw_rect(pymupdf.Rect(85, 95, 215, 130), color=(1, 0, 0))
        page.set_cropbox(pymupdf.Rect(40, 30, 360, 460))
        page.set_rotation(rotation)
        pdf.set_toc([[1, "ESG Report", 1]])
        data = pdf.tobytes()
    document = InputDocument(
        path_or_stream=BytesIO(data),
        format=InputFormat.PDF,
        backend=PyMuPdfDocumentBackend,
        filename="sample.pdf",
    )
    backend = document._backend
    page = backend.load_page(0)
    try:
        cells = list(page.get_text_cells())
        assert "ESG Report" in " ".join(c.text for c in cells)
        box = cells[0].rect.to_bounding_box()
        assert "ESG" in page.get_text_in_rect(
            BoundingBox(l=box.l - 2, t=box.t - 2, r=box.r + 2, b=box.b + 2)
        )
        size = page.get_size()
        assert 0 <= box.l < box.r <= size.width
        assert 0 <= box.t < box.b <= size.height
        image = page.get_page_image(scale=2)
        assert image.size == (round(size.width * 2), round(size.height * 2))
        crop = BoundingBox(l=10, t=20, r=90, b=100)
        assert page.get_page_image(scale=2, cropbox=crop).size == (160, 160)
        assert backend.get_document_outline()[0].title == "ESG Report"
        assert page.get_segmented_page().has_lines
    finally:
        page.unload()
        page.unload()
        backend.unload()
        backend.unload()


def test_page_is_invalid_after_its_document_is_unloaded():
    with pymupdf.open() as pdf:
        pdf.new_page()
        data = pdf.tobytes()
    document = InputDocument(
        path_or_stream=BytesIO(data),
        format=InputFormat.PDF,
        backend=PyMuPdfDocumentBackend,
        filename="sample.pdf",
    )
    page = document._backend.load_page(0)
    document._backend.unload()
    assert not page.is_valid()
    with pytest.raises(RuntimeError, match="unloaded"):
        page.get_size()


@pytest.mark.parametrize("clip", [(5, 5, 5, 10), (900, 900, 1000, 1000)])
def test_render_rejects_empty_page_intersection(clip):
    from docling.utils.pdf_render import render_page

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        with pytest.raises(ValueError, match="intersect"):
            render_page(page, scale=1, clip=pymupdf.Rect(clip))
