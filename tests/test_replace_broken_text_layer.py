# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Replacing a broken PDF text layer with OCR (OcrOptions.replace_broken_text_layer).

The test page shows "Proxy Statement" as an image, over a text layer that either
matches it or is the output of a font decoded as accented Latin letters.
"""

from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    OcrAutoOptions,
    OcrOptions,
    PdfPipelineOptions,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

pytestmark = pytest.mark.ml_ocr

_SHOWN = "Proxy Statement"
_BROKEN_LAYER = " ".join(
    [
        "\N{LATIN SMALL LETTER A WITH ACUTE}\N{LATIN SMALL LETTER A WITH DIAERESIS}"
        "\N{LATIN SMALL LETTER C WITH CEDILLA}\N{LATIN SMALL LETTER E WITH GRAVE}"
        "\N{LATIN SMALL LETTER I WITH CIRCUMFLEX}"
    ]
    * 12
)


def _page_pdf(
    path: Path,
    text_layer: str,
    *,
    invisible: bool = False,
    hidden_text: str | None = None,
) -> Path:
    """One page: `_SHOWN` drawn as an image, under a text layer of `text_layer`.

    `invisible` draws the layer with no ink; `hidden_text` adds an invisible line.
    """
    width, height = 400, 200
    image = Image.new("RGB", (width * 3, height * 3), "white")
    font = ImageFont.load_default(size=110)
    ImageDraw.Draw(image).text((60, 230), _SHOWN, fill="black", font=font)

    image_bytes = BytesIO()
    image.save(image_bytes, format="PNG")
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=width, height=height)
        page.insert_image(page.rect, stream=image_bytes.getvalue())
        _add_text(page, text_layer, y=112, invisible=invisible)
        if hidden_text is not None:
            _add_text(page, hidden_text, y=20, invisible=True)
        pdf.save(path)
    return path


def _add_text(
    page: pymupdf.Page, text_layer: str, *, y: float, invisible: bool
) -> None:
    page.insert_text(
        (20, page.rect.height - y),
        text_layer,
        fontname="helv",
        fontsize=9,
        color=(1, 1, 1),
        render_mode=3 if invisible else 0,
    )


def _convert(
    path: Path, *, replace: bool, ocr: OcrOptions | None = None
) -> ConversionResult:
    if ocr is None:
        ocr = TesseractCliOcrOptions(lang=["eng"], replace_broken_text_layer=replace)
    options = PdfPipelineOptions(do_ocr=True, do_table_structure=False, ocr_options=ocr)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    return converter.convert(path)


def test_broken_text_layer_is_replaced_by_ocr(tmp_path: Path) -> None:
    result = _convert(_page_pdf(tmp_path / "broken.pdf", _BROKEN_LAYER), replace=True)

    assert result.confidence.pages[1].parse_score == 0.0
    markdown = result.document.export_to_markdown()
    assert _SHOWN in markdown
    assert _BROKEN_LAYER[:5] not in markdown


def test_option_off_keeps_the_text_layer_and_its_score(tmp_path: Path) -> None:
    result = _convert(_page_pdf(tmp_path / "broken.pdf", _BROKEN_LAYER), replace=False)

    assert result.confidence.pages[1].parse_score == 1.0
    assert _BROKEN_LAYER[:5] in result.document.export_to_markdown()


def test_good_text_layer_is_kept(tmp_path: Path) -> None:
    layer = "Annual Proxy Statement of the Company"
    result = _convert(_page_pdf(tmp_path / "good.pdf", layer), replace=True)

    assert result.confidence.pages[1].parse_score == 1.0
    assert layer in result.document.export_to_markdown()


def test_poor_cell_score_alone_keeps_the_text_layer(tmp_path: Path) -> None:
    """An unmapped bullet glyph grades the page poor, but its text is good."""
    layer = "GLYPH<81> Annual Report of the Company"
    result = _convert(_page_pdf(tmp_path / "bullet.pdf", layer), replace=True)

    assert result.confidence.pages[1].parse_score == 0.0
    markdown = result.document.export_to_markdown()
    assert "Annual Report of the Company" in markdown
    assert _SHOWN not in markdown


def test_auto_ocr_engine_replaces_the_broken_layer(tmp_path: Path) -> None:
    """The engine OcrAutoOptions selects gets the option too."""
    ocr = OcrAutoOptions(replace_broken_text_layer=True)
    result = _convert(
        _page_pdf(tmp_path / "broken.pdf", _BROKEN_LAYER), replace=True, ocr=ocr
    )

    assert result.confidence.pages[1].parse_score == 0.0
    assert _BROKEN_LAYER[:5] not in result.document.export_to_markdown()


def test_invisible_text_does_not_grade_the_layer(tmp_path: Path) -> None:
    """Only visible text is judged."""
    pdf = _page_pdf(tmp_path / "hidden.pdf", _BROKEN_LAYER, invisible=True)
    result = _convert(pdf, replace=True)

    assert result.confidence.pages[1].parse_score == 1.0


def test_replaced_page_keeps_its_invisible_text(tmp_path: Path) -> None:
    hidden = "Accessible summary of the statement"
    pdf = _page_pdf(tmp_path / "broken.pdf", _BROKEN_LAYER, hidden_text=hidden)
    ocr = TesseractCliOcrOptions(lang=["eng"], replace_broken_text_layer=True)
    options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=False,
        generate_parsed_pages=True,
        ocr_options=ocr,
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    result = converter.convert(pdf)

    assert result.confidence.pages[1].parse_score == 0.0
    parsed = result.pages[0].parsed_page
    assert parsed is not None
    texts = [c.text for c in parsed.textline_cells]
    assert hidden in texts
    assert not any(_BROKEN_LAYER[:5] in t for t in texts)
