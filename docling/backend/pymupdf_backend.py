# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""PyMuPDF PDF backend. All public geometry is in the rotated display frame."""

from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Any

import pymupdf
from docling_core.types.doc import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfPageBoundaryType,
    PdfPageGeometry,
    SegmentedPdfPage,
    TextCell,
)
from PIL import Image
from rtree import index

from docling.backend.pdf_backend import PdfDocumentBackend, PdfPageBackend
from docling.datamodel.backend_options import PdfBackendOptions
from docling.datamodel.document import InputDocument
from docling.exceptions import DocumentLoadError
from docling.utils.locks import pymupdf_lock
from docling.utils.pdf_outline import _PdfOutlineItem, extract_outline_from_pymupdf
from docling.utils.pdf_render import render_page


def _merge_overlapping_boxes(
    boxes: list[BoundingBox], tolerance: float
) -> list[BoundingBox]:
    """Merge boxes that overlap (within ``tolerance``) into their connected components.

    All boxes must share the top-left origin. An R-tree keeps this near-linear: pages of
    vector art routinely carry thousands of path objects.
    """
    if not boxes:
        return []

    def _query(bbox: BoundingBox) -> tuple[float, float, float, float]:
        return (
            bbox.l - tolerance,
            bbox.t - tolerance,
            bbox.r + tolerance,
            bbox.b + tolerance,
        )

    prop = index.Property()
    prop.dimension = 2
    tree = index.Index(properties=prop)
    for i, bbox in enumerate(boxes):
        tree.insert(i, (bbox.l, bbox.t, bbox.r, bbox.b))

    merged: list[BoundingBox] = []
    visited: set[int] = set()
    for start in range(len(boxes)):
        if start in visited:
            continue

        visited.add(start)
        stack = [start]
        left, top, right, bottom = (
            boxes[start].l,
            boxes[start].t,
            boxes[start].r,
            boxes[start].b,
        )
        while stack:
            current = boxes[stack.pop()]
            left = min(left, current.l)
            top = min(top, current.t)
            right = max(right, current.r)
            bottom = max(bottom, current.b)
            for neighbor in tree.intersection(_query(current)):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        merged.append(
            BoundingBox(
                l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
            )
        )

    return merged


class PyMuPdfPageBackend(PdfPageBackend):
    def __init__(self, document: pymupdf.Document, page_no: int):
        with pymupdf_lock:
            self._page = document.load_page(page_no)
        self._page_no = page_no
        self._traces: list[dict[str, Any]] | None = None
        self._drawings: list[dict[str, Any]] | None = None
        self._images: list[dict[str, Any]] | None = None

    def _text_traces(self) -> list[dict[str, Any]]:
        with pymupdf_lock:
            if self._traces is None:
                self._traces = self._require_page().get_texttrace()
            return self._traces

    def _path_drawings(self) -> list[dict[str, Any]]:
        with pymupdf_lock:
            if self._drawings is None:
                self._drawings = self._require_page().get_drawings()
            return self._drawings

    def _image_info(self) -> list[dict[str, Any]]:
        with pymupdf_lock:
            if self._images is None:
                self._images = self._require_page().get_image_info(xrefs=True)
            return self._images

    @property
    def page_no(self) -> int:
        return self._page_no + 1

    def _require_page(self) -> pymupdf.Page:
        if not self.is_valid():
            raise RuntimeError("Page backend was unloaded")
        return self._page

    def is_valid(self) -> bool:
        return self._page is not None and self._page.parent is not None

    def _display_box(self, rect) -> BoundingBox:
        page = self._require_page()
        transformed = pymupdf.Rect(rect) * page.rotation_matrix
        return BoundingBox(
            l=transformed.x0,
            t=transformed.y0,
            r=transformed.x1,
            b=transformed.y1,
            coord_origin=CoordOrigin.TOPLEFT,
        )

    def _cells(
        self, visible_only: bool, clip: BoundingBox | None = None
    ) -> list[TextCell]:
        cells: list[TextCell] = []
        previous_origin: pymupdf.Point | None = None
        previous_direction: pymupdf.Point | None = None
        previous_end = 0.0
        previous_height = 0.0
        with pymupdf_lock:
            page = self._require_page()
            matrix = page.rotation_matrix
            for span in self._text_traces():
                if visible_only and (span["type"] == 3 or span["opacity"] == 0):
                    continue
                direction = (
                    pymupdf.Point(span["dir"]) * matrix - pymupdf.Point(0, 0) * matrix
                )
                for code, _, origin, bounds in span["chars"]:
                    text = chr(code).replace("\u00ad", "-")
                    box = self._display_box(bounds)
                    if clip is not None and not (
                        clip.l <= (box.l + box.r) / 2 <= clip.r
                        and clip.t <= (box.t + box.b) / 2 <= clip.b
                    ):
                        continue
                    if (
                        box.r <= 0
                        or box.b <= 0
                        or box.l >= page.rect.width
                        or box.t >= page.rect.height
                    ):
                        continue
                    baseline = pymupdf.Point(origin) * matrix
                    projections = [
                        x * direction.x + y * direction.y
                        for x, y in (
                            (box.l, box.t),
                            (box.r, box.t),
                            (box.l, box.b),
                            (box.r, box.b),
                        )
                    ]
                    height = float(span["size"])
                    gap = min(projections) - previous_end
                    same_line = False
                    if previous_origin is not None and previous_direction is not None:
                        offset = baseline - previous_origin
                        same_line = (
                            abs(direction.x - previous_direction.x) < 0.01
                            and abs(direction.y - previous_direction.y) < 0.01
                            and abs(offset.x * direction.y - offset.y * direction.x)
                            < min(height, previous_height) * 0.2
                            and -height * 0.2 <= gap <= height
                        )
                    if same_line:
                        previous = cells[-1]
                        prev = previous.rect.to_bounding_box()
                        separator = (
                            " "
                            if gap > height * 0.15
                            and not previous.text.endswith(" ")
                            and text != " "
                            else ""
                        )
                        previous.text += separator + text
                        previous.orig = previous.text
                        previous.rect = BoundingRectangle.from_bounding_box(
                            BoundingBox(
                                l=min(prev.l, box.l),
                                t=min(prev.t, box.t),
                                r=max(prev.r, box.r),
                                b=max(prev.b, box.b),
                            )
                        )
                    else:
                        cells.append(
                            TextCell(
                                index=len(cells),
                                text=text,
                                orig=text,
                                from_ocr=False,
                                rect=BoundingRectangle.from_bounding_box(box),
                            )
                        )
                    previous_origin = baseline
                    previous_direction = direction
                    previous_end = max(projections)
                    previous_height = height
        return [cell for cell in cells if cell.text.strip()]

    def get_text_cells(self) -> list[TextCell]:
        return self._cells(False)

    def get_visible_text_cells(self) -> list[TextCell]:
        return self._cells(True)

    def get_text_in_rect(self, bbox: BoundingBox) -> str:
        with pymupdf_lock:
            page = self._require_page()
            box = bbox.to_top_left_origin(page.rect.height)
            return "\n".join(cell.text for cell in self._cells(False, clip=box))

    def get_segmented_page(self) -> SegmentedPdfPage:
        size = self.get_size()
        box = BoundingBox(
            l=0, b=0, r=size.width, t=size.height, coord_origin=CoordOrigin.BOTTOMLEFT
        )
        geometry = PdfPageGeometry(
            angle=0,
            rect=BoundingRectangle.from_bounding_box(box),
            boundary_type=PdfPageBoundaryType.CROP_BOX,
            art_bbox=box,
            bleed_bbox=box,
            crop_bbox=box,
            media_bbox=box,
            trim_bbox=box,
        )
        cells = list(self.get_text_cells())
        return SegmentedPdfPage(
            dimension=geometry,
            textline_cells=cells,
            word_cells=[],
            char_cells=[],
            has_lines=bool(cells),
            has_words=False,
            has_chars=False,
        )

    def get_page_image(
        self, scale: float = 1, cropbox: BoundingBox | None = None
    ) -> Image.Image:
        with pymupdf_lock:
            page = self._require_page()
            box = cropbox.to_top_left_origin(page.rect.height) if cropbox else None
            clip = pymupdf.Rect(box.l, box.t, box.r, box.b) if box else None
            return render_page(page, scale=scale, clip=clip)

    def get_size(self) -> Size:
        with pymupdf_lock:
            rect = self._require_page().rect
            return Size(width=rect.width, height=rect.height)

    def get_bitmap_rects(self, scale: float = 1) -> Iterable[BoundingBox]:
        with pymupdf_lock:
            boxes = [
                self._display_box(info["bbox"]).scaled(scale=scale)
                for info in self._image_info()
            ]
        return boxes

    def get_shape_lines(
        self, *, horizontal: bool = True, vertical: bool = True, tolerance: float = 1e-3
    ) -> list[BoundingBox]:
        boxes = []
        with pymupdf_lock:
            page = self._require_page()
            for drawing in self._path_drawings():
                if (
                    drawing["type"] not in ("s", "fs")
                    or drawing.get("stroke_opacity", 1) == 0
                ):
                    continue
                for item in drawing["items"]:
                    segments = []
                    if item[0] == "l":
                        segments = [(item[1], item[2])]
                    elif item[0] == "re":
                        rect = item[1]
                        segments = [
                            (rect.tl, rect.tr),
                            (rect.tr, rect.br),
                            (rect.br, rect.bl),
                            (rect.bl, rect.tl),
                        ]
                    for start, end in segments:
                        start, end = (
                            start * page.rotation_matrix,
                            end * page.rotation_matrix,
                        )
                        if (horizontal and abs(start.y - end.y) <= tolerance) or (
                            vertical and abs(start.x - end.x) <= tolerance
                        ):
                            boxes.append(
                                BoundingBox(
                                    l=min(start.x, end.x),
                                    r=max(start.x, end.x),
                                    t=min(start.y, end.y),
                                    b=max(start.y, end.y),
                                )
                            )
        return boxes

    def _shape_boxes(self, filled_only: bool = False) -> list[BoundingBox]:
        boxes = []
        with pymupdf_lock:
            for drawing in self._path_drawings():
                filled = (
                    drawing["type"] in ("f", "fs")
                    and (drawing.get("fill_opacity") or 0) > 0
                )
                stroked = (
                    drawing["type"] in ("s", "fs")
                    and (drawing.get("stroke_opacity") or 0) > 0
                )
                if not filled and (filled_only or not stroked):
                    continue
                rect = pymupdf.Rect(drawing["rect"])
                if stroked and not filled_only:
                    half_width = (drawing.get("width") or 0) / 2
                    rect += (-half_width, -half_width, half_width, half_width)
                boxes.append(self._display_box(rect))
        return boxes

    def get_connected_shape_bounding_boxes(
        self, *, tolerance: float = 0.0
    ) -> list[BoundingBox]:
        return _merge_overlapping_boxes(self._shape_boxes(), tolerance)

    def get_thin_shape_boxes(self, *, max_thickness: float) -> list[BoundingBox]:
        return [
            box
            for box in self._shape_boxes(True)
            if min(box.width, box.height) <= max_thickness
        ]

    def get_embedded_image(
        self, bbox: BoundingBox, *, overlap_threshold: float = 0.8
    ) -> Image.Image | None:
        probe = bbox.to_top_left_origin(self.get_size().height)
        with pymupdf_lock:
            images = [
                (self._display_box(info["bbox"]), info) for info in self._image_info()
            ]
            candidates = [
                (box, info)
                for box, info in images
                if probe.intersection_over_self(box) >= overlap_threshold
                and box.intersection_over_self(probe) >= overlap_threshold
            ]
            if len(candidates) != 1:
                return None
            box, info = candidates[0]
            if info["xref"] == 0:
                return None
            others = self._shape_boxes() + [
                c.rect.to_bounding_box() for c in self.get_visible_text_cells()
            ]
            others.extend(other for other, item in images if item is not info)
            if any(
                max(box.l, other.l) < min(box.r, other.r)
                and max(box.t, other.t) < min(box.b, other.b)
                for other in others
            ):
                return None
            page = self._require_page()
            # Render in place to preserve image masks, color transforms and rotation.
            scale = max(info["width"] / box.width, info["height"] / box.height)
            return render_page(
                page, scale=scale, clip=pymupdf.Rect(box.l, box.t, box.r, box.b)
            )

    def has_content_in(
        self,
        *,
        bbox: BoundingBox,
        chars: bool = False,
        shapes: bool = True,
        bitmaps: bool = True,
    ) -> bool:
        probe = bbox.to_top_left_origin(self.get_size().height)
        boxes = self._shape_boxes() if shapes else []
        if bitmaps:
            boxes.extend(self.get_bitmap_rects())
        if chars:
            boxes.extend(
                cell.rect.to_bounding_box() for cell in self.get_visible_text_cells()
            )
        return any(
            box.l <= probe.r
            and probe.l <= box.r
            and box.t <= probe.b
            and probe.t <= box.b
            for box in boxes
        )

    def unload(self) -> None:
        with pymupdf_lock:
            self._page = None
            self._traces = self._drawings = self._images = None


class PyMuPdfDocumentBackend(PdfDocumentBackend):
    def __init__(
        self,
        in_doc: InputDocument,
        path_or_stream: BytesIO | Path,
        options: PdfBackendOptions | None = None,
    ):
        super().__init__(in_doc, path_or_stream, options)
        self._pdoc = None
        try:
            with pymupdf_lock:
                document = (
                    pymupdf.open(stream=path_or_stream.getvalue(), filetype="pdf")
                    if isinstance(path_or_stream, BytesIO)
                    else pymupdf.open(path_or_stream)
                )
                if document.needs_pass:
                    password = (
                        self.options.password.get_secret_value()
                        if self.options.password
                        else ""
                    )
                    if not document.authenticate(password):
                        document.close()
                        raise DocumentLoadError("PDF password is missing or incorrect")
                self._pdoc = document
        except (RuntimeError, ValueError) as exc:
            raise DocumentLoadError(
                f"PyMuPDF could not load document {self.document_hash}"
            ) from exc

    def page_count(self) -> int:
        with pymupdf_lock:
            if self._pdoc is None:
                raise RuntimeError("Document backend was unloaded")
            return self._pdoc.page_count

    def load_page(self, page_no: int) -> PyMuPdfPageBackend:
        with pymupdf_lock:
            if self._pdoc is None:
                raise RuntimeError("Document backend was unloaded")
            return PyMuPdfPageBackend(self._pdoc, page_no)

    def is_valid(self) -> bool:
        return self._pdoc is not None and self.page_count() > 0

    def get_document_outline(self) -> list[_PdfOutlineItem]:
        with pymupdf_lock:
            return (
                extract_outline_from_pymupdf(self._pdoc)
                if self._pdoc is not None
                else []
            )

    def unload(self) -> None:
        with pymupdf_lock:
            if self._pdoc is None:
                return
            self._pdoc.close()
            self._pdoc = None
            super().unload()
