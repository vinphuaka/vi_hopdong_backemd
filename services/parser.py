"""Trình phân tích tài liệu thông minh & Dịch vụ OCR Singleton (FR-01 / TC-06).

Hỗ trợ:
  - .docx (python-docx): trích xuất đoạn văn VÀ giữ nguyên bảng giá có cấu trúc theo đúng thứ tự đọc.
  - .pdf (PyMuPDF / fitz): trích xuất văn bản nhúng; tự động chuyển sang OCR khi số ký tự trung bình
    mỗi trang < 100 (PDF dạng scan).
  - .jpg / .jpeg / .png (Pillow + OCR): đọc ảnh và chạy OCR tiếng Việt.

Bảo mật:
  - Giới hạn dung lượng tệp tối đa (mặc định 15 MB) và kiểm tra magic bytes thay vì chỉ tin phần mở rộng.
"""
from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image

logger = logging.getLogger("contractguard.parser")

ALLOWED_EXTENSIONS = {".docx", ".pdf", ".jpg", ".jpeg", ".png"}
SCANNED_PDF_CHARS_PER_PAGE_THRESHOLD = 100


@dataclass
class ParsedDocument:
    text: str
    tables: List[List[List[str]]] = field(default_factory=list)
    ocr_used: bool = False
    ocr_engine: Optional[str] = None
    page_count: int = 1


class _OcrSingleton:
    """Singleton khởi tạo lười an toàn luồng cho PaddleOCR (chính, HF Spaces) với dự phòng EasyOCR (môi trường phát triển nội bộ)."""

    _lock = threading.Lock()
    _initialized = False
    _engine_name: Optional[str] = None
    _engine_obj = None

    @classmethod
    def check_available_engine(cls) -> Tuple[bool, Optional[str]]:
        """Báo cáo trạng thái sẵn sàng của công cụ OCR mà không ép tải mô hình nặng khi khởi động."""
        if cls._initialized:
            return cls._engine_obj is not None, cls._engine_name
        try:
            import paddleocr  # noqa: F401

            return True, "paddleocr"
        except Exception:
            pass
        try:
            import rapidocr_onnxruntime  # noqa: F401

            return True, "rapidocr-paddle"
        except Exception:
            pass
        try:
            import easyocr  # noqa: F401

            return True, "easyocr"
        except Exception:
            pass
        return False, None

    @classmethod
    def get_engine(cls):
        if cls._initialized:
            return cls._engine_name, cls._engine_obj
        with cls._lock:
            if cls._initialized:
                return cls._engine_name, cls._engine_obj
            # 1. Chính: PaddleOCR (lang='vi', CPU — Docker / HF Spaces)
            try:
                from paddleocr import PaddleOCR

                cls._engine_obj = PaddleOCR(use_angle_cls=True, lang="vi", show_log=False)
                cls._engine_name = "paddleocr"
                cls._initialized = True
                logger.info("Initialized Singleton PaddleOCR (lang='vi').")
                return cls._engine_name, cls._engine_obj
            except Exception as exc:
                logger.info("PaddleOCR not active (%s); checking RapidOCR (Paddle ONNX).", exc)

            # 2. Tầng 2: RapidOCR (runtime ONNX của PaddleOCR — dự phòng nhẹ trên CPU)
            try:
                from rapidocr_onnxruntime import RapidOCR

                cls._engine_obj = RapidOCR()
                cls._engine_name = "rapidocr-paddle"
                cls._initialized = True
                logger.info("Initialized Singleton RapidOCR (PaddleOCR ONNX).")
                return cls._engine_name, cls._engine_obj
            except Exception as exc:
                logger.info("RapidOCR not active (%s); checking EasyOCR.", exc)

            # 3. Tầng 3: EasyOCR (lang=['vi', 'en'], CPU)
            try:
                import easyocr

                cls._engine_obj = easyocr.Reader(["vi", "en"], gpu=False, verbose=False)
                cls._engine_name = "easyocr"
                cls._initialized = True
                logger.info("Initialized Singleton EasyOCR (vi/en).")
                return cls._engine_name, cls._engine_obj
            except Exception as exc:
                logger.warning("No OCR engine available (%s).", exc)
                cls._engine_name = None
                cls._engine_obj = None
                cls._initialized = True
                return None, None

    @classmethod
    def run_ocr_on_image_bytes(cls, image_bytes: bytes) -> Tuple[str, Optional[str]]:
        engine_name, engine = cls.get_engine()
        if engine is None:
            return "", None

        import numpy as np

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        arr = np.array(img)

        if engine_name == "paddleocr":
            result = engine.ocr(arr, cls=True)
            lines: List[str] = []
            if result:
                for page in result:
                    if not page:
                        continue
                    for item in page:
                        if item and len(item) >= 2 and isinstance(item[1], (list, tuple)):
                            text_seg = str(item[1][0]).strip()
                            if text_seg:
                                lines.append(text_seg)
            return "\n".join(lines), "paddleocr"

        if engine_name == "rapidocr-paddle":
            result, _elapse = engine(arr)
            lines = []
            if result:
                for item in result:
                    if item and len(item) >= 2:
                        text_seg = str(item[1]).strip()
                        if text_seg:
                            lines.append(text_seg)
            return "\n".join(lines), "rapidocr-paddle"

        if engine_name == "easyocr":
            results = engine.readtext(arr, detail=0, paragraph=True)
            lines = [str(seg).strip() for seg in results if str(seg).strip()]
            return "\n".join(lines), "easyocr"

        return "", None


class DocumentParser:
    """Trích xuất văn bản tiếng Việt có cấu trúc và bảng giá từ tệp DOCX, PDF và hình ảnh."""

    def __init__(self, ocr_enabled: bool = True, max_upload_bytes: int = 15 * 1024 * 1024) -> None:
        self.ocr_enabled = ocr_enabled
        self.max_upload_bytes = max_upload_bytes

    @staticmethod
    def ocr_status() -> Tuple[bool, Optional[str]]:
        return _OcrSingleton.check_available_engine()

    def validate_upload(self, filename: str, content: bytes) -> str:
        """Kiểm tra dung lượng, phần mở rộng và magic bytes. Trả về phần mở rộng viết thường đã chuẩn hóa."""
        if not content:
            raise ValueError("Tệp tải lên bị trống (0 byte).")
        if len(content) > self.max_upload_bytes:
            max_mb = self.max_upload_bytes // (1024 * 1024)
            raise ValueError(f"Kích thước tệp vượt quá giới hạn tối đa {max_mb}MB.")

        ext = Path(filename or "").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Định dạng '{ext or 'không xác định'}' không được hỗ trợ. "
                "Vui lòng tải lên .docx, .pdf, .jpg hoặc .png."
            )

        # Xác thực magic bytes (không bao giờ chỉ tin vào phần mở rộng tệp)
        if ext == ".pdf" and not content.startswith(b"%PDF"):
            raise ValueError("Nội dung tệp không phải PDF hợp lệ (sai chữ ký tệp).")
        if ext == ".docx" and not content.startswith(b"PK\x03\x04"):
            raise ValueError("Nội dung tệp không phải DOCX hợp lệ (sai chữ ký ZIP/OOXML).")
        if ext == ".png" and not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Nội dung tệp không phải ảnh PNG hợp lệ.")
        if ext in (".jpg", ".jpeg") and not content.startswith(b"\xff\xd8\xff"):
            raise ValueError("Nội dung tệp không phải ảnh JPEG hợp lệ.")

        return ext

    def parse(self, filename: str, content: bytes) -> ParsedDocument:
        ext = self.validate_upload(filename, content)
        if ext == ".docx":
            return self._parse_docx(content)
        if ext == ".pdf":
            return self._parse_pdf(content)
        return self._parse_image(content)

    def _parse_docx(self, content: bytes) -> ParsedDocument:
        doc = DocxDocument(io.BytesIO(content))
        parts: List[str] = []
        tables: List[List[List[str]]] = []

        # Duyệt các phần tử thân tài liệu theo đúng thứ tự gốc để bảng nằm ngay dưới điều khoản tương ứng
        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if text:
                    parts.append(text)
            elif isinstance(child, CT_Tbl):
                tbl = Table(child, doc)
                rows_matrix: List[List[str]] = []
                for row in tbl.rows:
                    cells = [" ".join(cell.text.split()).strip() for cell in row.cells]
                    rows_matrix.append(cells)
                if rows_matrix:
                    tables.append(rows_matrix)
                    # Biểu diễn bảng dạng dấu gạch đứng gọn nhẹ trong raw_text để ContractViewer & RuleEngine có thể trích dẫn
                    for r in rows_matrix:
                        line = " | ".join(c for c in r if c)
                        if line:
                            parts.append(line)

        full_text = "\n".join(parts).strip()
        return ParsedDocument(text=full_text, tables=tables, ocr_used=False, ocr_engine=None, page_count=1)

    def _parse_pdf(self, content: bytes) -> ParsedDocument:
        try:
            import pymupdf as fitz
        except ImportError as exc:
            raise RuntimeError("Thiếu thư viện PyMuPDF (fitz) để đọc tệp PDF.") from exc

        pdf = fitz.open(stream=content, filetype="pdf")
        try:
            page_count = max(len(pdf), 1)
            extracted_pages: List[str] = []
            for page in pdf:
                extracted_pages.append((page.get_text("text") or "").strip())

            digital_text = "\n\n".join(p for p in extracted_pages if p).strip()
            avg_chars = len(digital_text) / page_count

            # Kích hoạt OCR thông minh: < 100 ký tự mỗi trang -> PDF dạng scan
            if avg_chars < SCANNED_PDF_CHARS_PER_PAGE_THRESHOLD and self.ocr_enabled:
                ocr_pages: List[str] = []
                engine_used: Optional[str] = None
                for page in pdf:
                    pix = page.get_pixmap(dpi=200)
                    img_bytes = pix.tobytes("png")
                    page_text, eng = _OcrSingleton.run_ocr_on_image_bytes(img_bytes)
                    if eng:
                        engine_used = eng
                    if page_text:
                        ocr_pages.append(page_text)

                ocr_text = "\n\n".join(ocr_pages).strip()
                if ocr_text:
                    return ParsedDocument(
                        text=ocr_text,
                        tables=[],
                        ocr_used=True,
                        ocr_engine=engine_used,
                        page_count=page_count,
                    )

            return ParsedDocument(
                text=digital_text,
                tables=[],
                ocr_used=False,
                ocr_engine=None,
                page_count=page_count,
            )
        finally:
            pdf.close()

    def _parse_image(self, content: bytes) -> ParsedDocument:
        if not self.ocr_enabled:
            raise ValueError("Tính năng OCR hiện đang tắt trên máy chủ.")
        # Xác minh ảnh có thể được Pillow mở hợp lệ
        try:
            with Image.open(io.BytesIO(content)) as img:
                img.verify()
        except Exception as exc:
            raise ValueError("Tệp hình ảnh bị hỏng hoặc không thể giải mã.") from exc

        ocr_text, engine_used = _OcrSingleton.run_ocr_on_image_bytes(content)
        if not ocr_text:
            raise RuntimeError(
                "Không thể trích xuất văn bản từ hình ảnh. Vui lòng kiểm tra chất lượng ảnh hoặc cài đặt PaddleOCR/EasyOCR."
            )
        return ParsedDocument(
            text=ocr_text,
            tables=[],
            ocr_used=True,
            ocr_engine=engine_used,
            page_count=1,
        )
