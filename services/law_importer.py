"""Trình phân tích văn bản pháp luật Việt Nam phục vụ nhập hàng loạt DOCX/PDF cho quản trị viên.

Tách văn bản trích xuất từ luật, nghị định và thông tư Việt Nam thành các mục
có cấu trúc (article_code, title, content) dựa trên tiêu đề chuẩn "Điều <N>",
kèm cơ chế dự phòng gọn gàng cho các đoạn trích chỉ gồm một điều khoản.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

# Khớp với các dòng như:
#   "Điều 301. Mức phạt vi phạm"
#   "Điều 301: Mức phạt vi phạm"
#   "Điều 142 - Hậu quả của giao dịch..."
#   "Điều 15a. Quy định bổ sung"
_ARTICLE_HEADER_RE = re.compile(
    r"^\s*(Điều\s+\d+[a-zA-Z]?)\s*(?:[.:–—-]\s*(.*))?$",
    re.IGNORECASE,
)

# Các mẫu tiêu đề văn bản pháp luật Việt Nam phổ biến để tự động nhận diện law_name
_LAW_TITLE_PATTERNS = [
    re.compile(r"^\s*(LUẬT\s+[^\n]{4,120})$", re.IGNORECASE),
    re.compile(r"^\s*(BỘ\s+LUẬT\s+[^\n]{4,120})$", re.IGNORECASE),
    re.compile(r"^\s*(NGHỊ\s+ĐỊNH\s+[^\n]{4,120})$", re.IGNORECASE),
    re.compile(r"^\s*(THÔNG\s+TƯ\s+[^\n]{4,120})$", re.IGNORECASE),
    re.compile(r"^\s*(QUYẾT\s+ĐỊNH\s+[^\n]{4,120})$", re.IGNORECASE),
]


def infer_law_name(raw_text: str, filename: str, explicit_law_name: str = "") -> str:
    """Xác định tên văn bản luật từ đầu vào chỉ định, tiêu đề tài liệu hoặc tên tệp đã làm sạch."""
    cleaned_explicit = explicit_law_name.strip()
    if cleaned_explicit:
        return cleaned_explicit[:200]

    # Quét 25 dòng không trống đầu tiên để tìm tiêu đề luật/nghị định chính thức của Việt Nam
    top_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()][:25]
    for ln in top_lines:
        if _ARTICLE_HEADER_RE.match(ln):
            break
        for pat in _LAW_TITLE_PATTERNS:
            m = pat.match(ln)
            if m:
                candidate = re.sub(r"\s+", " ", m.group(1)).strip()
                if len(candidate) >= 6:
                    # Chuyển tiêu đề VIẾT HOA TOÀN BỘ sang dạng chữ thường dễ đọc nếu cần
                    if candidate.isupper():
                        candidate = candidate.capitalize()
                    return candidate[:200]

    stem = Path(filename or "Van_ban_phap_luat").stem
    pretty = re.sub(r"[_\-]+", " ", stem).strip()
    return (pretty or "Văn bản pháp luật")[:200]


def parse_law_articles(
    raw_text: str,
    filename: str = "",
    explicit_law_name: str = "",
) -> Tuple[str, List[Dict[str, str]]]:
    """Phân tích văn bản thô từ tệp pháp lý DOCX/PDF thành danh sách mục LawDocument có cấu trúc.

    Trả về:
        (resolved_law_name, list_of_articles) với mỗi điều luật chứa các khóa:
        {"article_code", "title", "content"}.
    """
    law_name = infer_law_name(raw_text, filename, explicit_law_name)
    lines = raw_text.splitlines()

    articles: List[Dict[str, str]] = []
    cur_code: str = ""
    cur_title: str = ""
    cur_body: List[str] = []

    def flush_current() -> None:
        nonlocal cur_code, cur_title, cur_body
        if not cur_code:
            return
        body_text = "\n".join(cur_body).strip()
        # Chuẩn hóa các dòng trống thừa
        body_text = re.sub(r"\n{3,}", "\n\n", body_text)
        # Bỏ qua các dòng mục lục không có nội dung (ví dụ: "Điều 1. Phạm vi..... 1")
        if len(body_text) < 10:
            cur_code, cur_title, cur_body = "", "", []
            return

        # Chuẩn hóa chữ hoa/thường cho article_code ("Điều 301")
        code_norm = re.sub(r"\s+", " ", cur_code).strip()
        code_norm = "Điều " + code_norm[len("điều"):].strip()
        title_clean = re.sub(r"\s+", " ", cur_title).strip().rstrip(".:-")
        if not title_clean:
            first_line = body_text.splitlines()[0].strip()
            title_clean = first_line[:120]

        articles.append(
            {
                "article_code": code_norm[:80],
                "title": title_clean[:255],
                "content": body_text[:10000],
            }
        )
        cur_code, cur_title, cur_body = "", "", []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if cur_code and cur_body and cur_body[-1] != "":
                cur_body.append("")
            continue

        # Bỏ qua ký hiệu số trang như "Trang 2/15" hoặc số đứng độc lập
        if re.fullmatch(r"(?:Trang\s*\d+(?:\s*/\s*\d+)?|\d{1,3})", stripped, re.IGNORECASE):
            continue

        m = _ARTICLE_HEADER_RE.match(stripped)
        if m:
            # Bỏ qua các dòng mục lục có dấu chấm kéo dài như "Điều 301. Mức phạt ......... 12"
            rest = (m.group(2) or "").strip()
            if re.search(r"\.{4,}\s*\d+\s*$", rest):
                continue
            flush_current()
            cur_code = m.group(1)
            cur_title = rest
            cur_body = []
        elif cur_code:
            cur_body.append(stripped)

    flush_current()

    # Dự phòng: nếu không tìm thấy tiêu đề "Điều N", nhập toàn bộ văn bản thành 1 mục tham chiếu
    if not articles:
        cleaned_full = re.sub(r"\n{3,}", "\n\n", raw_text.strip())
        if len(cleaned_full) >= 10:
            first_non_empty = next((ln.strip() for ln in lines if len(ln.strip()) >= 4), law_name)
            articles.append(
                {
                    "article_code": "Toàn văn",
                    "title": first_non_empty[:255],
                    "content": cleaned_full[:10000],
                }
            )

    return law_name, articles
