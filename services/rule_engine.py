"""Bộ quy tắc kiểm toán lai — Trình kiểm toán tất định về Tài chính, Số sang Chữ & Dẫn chiếu chéo (FR-04 / TC-02, TC-03, TC-04).

Chạy độc lập bằng Python thuần trực tiếp trên văn bản hợp đồng THÔ và các bảng đã trích xuất
để phát hiện những lỗi mà LLM thường bỏ sót:
  1. ARITHMETIC: Kiểm tra từng dòng bảng giá (Số lượng * Đơn giá != Thành tiền) & kiểm tra tổng phụ/tổng cộng.
  2. VAT_MISMATCH: Sai lệch phép tính thuế VAT (8% / 10%) so với tổng tiền hàng trước thuế.
  3. NUMBER_TEXT_MISMATCH: Chênh lệch giữa số tiền VNĐ viết bằng số và viết bằng chữ tiếng Việt
     ví dụ: "100.000.000 VNĐ (Bằng chữ: Một tỷ đồng)".
  4. BROKEN_REFERENCE: Dẫn chiếu tới Điều không tồn tại ("Điều 12" khi hợp đồng chỉ có Điều 1..9).
  5. TIMELINE_CONFLICT: Mâu thuẫn logic về ngày tháng/mốc thời gian (ngày giao hàng trước ngày ký,
     thời hạn bảo hành/khiếu nại mâu thuẫn giữa các điều khoản).
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

from schemas import RuleError


# ---------------------------------------------------------------------------
# Trình phân tích số viết bằng chữ tiếng Việt
# ---------------------------------------------------------------------------

_VN_DIGITS = {
    "không": 0,
    "linh": 0,
    "lẻ": 0,
    "một": 1,
    "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "năm": 5,
    "lăm": 5,
    "nhăm": 5,
    "sáu": 6,
    "bảy": 7,
    "bẩy": 7,
    "tám": 8,
    "chín": 9,
}

_VN_SCALES = {
    "tỷ": 1_000_000_000,
    "tỉ": 1_000_000_000,
    "triệu": 1_000_000,
    "nghìn": 1_000,
    "ngàn": 1_000,
}


def parse_vietnamese_number_words(phrase: str) -> Optional[int]:
    """Phân tích cụm từ số tiền viết bằng chữ tiếng Việt như 'Một trăm triệu năm trăm nghìn đồng chẵn' -> 100500000."""
    if not phrase:
        return None
    cleaned = phrase.lower()
    cleaned = re.sub(r"[\(\)\[\],.;:\-\/]", " ", cleaned)
    # Loại bỏ từ chỉ đơn vị tiền tệ / từ đệm ở cuối
    cleaned = re.sub(
        r"\b(việt\s+nam\s+đồng|đồng\s+chẵn|đồng|vnđ|vnd|chẵn|bằng\s+chữ|viết\s+bằng\s+chữ)\b",
        " ",
        cleaned,
    )
    tokens = [t for t in cleaned.split() if t]
    if not tokens:
        return None

    recognized = 0
    total = 0
    group_val = 0
    pending_digit: Optional[int] = None

    def _flush_pending() -> None:
        nonlocal group_val, pending_digit
        if pending_digit is not None:
            group_val += pending_digit
            pending_digit = None

    for tok in tokens:
        if tok in _VN_DIGITS:
            recognized += 1
            if tok in ("linh", "lẻ"):
                _flush_pending()
                continue
            val = _VN_DIGITS[tok]
            if pending_digit is not None:
                group_val += pending_digit
            pending_digit = val
        elif tok == "mười":
            recognized += 1
            _flush_pending()
            group_val += 10
        elif tok == "mươi":
            recognized += 1
            if pending_digit is not None:
                group_val += pending_digit * 10
                pending_digit = None
            else:
                group_val += 10
        elif tok == "trăm":
            recognized += 1
            if pending_digit is not None:
                group_val += pending_digit * 100
                pending_digit = None
            else:
                group_val += 100
        elif tok == "rưỡi":
            recognized += 1
            # ví dụ: "một triệu rưỡi" xử lý sau hàng đơn vị lớn, hoặc "mười lăm"
            group_val += 500
        elif tok in _VN_SCALES:
            recognized += 1
            scale = _VN_SCALES[tok]
            _flush_pending()
            if group_val == 0:
                # Xử lý cách viết rút gọn như "tỷ" hoặc "triệu" -> 1 * scale nếu total==0
                if total == 0:
                    group_val = 1
                else:
                    # Hàng tỷ lồng nhau, ví dụ: "một nghìn tỷ"
                    total *= scale
                    continue
            total += group_val * scale
            group_val = 0
        else:
            # Cho phép các từ đệm nhỏ như "và"
            if tok in ("và", "đúng"):
                continue
            # Nếu gặp văn bản không liên quan trước khi nhận diện được số thì dừng ngay
            if recognized == 0:
                return None

    _flush_pending()
    total += group_val
    return total if recognized > 0 and total > 0 else None


def parse_vn_number(raw: str) -> Optional[float]:
    """Phân tích chuỗi số định dạng Việt Nam như '5.000.000', '55,000,000', '10', '10.5'."""
    s = raw.strip()
    if not s:
        return None
    # Loại bỏ ký hiệu tiền tệ và khoảng trắng
    s = re.sub(r"(?i)(vnđ|vnd|đồng|đ|\s)", "", s)
    if not s or not re.match(r"^\d[\d.,]*$", s):
        return None

    # Mẫu 1: Dấu chấm phân tách hàng nghìn (ví dụ: 5.000.000 hoặc 50.000.000,5)
    if re.match(r"^\d{1,3}(?:\.\d{3})+(?:,\d+)?$", s):
        return float(s.replace(".", "").replace(",", "."))
    # Mẫu 2: Dấu phẩy phân tách hàng nghìn (ví dụ: 5,000,000 hoặc 50,000,000.5)
    if re.match(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$", s):
        return float(s.replace(",", ""))
    # Mẫu 3: Số thập phân dùng dấu phẩy đơn giản (ví dụ: 10,5)
    if re.match(r"^\d+,\d{1,2}$", s):
        return float(s.replace(",", "."))
    # Mẫu 4: Số nguyên thuần hoặc số thập phân dùng dấu chấm
    try:
        return float(s)
    except ValueError:
        return None


def format_vnd(amount: float) -> str:
    """Định dạng số thành chuỗi VNĐ chuẩn Việt Nam nhóm hàng nghìn bằng dấu chấm."""
    rounded = int(round(amount))
    return f"{rounded:,}".replace(",", ".") + " VNĐ"


# ---------------------------------------------------------------------------
# Bộ quy tắc kiểm toán lai (Hybrid Rule Engine)
# ---------------------------------------------------------------------------


class RuleEngine:
    """Trình kiểm toán hợp đồng tất định bằng Python cho phép tính số học, VAT, số-chữ, dẫn chiếu và mốc thời gian."""

    # Mẫu phép tính nhân nội tuyến: "10 x 5.000.000 = 55.000.000" hoặc "10 × 5.000.000 VNĐ = 55.000.000 VNĐ"
    _INLINE_MULT_RE = re.compile(
        r"(\d[\d.,]*)\s*(?:[x×\*])\s*(\d[\d.,]+)\s*(?:vnđ|vnd|đồng|đ)?\s*=\s*(\d[\d.,]+)\s*(?:vnđ|vnd|đồng|đ)?",
        re.IGNORECASE,
    )

    # Số theo sau bởi phần viết bằng chữ tiếng Việt trong ngoặc đơn hoặc sau "Bằng chữ:"
    _NUM_WORDS_RE = re.compile(
        r"(\d{1,3}(?:[.,]\d{3})+|\d{5,})\s*(?:vnđ|vnd|đồng|đ)?\s*(?:\(\s*(?:bằng\s*chữ\s*[:\-]?\s*)?([^)\n]{4,160})\)|[,;\-\n]\s*bằng\s*chữ\s*[:\-]\s*([^\n.]{4,160}))",
        re.IGNORECASE,
    )

    # Định nghĩa tiêu đề điều khoản ở đầu dòng: "Điều 1.", "ĐIỀU 9:", "Điều 5 - ..."
    _ARTICLE_DEF_RE = re.compile(
        r"(?im)^[ \t]*(?:điều)\s+(\d{1,3})\s*(?:[.:–\-]|\s|$)"
    )

    # Dẫn chiếu chéo tới một điều khoản ở bất kỳ đâu trong văn bản: "theo Điều 12", "tại Khoản 2 Điều 99", "quy định tại Điều 12"
    _ARTICLE_REF_RE = re.compile(
        r"(?i)(?:theo|tại|quy\s+định\s+(?:tại|ở)|nêu\s+(?:tại|ở)|dẫn\s+chiếu(?:\s+tới|\s+đến)?|căn\s+cứ(?:\s+vào)?|khoản\s+\d+\s+)[^\n.;]{0,20}?\bđiều\s+(\d{1,3})\b(?![^\n]{0,35}(?:luật|bộ\s+luật|nghị\s+định|thông\s+tư|ltm|blds))"
    )

    # Mẫu ngày tháng trong hợp đồng Việt Nam: dd/mm/yyyy hoặc "ngày dd tháng mm năm yyyy"
    _VN_DATE_SLASH_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
    _VN_DATE_TEXT_RE = re.compile(
        r"(?i)ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})"
    )

    def audit(
        self,
        raw_text: str,
        tables: Optional[List[List[List[str]]]] = None,
        default_vat_rate: int = 10,
    ) -> List[RuleError]:
        """Chạy tất cả các quy tắc kiểm toán tất định trên văn bản thô + các bảng đã trích xuất."""
        errors: List[RuleError] = []
        seen_keys: Set[Tuple[str, str]] = set()

        def _add(err: RuleError) -> None:
            key = (err.error_type, err.exact_quote.strip()[:120])
            if key not in seen_keys:
                seen_keys.add(key)
                errors.append(err)

        counter = [1]

        def _next_id() -> str:
            eid = f"rule-{counter[0]}"
            counter[0] += 1
            return eid

        for err in self._check_tables_and_vat(raw_text, tables or [], _next_id, default_vat_rate=default_vat_rate):
            _add(err)
        for err in self._check_inline_arithmetic(raw_text, _next_id):
            _add(err)
        for err in self._check_number_vs_words(raw_text, _next_id):
            _add(err)
        for err in self._check_broken_references(raw_text, _next_id):
            _add(err)
        for err in self._check_timeline_conflicts(raw_text, _next_id):
            _add(err)

        return errors

    # ------------------------------------------------------------------
    # 1. Phép tính bảng giá + Tạm tính + VAT (8% / 10%) + Tổng cộng
    # ------------------------------------------------------------------
    def _check_tables_and_vat(
        self,
        raw_text: str,
        tables: List[List[List[str]]],
        next_id,
        default_vat_rate: int = 10,
    ) -> List[RuleError]:
        findings: List[RuleError] = []

        # Cũng phân tích các bảng markdown/văn bản phân cách bằng dấu gạch đứng nếu không có bảng DOCX có cấu trúc
        parsed_tables = list(tables)
        if not parsed_tables:
            parsed_tables.extend(self._extract_pipe_tables(raw_text))

        for table in parsed_tables:
            if len(table) < 2:
                continue

            header_idx = 0
            qty_col: Optional[int] = None
            price_col: Optional[int] = None
            total_col: Optional[int] = None

            for r_idx, row in enumerate(table[:3]):
                lower_cells = [c.lower().strip() for c in row]
                for c_idx, cell in enumerate(lower_cells):
                    if qty_col is None and any(k in cell for k in ("số lượng", "sl", "qty")):
                        qty_col = c_idx
                    elif price_col is None and any(k in cell for k in ("đơn giá", "giá đơn vị", "unit price")):
                        price_col = c_idx
                    elif total_col is None and any(k in cell for k in ("thành tiền", "tổng tiền", "tổng cộng", "amount")):
                        total_col = c_idx
                if qty_col is not None and price_col is not None and total_col is not None:
                    header_idx = r_idx
                    break

            computed_subtotal = 0.0
            has_line_items = False
            stated_subtotal: Optional[float] = None
            stated_vat: Optional[float] = None
            vat_rate: Optional[float] = None
            vat_quote: str = ""
            stated_grand_total: Optional[float] = None
            grand_quote: str = ""

            for row in table[header_idx + 1 :]:
                row_text = " | ".join(c.strip() for c in row if c.strip())
                row_lower = row_text.lower()

                # Phát hiện các dòng tổng hợp (Tạm tính / VAT / Tổng cộng)
                if any(k in row_lower for k in ("thuế vat", "thuế gtgt", "vat 8%", "vat 10%", "gtgt")):
                    rate_m = re.search(r"(\d{1,2})\s*%", row_text)
                    if rate_m:
                        vat_rate = float(rate_m.group(1)) / 100.0
                    else:
                        vat_rate = float(default_vat_rate) / 100.0
                    nums = [parse_vn_number(c) for c in row]
                    nums = [n for n in nums if n is not None and n >= 1000]
                    if nums:
                        stated_vat = nums[-1]
                        vat_quote = row_text
                    continue

                if any(
                    k in row_lower
                    for k in ("tổng cộng", "tổng giá trị", "tổng thanh toán", "cộng tiền hàng", "tạm tính")
                ):
                    nums = [parse_vn_number(c) for c in row]
                    nums = [n for n in nums if n is not None and n >= 1000]
                    if nums:
                        if any(k in row_lower for k in ("cộng tiền hàng", "tạm tính", "trước thuế")):
                            stated_subtotal = nums[-1]
                            if has_line_items and abs(stated_subtotal - computed_subtotal) > 1.0:
                                findings.append(
                                    RuleError(
                                        id=next_id(),
                                        error_type="ARITHMETIC",
                                        severity="HIGH",
                                        title="Sai tổng cộng tiền hàng trước thuế",
                                        exact_quote=row_text,
                                        expected_value=format_vnd(computed_subtotal),
                                        actual_value=format_vnd(stated_subtotal),
                                        explanation=(
                                            f"Tổng cộng các dòng hàng hóa là {format_vnd(computed_subtotal)}, "
                                            f"nhưng hợp đồng ghi {format_vnd(stated_subtotal)}."
                                        ),
                                    )
                                )
                        else:
                            stated_grand_total = nums[-1]
                            grand_quote = row_text
                    continue

                # Kiểm tra dòng hàng hóa thông thường: Số lượng * Đơn giá = Thành tiền
                if qty_col is not None and price_col is not None and total_col is not None:
                    if max(qty_col, price_col, total_col) < len(row):
                        qty = parse_vn_number(row[qty_col])
                        unit_price = parse_vn_number(row[price_col])
                        line_total = parse_vn_number(row[total_col])
                        if qty is not None and unit_price is not None and line_total is not None and qty > 0 and unit_price >= 100:
                            has_line_items = True
                            expected = qty * unit_price
                            computed_subtotal += expected
                            if abs(expected - line_total) > 1.0:
                                diff = line_total - expected
                                sign = "+" if diff > 0 else "-"
                                findings.append(
                                    RuleError(
                                        id=next_id(),
                                        error_type="ARITHMETIC",
                                        severity="HIGH",
                                        title="Sai phép tính thành tiền trong bảng giá",
                                        exact_quote=row_text,
                                        expected_value=format_vnd(expected),
                                        actual_value=format_vnd(line_total),
                                        explanation=(
                                            f"Số lượng ({int(qty) if qty.is_integer() else qty}) × Đơn giá ({format_vnd(unit_price)}) "
                                            f"= {format_vnd(expected)}, nhưng bảng ghi {format_vnd(line_total)} "
                                            f"(chênh lệch {sign}{format_vnd(abs(diff))})."
                                        ),
                                    )
                                )

            # Kiểm tra thuế VAT dựa trên tổng tiền hàng trước thuế
            base_for_vat = computed_subtotal if has_line_items else stated_subtotal
            if base_for_vat and stated_vat is not None and vat_rate in (0.08, 0.10, 0.05):
                expected_vat = base_for_vat * vat_rate
                if abs(expected_vat - stated_vat) > 10.0:
                    pct = int(round(vat_rate * 100))
                    findings.append(
                        RuleError(
                            id=next_id(),
                            error_type="VAT_MISMATCH",
                            severity="HIGH",
                            title=f"Tính sai thuế VAT {pct}%",
                            exact_quote=vat_quote,
                            expected_value=format_vnd(expected_vat),
                            actual_value=format_vnd(stated_vat),
                            explanation=(
                                f"Thuế VAT {pct}% tính trên giá trị hàng hóa đúng ({format_vnd(base_for_vat)}) "
                                f"phải là {format_vnd(expected_vat)}, nhưng hợp đồng đang ghi {format_vnd(stated_vat)}."
                            ),
                        )
                    )

            # Kiểm tra Tổng cộng = tiền hàng trước thuế + VAT kỳ vọng
            if base_for_vat and stated_grand_total is not None:
                expected_vat_amt = base_for_vat * vat_rate if vat_rate else (stated_vat or 0.0)
                expected_grand = base_for_vat + expected_vat_amt
                if abs(expected_grand - stated_grand_total) > 10.0:
                    findings.append(
                        RuleError(
                            id=next_id(),
                            error_type="ARITHMETIC",
                            severity="HIGH",
                            title="Sai tổng giá trị thanh toán sau thuế",
                            exact_quote=grand_quote,
                            expected_value=format_vnd(expected_grand),
                            actual_value=format_vnd(stated_grand_total),
                            explanation=(
                                f"Tổng giá trị đúng (Tiền hàng {format_vnd(base_for_vat)} + VAT {format_vnd(expected_vat_amt)}) "
                                f"là {format_vnd(expected_grand)}, nhưng hợp đồng ghi {format_vnd(stated_grand_total)}."
                            ),
                        )
                    )

        # Cũng quét các dòng văn bản thường để tìm sai lệch VAT (ví dụ: "Thuế VAT 10%: 6.000.000 VNĐ" cạnh tạm tính)
        findings.extend(self._check_inline_vat_in_text(raw_text, next_id))
        return findings

    def _extract_pipe_tables(self, text: str) -> List[List[List[str]]]:
        tables: List[List[List[str]]] = []
        current: List[List[str]] = []
        for line in text.splitlines():
            stripped = line.strip()
            if "|" in stripped and len(stripped.split("|")) >= 3:
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                # Bỏ qua các dòng phân cách bảng markdown như --- | ---
                if all(re.match(r"^[-:\s]+$", c) for c in cells if c):
                    continue
                current.append(cells)
            else:
                if len(current) >= 2:
                    tables.append(current)
                current = []
        if len(current) >= 2:
            tables.append(current)
        return tables

    def _check_inline_vat_in_text(self, text: str, next_id) -> List[RuleError]:
        findings: List[RuleError] = []
        # Khớp mẫu "Giá trị trước thuế: 50.000.000 VNĐ ... Thuế VAT (10%): 6.500.000 VNĐ"
        pre_tax_m = re.search(
            r"(?i)(?:tổng\s+tiền\s+hàng|giá\s+trị\s+trước\s+thuế|tạm\s+tính)\s*[:\-]?\s*(\d{1,3}(?:[.,]\d{3})+)\s*(?:vnđ|vnd|đồng)?",
            text,
        )
        vat_m = re.search(
            r"(?i)(thuế\s*(?:vat|gtgt)\s*\(?(\d{1,2})\s*%\)?\s*[:\-]?\s*(\d{1,3}(?:[.,]\d{3})+)\s*(?:vnđ|vnd|đồng)?)",
            text,
        )
        if pre_tax_m and vat_m:
            base = parse_vn_number(pre_tax_m.group(1))
            rate_pct = int(vat_m.group(2))
            actual_vat = parse_vn_number(vat_m.group(3))
            if base and actual_vat and rate_pct in (5, 8, 10):
                expected_vat = base * (rate_pct / 100.0)
                if abs(expected_vat - actual_vat) > 10.0:
                    findings.append(
                        RuleError(
                            id=next_id(),
                            error_type="VAT_MISMATCH",
                            severity="HIGH",
                            title=f"Tính sai thuế VAT {rate_pct}%",
                            exact_quote=vat_m.group(1).strip(),
                            expected_value=format_vnd(expected_vat),
                            actual_value=format_vnd(actual_vat),
                            explanation=(
                                f"Thuế VAT {rate_pct}% trên {format_vnd(base)} phải bằng {format_vnd(expected_vat)}, "
                                f"nhưng văn bản đang ghi {format_vnd(actual_vat)}."
                            ),
                        )
                    )
        return findings

    # ------------------------------------------------------------------
    # 2. Kiểm tra phép nhân nội tuyến ("10 × 5.000.000 = 55.000.000")
    # ------------------------------------------------------------------
    def _check_inline_arithmetic(self, text: str, next_id) -> List[RuleError]:
        findings: List[RuleError] = []
        for match in self._INLINE_MULT_RE.finditer(text):
            left = parse_vn_number(match.group(1))
            right = parse_vn_number(match.group(2))
            actual = parse_vn_number(match.group(3))
            if left is None or right is None or actual is None:
                continue
            expected = left * right
            if expected >= 1000 and abs(expected - actual) > 1.0:
                findings.append(
                    RuleError(
                        id=next_id(),
                        error_type="ARITHMETIC",
                        severity="HIGH",
                        title="Sai phép tính nhân thành tiền",
                        exact_quote=match.group(0).strip(),
                        expected_value=format_vnd(expected),
                        actual_value=format_vnd(actual),
                        explanation=(
                            f"Phép tính {match.group(1)} × {match.group(2)} phải bằng {format_vnd(expected)}, "
                            f"nhưng hợp đồng ghi {format_vnd(actual)}."
                        ),
                    )
                )
        return findings

    # ------------------------------------------------------------------
    # 3. Đối chiếu số tiền bằng số và viết bằng chữ tiếng Việt (TC-03)
    # ------------------------------------------------------------------
    def _check_number_vs_words(self, text: str, next_id) -> List[RuleError]:
        findings: List[RuleError] = []
        for match in self._NUM_WORDS_RE.finditer(text):
            num_raw = match.group(1)
            words_raw = (match.group(2) or match.group(3) or "").strip()
            numeric_val = parse_vn_number(num_raw)
            if numeric_val is None or numeric_val < 10_000:
                continue
            # Đảm bảo words_raw giống cụm số viết bằng chữ tiếng Việt (phải chứa từ chỉ hàng/đơn vị tiền tệ)
            if not re.search(r"(?i)\b(nghìn|ngàn|triệu|tỷ|tỉ|trăm|đồng)\b", words_raw):
                continue
            parsed_words_val = parse_vietnamese_number_words(words_raw)
            if parsed_words_val is None:
                continue
            if abs(int(round(numeric_val)) - parsed_words_val) > 1:
                findings.append(
                    RuleError(
                        id=next_id(),
                        error_type="NUMBER_TEXT_MISMATCH",
                        severity="HIGH",
                        title="Lệch số tiền bằng số và bằng chữ tiếng Việt",
                        exact_quote=match.group(0).strip(),
                        expected_value=f"{format_vnd(numeric_val)} (khớp với số bằng chữ)",
                        actual_value=f"Bằng số: {format_vnd(numeric_val)} ≠ Bằng chữ: {format_vnd(parsed_words_val)}",
                        explanation=(
                            f"Số tiền viết bằng số là {format_vnd(numeric_val)}, trong khi phần viết bằng chữ "
                            f"“{words_raw}” có giá trị {format_vnd(parsed_words_val)}. Đây là lỗi nghiêm trọng dễ gây tranh chấp giá trị thanh toán."
                        ),
                    )
                )
        return findings

    # ------------------------------------------------------------------
    # 4. Kiểm tra dẫn chiếu chéo tới Điều không tồn tại (TC-04)
    # ------------------------------------------------------------------
    def _check_broken_references(self, text: str, next_id) -> List[RuleError]:
        findings: List[RuleError] = []
        defined_articles: Set[int] = {
            int(m.group(1)) for m in self._ARTICLE_DEF_RE.finditer(text)
        }
        if not defined_articles:
            return findings

        max_article = max(defined_articles)
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            for m in self._ARTICLE_REF_RE.finditer(stripped):
                ref_num = int(m.group(1))
                # Bỏ qua dẫn chiếu tới văn bản luật bên ngoài (ví dụ: "Điều 301 Luật Thương mại 2005" hoặc "Điều 117 BLDS")
                window = stripped[m.start() : min(len(stripped), m.end() + 45)].lower()
                if any(
                    law_kw in window
                    for law_kw in ("luật", "bộ luật", "nghị định", "thông tư", "ltm", "blds", "2005", "2015")
                ):
                    continue
                if ref_num not in defined_articles:
                    findings.append(
                        RuleError(
                            id=next_id(),
                            error_type="BROKEN_REFERENCE",
                            severity="HIGH",
                            title=f"Dẫn chiếu tới Điều {ref_num} không tồn tại trong hợp đồng",
                            exact_quote=stripped,
                            expected_value=f"Điều hợp lệ trong phạm vi Điều 1 – Điều {max_article}",
                            actual_value=f"Dẫn chiếu tới Điều {ref_num}",
                            explanation=(
                                f"Hợp đồng hiện chỉ định nghĩa các Điều {sorted(defined_articles)}, "
                                f"không có Điều {ref_num}. Cần rà soát và sửa lại số điều khoản dẫn chiếu."
                            ),
                        )
                    )
        return findings

    # ------------------------------------------------------------------
    # 5. Mâu thuẫn mốc thời gian / ngày tháng
    # ------------------------------------------------------------------
    def _check_timeline_conflicts(self, text: str, next_id) -> List[RuleError]:
        findings: List[RuleError] = []

        def _extract_first_date(snippet: str) -> Optional[datetime]:
            m1 = self._VN_DATE_SLASH_RE.search(snippet)
            if m1:
                try:
                    return datetime(int(m1.group(3)), int(m1.group(2)), int(m1.group(1)))
                except ValueError:
                    pass
            m2 = self._VN_DATE_TEXT_RE.search(snippet)
            if m2:
                try:
                    return datetime(int(m2.group(3)), int(m2.group(2)), int(m2.group(1)))
                except ValueError:
                    pass
            return None

        signing_date: Optional[datetime] = None
        signing_quote = ""
        delivery_date: Optional[datetime] = None
        delivery_quote = ""

        for line in text.splitlines():
            low = line.lower()
            if signing_date is None and any(k in low for k in ("hôm nay", "ngày ký", "ký kết ngày", "lập ngày")):
                dt = _extract_first_date(line)
                if dt:
                    signing_date = dt
                    signing_quote = line.strip()
            if delivery_date is None and any(k in low for k in ("ngày giao hàng", "thời hạn giao hàng", "giao hàng trước ngày", "giao hàng vào ngày")):
                dt = _extract_first_date(line)
                if dt:
                    delivery_date = dt
                    delivery_quote = line.strip()

        if signing_date and delivery_date and delivery_date < signing_date:
            findings.append(
                RuleError(
                    id=next_id(),
                    error_type="TIMELINE_CONFLICT",
                    severity="MEDIUM",
                    title="Xung đột mốc thời gian: Ngày giao hàng trước ngày ký hợp đồng",
                    exact_quote=delivery_quote or signing_quote,
                    expected_value=f"Ngày giao hàng ≥ {signing_date.strftime('%d/%m/%Y')}",
                    actual_value=f"Ngày giao hàng: {delivery_date.strftime('%d/%m/%Y')} < Ngày ký: {signing_date.strftime('%d/%m/%Y')}",
                    explanation=(
                        f"Ngày giao hàng ({delivery_date.strftime('%d/%m/%Y')}) sớm hơn ngày ký kết hợp đồng "
                        f"({signing_date.strftime('%d/%m/%Y')}). Cần kiểm tra lại mốc thời gian thực hiện."
                    ),
                )
            )

        # Kiểm tra mâu thuẫn số ngày bảo hành/giao hàng giữa nội dung chính và Phụ lục
        warranty_mentions = list(
            re.finditer(r"(?i)(thời\s*hạn\s*bảo\s*hành[^\n.]{0,60}?(\d{1,3})\s*(tháng|ngày|năm))", text)
        )
        if len(warranty_mentions) >= 2:
            durations = {(int(m.group(2)), m.group(3).lower()) for m in warranty_mentions}
            if len(durations) > 1:
                first_q = warranty_mentions[0].group(1).strip()
                second_q = warranty_mentions[-1].group(1).strip()
                findings.append(
                    RuleError(
                        id=next_id(),
                        error_type="TIMELINE_CONFLICT",
                        severity="MEDIUM",
                        title="Xung đột thời hạn bảo hành giữa các điều khoản",
                        exact_quote=second_q,
                        expected_value=f"Thống nhất 1 mốc thời hạn (trước đó ghi: {first_q})",
                        actual_value=second_q,
                        explanation=(
                            f"Hợp đồng ghi nhận hai mốc thời hạn bảo hành không thống nhất: "
                            f"“{first_q}” và “{second_q}”."
                        ),
                    )
                )

        return findings
