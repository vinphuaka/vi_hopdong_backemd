"""Dịch vụ Ẩn danh (Masking), Khôi phục (Unmasking) PII & Mã hóa Fernet ưu tiên quyền riêng tư (TC-01 / FR-03).

Phát hiện và ẩn danh cục bộ các thực thể nhạy cảm trong hợp đồng B2B Việt Nam TRƯỚC KHI bất kỳ văn bản nào
được gửi tới LLM bên ngoài:
  - Tên công ty -> [CONG_TY_N]
  - Mã số thuế (MST) -> [MST_N]
  - Số tài khoản ngân hàng (STK) -> [STK_N]
  - Căn cước công dân (CCCD / CMND) -> [CCCD_N]
  - Địa chỉ email -> [EMAIL_N]
  - Số điện thoại Việt Nam -> [SDT_N]
  - Địa chỉ đường phố -> [DIA_CHI_N]
  - Người đại diện theo pháp luật -> [DAI_DIEN_N]

Bảng ánh xạ từ token về giá trị gốc được mã hóa đối xứng bằng cryptography.fernet.Fernet
trước khi lưu xuống SQLite / Supabase PostgreSQL.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken


@dataclass
class MaskingResult:
    masked_text: str
    mapping: Dict[str, str] = field(default_factory=dict)  # token -> giá trị gốc
    counts_by_type: Dict[str, int] = field(default_factory=dict)
    total_masked: int = 0
    encrypted_mapping: str = ""


class PiiMasker:
    """Trình ẩn danh/khôi phục PII cục bộ tất định kèm mã hóa bảng ánh xạ bằng Fernet."""

    # Sắp xếp từ mẫu cụ thể / có cấu trúc nhất đến mẫu ngữ cảnh rộng hơn để các token không bao giờ xung đột.
    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

    # MST: theo ngữ cảnh "Mã số thuế / MST: 0101234567" hoặc "0101234567-001"
    _MST_RE = re.compile(
        r"(?i)((?:mã\s*số\s*thuế|mst)\s*[:\-]?\s*)(\d{10}(?:-\d{3})?)"
    )

    # Số tài khoản ngân hàng (STK): nhãn ngữ cảnh theo sau bởi 8-19 chữ số (có thể kèm khoảng trắng/gạch ngang)
    _STK_RE = re.compile(
        r"(?i)((?:số\s*tài\s*khoản|tài\s*khoản\s*(?:số|ngân\s*hàng)?|stk)\s*[:\-]?\s*)(\d[\d\s\-]{7,20}\d)"
    )

    # CCCD / CMND: nhãn ngữ cảnh theo sau bởi 9 hoặc 12 chữ số
    _CCCD_RE = re.compile(
        r"(?i)((?:cccd|cmnd|căn\s*cước\s*công\s*dân|chứng\s*minh\s*nhân\s*dân|số\s*định\s*danh)\s*(?:số)?\s*[:\-]?\s*)(\d{9}|\d{12})\b"
    )

    # Số điện thoại Việt Nam: có nhãn ngữ cảnh HOẶC đứng độc lập +84 / 0[35789] / máy bàn 02x
    _PHONE_LABELED_RE = re.compile(
        r"(?i)((?:điện\s*thoại|sđt|sdt|tel|hotline|di\s*động|fax)\s*[:\-]?\s*)((?:\+84|0)(?:[\s.\-]?\d){8,10})\b"
    )
    _PHONE_STANDALONE_RE = re.compile(
        r"(?<!\d)((?:\+84|0)(?:3|5|7|8|9)\d(?:[\s.\-]?\d){7})(?!\d)"
    )

    # Tên công ty (Công ty TNHH / Cổ phần / Hợp danh / Doanh nghiệp tư nhân / Hộ kinh doanh)
    _COMPANY_RE = re.compile(
        r"(?i)\b((?:công\s+ty\s+(?:tnhh(?:\s+một\s+thành\s+viên|\s+mtv)?|cổ\s+phần|cp|hợp\s+danh|trách\s+nhiệm\s+hữu\s+hạn)|doanh\s+nghiệp\s+tư\s+nhân|dntn|hộ\s+kinh\s+doanh)\s+[^\n,;:\(\)]{2,90}?)(?=\s*(?:\n|,|;|\(|\)|\.|\s+(?:địa\s+chỉ|trụ\s+sở|mst|mã\s+số\s+thuế|đại\s+diện|sau\s+đây|gọi\s+tắt|$)))"
    )

    # Dòng địa chỉ theo sau nhãn "Địa chỉ / Trụ sở chính:"
    _ADDRESS_RE = re.compile(
        r"(?i)((?:địa\s*chỉ(?:\s*trụ\s*sở(?:\s*chính)?)?|trụ\s*sở(?:\s*chính)?)\s*[:\-]\s*)([^\n]{8,160})"
    )

    # Tên người đại diện theo sau nhãn "Đại diện / Người đại diện:"
    _REP_RE = re.compile(
        r"(?i)((?:người\s+)?đại\s*diện(?:\s*theo\s*pháp\s*luật)?\s*[:\-]\s*(?:ông|bà|mr\.?|ms\.?)?\s*)([A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴÝỶỸ][^\n,;:\(\)–—\-]{2,55}?)(?=\s*(?:\n|,|;|–|—|-|\(|\)|chức\s+vụ|cccd|cmnd|sđt|$))"
    )

    def __init__(self, fernet_key: str) -> None:
        key_bytes = fernet_key.encode("utf-8") if isinstance(fernet_key, str) else fernet_key
        self._fernet = Fernet(key_bytes)

    def encrypt_mapping(self, mapping: Dict[str, str]) -> str:
        """Mã hóa từ điển ánh xạ token->giá trị gốc thành chuỗi bản mã Fernet."""
        payload = json.dumps(mapping, ensure_ascii=False).encode("utf-8")
        return self._fernet.encrypt(payload).decode("utf-8")

    def decrypt_mapping(self, ciphertext: str) -> Dict[str, str]:
        """Giải mã chuỗi bản mã Fernet trở lại từ điển ánh xạ token->giá trị gốc."""
        if not ciphertext:
            return {}
        try:
            decrypted = self._fernet.decrypt(ciphertext.encode("utf-8"))
            data = json.loads(decrypted.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except (InvalidToken, ValueError, TypeError):
            return {}

    def mask_text(
        self,
        text: str,
        existing_mapping: Optional[Dict[str, str]] = None,
        enabled_types: Optional[List[str]] = None,
        custom_keywords: Optional[List[str]] = None,
    ) -> MaskingResult:
        """Ẩn danh các thực thể PII tiếng Việt một cách tất định; hỗ trợ chính sách theo loại & từ khóa tùy chỉnh."""
        if not text:
            return MaskingResult(masked_text="", encrypted_mapping=self.encrypt_mapping({}))

        allowed = set(enabled_types) if enabled_types is not None else {
            "CONG_TY", "MST", "STK", "CCCD", "SDT", "EMAIL", "DIA_CHI", "DAI_DIEN"
        }

        token_to_orig: Dict[str, str] = dict(existing_mapping or {})
        orig_to_token: Dict[str, str] = {v: k for k, v in token_to_orig.items()}
        type_counters: Dict[str, int] = {}

        # Khởi tạo bộ đếm từ existing_mapping để các token mới tiếp nối tuần tự
        for token in token_to_orig:
            m = re.match(r"^\[([A-Z_]+)_(\d+)\]$", token)
            if m:
                ent_type, idx = m.group(1), int(m.group(2))
                type_counters[ent_type] = max(type_counters.get(ent_type, 0), idx)

        counts_by_type: Dict[str, int] = {}

        def _register(ent_type: str, value: str) -> str:
            cleaned = value.strip()
            if not cleaned or re.match(r"^\[[A-Z_]+_\d+\]$", cleaned):
                return value
            if cleaned in orig_to_token:
                tok = orig_to_token[cleaned]
                counts_by_type[ent_type] = counts_by_type.get(ent_type, 0) + 1
                return tok
            next_idx = type_counters.get(ent_type, 0) + 1
            type_counters[ent_type] = next_idx
            tok = f"[{ent_type}_{next_idx}]"
            token_to_orig[tok] = cleaned
            orig_to_token[cleaned] = tok
            counts_by_type[ent_type] = counts_by_type.get(ent_type, 0) + 1
            return tok

        masked = text

        # 0. Thay thế trước các giá trị PII đã biết từ existing_mapping (ưu tiên chuỗi dài nhất trước)
        if existing_mapping:
            for orig_val in sorted(orig_to_token.keys(), key=len, reverse=True):
                if orig_val and orig_val in masked:
                    tok = orig_to_token[orig_val]
                    m = re.match(r"^\[([A-Z_]+)_\d+\]$", tok)
                    ent_type = m.group(1) if m else "OTHER"
                    occurrences = masked.count(orig_val)
                    masked = masked.replace(orig_val, tok)
                    counts_by_type[ent_type] = counts_by_type.get(ent_type, 0) + occurrences

        # 0.5 Ẩn danh trước các từ khóa nhạy cảm do người dùng định nghĩa (ưu tiên dài nhất trước, không phân biệt hoa thường)
        if custom_keywords:
            clean_kws = sorted(
                {kw.strip() for kw in custom_keywords if kw and len(kw.strip()) >= 2},
                key=len,
                reverse=True,
            )
            for kw in clean_kws:
                pat = re.compile(re.escape(kw), re.IGNORECASE)
                masked = pat.sub(lambda m: _register("CUSTOM", m.group(0)), masked)

        # 1. Địa chỉ email
        if "EMAIL" in allowed:
            masked = self._EMAIL_RE.sub(lambda m: _register("EMAIL", m.group(0)), masked)

        # 2. Mã số thuế (MST)
        if "MST" in allowed:
            masked = self._MST_RE.sub(
                lambda m: f"{m.group(1)}{_register('MST', m.group(2))}", masked
            )

        # 3. Số tài khoản ngân hàng (STK)
        if "STK" in allowed:
            masked = self._STK_RE.sub(
                lambda m: f"{m.group(1)}{_register('STK', m.group(2))}", masked
            )

        # 4. Căn cước công dân (CCCD/CMND)
        if "CCCD" in allowed:
            masked = self._CCCD_RE.sub(
                lambda m: f"{m.group(1)}{_register('CCCD', m.group(2))}", masked
            )

        # 5. Số điện thoại (có nhãn trước rồi đến số di động đứng độc lập)
        if "SDT" in allowed:
            masked = self._PHONE_LABELED_RE.sub(
                lambda m: f"{m.group(1)}{_register('SDT', m.group(2))}", masked
            )
            masked = self._PHONE_STANDALONE_RE.sub(
                lambda m: _register("SDT", m.group(1)), masked
            )

        # 6. Tên công ty
        if "CONG_TY" in allowed:
            def _replace_company(match: re.Match) -> str:
                val = match.group(1).strip().rstrip(".,;:")
                # Tránh ẩn danh các cụm từ pháp lý chung chung như "Công ty theo quy định pháp luật"
                if len(val) < 10:
                    return match.group(0)
                tok = _register("CONG_TY", val)
                return match.group(0).replace(val, tok, 1)

            masked = self._COMPANY_RE.sub(_replace_company, masked)

        # 7. Địa chỉ
        if "DIA_CHI" in allowed:
            masked = self._ADDRESS_RE.sub(
                lambda m: f"{m.group(1)}{_register('DIA_CHI', m.group(2))}", masked
            )

        # 8. Người đại diện theo pháp luật
        if "DAI_DIEN" in allowed:
            def _replace_rep(match: re.Match) -> str:
                name = match.group(2).strip().rstrip(".,;:")
                # Yêu cầu ít nhất 2 từ (họ tên tiếng Việt đầy đủ)
                if len(name.split()) < 2 or len(name) > 50:
                    return match.group(0)
                tok = _register("DAI_DIEN", name)
                return f"{match.group(1)}{tok}"

            masked = self._REP_RE.sub(_replace_rep, masked)

        # 9. Lượt quét thứ hai: ẩn danh các lần xuất hiện lặp lại của công ty / MST / STK đã bắt được trước đó
        for orig_val in sorted(orig_to_token.keys(), key=len, reverse=True):
            if len(orig_val) >= 6 and orig_val in masked:
                masked = masked.replace(orig_val, orig_to_token[orig_val])

        total_unique_entities = len(token_to_orig)
        # Tính lại số thực thể duy nhất theo từng loại để báo cáo minh bạch chính xác
        unique_counts_by_type: Dict[str, int] = {}
        for tok in token_to_orig:
            m = re.match(r"^\[([A-Z_]+)_\d+\]$", tok)
            if m:
                t = m.group(1)
                unique_counts_by_type[t] = unique_counts_by_type.get(t, 0) + 1

        encrypted = self.encrypt_mapping(token_to_orig)
        return MaskingResult(
            masked_text=masked,
            mapping=token_to_orig,
            counts_by_type=unique_counts_by_type,
            total_masked=total_unique_entities,
            encrypted_mapping=encrypted,
        )

    @staticmethod
    def unmask_text(text: str, mapping: Dict[str, str]) -> str:
        """Khôi phục tất cả token đã ẩn danh về giá trị PII gốc."""
        if not text or not mapping:
            return text
        restored = text
        # Sắp xếp token dài nhất trước (ví dụ: [CONG_TY_10] trước [CONG_TY_1])
        for token in sorted(mapping.keys(), key=len, reverse=True):
            restored = restored.replace(token, mapping[token])
        return restored

    @classmethod
    def unmask_object(cls, obj: Any, mapping: Dict[str, str]) -> Any:
        """Đệ quy khôi phục tất cả chuỗi bên trong dict / list / đầu ra Pydantic lồng nhau."""
        if not mapping:
            return obj
        if isinstance(obj, str):
            return cls.unmask_text(obj, mapping)
        if isinstance(obj, list):
            return [cls.unmask_object(item, mapping) for item in obj]
        if isinstance(obj, dict):
            return {k: cls.unmask_object(v, mapping) for k, v in obj.items()}
        return obj
