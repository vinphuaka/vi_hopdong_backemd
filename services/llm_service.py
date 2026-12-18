"""Dịch vụ Phân tích Pháp lý AI & Hỏi đáp Hội thoại (FR-02, FR-05, FR-07 / TC-05, TC-07).

Hỗ trợ liền mạch ba nhà cung cấp thời gian chạy được cấu hình qua .env (`LLM_PROVIDER`):
  1. `gemini`      — Google Gemini API (`google-genai`), temperature=0.1, xác thực JSON chặt chẽ
                     bằng Pydantic v2 với tối đa 2 lần thử lại tự động.
  2. `ollama`      — LLM ngoại tuyến cục bộ (Qwen2.5 / Llama3) thông qua Ollama HTTP API.
  3. `local_legal` — Bộ phân tích pháp lý B2B Việt Nam tích hợp dựa trên RAG (không cần khóa API
                     để chạy demo cục bộ tức thì và kiểm thử tự động pytest).

BẤT BIẾN QUYỀN RIÊNG TƯ:
  Dịch vụ này CHỈ nhận văn bản ĐÃ ẨN DANH (khi bật ẩn danh PII). Nó không bao giờ thấy MST,
  số tài khoản ngân hàng, CCCD, số điện thoại, email hay tên công ty gốc.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

import httpx
from pydantic import ValidationError

from schemas import LlmAnalysisPayload, MissingClause, RiskItem, RuleError, UserLegalRole
from services.rag_service import RetrievedLaw

logger = logging.getLogger("contractguard.llm")


ANALYSIS_SYSTEM_PROMPT = """Bạn là Luật sư Thương mại B2B cao cấp tại Việt Nam chuyên rà soát Hợp đồng Mua bán Hàng hóa theo Luật Thương mại 2005 và Bộ luật Dân sự 2015.

QUY TẮC BẮT BUỘC:
1. Đứng hoàn toàn về phía vai trò pháp lý được giao (BUYER = Bên Mua, hoặc SELLER = Bên Bán). Mọi đánh giá rủi ro và gợi ý chỉnh sửa phải bảo vệ tối đa quyền lợi của vai trò đó.
2. CHỈ được trích dẫn căn cứ pháp lý từ danh sách ĐIỀU LUẬT RAG được cung cấp bên dưới. TUYỆT ĐỐI KHÔNG bịa số điều luật.
3. Giữ nguyên các token ẩn danh PII (ví dụ [CONG_TY_1], [MST_1], [STK_1]...) đúng chính tả như trong văn bản đầu vào để hệ thống khôi phục (unmask) chính xác.
4. `exact_quote` PHẢI là câu hoặc cụm từ trích nguyên văn từ hợp đồng để giao diện tô màu chính xác.
5. Trả về DUY NHẤT một đối tượng JSON hợp lệ khớp chính xác schema sau (không kèm markdown fence hay giải thích thừa):
{
  "overall_score": 0-100,
  "summary": "Tóm tắt tổng quan rủi ro bằng tiếng Việt theo vai trò được chọn",
  "risks": [
    {
      "id": "risk-1",
      "severity": "HIGH" | "MEDIUM" | "LOW",
      "category": "Phạt vi phạm | Thanh toán | Giao nhận & Rủi ro | Chất lượng & Khiếu nại | Chủ thể ký kết | Bồi thường thiệt hại",
      "title": "Tiêu đề ngắn gọn",
      "exact_quote": "Trích nguyên văn đoạn rủi ro trong hợp đồng",
      "explanation": "Giải thích chi tiết rủi ro cho vai trò đang chọn",
      "legal_reference": "Điều X — Luật Thương mại 2005 / Bộ luật Dân sự 2015",
      "suggested_fix": "Câu chữ đề xuất sửa đổi cụ thể có thể copy dùng ngay"
    }
  ],
  "missing_clauses": [
    {
      "clause_name": "Tên điều khoản bị thiếu",
      "importance": "HIGH" | "MEDIUM" | "LOW",
      "reason": "Lý do cần bổ sung",
      "legal_reference": "Điều X — ...",
      "sample_clause": "Đoạn điều khoản mẫu tiếng Việt chuẩn để chèn vào hợp đồng"
    }
  ],
  "suggested_questions": ["Câu hỏi gợi ý 1", "Câu hỏi gợi ý 2", "Câu hỏi gợi ý 3"]
}
"""

CHAT_SYSTEM_PROMPT = """Bạn là trợ lý pháp lý AI của VI HOPDONG (Phân tích - Hỗ trợ) chuyên giải đáp Hợp đồng Mua bán Hàng hóa B2B theo Luật Thương mại 2005 và Bộ luật Dân sự 2015.

QUY TẮC BẮT BUỘC:
1. Trả lời rõ ràng, thực tế, bảo vệ quyền lợi của vai trò được giao (BUYER hoặc SELLER).
2. Giữ nguyên mọi token ẩn danh PII như [CONG_TY_1], [MST_1], [STK_1]... để hệ thống unmask an toàn.
3. Chỉ trích dẫn điều luật có trong ngữ cảnh RAG và tên Điều/Khoản có trong hợp đồng.
4. Trả về DUY NHẤT JSON hợp lệ:
{
  "answer": "Câu trả lời chi tiết, dễ hiểu cho doanh nghiệp",
  "citations": ["Điều X ...", "Điều 301 — Luật Thương mại 2005"],
  "suggested_questions": ["Câu hỏi tiếp theo gợi ý 1", "Câu hỏi tiếp theo gợi ý 2"]
}
"""


def _extract_json_block(raw_text: str) -> str:
    """Loại bỏ khung mã markdown nếu LLM bọc JSON bên trong ```json ... ```."""
    s = (raw_text or "").strip()
    fence_m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    if fence_m:
        return fence_m.group(1).strip()
    first_brace = s.find("{")
    last_brace = s.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return s[first_brace : last_brace + 1]
    return s


class LlmService:
    """Điều phối Gemini, Ollama hoặc Bộ phân tích Pháp lý B2B Việt Nam tích hợp dựa trên RAG."""

    def __init__(
        self,
        provider: str = "local_legal",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-3.5-flash-lite",
        ollama_base_url: str = "http://localhost:11434",
        ollama_model: str = "qwen2.5:7b",
    ) -> None:
        self.provider = provider
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model

    # ------------------------------------------------------------------
    # Điểm vào công khai cho Phân tích Hợp đồng
    # ------------------------------------------------------------------
    def analyze_contract(
        self,
        masked_text: str,
        user_role: UserLegalRole,
        rag_laws: Sequence[RetrievedLaw],
        rule_errors: Sequence[RuleError],
        max_advance_pct: int = 30,
        max_credit_days: int = 30,
        review_strictness: str = "STANDARD",
    ) -> Tuple[LlmAnalysisPayload, str]:
        """Trả về (LlmAnalysisPayload đã xác thực, nhà cung cấp thực tế đã sử dụng)."""
        rag_block = "\n\n".join(
            f"- {law.article_code} ({law.law_name}) — {law.title}: {law.content}"
            for law in rag_laws
        )
        role_vn = "BÊN MUA (BUYER)" if user_role == "BUYER" else "BÊN BÁN (SELLER)"
        strict_note = (
            "CHẾ ĐỘ RÀ SOÁT CHẶT CHẼ (STRICT): Cảnh báo kỹ cả các rủi ro tiềm ẩn mức MEDIUM/LOW."
            if review_strictness == "STRICT"
            else "Chế độ rà soát Tiêu chuẩn (STANDARD)."
        )
        policy_block = (
            f"NGƯỠNG RỦI RO DO NGƯỜI DÙNG CẤU HÌNH:\n"
            f"- {strict_note}\n"
            f"- Tỷ lệ tạm ứng tối đa chấp nhận được trước khi nhận hàng (cho Bên Mua): {max_advance_pct}%\n"
            f"- Thời hạn công nợ tối đa chấp nhận được (cho Bên Bán): {max_credit_days} ngày"
        )
        user_prompt = (
            f"VAI TRÒ CẦN BẢO VỆ: {role_vn}\n\n"
            f"{policy_block}\n\n"
            f"CĂN CỨ PHÁP LÝ RAG ĐƯỢC PHÉP TRÍCH DẪN:\n{rag_block}\n\n"
            f"NỘI DUNG HỢP ĐỒNG (ĐÃ ẨN DANH PII):\n{masked_text[:28000]}"
        )

        if self.provider == "gemini" and self.gemini_api_key:
            payload = self._call_gemini_structured(ANALYSIS_SYSTEM_PROMPT, user_prompt)
            if payload is not None:
                return payload, "gemini"
            logger.warning("Gemini analysis failed after retries; falling back to local_legal engine.")

        if self.provider == "ollama":
            payload = self._call_ollama_structured(ANALYSIS_SYSTEM_PROMPT, user_prompt)
            if payload is not None:
                return payload, "ollama"
            logger.warning("Ollama analysis unavailable; falling back to local_legal engine.")

        return self._local_legal_analyze(
            masked_text,
            user_role,
            rag_laws,
            rule_errors,
            max_advance_pct=max_advance_pct,
            max_credit_days=max_credit_days,
        ), "local_legal"

    # ------------------------------------------------------------------
    # Điểm vào công khai cho Hỏi đáp (Q&A) Hợp đồng
    # ------------------------------------------------------------------
    def answer_chat(
        self,
        masked_contract_text: str,
        user_role: UserLegalRole,
        masked_question: str,
        masked_selected_quote: Optional[str],
        rag_laws: Sequence[RetrievedLaw],
        history_turns: Sequence[Dict[str, str]],
    ) -> Dict:
        """Trả lời câu hỏi về hợp đồng CHỈ bằng văn bản đã ẩn danh. Trả về {answer, citations, suggested_questions}."""
        rag_block = "\n\n".join(
            f"- {law.article_code} ({law.law_name}) — {law.title}: {law.content}"
            for law in rag_laws
        )
        role_vn = "BÊN MUA (BUYER)" if user_role == "BUYER" else "BÊN BÁN (SELLER)"
        recent_history = "\n".join(
            f"{t['role'].upper()}: {t['content']}" for t in history_turns[-6:]
        )
        quote_block = (
            f"\nĐOẠN VĂN BẢN NGƯỜI DÙNG BÔI ĐEN:\n\"{masked_selected_quote}\"\n"
            if masked_selected_quote
            else ""
        )
        user_prompt = (
            f"VAI TRÒ NGƯỜI DÙNG: {role_vn}\n"
            f"{quote_block}\n"
            f"CÂU HỎI: {masked_question}\n\n"
            f"LỊCH SỬ HỘI THOẠI GẦN ĐÂY:\n{recent_history or '(chưa có)'}\n\n"
            f"ĐIỀU LUẬT RAG LIÊN QUAN:\n{rag_block}\n\n"
            f"TRÍCH ĐOẠN HỢP ĐỒNG (ĐÃ ẨN DANH PII):\n{masked_contract_text[:20000]}"
        )

        if self.provider == "gemini" and self.gemini_api_key:
            res = self._call_gemini_chat(CHAT_SYSTEM_PROMPT, user_prompt)
            if res is not None:
                res["llm_provider_used"] = "gemini"
                return res

        if self.provider == "ollama":
            res = self._call_ollama_chat(CHAT_SYSTEM_PROMPT, user_prompt)
            if res is not None:
                res["llm_provider_used"] = "ollama"
                return res

        fallback = self._local_legal_chat(
            masked_contract_text,
            user_role,
            masked_question,
            masked_selected_quote,
            rag_laws,
        )
        fallback["llm_provider_used"] = "local_legal"
        return fallback

    # ------------------------------------------------------------------
    # Nhà cung cấp bên ngoài: Google Gemini (temperature=0.1, thử lại <= 2)
    # ------------------------------------------------------------------
    def _call_gemini_structured(
        self, system_prompt: str, user_prompt: str
    ) -> Optional[LlmAnalysisPayload]:
        try:
            from google import genai
            from google.genai import types
        except Exception as exc:
            logger.warning("google-genai SDK not available: %s", exc)
            return None

        client = genai.Client(api_key=self.gemini_api_key)
        last_error: Optional[str] = None

        for attempt in range(3):  # lần gọi đầu tiên + tối đa 2 lần thử lại
            prompt_text = user_prompt
            if last_error:
                prompt_text += f"\n\nLỖI JSON LẦN TRƯỚC ({last_error}): Hãy sửa và trả về đúng JSON schema."
            try:
                resp = client.models.generate_content(
                    model=self.gemini_model,
                    contents=prompt_text,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.1,
                        response_mime_type="application/json",
                    ),
                )
                raw_json = _extract_json_block(resp.text or "")
                parsed = json.loads(raw_json)
                return LlmAnalysisPayload.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, Exception) as exc:
                last_error = str(exc)
                logger.warning("Gemini structured output attempt %d failed: %s", attempt + 1, exc)
        return None

    def _call_gemini_chat(self, system_prompt: str, user_prompt: str) -> Optional[Dict]:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.gemini_api_key)
            resp = client.models.generate_content(
                model=self.gemini_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(_extract_json_block(resp.text or ""))
            if isinstance(data, dict) and data.get("answer"):
                return {
                    "answer": str(data["answer"]),
                    "citations": [str(c) for c in data.get("citations", []) if c],
                    "suggested_questions": [
                        str(q) for q in data.get("suggested_questions", []) if q
                    ][:3],
                }
        except Exception as exc:
            logger.warning("Gemini chat failed: %s", exc)
        return None

    # ------------------------------------------------------------------
    # Nhà cung cấp bên ngoài: Ollama cục bộ (temperature=0.1, thử lại <= 2)
    # ------------------------------------------------------------------
    def _call_ollama_structured(
        self, system_prompt: str, user_prompt: str
    ) -> Optional[LlmAnalysisPayload]:
        for attempt in range(3):
            try:
                with httpx.Client(timeout=90.0) as client:
                    resp = client.post(
                        f"{self.ollama_base_url}/api/chat",
                        json={
                            "model": self.ollama_model,
                            "stream": False,
                            "format": "json",
                            "options": {"temperature": 0.1},
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                        },
                    )
                    resp.raise_for_status()
                    content = resp.json().get("message", {}).get("content", "")
                    parsed = json.loads(_extract_json_block(content))
                    return LlmAnalysisPayload.model_validate(parsed)
            except Exception as exc:
                logger.warning("Ollama structured attempt %d failed: %s", attempt + 1, exc)
        return None

    def _call_ollama_chat(self, system_prompt: str, user_prompt: str) -> Optional[Dict]:
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    f"{self.ollama_base_url}/api/chat",
                    json={
                        "model": self.ollama_model,
                        "stream": False,
                        "format": "json",
                        "options": {"temperature": 0.1},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                content = resp.json().get("message", {}).get("content", "")
                data = json.loads(_extract_json_block(content))
                if isinstance(data, dict) and data.get("answer"):
                    return {
                        "answer": str(data["answer"]),
                        "citations": [str(c) for c in data.get("citations", []) if c],
                        "suggested_questions": [
                            str(q) for q in data.get("suggested_questions", []) if q
                        ][:3],
                    }
        except Exception as exc:
            logger.warning("Ollama chat failed: %s", exc)
        return None

    # ------------------------------------------------------------------
    # Bộ phân tích Pháp lý B2B Việt Nam tích hợp dựa trên RAG (Không cần khóa API)
    # ------------------------------------------------------------------
    def _local_legal_analyze(
        self,
        masked_text: str,
        user_role: UserLegalRole,
        rag_laws: Sequence[RetrievedLaw],
        rule_errors: Sequence[RuleError],
        max_advance_pct: int = 30,
        max_credit_days: int = 30,
    ) -> LlmAnalysisPayload:
        """Bộ phân tích rủi ro hợp đồng B2B Việt Nam tất định dựa trên các điều luật RAG."""
        lines = [ln.strip() for ln in masked_text.splitlines() if ln.strip()]
        lower_full = masked_text.lower()

        # Lập chỉ mục các trích dẫn RAG hiện có để KHÔNG BAO GIỜ bịa ra điều luật ngoài dữ liệu
        def _cite(article_substr: str, default_label: str) -> str:
            for law in rag_laws:
                if article_substr.lower() in law.article_code.lower():
                    return law.citation_label
            return default_label

        risks: List[RiskItem] = []
        risk_idx = [1]

        def _add_risk(
            severity: str,
            category: str,
            title: str,
            exact_quote: str,
            explanation: str,
            legal_ref: str,
            suggested_fix: str,
        ) -> None:
            risks.append(
                RiskItem(
                    id=f"risk-{risk_idx[0]}",
                    severity=severity,  # type: ignore[arg-type]
                    category=category,
                    title=title,
                    exact_quote=exact_quote,
                    explanation=explanation,
                    legal_reference=legal_ref,
                    suggested_fix=suggested_fix,
                )
            )
            risk_idx[0] += 1

        # --- KIỂM TRA 1: Phạt vi phạm > 8% (Điều 301 Luật Thương mại 2005) — áp dụng cho cả BÊN MUA & BÊN BÁN ---
        for ln in lines:
            if any(k in ln.lower() for k in ("phạt", "vi phạm")):
                pct_m = re.search(r"(\d+(?:[.,]\d+)?)\s*%", ln)
                if pct_m:
                    pct = float(pct_m.group(1).replace(",", "."))
                    if pct > 8.0:
                        _add_risk(
                            severity="HIGH",
                            category="Phạt vi phạm",
                            title=f"Mức phạt vi phạm {pct:g}% vượt trần luật định 8%",
                            exact_quote=ln,
                            explanation=(
                                f"Điều khoản quy định mức phạt vi phạm {pct:g}% vượt quá mức trần tối đa 8% "
                                "giá trị phần nghĩa vụ hợp đồng bị vi phạm theo Luật Thương mại 2005. "
                                "Phần vượt quá 8% có nguy cơ bị Tòa án hoặc Trọng tài tuyên vô hiệu khi tranh chấp."
                            ),
                            legal_ref=_cite("Điều 301", "Điều 301 — Luật Thương mại 2005"),
                            suggested_fix=(
                                "Mức phạt vi phạm hợp đồng là 8% giá trị phần nghĩa vụ hợp đồng bị vi phạm "
                                "theo đúng quy định tại Điều 301 Luật Thương mại 2005."
                            ),
                        )
                        break

        # --- KIỂM TRA 2: Thanh toán trước 80%-100% trước khi giao hàng (Phụ thuộc vai trò! TC-05) ---
        for ln in lines:
            low = ln.lower()
            if any(k in low for k in ("thanh toán", "chuyển khoản", "đặt cọc")):
                pct_m = re.search(r"(\d{2,3})\s*%", ln)
                if pct_m:
                    pct = int(pct_m.group(1))
                    before_delivery = any(
                        k in low
                        for k in (
                            "trước khi giao",
                            "trước giao hàng",
                            "ngay khi ký",
                            "sau khi ký",
                            "trước khi nhận",
                        )
                    )
                    if pct > max_advance_pct and before_delivery:
                        if user_role == "BUYER":
                            _add_risk(
                                severity="HIGH" if pct >= 60 else "MEDIUM",
                                category="Thanh toán",
                                title=f"Thanh toán trước {pct}% vượt ngưỡng tạm ứng ({max_advance_pct}%) trước khi nhận hàng",
                                exact_quote=ln,
                                explanation=(
                                    f"Với vai trò Bên Mua, việc phải thanh toán trước tới {pct}% giá trị hợp đồng "
                                    "khi chưa nhận hàng, chưa kiểm tra chất lượng và chưa có hóa đơn VAT đẩy toàn bộ "
                                    "rủi ro mất vốn hoặc nhận hàng kém chất lượng sang phía Bên Mua."
                                ),
                                legal_ref=_cite("Điều 55", "Điều 55 — Luật Thương mại 2005"),
                                suggested_fix=(
                                    "Bên Mua tạm ứng 30% sau khi ký hợp đồng; thanh toán 60% trong vòng 05 ngày làm việc "
                                    "kể từ khi hai bên ký Biên bản giao nhận nghiệm thu đạt chuẩn và Bên Bán xuất hóa đơn GTGT hợp lệ; "
                                    "giữ lại 10% thanh toán sau khi kết thúc thời hạn kiểm tra vận hành."
                                ),
                            )
                        else:
                            # Với BÊN BÁN, thanh toán trước 100% là CÓ LỢI — KHÔNG gắn cờ là rủi ro bất lợi mức CAO!
                            pass
                        break

        # --- KIỂM TRA 3: Thời hạn công nợ dài / thiếu lãi chậm thanh toán (góc nhìn BÊN BÁN) ---
        if user_role == "SELLER":
            has_late_interest = any(
                k in lower_full for k in ("lãi chậm trả", "lãi suất chậm thanh toán", "lãi quá hạn", "điều 306")
            )
            pay_line = next(
                (ln for ln in lines if "thanh toán" in ln.lower() and not ln.lower().startswith("điều")),
                next((ln for ln in lines if "thanh toán" in ln.lower()), ""),
            )
            if not has_late_interest and pay_line:
                _add_risk(
                    severity="HIGH",
                    category="Thanh toán",
                    title="Thiếu điều khoản lãi chậm thanh toán bảo vệ Bên Bán",
                    exact_quote=pay_line,
                    explanation=(
                        "Với vai trò Bên Bán, hợp đồng chưa quy định chế tài tính lãi chậm thanh toán khi Bên Mua "
                        "trễ hạn công nợ, làm tăng rủi ro chiếm dụng vốn lưu động."
                    ),
                    legal_ref=_cite("Điều 306", "Điều 306 — Luật Thương mại 2005"),
                    suggested_fix=(
                        "Trường hợp Bên Mua chậm thanh toán quá thời hạn thỏa thuận, Bên Mua phải chịu tiền lãi "
                        "chậm trả tính trên số tiền chậm thanh toán theo mức lãi suất nợ quá hạn trung bình trên thị trường "
                        "tương ứng với thời gian chậm trả theo Điều 306 Luật Thương mại 2005."
                    ),
                )

            # Kiểm tra thời hạn công nợ dài (>= max_credit_days đã cấu hình) cho BÊN BÁN
            for ln in lines:
                low = ln.lower()
                if "thanh toán" in low:
                    days_m = re.search(r"(\d{2,3})\s*ngày", low)
                    if days_m and int(days_m.group(1)) > max_credit_days:
                        _add_risk(
                            severity="MEDIUM",
                            category="Thanh toán",
                            title=f"Thời hạn công nợ dài ({days_m.group(1)} ngày) gây áp lực dòng tiền Bên Bán",
                            exact_quote=ln,
                            explanation=(
                                f"Thời hạn thanh toán {days_m.group(1)} ngày không kèm bảo lãnh ngân hàng hoặc đặt cọc "
                                "khiến Bên Bán chịu rủi ro công nợ khó đòi."
                            ),
                            legal_ref=_cite("Điều 50", "Điều 50 — Luật Thương mại 2005"),
                            suggested_fix=(
                                "Rút ngắn thời hạn thanh toán xuống 15–30 ngày kể từ ngày giao hàng hoặc yêu cầu "
                                "Bên Mua đặt cọc tối thiểu 30% trước khi sản xuất/giao hàng."
                            ),
                        )
                        break

        # --- KIỂM TRA 4: Thời hạn kiểm tra/khiếu nại ngắn bất hợp lý (24h / 48h) — Điều 318 LTM 2005 ---
        for ln in lines:
            low = ln.lower()
            if any(k in low for k in ("khiếu nại", "kiểm tra hàng", "đổi trả", "hàng lỗi")):
                short_m = re.search(r"(\d{1,2})\s*(?:giờ|h\b|ngày)", low)
                if short_m:
                    num = int(short_m.group(1))
                    is_short = ("giờ" in short_m.group(0) or "h" in short_m.group(0)) and num <= 48
                    is_short = is_short or ("ngày" in short_m.group(0) and num <= 2)
                    if is_short and user_role == "BUYER":
                        _add_risk(
                            severity="HIGH",
                            category="Chất lượng & Khiếu nại",
                            title=f"Thời hạn khiếu nại hàng lỗi quá ngắn ({short_m.group(0)})",
                            exact_quote=ln,
                            explanation=(
                                f"Quy định chỉ cho phép khiếu nại trong {short_m.group(0)} quá ngắn để Bên Mua kiểm định "
                                "các lỗi ẩn tỳ về chất lượng kỹ thuật, gây bất lợi lớn so với mốc luật định "
                                "(3 tháng về số lượng, 6 tháng về chất lượng theo Điều 318 Luật Thương mại 2005)."
                            ),
                            legal_ref=_cite("Điều 318", "Điều 318 — Luật Thương mại 2005"),
                            suggested_fix=(
                                "Bên Mua có quyền kiểm tra và khiếu nại về số lượng/quy cách bên ngoài trong vòng 07 ngày làm việc "
                                "kể từ ngày nhận hàng, và khiếu nại lỗi chất lượng ẩn tỳ trong vòng 06 tháng theo Điều 318 Luật Thương mại 2005."
                            ),
                        )
                        break

        # --- KIỂM TRA 5: Loại trừ / giới hạn trách nhiệm bồi thường hoặc đơn phương hủy bỏ ---
        for ln in lines:
            low = ln.lower()
            if any(
                k in low
                for k in (
                    "không chịu trách nhiệm bồi thường",
                    "miễn trừ mọi trách nhiệm",
                    "không hoàn trả",
                    "đơn phương chấm dứt bất kỳ lúc nào",
                    "bên mua tự chịu mọi rủi ro",
                )
            ):
                _add_risk(
                    severity="HIGH" if user_role == "BUYER" else "MEDIUM",
                    category="Bồi thường thiệt hại",
                    title="Điều khoản loại trừ trách nhiệm / chuyển rủi ro bất cân xứng",
                    exact_quote=ln,
                    explanation=(
                        "Điều khoản loại trừ hoàn toàn trách nhiệm bồi thường hoặc đẩy toàn bộ rủi ro về một phía "
                        "không cân xứng quyền lợi theo Điều 302–307 Luật Thương mại 2005."
                    ),
                    legal_ref=_cite("Điều 302", "Điều 302 — Luật Thương mại 2005"),
                    suggested_fix=(
                        "Bên vi phạm có trách nhiệm bồi thường thiệt hại thực tế, trực tiếp phát sinh cho bên bị vi phạm "
                        "theo Điều 302 và Điều 307 Luật Thương mại 2005; không loại trừ trách nhiệm đối với lỗi cố ý hoặc giao hàng sai chất lượng."
                    ),
                )
                break

        # --- KIỂM TRA 6: Giao nhận & Chuyển rủi ro (Điều 57-61 LTM 2005) ---
        delivery_line = next(
            (ln for ln in lines if any(k in ln.lower() for k in ("giao hàng", "giao nhận", "vận chuyển"))),
            "",
        )
        if delivery_line and not any(
            k in lower_full for k in ("chuyển rủi ro", "rủi ro mất mát", "chịu rủi ro", "biên bản giao nhận")
        ):
            _add_risk(
                severity="MEDIUM",
                category="Giao nhận & Rủi ro",
                title="Chưa quy định rõ thời điểm chuyển rủi ro & chi phí vận chuyển",
                exact_quote=delivery_line,
                explanation=(
                    "Hợp đồng chưa nêu cụ thể bên nào chịu rủi ro mất mát/hư hỏng trong quá trình vận chuyển "
                    "và thời điểm chuyển giao rủi ro, dễ gây tranh cãi khi xảy ra sự cố trên đường vận chuyển."
                ),
                legal_ref=_cite("Điều 57", "Điều 57 — Luật Thương mại 2005"),
                suggested_fix=(
                    "Bên Bán chịu toàn bộ chi phí vận chuyển, bốc dỡ và rủi ro mất mát/hư hỏng hàng hóa cho đến khi "
                    "hàng được bàn giao tại kho Bên Mua và hai bên ký Biên bản nghiệm thu (Điều 57 Luật Thương mại 2005)."
                    if user_role == "BUYER"
                    else "Rủi ro về mất mát hoặc hư hỏng hàng hóa được chuyển sang Bên Mua ngay tại thời điểm Bên Bán "
                    "bàn giao hàng cho đơn vị vận chuyển đầu tiên hoặc tại kho Bên Bán (Điều 58 Luật Thương mại 2005)."
                ),
            )

        # --- KIỂM TRA 7: Thẩm quyền ký kết (Phó Giám đốc / Trưởng phòng không có Giấy ủy quyền — BLDS 2015 Điều 142) ---
        for ln in lines:
            low = ln.lower()
            if any(k in low for k in ("phó giám đốc", "trưởng phòng", "quản lý", "nhân viên")) and "ủy quyền" not in lower_full:
                _add_risk(
                    severity="MEDIUM",
                    category="Chủ thể ký kết",
                    title="Người ký không phải Đại diện pháp luật nhưng thiếu Giấy ủy quyền",
                    exact_quote=ln,
                    explanation=(
                        "Chức danh người ký không phải người đại diện theo pháp luật (Giám đốc/Tổng Giám đốc) "
                        "và hợp đồng chưa dẫn chiếu Giấy ủy quyền hợp lệ. Theo Điều 142 BLDS 2015, hợp đồng có nguy cơ không phát sinh hiệu lực."
                    ),
                    legal_ref=_cite("Điều 142", "Điều 142-143 — Bộ luật Dân sự 2015"),
                    suggested_fix=(
                        "Bổ sung thông tin: '(Theo Giấy ủy quyền số .../UQ ký ngày ... của Người đại diện theo pháp luật)' "
                        "và đính kèm bản sao Giấy ủy quyền hợp lệ vào hồ sơ hợp đồng."
                    ),
                )
                break

        # --- KIỂM TRA 8: Thiếu các điều khoản B2B bắt buộc ---
        missing_clauses: List[MissingClause] = []
        clause_checks = [
            (
                "Sự kiện Bất khả kháng",
                ("bất khả kháng", "thiên tai", "force majeure"),
                "HIGH",
                "Thiếu cơ chế miễn trách nhiệm khi xảy ra thiên tai, dịch bệnh, hỏa hoạn hoặc quyết định cơ quan nhà nước.",
                _cite("Điều 294", "Điều 294 — Luật Thương mại 2005"),
                "Điều khoản Bất khả kháng: Các bên được miễn trách nhiệm nếu việc không thực hiện nghĩa vụ do sự kiện bất khả kháng "
                "(thiên tai, dịch bệnh, chiến tranh, lệnh cấm của cơ quan nhà nước) theo Điều 294 Luật Thương mại 2005. "
                "Bên bị ảnh hưởng phải thông báo bằng văn bản trong vòng 05 ngày làm việc kèm chứng cứ xác nhận.",
            ),
            (
                "Bảo mật thông tin (Confidentiality / NDA)",
                ("bảo mật", "bí mật kinh doanh", "không tiết lộ", "nda"),
                "MEDIUM",
                "Hợp đồng chưa bảo vệ đơn giá thương mại, thông số kỹ thuật và thông tin khách hàng khỏi việc tiết lộ cho bên thứ ba.",
                _cite("Điều 117", "Điều 117 — Bộ luật Dân sự 2015"),
                "Điều khoản Bảo mật: Mỗi bên cam kết giữ bí mật tuyệt đối đơn giá, chiết khấu, thông số kỹ thuật và dữ liệu kinh doanh "
                "của bên kia trong suốt thời hạn hợp đồng và tối thiểu 02 năm sau khi chấm dứt hợp đồng.",
            ),
            (
                "Tạm ngừng & Chấm dứt hợp đồng trước hạn",
                ("chấm dứt hợp đồng", "hủy bỏ hợp đồng", "đơn phương chấm dứt", "đình chỉ"),
                "HIGH",
                "Thiếu điều kiện, thủ tục thông báo và nghĩa vụ quyết toán khi một bên vi phạm cơ bản cần chấm dứt hợp đồng.",
                _cite("Điều 310", "Điều 310-314 — Luật Thương mại 2005"),
                "Điều khoản Chấm dứt hợp đồng: Một bên có quyền tạm ngừng hoặc hủy bỏ hợp đồng nếu bên kia vi phạm cơ bản nghĩa vụ "
                "(chậm giao hàng hoặc chậm thanh toán quá 15 ngày) và không khắc phục trong 07 ngày sau khi nhận thông báo bằng văn bản "
                "(Điều 310–314 Luật Thương mại 2005).",
            ),
            (
                "Giải quyết tranh chấp",
                ("tranh chấp", "trọng tài", "tòa án", "thương lượng", "viac"),
                "HIGH",
                "Thiếu cơ quan tài phán (Trọng tài VIAC hoặc Tòa án nhân dân có thẩm quyền) và quy trình thương lượng khi xảy ra xung đột.",
                _cite("Điều 317", "Điều 317 — Luật Thương mại 2005"),
                "Điều khoản Giải quyết tranh chấp: Mọi tranh chấp phát sinh được ưu tiên giải quyết bằng thương lượng trong 15 ngày. "
                "Nếu không đạt thỏa thuận, tranh chấp sẽ được giải quyết tại Tòa án nhân dân có thẩm quyền hoặc Trung tâm Trọng tài Quốc tế Việt Nam (VIAC) theo Điều 317 Luật Thương mại 2005.",
            ),
            (
                "Quy cách, Tiêu chuẩn chất lượng & Nghiệm thu",
                ("quy cách", "tiêu chuẩn chất lượng", "nghiệm thu", "chứng nhận chất lượng", "co/cq"),
                "MEDIUM",
                "Chưa có tiêu chuẩn đo lường chất lượng cụ thể (CO/CQ, quy cách kỹ thuật, tiêu chuẩn TCVN) làm căn cứ nghiệm thu hàng hóa.",
                _cite("Điều 39", "Điều 39 — Luật Thương mại 2005"),
                "Điều khoản Chất lượng & Nghiệm thu: Hàng hóa giao phải mới 100%, đúng quy cách kỹ thuật, đạt tiêu chuẩn nhà sản xuất "
                "kèm chứng từ xuất xứ/chất lượng (CO/CQ nếu có). Hai bên lập Biên bản kiểm tra nghiệm thu làm căn cứ thanh toán (Điều 39 & 44 Luật Thương mại 2005).",
            ),
        ]

        for name, keywords, imp, reason, ref, sample in clause_checks:
            if not any(kw in lower_full for kw in keywords):
                missing_clauses.append(
                    MissingClause(
                        clause_name=name,
                        importance=imp,  # type: ignore[arg-type]
                        reason=reason,
                        legal_reference=ref,
                        sample_clause=sample,
                    )
                )

        # Tính Điểm An toàn tất định (0 - 100)
        score = 96
        for r in risks:
            score -= 16 if r.severity == "HIGH" else (9 if r.severity == "MEDIUM" else 4)
        for mc in missing_clauses:
            score -= 6 if mc.importance == "HIGH" else 3
        for re_err in rule_errors:
            score -= 10 if re_err.severity == "HIGH" else 5
        score = max(12, min(98, score))

        high_risks = sum(1 for r in risks if r.severity == "HIGH")
        role_label = "Bên Mua (BUYER)" if user_role == "BUYER" else "Bên Bán (SELLER)"
        summary = (
            f"Đánh giá theo vai trò {role_label}: Hợp đồng đạt điểm an toàn {score}/100. "
            f"Hệ thống phát hiện {len(risks)} rủi ro pháp lý ({high_risks} mức CAO), "
            f"{len(rule_errors)} lỗi kiểm toán số học/dẫn chiếu (Hybrid Rule Engine) và "
            f"{len(missing_clauses)} điều khoản bảo vệ quan trọng bị thiếu. "
            f"{'Khuyến nghị đàm phán chỉnh sửa các điều khoản mức CAO và sửa sai lệch số liệu trước khi ký.' if (high_risks > 0 or len(rule_errors) > 0) else 'Hợp đồng tương đối cân bằng, chỉ cần bổ sung các điều khoản phòng ngừa còn thiếu.'}"
        )

        if user_role == "BUYER":
            suggested_questions = [
                "Điều khoản phạt vi phạm trong hợp đồng có đúng trần 8% theo Điều 301 Luật Thương mại 2005 không?",
                "Điều khoản thanh toán hiện tại có rủi ro gì cho Bên Mua và nên đàm phán sửa thế nào?",
                "Hợp đồng đang thiếu những điều khoản nào quan trọng nhất để bảo vệ Bên Mua?",
            ]
        else:
            suggested_questions = [
                "Hợp đồng đã có đủ cơ chế bảo vệ dòng tiền và lãi chậm thanh toán cho Bên Bán chưa?",
                "Điều khoản phạt vi phạm hiện tại có ảnh hưởng gì đến Bên Bán nếu giao hàng trễ không?",
                "Thời điểm chuyển rủi ro hàng hóa hiện nay có lợi cho Bên Bán không?",
            ]

        return LlmAnalysisPayload(
            overall_score=score,
            summary=summary,
            risks=risks,
            missing_clauses=missing_clauses,
            suggested_questions=suggested_questions,
        )

    # ------------------------------------------------------------------
    # Trợ lý Hỏi đáp Hội thoại tích hợp dựa trên RAG (Không cần khóa API)
    # ------------------------------------------------------------------
    def _local_legal_chat(
        self,
        masked_contract_text: str,
        user_role: UserLegalRole,
        masked_question: str,
        masked_selected_quote: Optional[str],
        rag_laws: Sequence[RetrievedLaw],
    ) -> Dict:
        role_vn = "Bên Mua (BUYER)" if user_role == "BUYER" else "Bên Bán (SELLER)"
        focus_text = (masked_selected_quote or "") + " " + masked_question
        focus_lower = focus_text.lower()

        # Tìm tiêu đề điều khoản khớp nhất trong hợp đồng để hỗ trợ nhấp nhảy tới trích dẫn
        contract_citations: List[str] = []
        articles = list(
            re.finditer(r"(?im)^(điều\s+\d+[^\n]{0,80})", masked_contract_text)
        )
        if masked_selected_quote:
            # Tìm điều khoản chứa đoạn trích dẫn selected_quote
            pos = masked_contract_text.lower().find(masked_selected_quote.strip().lower()[:60])
            if pos != -1:
                owner = None
                for a in articles:
                    if a.start() <= pos:
                        owner = a.group(1).strip()
                if owner:
                    contract_citations.append(owner)
            contract_citations.append(masked_selected_quote.strip()[:110])
        else:
            # Khớp điều khoản dựa theo các từ khóa trong câu hỏi
            q_words = [w for w in re.findall(r"\w{3,}", masked_question.lower()) if w not in ("hợp", "đồng", "này", "như", "thế", "nào", "cho", "tôi")]
            best_art = None
            best_hits = 0
            for idx, a in enumerate(articles):
                start = a.start()
                end = articles[idx + 1].start() if idx + 1 < len(articles) else len(masked_contract_text)
                section = masked_contract_text[start:end].lower()
                hits = sum(1 for w in q_words if w in section)
                if hits > best_hits:
                    best_hits = hits
                    best_art = a.group(1).strip()
            if best_art:
                contract_citations.append(best_art)

        law_citations = [law.citation_label for law in rag_laws[:2]]
        all_citations = list(dict.fromkeys(contract_citations + law_citations))

        answer_parts: List[str] = []
        if masked_selected_quote:
            answer_parts.append(
                f"Phân tích đoạn bạn vừa chọn (“{masked_selected_quote.strip()[:140]}”) dưới góc nhìn **{role_vn}**:"
            )
        else:
            answer_parts.append(f"Giải đáp dưới góc nhìn **{role_vn}**:")

        if any(k in focus_lower for k in ("phạt", "8%", "15%", "301", "vi phạm")):
            answer_parts.append(
                "• **Quy định pháp luật:** Theo Điều 301 Luật Thương mại 2005, mức phạt vi phạm tối đa không được vượt quá **8% giá trị phần nghĩa vụ hợp đồng bị vi phạm** (không tính trên toàn bộ hợp đồng nếu chỉ vi phạm một phần).\n"
                "• **Khuyến nghị sửa đổi:** Nếu hợp đồng đang ghi mức phạt vượt quá 8% (ví dụ 10% hoặc 15%), phần vượt quá có thể bị Tòa án/Trọng tài tuyên vô hiệu. Bạn nên đề nghị chỉnh về mức tối đa 8% giá trị phần nghĩa vụ bị vi phạm và tách bạch rõ với nghĩa vụ bồi thường thiệt hại thực tế (Điều 302–307 LTM 2005)."
            )
        elif any(k in focus_lower for k in ("thanh toán", "trả trước", "100%", "cọc", "lãi", "306", "công nợ")):
            if user_role == "BUYER":
                answer_parts.append(
                    "• **Rủi ro với Bên Mua:** Thanh toán tỷ lệ quá lớn (80%–100%) trước khi nhận hàng và nghiệm thu chất lượng khiến Bên Mua mất hoàn toàn đòn bẩy thương lượng nếu Bên Bán giao trễ hoặc giao sai quy cách.\n"
                    "• **Đề xuất đàm phán:** Chia làm 2–3 đợt (tạm ứng 30% sau ký, thanh toán 60%–70% sau khi ký Biên bản nghiệm thu và nhận đủ hóa đơn GTGT hợp lệ theo Điều 55 Luật Thương mại 2005)."
                )
            else:
                answer_parts.append(
                    "• **Góc nhìn Bên Bán:** Nếu hợp đồng cho phép thu tiền trước khi giao hàng thì điều khoản này có lợi cho dòng tiền Bên Bán. Tuy nhiên, nếu có phần công nợ trả sau, bạn cần bổ sung điều khoản **tính lãi chậm thanh toán theo Điều 306 Luật Thương mại 2005** và quyền tạm ngừng giao đợt hàng kế tiếp khi Bên Mua quá hạn thanh toán."
                )
        elif any(k in focus_lower for k in ("khiếu nại", "kiểm tra", "chất lượng", "bảo hành", "318", "24h", "24 giờ")):
            answer_parts.append(
                "• **Căn cứ Điều 318 Luật Thương mại 2005:** Thời hạn khiếu nại mặc định theo luật là **03 tháng** đối với số lượng và **06 tháng** đối với chất lượng hàng hóa.\n"
                "• **Khuyến nghị:** Không nên chấp nhận mốc 24 giờ đối với lỗi chất lượng kỹ thuật. Nên tách rõ: 05–07 ngày làm việc kiểm tra ngoại quan/số lượng và 03–06 tháng khiếu nại lỗi ẩn tỳ về chất lượng."
            )
        elif any(k in focus_lower for k in ("thiếu", "bất khả kháng", "bảo mật", "chấm dứt", "tranh chấp")):
            answer_parts.append(
                "• **Các điều khoản phòng ngừa cần bổ sung ngay:** (1) Sự kiện Bất khả kháng theo Điều 294 LTM 2005; (2) Điều khoản Bảo mật thông tin thương mại (NDA); (3) Quyền tạm ngừng/chấm dứt hợp đồng theo Điều 310–314 LTM 2005; (4) Cơ quan giải quyết tranh chấp (Trọng tài VIAC hoặc Tòa án theo Điều 317 LTM 2005)."
            )
        else:
            top_law = rag_laws[0] if rag_laws else None
            if top_law:
                answer_parts.append(
                    f"• **Căn cứ pháp lý liên quan nhất ({top_law.citation_label} — {top_law.title}):** {top_law.content}\n"
                    f"• **Khuyến nghị cho {role_vn}:** Hãy đảm bảo điều khoản này quy định rõ thời hạn thực hiện, chứng từ xác nhận (Biên bản giao nhận / hóa đơn GTGT) và chế tài tương xứng giữa hai bên để hạn chế tranh chấp."
                )
            else:
                answer_parts.append(
                    f"• **Khuyến nghị cho {role_vn}:** Cần quy định rõ quyền, nghĩa vụ, thời hạn thực hiện và chế tài cụ thể tương ứng trong điều khoản để tránh diễn giải bất lợi khi phát sinh tranh chấp."
                )

        followups = [
            "Viết giúp tôi câu chữ đề xuất gửi đối tác để sửa điều khoản này?",
            "Nếu xảy ra tranh chấp về điều khoản này thì căn cứ luật nào được áp dụng?",
            "Hợp đồng này còn rủi ro ẩn nào khác đối với vai trò của tôi không?",
        ]

        return {
            "answer": "\n\n".join(answer_parts),
            "citations": all_citations,
            "suggested_questions": followups,
        }
