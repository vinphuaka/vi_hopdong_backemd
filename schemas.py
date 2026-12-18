"""Các Pydantic v2 Schema — Đồng bộ chặt chẽ theo tài liệu docs/02_api_contract.md."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field

# ---------------------------------------------------------------------------
# Schema xác thực (Auth)
# ---------------------------------------------------------------------------


class UserRegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(default="", max_length=120)


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class FirebaseAuthRequest(BaseModel):
    id_token: str = Field(..., min_length=20, max_length=8192)


ALL_PII_TYPES = ["CONG_TY", "MST", "STK", "CCCD", "SDT", "EMAIL", "DIA_CHI", "DAI_DIEN"]


class UserSettingsModel(BaseModel):
    default_role: Literal["BUYER", "SELLER"] = "BUYER"
    default_pii_mask: bool = True
    pii_enabled_types: List[str] = Field(default_factory=lambda: list(ALL_PII_TYPES))
    pii_custom_keywords: List[str] = Field(default_factory=list, max_length=30)
    default_vat_rate: Literal[8, 10] = 10
    max_advance_pct: int = Field(default=30, ge=10, le=90)
    max_credit_days: int = Field(default=30, ge=7, le=180)
    review_strictness: Literal["STANDARD", "STRICT"] = "STANDARD"
    retention_days: Literal[0, 7, 30] = 0


class UserProfileUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(default="", max_length=30)
    job_title: str = Field(default="", max_length=120)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=6, max_length=128)


class DeleteAccountRequest(BaseModel):
    confirm_email: EmailStr


class AdminAiSettingsOut(BaseModel):
    llm_provider: Literal["gemini", "ollama", "local_legal"]
    gemini_model: str
    ollama_model: str
    ocr_enabled: bool
    gemini_configured: bool


class AdminAiSettingsUpdate(BaseModel):
    llm_provider: Optional[Literal["gemini", "ollama", "local_legal"]] = None
    gemini_model: Optional[str] = Field(default=None, min_length=3, max_length=80)
    ollama_model: Optional[str] = Field(default=None, min_length=2, max_length=80)
    ocr_enabled: Optional[bool] = None


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    full_name: str
    phone: str = ""
    job_title: str = ""
    role: Literal["USER", "ADMIN"]
    created_at: Optional[datetime] = None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------------------------------------------------------------------------
# Đối tượng giá trị phân tích (4 lớp kết quả khớp với sơ đồ lớp UML)
# ---------------------------------------------------------------------------

SeverityLevel = Literal["HIGH", "MEDIUM", "LOW"]
UserLegalRole = Literal["BUYER", "SELLER"]
RuleErrorType = Literal[
    "ARITHMETIC",
    "VAT_MISMATCH",
    "NUMBER_TEXT_MISMATCH",
    "BROKEN_REFERENCE",
    "TIMELINE_CONFLICT",
]


class PiiSummary(BaseModel):
    enabled: bool = True
    total_masked: int = 0
    counts_by_type: Dict[str, int] = Field(default_factory=dict)
    mapping_encrypted: bool = True


class MaskPreviewItem(BaseModel):
    """Một mục đối chiếu token ẩn danh -> giá trị gốc để người dùng kiểm tra trước khi gửi AI."""

    token: str
    entity_type: str
    original: str


class MaskPreviewResponse(BaseModel):
    """Phản hồi xem trước văn bản đã ẩn danh PII (chỉ xử lý cục bộ, chưa gọi LLM)."""

    filename: str
    ocr_used: bool = False
    ocr_engine: Optional[str] = None
    pii_summary: PiiSummary
    masked_text_preview: str
    masked_items: List[MaskPreviewItem] = Field(default_factory=list)
    extra_keywords_applied: List[str] = Field(default_factory=list)


class RiskItem(BaseModel):
    id: str
    severity: SeverityLevel
    category: str
    title: str
    exact_quote: str
    explanation: str
    legal_reference: str
    suggested_fix: str


class MissingClause(BaseModel):
    clause_name: str
    importance: SeverityLevel
    reason: str
    legal_reference: str
    sample_clause: str


class RuleError(BaseModel):
    id: str
    error_type: RuleErrorType
    severity: SeverityLevel
    title: str
    exact_quote: str
    expected_value: str
    actual_value: str
    explanation: str


class LlmAnalysisPayload(BaseModel):
    """Schema chặt chẽ dùng để kiểm định phản hồi JSON có cấu trúc từ LLM."""

    overall_score: int = Field(..., ge=0, le=100)
    summary: str = Field(..., min_length=10)
    risks: List[RiskItem] = Field(default_factory=list)
    missing_clauses: List[MissingClause] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Schema trò chuyện (Chat)
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    selected_quote: Optional[str] = Field(default=None, max_length=4000)


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: Literal["user", "assistant"]
    selected_quote: Optional[str] = None
    content: str
    citations: List[str] = Field(default_factory=list)
    created_at: datetime


class ChatResponse(BaseModel):
    message_id: int
    answer: str
    citations: List[str] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)
    pii_masked: bool = True
    llm_provider_used: str = "local_legal"
    created_at: datetime


# ---------------------------------------------------------------------------
# Phản hồi API phân tích hợp đồng
# ---------------------------------------------------------------------------


class ContractAnalysisResponse(BaseModel):
    analysis_id: str
    filename: str
    user_role: UserLegalRole
    ocr_used: bool
    ocr_engine: Optional[str] = None
    llm_provider_used: str = "local_legal"
    created_at: datetime
    raw_text: str
    masked_text_preview: str
    pii_summary: PiiSummary
    overall_score: int = Field(..., ge=0, le=100)
    summary: str
    risks: List[RiskItem] = Field(default_factory=list)
    missing_clauses: List[MissingClause] = Field(default_factory=list)
    rule_errors: List[RuleError] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)
    chat_messages: List[ChatMessageOut] = Field(default_factory=list)


class ContractHistoryItem(BaseModel):
    analysis_id: str
    filename: str
    user_role: UserLegalRole
    overall_score: int
    ocr_used: bool
    risks_count: int
    rule_errors_count: int
    created_at: datetime


class ContractHistoryResponse(BaseModel):
    items: List[ContractHistoryItem]
    total: int
    limit: int
    offset: int


# ---------------------------------------------------------------------------
# Văn bản pháp luật (Kho tri thức RAG dành cho Admin)
# ---------------------------------------------------------------------------


class LawDocumentIn(BaseModel):
    law_name: str = Field(..., min_length=2, max_length=200)
    article_code: str = Field(..., min_length=2, max_length=80)
    title: str = Field(..., min_length=2, max_length=255)
    content: str = Field(..., min_length=10, max_length=10000)


class LawDocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    law_name: str
    article_code: str
    title: str
    content: str
    updated_by: Optional[str] = None
    updated_at: datetime


class LawDocumentListResponse(BaseModel):
    items: List[LawDocumentOut]
    total: int


class LawUploadResponse(BaseModel):
    law_name: str
    filename: str
    imported_count: int
    updated_count: int
    total_processed: int
    ocr_used: bool = False
    rag_docs_count: int
    items: List[LawDocumentOut]


# ---------------------------------------------------------------------------
# Kiểm tra trạng thái hệ thống (Health Check)
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    db_type: str
    llm_provider: str
    ocr_ready: bool
    ocr_engine: Optional[str] = None
    rag_backend: str
    rag_docs_count: int


# ---------------------------------------------------------------------------
# Schema cho trang quản trị (Admin Console)
# ---------------------------------------------------------------------------


class AdminOverviewResponse(BaseModel):
    total_users: int
    admin_count: int
    user_count: int
    total_analyses: int
    avg_score: int
    ocr_analyses_count: int
    buyer_count: int
    seller_count: int
    high_risks_total: int
    medium_risks_total: int
    low_risks_total: int
    rule_errors_total: int
    total_laws: int
    total_chat_messages: int
    health: HealthResponse


class AdminUserItem(BaseModel):
    id: str
    email: str
    full_name: str
    phone: str = ""
    job_title: str = ""
    role: Literal["USER", "ADMIN"]
    analyses_count: int = 0
    created_at: Optional[datetime] = None


class AdminUserListResponse(BaseModel):
    items: List[AdminUserItem]
    total: int


class AdminUserRoleUpdate(BaseModel):
    role: Literal["USER", "ADMIN"]


class AdminAnalysisItem(BaseModel):
    analysis_id: str
    filename: str
    user_email: str
    user_full_name: str
    user_role: UserLegalRole
    overall_score: int
    ocr_used: bool
    llm_provider_used: str = ""
    risks_count: int
    rule_errors_count: int
    pii_masked_count: int
    created_at: datetime


class AdminAnalysisListResponse(BaseModel):
    items: List[AdminAnalysisItem]
    total: int
