"""Các SQLAlchemy 2.0 ORM Model — Lược đồ ERD chuẩn 3NF gồm 08 bảng:
1. users              — Người dùng và Quản trị viên
2. user_settings      — Cài đặt ẩn danh PII và ngưỡng rà soát cá nhân (1:1 với users)
3. contract_analyses  — Phiên phân tích hợp đồng (1:N với users)
4. risk_findings      — Chi tiết rủi ro pháp lý (1:N với contract_analyses, 0..1:N với law_documents)
5. rule_violations    — Lỗi kiểm tra số liệu & quy tắc độc lập (1:N với contract_analyses)
6. chat_messages      — Lịch sử hỏi đáp AI theo hợp đồng (1:N với contract_analyses)
7. law_documents      — Kho văn bản luật Việt Nam (0..1:N với users)
8. system_configs     — Cấu hình mô hình AI và OCR toàn hệ thống (0..1:N với users)
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database import Base

DEFAULT_MASKED_ENTITY_TYPES = [
    "CONG_TY",
    "MST",
    "STK",
    "CCCD",
    "SDT",
    "EMAIL",
    "DIA_CHI",
    "DAI_DIEN",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


def _default_entity_types() -> list[str]:
    return list(DEFAULT_MASKED_ENTITY_TYPES)


class User(Base):
    """Bảng 1: users — Lưu trữ tài khoản, hồ sơ cá nhân, quyền hạn và nguồn đăng nhập."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    phone: Mapped[str] = mapped_column(String(30), nullable=False, default="")
    job_title: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    settings_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="USER")  # Vai trò: USER | ADMIN
    auth_provider: Mapped[str] = mapped_column(
        String(20), nullable=False, default="LOCAL"
    )  # Phương thức tạo tài khoản: LOCAL | GOOGLE
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    settings_row: Mapped["UserSetting | None"] = relationship(
        "UserSetting", back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    analyses: Mapped[list["ContractAnalysis"]] = relationship(
        "ContractAnalysis", back_populates="user", cascade="all, delete-orphan"
    )
    updated_laws: Mapped[list["LawDocument"]] = relationship(
        "LawDocument", back_populates="updater"
    )
    updated_configs: Mapped[list["SystemConfig"]] = relationship(
        "SystemConfig", back_populates="updater"
    )


class UserSetting(Base):
    """Bảng 2: user_settings — Cài đặt ẩn danh PII, từ khóa riêng và ngưỡng rà soát (1:1 với users)."""

    __tablename__ = "user_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), unique=True, index=True, nullable=False
    )
    auto_mask_pii: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    masked_entity_types: Mapped[list] = mapped_column(JSON, nullable=False, default=_default_entity_types)
    custom_keywords: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    default_vat_rate: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    strictness_level: Mapped[str] = mapped_column(String(20), nullable=False, default="STANDARD")
    max_advance_percent: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    max_payment_days: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    auto_delete_days: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    user: Mapped["User"] = relationship("User", back_populates="settings_row")


class ContractAnalysis(Base):
    """Bảng 3: contract_analyses — Lưu thông tin tổng quan từng phiên rà soát hợp đồng."""

    __tablename__ = "contract_analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    user_role: Mapped[str] = mapped_column(String(20), nullable=False)  # Vai trò pháp lý: BUYER | SELLER
    ocr_used: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    masked_text_preview: Mapped[str] = mapped_column(Text, nullable=False)
    pii_mapping_encrypted: Mapped[str] = mapped_column(Text, nullable=False, default="")
    analysis_result_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    overall_score: Mapped[int] = mapped_column(Integer, nullable=False, default=50)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="analyses")
    risk_findings: Mapped[list["RiskFinding"]] = relationship(
        "RiskFinding",
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="RiskFinding.id.asc()",
    )
    rule_violations: Mapped[list["RuleViolation"]] = relationship(
        "RuleViolation",
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="RuleViolation.id.asc()",
    )
    chat_messages: Mapped[list["ChatMessage"]] = relationship(
        "ChatMessage",
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="ChatMessage.created_at.asc()",
    )


class RiskFinding(Base):
    """Bảng 4: risk_findings — Tách chuẩn từng thẻ cảnh báo rủi ro pháp lý liên kết tới kho luật."""

    __tablename__ = "risk_findings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("contract_analyses.id", ondelete="CASCADE"), index=True, nullable=False
    )
    law_document_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("law_documents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    severity: Mapped[str] = mapped_column(String(20), nullable=False)  # HIGH | MEDIUM | LOW
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    exact_quote: Mapped[str] = mapped_column(Text, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    legal_basis: Mapped[str | None] = mapped_column(String(255), nullable=True)
    suggested_revision: Mapped[str] = mapped_column(Text, nullable=False)

    analysis: Mapped["ContractAnalysis"] = relationship("ContractAnalysis", back_populates="risk_findings")
    law_document: Mapped["LawDocument | None"] = relationship("LawDocument", back_populates="risk_findings")


class RuleViolation(Base):
    """Bảng 5: rule_violations — Lưu các lỗi số liệu, thuế suất, số-chữ, dẫn chiếu và mốc thời gian."""

    __tablename__ = "rule_violations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("contract_analyses.id", ondelete="CASCADE"), index=True, nullable=False
    )
    rule_code: Mapped[str] = mapped_column(String(40), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)  # HIGH | MEDIUM | LOW
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    exact_quote: Mapped[str] = mapped_column(Text, nullable=False)
    expected_value: Mapped[str | None] = mapped_column(String(120), nullable=True)
    actual_value: Mapped[str | None] = mapped_column(String(120), nullable=True)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)

    analysis: Mapped["ContractAnalysis"] = relationship("ContractAnalysis", back_populates="rule_violations")


class ChatMessage(Base):
    """Bảng 6: chat_messages — Lưu tuần tự các lượt hội thoại hỏi đáp AI gắn với từng hợp đồng."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("contract_analyses.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # Vai trò tin nhắn: user | assistant
    selected_quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations_json: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    analysis: Mapped["ContractAnalysis"] = relationship("ContractAnalysis", back_populates="chat_messages")


class LawDocument(Base):
    """Bảng 7: law_documents — Kho điều luật Việt Nam phục vụ tra cứu và làm căn cứ RAG."""

    __tablename__ = "law_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    law_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    article_code: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    updated_by: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    updater: Mapped["User | None"] = relationship("User", back_populates="updated_laws")
    risk_findings: Mapped[list["RiskFinding"]] = relationship(
        "RiskFinding", back_populates="law_document"
    )


class SystemConfig(Base):
    """Bảng 8: system_configs — Cấu hình vận hành AI và OCR toàn hệ thống do quản trị viên quản lý."""

    __tablename__ = "system_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    config_key: Mapped[str] = mapped_column(String(60), unique=True, index=True, nullable=False)
    ai_provider: Mapped[str] = mapped_column(String(40), nullable=False, default="auto")
    ai_model: Mapped[str] = mapped_column(String(80), nullable=False, default="gemini-3.5-flash-lite")
    ocr_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    max_upload_mb: Mapped[int] = mapped_column(Integer, nullable=False, default=15)
    updated_by: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    updater: Mapped["User | None"] = relationship("User", back_populates="updated_configs")
