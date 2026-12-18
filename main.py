"""ContractGuard AI — Điểm khởi chạy ứng dụng FastAPI (ContractController).

Triển khai trọn vẹn quy trình rà soát hợp đồng B2B đầu-cuối (End-to-End):
  Tải tệp lên -> Smart Parser/OCR -> Hybrid Rule Engine (văn bản gốc) -> Ẩn danh PII ->
  Truy xuất RAG (ChromaDB) -> Phân tích có cấu trúc bằng LLM -> Khôi phục PII ->
  Mã hóa ánh xạ bằng Fernet & Lưu cơ sở dữ liệu -> Trả về ContractAnalysisResponse
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from auth import (
    auth_rate_limiter,
    client_ip,
    create_access_token,
    get_current_user,
    hash_password,
    require_admin,
    verify_firebase_id_token,
    verify_password,
)
from config import BACKEND_DIR, get_settings
from database import SessionLocal, get_db, init_db
from models import (
    ChatMessage,
    ContractAnalysis,
    LawDocument,
    RiskFinding,
    RuleViolation,
    SystemConfig,
    User,
    UserSetting,
)
from schemas import (
    AdminAiSettingsOut,
    AdminAiSettingsUpdate,
    AdminAnalysisItem,
    AdminAnalysisListResponse,
    AdminOverviewResponse,
    AdminUserItem,
    AdminUserListResponse,
    AdminUserRoleUpdate,
    AuthResponse,
    ChangePasswordRequest,
    ChatMessageOut,
    ChatRequest,
    ChatResponse,
    ContractAnalysisResponse,
    ContractHistoryItem,
    ContractHistoryResponse,
    DeleteAccountRequest,
    FirebaseAuthRequest,
    HealthResponse,
    LawDocumentIn,
    LawDocumentListResponse,
    LawDocumentOut,
    LawUploadResponse,
    MaskPreviewItem,
    MaskPreviewResponse,
    MissingClause,
    PiiSummary,
    RiskItem,
    RuleError,
    UserLegalRole,
    UserLoginRequest,
    UserOut,
    UserProfileUpdateRequest,
    UserRegisterRequest,
    UserSettingsModel,
)
from services.law_importer import parse_law_articles
from services.llm_service import LlmService
from services.parser import DocumentParser
from services.pii_masker import PiiMasker
from services.rag_service import RagService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("contractguard.api")

settings = get_settings()

# Các thể hiện dịch vụ dùng chung (6 dịch vụ cốt lõi khớp với sơ đồ lớp UML)
document_parser = DocumentParser(
    ocr_enabled=settings.ocr_enabled,
    max_upload_bytes=settings.max_upload_bytes,
)
pii_masker = PiiMasker(fernet_key=settings.effective_fernet_key)
from services.rule_engine import RuleEngine  # noqa: E402

rule_engine = RuleEngine()
rag_service = RagService.get_instance(persist_dir=settings.chroma_persist_dir)
llm_service = LlmService(
    provider=settings.effective_llm_provider,
    gemini_api_key=settings.gemini_api_key,
    gemini_model=settings.gemini_model,
    ollama_base_url=settings.ollama_base_url,
    ollama_model=settings.ollama_model,
)


def _sync_rag_from_db(db: Session) -> int:
    rows = db.scalars(select(LawDocument).order_by(LawDocument.id.asc())).all()
    records = [
        {
            "id": row.id,
            "law_name": row.law_name,
            "article_code": row.article_code,
            "title": row.title,
            "content": row.content,
        }
        for row in rows
    ]
    return rag_service.sync_documents(records)


def _upsert_user_setting_row(db: Session, user: User, cfg: UserSettingsModel) -> UserSetting:
    """Đồng bộ cài đặt người dùng sang bảng chuẩn hóa user_settings (quan hệ 1:1 với users)."""
    row = db.scalar(select(UserSetting).where(UserSetting.user_id == user.id))
    if row is None:
        row = UserSetting(user_id=user.id)
        db.add(row)
    row.auto_mask_pii = bool(cfg.default_pii_mask)
    row.masked_entity_types = list(cfg.pii_enabled_types)
    row.custom_keywords = list(cfg.pii_custom_keywords)
    row.default_vat_rate = int(cfg.default_vat_rate)
    row.strictness_level = str(cfg.review_strictness)[:20]
    row.max_advance_percent = int(cfg.max_advance_pct)
    row.max_payment_days = int(cfg.max_credit_days)
    row.auto_delete_days = int(cfg.retention_days)
    return row


def _match_law_document_id(legal_basis: Optional[str], laws: List[LawDocument]) -> Optional[int]:
    """Khớp chuỗi căn cứ pháp lý (vd: 'Điều 301 — Luật Thương mại 2005') với khóa chính bảng law_documents."""
    if not legal_basis or not laws:
        return None
    basis_low = legal_basis.lower()
    art_m = re.search(r"điều\s+\d+[a-z]?", basis_low)
    art_code = art_m.group(0).strip() if art_m else ""
    fallback_id: Optional[int] = None
    for law in laws:
        law_art = (law.article_code or "").strip().lower()
        law_name = (law.law_name or "").strip().lower()
        if art_code and law_art == art_code:
            if law_name and law_name in basis_low:
                return law.id
            if fallback_id is None:
                fallback_id = law.id
    return fallback_id


def _persist_normalized_findings(
    db: Session,
    analysis_id: str,
    risks: List[dict],
    rule_errors: List[dict],
    laws_cache: Optional[List[LawDocument]] = None,
) -> None:
    """Ghi tách chuẩn từng thẻ rủi ro vào risk_findings và lỗi quy tắc vào rule_violations."""
    laws = laws_cache if laws_cache is not None else list(db.scalars(select(LawDocument)).all())
    for r in risks or []:
        legal_ref = str(r.get("legal_reference") or "").strip() or None
        db.add(
            RiskFinding(
                analysis_id=analysis_id,
                law_document_id=_match_law_document_id(legal_ref, laws),
                severity=str(r.get("severity") or "MEDIUM")[:20],
                category=str(r.get("category") or "Khác")[:80],
                title=str(r.get("title") or "")[:255],
                exact_quote=str(r.get("exact_quote") or ""),
                explanation=str(r.get("explanation") or ""),
                legal_basis=legal_ref[:255] if legal_ref else None,
                suggested_revision=str(r.get("suggested_fix") or ""),
            )
        )
    for err in rule_errors or []:
        expected = err.get("expected_value")
        actual = err.get("actual_value")
        db.add(
            RuleViolation(
                analysis_id=analysis_id,
                rule_code=str(err.get("error_type") or "ARITHMETIC")[:40],
                severity=str(err.get("severity") or "HIGH")[:20],
                title=str(err.get("title") or "")[:255],
                exact_quote=str(err.get("exact_quote") or ""),
                expected_value=str(expected)[:120] if expected is not None else None,
                actual_value=str(actual)[:120] if actual is not None else None,
                explanation=str(err.get("explanation") or ""),
            )
        )


def _active_ai_model_name() -> str:
    if llm_service.provider == "gemini":
        return llm_service.gemini_model
    if llm_service.provider == "ollama":
        return llm_service.ollama_model
    return "local_legal"


def _upsert_system_config(db: Session, updated_by: Optional[str] = None) -> SystemConfig:
    """Lưu cấu hình AI và OCR đang kích hoạt vào bảng system_configs."""
    cfg_row = db.scalar(select(SystemConfig).where(SystemConfig.config_key == "active_ai_profile"))
    if cfg_row is None:
        cfg_row = SystemConfig(config_key="active_ai_profile")
        db.add(cfg_row)
    cfg_row.ai_provider = str(llm_service.provider)[:40]
    cfg_row.ai_model = _active_ai_model_name()[:80]
    cfg_row.ocr_enabled = bool(document_parser.ocr_enabled)
    cfg_row.max_upload_mb = int(settings.max_upload_mb)
    if updated_by is not None:
        cfg_row.updated_by = updated_by
    return cfg_row


def _seed_initial_data() -> None:
    """Khởi tạo dữ liệu mẫu, đồng bộ 08 bảng chuẩn 3NF và nạp kho điều luật Việt Nam vào RAG."""
    init_db()
    db = SessionLocal()
    try:
        # 1. Khởi tạo tài khoản Admin
        admin = db.scalar(select(User).where(User.email == settings.admin_email.lower()))
        if admin is None:
            admin = User(
                email=settings.admin_email.lower(),
                password_hash=hash_password(settings.admin_password),
                full_name="Quản trị viên Hệ thống",
                role="ADMIN",
                auth_provider="LOCAL",
            )
            db.add(admin)
            db.flush()

        # 2. Khởi tạo tài khoản người dùng Demo
        demo_user = db.scalar(select(User).where(User.email == settings.demo_user_email.lower()))
        if demo_user is None:
            demo_user = User(
                email=settings.demo_user_email.lower(),
                password_hash=hash_password(settings.demo_user_password),
                full_name="Nguyễn Minh Quân (Demo)",
                role="USER",
                auth_provider="LOCAL",
            )
            db.add(demo_user)
            db.flush()

        # 3. Khởi tạo văn bản pháp luật nếu bảng đang trống
        existing_laws = db.scalars(select(LawDocument).limit(1)).first()
        if existing_laws is None:
            sample_path = BACKEND_DIR / "data" / "laws_sample.json"
            if sample_path.exists():
                sample_laws = json.loads(sample_path.read_text(encoding="utf-8"))
                for item in sample_laws:
                    db.add(
                        LawDocument(
                            law_name=item["law_name"],
                            article_code=item["article_code"],
                            title=item["title"],
                            content=item["content"],
                            source_filename="laws_sample.json",
                            updated_by=admin.id,
                        )
                    )
            db.flush()

        # 4. Đảm bảo mỗi tài khoản đều có đủ bản ghi 1:1 trong bảng user_settings
        all_users = db.scalars(select(User)).all()
        existing_setting_uids = set(db.scalars(select(UserSetting.user_id)).all())
        for usr in all_users:
            if usr.id not in existing_setting_uids:
                _upsert_user_setting_row(db, usr, _get_user_settings(usr))

        # 5. Đảm bảo bảng system_configs có bản ghi cấu hình AI/OCR mặc định
        sys_cfg = db.scalar(select(SystemConfig).where(SystemConfig.config_key == "active_ai_profile"))
        if sys_cfg is None:
            _upsert_system_config(db, updated_by=admin.id)

        # 6. Đồng bộ dữ liệu cũ (backfill) từ analysis_result_json sang risk_findings & rule_violations
        all_laws = list(db.scalars(select(LawDocument)).all())
        all_analyses = db.scalars(select(ContractAnalysis)).all()
        analyses_with_risks = set(db.scalars(select(RiskFinding.analysis_id).distinct()).all())
        analyses_with_rules = set(db.scalars(select(RuleViolation.analysis_id).distinct()).all())
        for rec in all_analyses:
            blob = rec.analysis_result_json or {}
            if not rec.summary and blob.get("summary"):
                rec.summary = str(blob.get("summary") or "")
            if not rec.file_size_bytes and rec.raw_text:
                rec.file_size_bytes = len(rec.raw_text.encode("utf-8"))
            need_risks = rec.id not in analyses_with_risks and bool(blob.get("risks"))
            need_rules = rec.id not in analyses_with_rules and bool(blob.get("rule_errors"))
            if need_risks or need_rules:
                _persist_normalized_findings(
                    db,
                    analysis_id=rec.id,
                    risks=blob.get("risks", []) if need_risks else [],
                    rule_errors=blob.get("rule_errors", []) if need_rules else [],
                    laws_cache=all_laws,
                )

        db.commit()
        count = _sync_rag_from_db(db)
        logger.info("Startup ready: synced %d Vietnamese legal articles into RAG (%s).", count, rag_service.backend_name)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _seed_initial_data()
    yield


app = FastAPI(
    title="VI HOPDONG — Phân tích & Hỗ trợ API",
    version=settings.app_version,
    description=(
        "Hệ thống Web hỗ trợ Rà soát & Phân tích Rủi ro Hợp đồng Mua bán Hàng hóa (B2B) "
        "theo Luật Thương mại 2005 & BLDS 2015 — tích hợp PII Masking (Fernet) & Hybrid Rule Engine."
    ),
    lifespan=lifespan,
)

# Giới hạn CORS theo danh sách origin tường minh từ cấu hình (không bao giờ dùng wildcard '*' khi bật credentials)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# Middleware bổ sung các HTTP header bảo mật
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# Định dạng phản hồi lỗi thống nhất (khớp với docs/02_api_contract.md)
@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    code_map = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        409: "CONFLICT",
        413: "PAYLOAD_TOO_LARGE",
        422: "VALIDATION_ERROR",
        429: "RATE_LIMITED",
    }
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": code_map.get(exc.status_code, "HTTP_ERROR"),
                "message": str(exc.detail),
                "details": None,
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Dữ liệu đầu vào không hợp lệ.",
                "details": exc.errors(),
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "Đã xảy ra lỗi hệ thống nội bộ. Vui lòng thử lại.",
                "details": None,
            }
        },
    )


# ---------------------------------------------------------------------------
# Hàm hỗ trợ: Chuyển đổi bản ghi ORM ContractAnalysis -> ContractAnalysisResponse
# ---------------------------------------------------------------------------
def _serialize_analysis(record: ContractAnalysis) -> ContractAnalysisResponse:
    blob = record.analysis_result_json or {}
    pii_data = blob.get("pii_summary") or {
        "enabled": bool(record.pii_mapping_encrypted),
        "total_masked": 0,
        "counts_by_type": {},
        "mapping_encrypted": bool(record.pii_mapping_encrypted),
    }
    chat_items = [
        ChatMessageOut(
            id=msg.id,
            role=msg.role,  # type: ignore[arg-type]
            selected_quote=msg.selected_quote,
            content=msg.content,
            citations=msg.citations_json or [],
            created_at=msg.created_at,
        )
        for msg in (record.chat_messages or [])
    ]
    return ContractAnalysisResponse(
        analysis_id=record.id,
        filename=record.filename,
        user_role=record.user_role,  # type: ignore[arg-type]
        ocr_used=record.ocr_used,
        ocr_engine=blob.get("ocr_engine"),
        llm_provider_used=blob.get("llm_provider_used", "local_legal"),
        created_at=record.created_at,
        raw_text=record.raw_text,
        masked_text_preview=record.masked_text_preview,
        pii_summary=PiiSummary.model_validate(pii_data),
        overall_score=record.overall_score,
        summary=blob.get("summary", ""),
        risks=[RiskItem.model_validate(r) for r in blob.get("risks", [])],
        missing_clauses=[MissingClause.model_validate(m) for m in blob.get("missing_clauses", [])],
        rule_errors=[RuleError.model_validate(e) for e in blob.get("rule_errors", [])],
        suggested_questions=blob.get("suggested_questions", []),
        chat_messages=chat_items,
    )


# ---------------------------------------------------------------------------
# 1. Kiểm tra trạng thái hệ thống & Endpoint gốc
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check():
    ocr_ready, ocr_engine = document_parser.ocr_status()
    return HealthResponse(
        status="ok",
        db_type=settings.db_type,
        llm_provider=llm_service.provider,
        ocr_ready=ocr_ready,
        ocr_engine=ocr_engine,
        rag_backend=rag_service.backend_name,
        rag_docs_count=rag_service.docs_count,
    )


# ---------------------------------------------------------------------------
# 2. Các endpoint xác thực & quản lý tài khoản
# ---------------------------------------------------------------------------
@app.post("/api/v1/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: UserRegisterRequest, request: Request, db: Session = Depends(get_db)):
    auth_rate_limiter.check(f"reg:{client_ip(request)}")
    normalized_email = payload.email.lower().strip()
    existing = db.scalar(select(User).where(User.email == normalized_email))
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email này đã được đăng ký. Vui lòng đăng nhập.",
        )

    user = User(
        email=normalized_email,
        password_hash=hash_password(payload.password),
        full_name=payload.full_name.strip() or normalized_email.split("@")[0],
        role="USER",
        auth_provider="LOCAL",
    )
    db.add(user)
    db.flush()
    _upsert_user_setting_row(db, user, UserSettingsModel())
    db.commit()
    db.refresh(user)
    token = create_access_token(user)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@app.post("/api/v1/auth/login", response_model=AuthResponse)
def login(payload: UserLoginRequest, request: Request, db: Session = Depends(get_db)):
    auth_rate_limiter.check(f"login:{client_ip(request)}")
    normalized_email = payload.email.lower().strip()
    user = db.scalar(select(User).where(User.email == normalized_email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email hoặc mật khẩu không chính xác.",
        )
    token = create_access_token(user)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@app.post("/api/v1/auth/google", response_model=AuthResponse)
def login_with_google(
    payload: FirebaseAuthRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    """Xác minh Firebase Google ID Token, tạo mới hoặc cập nhật người dùng trong cơ sở dữ liệu (Supabase/SQLite) và cấp JWT của ứng dụng."""
    auth_rate_limiter.check(f"google:{client_ip(request)}")
    claims = verify_firebase_id_token(payload.id_token)
    normalized_email = str(claims["email"]).lower().strip()
    display_name = str(claims.get("name") or "").strip() or normalized_email.split("@")[0]

    user = db.scalar(select(User).where(User.email == normalized_email))
    if user is None:
        user = User(
            email=normalized_email,
            password_hash=hash_password(secrets.token_urlsafe(32)),
            full_name=display_name[:120],
            role="USER",
            auth_provider="GOOGLE",
        )
        db.add(user)
        db.flush()
        _upsert_user_setting_row(db, user, UserSettingsModel())
        db.commit()
        db.refresh(user)
    elif not user.full_name and display_name:
        user.full_name = display_name[:120]
        db.commit()
        db.refresh(user)

    token = create_access_token(user)
    return AuthResponse(access_token=token, user=UserOut.model_validate(user))


@app.get("/api/v1/auth/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    return UserOut.model_validate(current_user)


@app.patch("/api/v1/auth/me", response_model=UserOut)
def update_my_profile(
    payload: UserProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    cleaned_name = payload.full_name.strip()
    if not cleaned_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Họ và tên không được để trống.",
        )
    # Email cố định theo thiết kế và không bao giờ được phép thay đổi tại đây
    current_user.full_name = cleaned_name
    current_user.phone = payload.phone.strip()
    current_user.job_title = payload.job_title.strip()
    db.commit()
    db.refresh(current_user)
    return UserOut.model_validate(current_user)


def _get_user_settings(user: User) -> UserSettingsModel:
    try:
        base_data = dict(user.settings_json or {})
        row = getattr(user, "settings_row", None)
        if row is not None:
            base_data.update(
                {
                    "default_pii_mask": row.auto_mask_pii,
                    "pii_enabled_types": row.masked_entity_types or UserSettingsModel().pii_enabled_types,
                    "pii_custom_keywords": row.custom_keywords or [],
                    "default_vat_rate": row.default_vat_rate,
                    "review_strictness": row.strictness_level,
                    "max_advance_pct": row.max_advance_percent,
                    "max_credit_days": row.max_payment_days,
                    "retention_days": row.auto_delete_days,
                }
            )
        return UserSettingsModel.model_validate(base_data)
    except Exception:
        return UserSettingsModel()


def _prune_expired_history(user: User, db: Session) -> int:
    user_cfg = _get_user_settings(user)
    if user_cfg.retention_days <= 0:
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=user_cfg.retention_days)
    expired = db.scalars(
        select(ContractAnalysis).where(
            ContractAnalysis.user_id == user.id,
            ContractAnalysis.created_at < cutoff,
        )
    ).all()
    count = len(expired)
    if count:
        for row in expired:
            db.delete(row)
        db.commit()
    return count


@app.get("/api/v1/auth/settings", response_model=UserSettingsModel)
def get_my_settings(current_user: User = Depends(get_current_user)):
    return _get_user_settings(current_user)


@app.put("/api/v1/auth/settings", response_model=UserSettingsModel)
def update_my_settings(
    payload: UserSettingsModel,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    cleaned_keywords = []
    seen_kw = set()
    for kw in payload.pii_custom_keywords:
        c = kw.strip()
        if len(c) >= 2 and c.lower() not in seen_kw:
            seen_kw.add(c.lower())
            cleaned_keywords.append(c[:80])
    normalized = payload.model_copy(update={"pii_custom_keywords": cleaned_keywords[:30]})
    current_user.settings_json = normalized.model_dump()
    _upsert_user_setting_row(db, current_user, normalized)
    db.commit()
    db.refresh(current_user)
    _prune_expired_history(current_user, db)
    return normalized


@app.post("/api/v1/auth/change-password")
def change_my_password(
    payload: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(payload.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mật khẩu hiện tại không chính xác.",
        )
    if payload.current_password == payload.new_password:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mật khẩu mới phải khác mật khẩu hiện tại.",
        )
    current_user.password_hash = hash_password(payload.new_password)
    db.commit()
    return {"updated": True, "message": "Đổi mật khẩu thành công."}


@app.delete("/api/v1/auth/me")
def delete_my_account(
    payload: DeleteAccountRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.confirm_email.lower().strip() != current_user.email.lower():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email xác nhận không khớp với tài khoản hiện tại.",
        )
    if current_user.role == "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Không thể tự xóa tài khoản Quản trị viên (ADMIN).",
        )
    db.delete(current_user)
    db.commit()
    return {"deleted": True}


# ---------------------------------------------------------------------------
# 3. Quy trình xem trước ẩn danh & phân tích hợp đồng cốt lõi (FR-01 .. FR-05)
# ---------------------------------------------------------------------------
def _parse_extra_keywords(raw: str) -> List[str]:
    """Tách danh sách từ khóa nhạy cảm bổ sung từ chuỗi JSON hoặc ngăn cách bằng dấu phẩy/xuống dòng."""
    if not raw or not raw.strip():
        return []
    items: List[str] = []
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                items = [str(x) for x in parsed]
        except ValueError:
            items = []
    if not items:
        items = re.split(r"[,;\r\n]+", stripped)
    cleaned: List[str] = []
    seen = set()
    for kw in items:
        val = kw.strip()
        if len(val) >= 2 and val.lower() not in seen:
            seen.add(val.lower())
            cleaned.append(val[:80])
    return cleaned[:50]


def _merge_custom_keywords(base_keywords: List[str], extra_keywords: List[str]) -> List[str]:
    """Gộp từ khóa nhạy cảm mặc định của người dùng với từ khóa bổ sung trong phiên xem trước."""
    merged: List[str] = []
    seen = set()
    for kw in [*(base_keywords or []), *(extra_keywords or [])]:
        val = (kw or "").strip()
        if len(val) >= 2 and val.lower() not in seen:
            seen.add(val.lower())
            merged.append(val)
    return merged[:80]


def _build_mask_preview_items(mapping: dict) -> List[MaskPreviewItem]:
    """Chuyển bảng ánh xạ token -> giá trị gốc thành danh sách đối chiếu có thứ tự cho giao diện xem trước."""
    items: List[MaskPreviewItem] = []
    for token, original in (mapping or {}).items():
        m = re.match(r"^\[([A-Z_]+)_(\d+)\]$", token)
        ent_type = m.group(1) if m else "OTHER"
        items.append(MaskPreviewItem(token=token, entity_type=ent_type, original=original))
    items.sort(key=lambda item: (item.entity_type, len(item.token), item.token))
    return items


@app.post("/api/v1/contracts/preview-mask", response_model=MaskPreviewResponse)
async def preview_contract_mask(
    file: UploadFile = File(...),
    enable_pii_mask: bool = Form(True),
    extra_keywords: str = Form(""),
    current_user: User = Depends(get_current_user),
):
    """Trích xuất và ẩn danh PII cục bộ để người dùng xem trước tệp đã ẩn trước khi gửi lên model AI."""
    content = await file.read()
    filename = Path(file.filename or "contract.docx").name

    try:
        parsed = document_parser.parse(filename, content)
    except ValueError as exc:
        status_code = (
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
            if "vượt quá giới hạn" in str(exc).lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    raw_text = parsed.text.strip()
    if len(raw_text) < 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Không trích xuất được đủ nội dung văn bản từ tệp hợp đồng.",
        )

    user_cfg = _get_user_settings(current_user)
    extra_kw_list = _parse_extra_keywords(extra_keywords)
    merged_keywords = _merge_custom_keywords(user_cfg.pii_custom_keywords, extra_kw_list)

    if enable_pii_mask:
        mask_res = pii_masker.mask_text(
            raw_text,
            enabled_types=user_cfg.pii_enabled_types,
            custom_keywords=merged_keywords,
        )
        return MaskPreviewResponse(
            filename=filename,
            ocr_used=parsed.ocr_used,
            ocr_engine=parsed.ocr_engine,
            pii_summary=PiiSummary(
                enabled=True,
                total_masked=mask_res.total_masked,
                counts_by_type=mask_res.counts_by_type,
                mapping_encrypted=True,
            ),
            masked_text_preview=mask_res.masked_text,
            masked_items=_build_mask_preview_items(mask_res.mapping),
            extra_keywords_applied=extra_kw_list,
        )

    return MaskPreviewResponse(
        filename=filename,
        ocr_used=parsed.ocr_used,
        ocr_engine=parsed.ocr_engine,
        pii_summary=PiiSummary(
            enabled=False,
            total_masked=0,
            counts_by_type={},
            mapping_encrypted=False,
        ),
        masked_text_preview=raw_text,
        masked_items=[],
        extra_keywords_applied=[],
    )


@app.post("/api/v1/contracts/analyze", response_model=ContractAnalysisResponse)
async def analyze_contract(
    file: UploadFile = File(...),
    user_role: UserLegalRole = Form(...),
    enable_pii_mask: bool = Form(True),
    extra_keywords: str = Form(""),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    content = await file.read()
    filename = Path(file.filename or "contract.docx").name

    # Bước 1: Kiểm tra hợp lệ & trích xuất nội dung tài liệu (DOCX / PDF số / Smart OCR)
    try:
        parsed = document_parser.parse(filename, content)
    except ValueError as exc:
        status_code = (
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
            if "vượt quá giới hạn" in str(exc).lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    raw_text = parsed.text.strip()
    if len(raw_text) < 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Không trích xuất được đủ nội dung văn bản từ tệp hợp đồng.",
        )

    # Tải chính sách PII và ngưỡng quy tắc/rủi ro cá nhân hóa của người dùng
    user_cfg = _get_user_settings(current_user)
    extra_kw_list = _parse_extra_keywords(extra_keywords)
    merged_keywords = _merge_custom_keywords(user_cfg.pii_custom_keywords, extra_kw_list)

    # Bước 2A: Hybrid Rule Engine chạy trực tiếp trên văn bản gốc và các bảng có cấu trúc
    rule_errors = rule_engine.audit(
        raw_text,
        tables=parsed.tables,
        default_vat_rate=user_cfg.default_vat_rate,
    )

    # Bước 2B: Ẩn danh PII ưu tiên quyền riêng tư + mã hóa Fernet TRƯỚC mọi lệnh gọi LLM
    if enable_pii_mask:
        mask_res = pii_masker.mask_text(
            raw_text,
            enabled_types=user_cfg.pii_enabled_types,
            custom_keywords=merged_keywords,
        )
        text_for_llm = mask_res.masked_text
        pii_mapping = mask_res.mapping
        encrypted_mapping = mask_res.encrypted_mapping
        pii_summary = PiiSummary(
            enabled=True,
            total_masked=mask_res.total_masked,
            counts_by_type=mask_res.counts_by_type,
            mapping_encrypted=True,
        )
    else:
        text_for_llm = raw_text
        pii_mapping = {}
        encrypted_mapping = ""
        pii_summary = PiiSummary(
            enabled=False,
            total_masked=0,
            counts_by_type={},
            mapping_encrypted=False,
        )

    # Bước 3: Truy xuất RAG từ kho Luật Thương mại & Bộ luật Dân sự Việt Nam
    rag_laws = rag_service.retrieve(text_for_llm[:4000], top_k=8)

    # Bước 4: Phân tích có cấu trúc bằng LLM (chỉ nhận văn bản đã ẩn danh khi bật PII masking)
    llm_payload, provider_used = llm_service.analyze_contract(
        masked_text=text_for_llm,
        user_role=user_role,
        rag_laws=rag_laws,
        rule_errors=rule_errors,
        max_advance_pct=user_cfg.max_advance_pct,
        max_credit_days=user_cfg.max_credit_days,
        review_strictness=user_cfg.review_strictness,
    )

    # Bước 5: Khôi phục các token PII về thực thể doanh nghiệp gốc trong kết quả hiển thị cho người dùng
    unmasked_dict = pii_masker.unmask_object(llm_payload.model_dump(), pii_mapping)
    unmasked_summary = unmasked_dict["summary"]
    unmasked_risks = unmasked_dict["risks"]
    unmasked_missing = unmasked_dict["missing_clauses"]
    unmasked_questions = unmasked_dict["suggested_questions"]

    # Bước 6: Lưu kết quả vào cơ sở dữ liệu (ERD 08 bảng chuẩn 3NF; pii_mapping_encrypted lưu dạng bản mã Fernet)
    rule_errors_dicts = [e.model_dump() for e in rule_errors]
    analysis_blob = {
        "ocr_engine": parsed.ocr_engine,
        "llm_provider_used": provider_used,
        "pii_summary": pii_summary.model_dump(),
        "summary": unmasked_summary,
        "risks": unmasked_risks,
        "missing_clauses": unmasked_missing,
        "rule_errors": rule_errors_dicts,
        "suggested_questions": unmasked_questions,
    }

    record = ContractAnalysis(
        user_id=current_user.id,
        filename=filename,
        file_size_bytes=len(content),
        user_role=user_role,
        ocr_used=parsed.ocr_used,
        raw_text=raw_text,
        masked_text_preview=text_for_llm,
        pii_mapping_encrypted=encrypted_mapping,
        analysis_result_json=analysis_blob,
        overall_score=int(unmasked_dict["overall_score"]),
        summary=unmasked_summary,
    )
    db.add(record)
    db.flush()
    _persist_normalized_findings(
        db,
        analysis_id=record.id,
        risks=unmasked_risks,
        rule_errors=rule_errors_dicts,
    )
    db.commit()
    db.refresh(record)

    return _serialize_analysis(record)


# ---------------------------------------------------------------------------
# 4. Lịch sử & Chi tiết hợp đồng (kèm cơ chế chống IDOR kiểm soát quyền sở hữu chặt chẽ)
# ---------------------------------------------------------------------------
@app.get("/api/v1/contracts/history", response_model=ContractHistoryResponse)
def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _prune_expired_history(current_user, db)
    base_q = select(ContractAnalysis).where(ContractAnalysis.user_id == current_user.id)
    all_rows = db.scalars(base_q.order_by(desc(ContractAnalysis.created_at))).all()
    total = len(all_rows)
    page_rows = all_rows[offset : offset + limit]

    items = []
    for row in page_rows:
        blob = row.analysis_result_json or {}
        items.append(
            ContractHistoryItem(
                analysis_id=row.id,
                filename=row.filename,
                user_role=row.user_role,  # type: ignore[arg-type]
                overall_score=row.overall_score,
                ocr_used=row.ocr_used,
                risks_count=len(blob.get("risks", [])),
                rule_errors_count=len(blob.get("rule_errors", [])),
                created_at=row.created_at,
            )
        )
    return ContractHistoryResponse(items=items, total=total, limit=limit, offset=offset)


def _get_owned_analysis(analysis_id: str, user: User, db: Session) -> ContractAnalysis:
    record = db.get(ContractAnalysis, analysis_id)
    if record is None or (record.user_id != user.id and user.role != "ADMIN"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy bản phân tích hợp đồng này.",
        )
    return record


@app.get("/api/v1/contracts/export")
def export_my_history(
    format: str = Query(default="json", pattern="^(json|csv)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Xuất toàn bộ lịch sử rà soát của người dùng đang đăng nhập dưới định dạng JSON hoặc CSV UTF-8 tương thích Excel."""
    rows = db.scalars(
        select(ContractAnalysis)
        .where(ContractAnalysis.user_id == current_user.id)
        .order_by(desc(ContractAnalysis.created_at))
    ).all()

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "analysis_id",
            "filename",
            "user_role",
            "overall_score",
            "ocr_used",
            "llm_provider_used",
            "risks_count",
            "rule_errors_count",
            "missing_clauses_count",
            "summary",
            "created_at",
        ])
        for row in rows:
            blob = row.analysis_result_json or {}
            writer.writerow([
                row.id,
                row.filename,
                row.user_role,
                row.overall_score,
                row.ocr_used,
                blob.get("llm_provider_used", ""),
                len(blob.get("risks", [])),
                len(blob.get("rule_errors", [])),
                len(blob.get("missing_clauses", [])),
                blob.get("summary", ""),
                row.created_at.isoformat() if row.created_at else "",
            ])
        csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="vi_hopdong_history.csv"'},
        )

    export_payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "user_email": current_user.email,
        "total": len(rows),
        "items": [
            {
                "analysis_id": row.id,
                "filename": row.filename,
                "user_role": row.user_role,
                "overall_score": row.overall_score,
                "ocr_used": row.ocr_used,
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "summary": (row.analysis_result_json or {}).get("summary", ""),
                "risks": (row.analysis_result_json or {}).get("risks", []),
                "rule_errors": (row.analysis_result_json or {}).get("rule_errors", []),
                "missing_clauses": (row.analysis_result_json or {}).get("missing_clauses", []),
            }
            for row in rows
        ],
    }
    return Response(
        content=json.dumps(export_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="vi_hopdong_history.json"'},
    )


@app.get("/api/v1/contracts/{analysis_id}", response_model=ContractAnalysisResponse)
def get_contract_detail(
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = _get_owned_analysis(analysis_id, current_user, db)
    return _serialize_analysis(record)


@app.delete("/api/v1/contracts/history/all")
def clear_my_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = db.scalars(
        select(ContractAnalysis).where(ContractAnalysis.user_id == current_user.id)
    ).all()
    count = len(rows)
    for row in rows:
        db.delete(row)
    db.commit()
    return {"deleted_count": count}


@app.delete("/api/v1/contracts/{analysis_id}")
def delete_contract(
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = _get_owned_analysis(analysis_id, current_user, db)
    db.delete(record)
    db.commit()
    return {"deleted": True, "analysis_id": analysis_id}


# ---------------------------------------------------------------------------
# 5. Trò chuyện tương tác với hợp đồng kèm bôi đen đặt câu hỏi & trích dẫn pháp lý (FR-07 / TC-07)
# ---------------------------------------------------------------------------
@app.get("/api/v1/contracts/{analysis_id}/chat", response_model=List[ChatMessageOut])
def get_chat_messages(
    analysis_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = _get_owned_analysis(analysis_id, current_user, db)
    return [
        ChatMessageOut(
            id=m.id,
            role=m.role,  # type: ignore[arg-type]
            selected_quote=m.selected_quote,
            content=m.content,
            citations=m.citations_json or [],
            created_at=m.created_at,
        )
        for m in record.chat_messages
    ]


@app.post("/api/v1/contracts/{analysis_id}/chat", response_model=ChatResponse)
def chat_with_contract(
    analysis_id: str,
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = _get_owned_analysis(analysis_id, current_user, db)

    # Giải mã bảng ánh xạ PII (Fernet) đã lưu để câu hỏi và đoạn trích dùng chung bộ token ẩn danh
    existing_mapping = (
        pii_masker.decrypt_mapping(record.pii_mapping_encrypted)
        if record.pii_mapping_encrypted
        else {}
    )
    pii_enabled = bool(record.pii_mapping_encrypted)

    if pii_enabled:
        user_cfg = _get_user_settings(current_user)
        q_mask = pii_masker.mask_text(
            payload.question,
            existing_mapping=existing_mapping,
            enabled_types=user_cfg.pii_enabled_types,
            custom_keywords=user_cfg.pii_custom_keywords,
        )
        combined_mapping = q_mask.mapping
        masked_question = q_mask.masked_text

        masked_quote: Optional[str] = None
        if payload.selected_quote:
            sq_mask = pii_masker.mask_text(
                payload.selected_quote,
                existing_mapping=combined_mapping,
                enabled_types=user_cfg.pii_enabled_types,
                custom_keywords=user_cfg.pii_custom_keywords,
            )
            combined_mapping = sq_mask.mapping
            masked_quote = sq_mask.masked_text

        masked_contract = record.masked_text_preview
    else:
        combined_mapping = {}
        masked_question = payload.question
        masked_quote = payload.selected_quote
        masked_contract = record.raw_text

    # Ẩn danh lịch sử trò chuyện gần đây trước khi gửi ngữ cảnh cho LLM
    history_turns = []
    for msg in record.chat_messages[-6:]:
        c_text = (
            pii_masker.mask_text(
                msg.content,
                existing_mapping=combined_mapping,
                enabled_types=user_cfg.pii_enabled_types,
                custom_keywords=user_cfg.pii_custom_keywords,
            ).masked_text
            if pii_enabled
            else msg.content
        )
        history_turns.append({"role": msg.role, "content": c_text})

    # Truy xuất các điều luật liên quan dựa trên câu hỏi của người dùng và đoạn trích được chọn
    rag_query = f"{masked_question} {masked_quote or ''}"
    rag_laws = rag_service.retrieve(rag_query, top_k=5)

    # Gọi LLM với ngữ cảnh đã được ẩn danh hoàn toàn
    llm_res = llm_service.answer_chat(
        masked_contract_text=masked_contract,
        user_role=record.user_role,  # type: ignore[arg-type]
        masked_question=masked_question,
        masked_selected_quote=masked_quote,
        rag_laws=rag_laws,
        history_turns=history_turns,
    )

    # Khôi phục PII trong câu trả lời, trích dẫn và câu hỏi gợi ý về thông tin gốc để hiển thị cho người dùng
    unmasked_res = pii_masker.unmask_object(llm_res, combined_mapping)

    # Lưu cả tin nhắn người dùng và phản hồi của trợ lý vào bảng chat_messages
    user_msg = ChatMessage(
        analysis_id=record.id,
        role="user",
        selected_quote=payload.selected_quote,
        content=payload.question,
        citations_json=[],
    )
    assistant_msg = ChatMessage(
        analysis_id=record.id,
        role="assistant",
        selected_quote=None,
        content=unmasked_res["answer"],
        citations_json=unmasked_res.get("citations", []),
    )
    db.add(user_msg)
    db.add(assistant_msg)
    db.commit()
    db.refresh(assistant_msg)

    return ChatResponse(
        message_id=assistant_msg.id,
        answer=assistant_msg.content,
        citations=assistant_msg.citations_json or [],
        suggested_questions=unmasked_res.get("suggested_questions", []),
        pii_masked=pii_enabled,
        llm_provider_used=llm_res.get("llm_provider_used", "local_legal"),
        created_at=assistant_msg.created_at,
    )


# ---------------------------------------------------------------------------
# 6. Quản lý kho tri thức pháp luật (Đọc công khai + Admin CRUD & đồng bộ RAG)
# ---------------------------------------------------------------------------
@app.get("/api/v1/laws", response_model=LawDocumentListResponse)
@app.get("/api/v1/admin/laws", response_model=LawDocumentListResponse)
def list_laws(db: Session = Depends(get_db)):
    rows = db.scalars(select(LawDocument).order_by(LawDocument.id.asc())).all()
    items = [LawDocumentOut.model_validate(r) for r in rows]
    return LawDocumentListResponse(items=items, total=len(items))


@app.post("/api/v1/admin/laws", response_model=LawDocumentOut, status_code=status.HTTP_201_CREATED)
@app.post("/api/v1/laws", response_model=LawDocumentOut, status_code=status.HTTP_201_CREATED)
def create_law(
    payload: LawDocumentIn,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    law = LawDocument(
        law_name=payload.law_name.strip(),
        article_code=payload.article_code.strip(),
        title=payload.title.strip(),
        content=payload.content.strip(),
        updated_by=admin_user.id,
    )
    db.add(law)
    db.commit()
    db.refresh(law)
    _sync_rag_from_db(db)
    return LawDocumentOut.model_validate(law)


@app.put("/api/v1/admin/laws/{law_id}", response_model=LawDocumentOut)
def update_law(
    law_id: int,
    payload: LawDocumentIn,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    law = db.get(LawDocument, law_id)
    if law is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy điều luật.")
    law.law_name = payload.law_name.strip()
    law.article_code = payload.article_code.strip()
    law.title = payload.title.strip()
    law.content = payload.content.strip()
    law.updated_by = admin_user.id
    db.commit()
    db.refresh(law)
    _sync_rag_from_db(db)
    return LawDocumentOut.model_validate(law)


@app.delete("/api/v1/admin/laws/{law_id}")
def delete_law(
    law_id: int,
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    law = db.get(LawDocument, law_id)
    if law is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy điều luật.")
    db.delete(law)
    db.commit()
    _sync_rag_from_db(db)
    return {"deleted": True, "id": law_id}


# ---------------------------------------------------------------------------
# 6B. Cấu hình AI & OCR thời gian chạy của Admin (chỉ phân quyền ADMIN)
# ---------------------------------------------------------------------------
@app.get("/api/v1/admin/settings", response_model=AdminAiSettingsOut)
def get_admin_ai_settings(_admin_user: User = Depends(require_admin)):
    return AdminAiSettingsOut(
        llm_provider=llm_service.provider,  # type: ignore[arg-type]
        gemini_model=llm_service.gemini_model,
        ollama_model=llm_service.ollama_model,
        ocr_enabled=document_parser.ocr_enabled,
        gemini_configured=bool(llm_service.gemini_api_key.strip()),
    )


@app.patch("/api/v1/admin/settings", response_model=AdminAiSettingsOut)
def update_admin_ai_settings(
    payload: AdminAiSettingsUpdate,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if payload.llm_provider is not None:
        if payload.llm_provider == "gemini" and not llm_service.gemini_api_key.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chưa cấu hình GEMINI_API_KEY trong .env nên không thể chuyển sang Gemini.",
            )
        llm_service.provider = payload.llm_provider
    if payload.gemini_model is not None:
        llm_service.gemini_model = payload.gemini_model.strip()
    if payload.ollama_model is not None:
        llm_service.ollama_model = payload.ollama_model.strip()
    if payload.ocr_enabled is not None:
        document_parser.ocr_enabled = payload.ocr_enabled

    _upsert_system_config(db, updated_by=admin_user.id)
    db.commit()

    return AdminAiSettingsOut(
        llm_provider=llm_service.provider,  # type: ignore[arg-type]
        gemini_model=llm_service.gemini_model,
        ollama_model=llm_service.ollama_model,
        ocr_enabled=document_parser.ocr_enabled,
        gemini_configured=bool(llm_service.gemini_api_key.strip()),
    )


# ---------------------------------------------------------------------------
# 6C. Các endpoint trang quản trị Admin (Tổng quan, phân quyền người dùng, kiểm tra bản phân tích, đồng bộ RAG)
# ---------------------------------------------------------------------------
@app.get("/api/v1/admin/overview", response_model=AdminOverviewResponse)
def get_admin_overview(
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    users = db.scalars(select(User)).all()
    analyses = db.scalars(select(ContractAnalysis)).all()
    laws_count = len(db.scalars(select(LawDocument.id)).all())
    chats_count = len(db.scalars(select(ChatMessage.id)).all())

    admin_count = sum(1 for u in users if u.role == "ADMIN")
    user_count = len(users) - admin_count
    total_analyses = len(analyses)
    avg_score = round(sum(a.overall_score for a in analyses) / total_analyses) if total_analyses else 0
    ocr_count = sum(1 for a in analyses if a.ocr_used)
    buyer_count = sum(1 for a in analyses if a.user_role == "BUYER")
    seller_count = sum(1 for a in analyses if a.user_role == "SELLER")

    high_risks = 0
    medium_risks = 0
    low_risks = 0
    rule_errors = 0
    for a in analyses:
        blob = a.analysis_result_json or {}
        for r in blob.get("risks", []):
            sev = (r.get("severity") or "").upper()
            if sev == "HIGH":
                high_risks += 1
            elif sev == "MEDIUM":
                medium_risks += 1
            else:
                low_risks += 1
        rule_errors += len(blob.get("rule_errors", []))

    ocr_ready, ocr_engine = document_parser.ocr_status()
    health_obj = HealthResponse(
        status="ok",
        db_type=settings.db_type,
        llm_provider=llm_service.provider,
        ocr_ready=ocr_ready,
        ocr_engine=ocr_engine,
        rag_backend=rag_service.backend_name,
        rag_docs_count=rag_service.docs_count,
    )

    return AdminOverviewResponse(
        total_users=len(users),
        admin_count=admin_count,
        user_count=user_count,
        total_analyses=total_analyses,
        avg_score=avg_score,
        ocr_analyses_count=ocr_count,
        buyer_count=buyer_count,
        seller_count=seller_count,
        high_risks_total=high_risks,
        medium_risks_total=medium_risks,
        low_risks_total=low_risks,
        rule_errors_total=rule_errors,
        total_laws=laws_count,
        total_chat_messages=chats_count,
        health=health_obj,
    )


@app.get("/api/v1/admin/users", response_model=AdminUserListResponse)
def list_admin_users(
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    users = db.scalars(select(User).order_by(desc(User.created_at))).all()
    analyses = db.scalars(select(ContractAnalysis.user_id)).all()
    counts: dict[str, int] = {}
    for uid in analyses:
        counts[uid] = counts.get(uid, 0) + 1

    items = [
        AdminUserItem(
            id=u.id,
            email=u.email,
            full_name=u.full_name,
            phone=u.phone or "",
            job_title=u.job_title or "",
            role=u.role,  # type: ignore[arg-type]
            analyses_count=counts.get(u.id, 0),
            created_at=u.created_at,
        )
        for u in users
    ]
    return AdminUserListResponse(items=items, total=len(items))


@app.patch("/api/v1/admin/users/{user_id}/role", response_model=AdminUserItem)
def update_admin_user_role(
    user_id: str,
    payload: AdminUserRoleUpdate,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy người dùng.")
    if target.id == admin_user.id and payload.role != "ADMIN":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không thể tự hạ quyền ADMIN của chính bạn.",
        )
    target.role = payload.role
    db.commit()
    db.refresh(target)
    analyses_count = len(
        db.scalars(select(ContractAnalysis.id).where(ContractAnalysis.user_id == target.id)).all()
    )
    return AdminUserItem(
        id=target.id,
        email=target.email,
        full_name=target.full_name,
        phone=target.phone or "",
        job_title=target.job_title or "",
        role=target.role,  # type: ignore[arg-type]
        analyses_count=analyses_count,
        created_at=target.created_at,
    )


@app.delete("/api/v1/admin/users/{user_id}")
def delete_admin_user(
    user_id: str,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy người dùng.")
    if target.id == admin_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không thể tự xóa tài khoản quản trị đang đăng nhập.",
        )
    db.delete(target)
    db.commit()
    return {"deleted": True, "id": user_id}


@app.get("/api/v1/admin/analyses", response_model=AdminAnalysisListResponse)
def list_admin_analyses(
    role: Optional[str] = Query(default=None, pattern="^(BUYER|SELLER)$"),
    max_score: Optional[int] = Query(default=None, ge=0, le=100),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    users_by_id = {u.id: u for u in db.scalars(select(User)).all()}
    stmt = select(ContractAnalysis).order_by(desc(ContractAnalysis.created_at))
    if role:
        stmt = stmt.where(ContractAnalysis.user_role == role)
    if max_score is not None:
        stmt = stmt.where(ContractAnalysis.overall_score <= max_score)

    all_rows = db.scalars(stmt).all()
    total = len(all_rows)
    page_rows = all_rows[offset : offset + limit]

    items: List[AdminAnalysisItem] = []
    for row in page_rows:
        owner = users_by_id.get(row.user_id)
        blob = row.analysis_result_json or {}
        pii_sum = blob.get("pii_summary") or {}
        items.append(
            AdminAnalysisItem(
                analysis_id=row.id,
                filename=row.filename,
                user_email=owner.email if owner else "(đã xóa)",
                user_full_name=owner.full_name if owner else "",
                user_role=row.user_role,  # type: ignore[arg-type]
                overall_score=row.overall_score,
                ocr_used=row.ocr_used,
                llm_provider_used=blob.get("llm_provider_used", ""),
                risks_count=len(blob.get("risks", [])),
                rule_errors_count=len(blob.get("rule_errors", [])),
                pii_masked_count=int(pii_sum.get("total_masked", 0) or 0),
                created_at=row.created_at,
            )
        )
    return AdminAnalysisListResponse(items=items, total=total)


@app.delete("/api/v1/admin/analyses/{analysis_id}")
def delete_admin_analysis(
    analysis_id: str,
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    record = db.get(ContractAnalysis, analysis_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy bản phân tích.")
    db.delete(record)
    db.commit()
    return {"deleted": True, "analysis_id": analysis_id}


@app.post("/api/v1/admin/laws/reindex")
def reindex_admin_laws(
    _admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    _sync_rag_from_db(db)
    return {
        "reindexed": True,
        "rag_backend": rag_service.backend_name,
        "rag_docs_count": rag_service.docs_count,
    }


@app.post("/api/v1/admin/laws/upload", response_model=LawUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_law_file(
    file: UploadFile = File(...),
    law_name: str = Form(default=""),
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Nhập hàng loạt các điều luật Việt Nam từ tệp Word (.docx) hoặc PDF (.pdf) vào cơ sở dữ liệu & kho RAG."""
    filename = file.filename or "van_ban_phap_luat.docx"
    ext = Path(filename).suffix.lower()
    if ext not in {".docx", ".pdf"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Kho luật chỉ hỗ trợ tệp Word (.docx) hoặc PDF (.pdf).",
        )

    file_bytes = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(file_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Tệp tải lên đang trống.")
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Tệp vượt quá giới hạn {settings.max_upload_mb} MB.",
        )

    try:
        parsed = document_parser.parse(filename, file_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    resolved_law_name, extracted = parse_law_articles(
        parsed.text,
        filename=filename,
        explicit_law_name=law_name,
    )
    if not extracted:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Không trích xuất được nội dung điều luật hợp lệ từ tệp tải lên.",
        )

    # Lập chỉ mục các điều luật hiện có (không phân biệt hoa thường) để cập nhật/thêm mới chính xác
    existing_rows = db.scalars(select(LawDocument)).all()
    existing_map = {
        (row.law_name.strip().lower(), row.article_code.strip().lower()): row
        for row in existing_rows
    }

    imported_count = 0
    updated_count = 0
    touched_rows: List[LawDocument] = []

    for art in extracted:
        key = (resolved_law_name.strip().lower(), art["article_code"].strip().lower())
        existing = existing_map.get(key)
        if existing is not None:
            existing.title = art["title"]
            existing.content = art["content"]
            existing.source_filename = filename[:255]
            existing.updated_by = admin_user.id
            touched_rows.append(existing)
            updated_count += 1
        else:
            row = LawDocument(
                law_name=resolved_law_name,
                article_code=art["article_code"],
                title=art["title"],
                content=art["content"],
                source_filename=filename[:255],
                updated_by=admin_user.id,
            )
            db.add(row)
            existing_map[key] = row
            touched_rows.append(row)
            imported_count += 1

    db.commit()
    for row in touched_rows:
        db.refresh(row)

    _sync_rag_from_db(db)

    return LawUploadResponse(
        law_name=resolved_law_name,
        filename=filename,
        imported_count=imported_count,
        updated_count=updated_count,
        total_processed=len(touched_rows),
        ocr_used=parsed.ocr_used,
        rag_docs_count=rag_service.docs_count,
        items=[LawDocumentOut.model_validate(r) for r in touched_rows],
    )
