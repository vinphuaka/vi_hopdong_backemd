"""Cấu hình ứng dụng được nạp từ các biến môi trường (.env)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from cryptography.fernet import Fernet
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_DB_PATH = BACKEND_DIR / "contract_guard.db"
LOCAL_FERNET_FILE = BACKEND_DIR / ".local_fernet.key"


def _load_or_create_local_fernet_key() -> str:
    """Lưu cố định khóa Fernet môi trường phát triển ở cục bộ để các bản ghi SQLite vẫn giải mã được sau khi khởi động lại."""
    if LOCAL_FERNET_FILE.exists():
        key = LOCAL_FERNET_FILE.read_text(encoding="utf-8").strip()
        if key:
            return key
    key = Fernet.generate_key().decode("utf-8")
    try:
        LOCAL_FERNET_FILE.write_text(key, encoding="utf-8")
    except OSError:
        pass
    return key


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VI HOPDONG — Phân tích & Hỗ trợ"
    app_version: str = "2.0.0"

    # Cơ sở dữ liệu (mặc định SQLite cục bộ; chuyển sang URL Supabase PostgreSQL khi triển khai)
    database_url: str = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"

    # Bảo mật & Mã hóa
    fernet_key: str = ""
    jwt_secret_key: str = "dev-only-contractguard-secret-change-in-production-2026"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 1440
    firebase_project_id: str = "web-ai-hop-dong"

    # Nhà cung cấp LLM: "auto" | "gemini" | "ollama" | "local_legal"
    llm_provider: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # Cấu hình OCR & RAG
    ocr_enabled: bool = True
    chroma_persist_dir: str = str((BACKEND_DIR / "chroma_db").as_posix())

    # CORS & Giới hạn tải tệp lên
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"
    max_upload_mb: int = 15

    # Tài khoản mẫu demo/admin khởi tạo mặc định
    admin_email: str = "admin@contractguard.vn"
    admin_password: str = "Admin@123456"
    demo_user_email: str = "demo@contractguard.vn"
    demo_user_password: str = "Demo@123456"

    @property
    def normalized_database_url(self) -> str:
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql://", 1)
        # Tự động dùng driver psycopg3 cho Supabase Transaction Pooler (cổng 6543) để tắt prepared statements an toàn
        if url.startswith("postgresql://") and ":6543" in url:
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        return url

    @property
    def db_type(self) -> str:
        url = self.normalized_database_url.lower()
        if url.startswith("postgresql"):
            return "postgresql"
        return "sqlite"

    @property
    def effective_fernet_key(self) -> str:
        if self.fernet_key and self.fernet_key.strip():
            return self.fernet_key.strip()
        env_key = os.getenv("FERNET_KEY", "").strip()
        if env_key:
            return env_key
        return _load_or_create_local_fernet_key()

    @property
    def effective_llm_provider(self) -> str:
        provider = self.llm_provider.strip().lower()
        if provider == "auto":
            if self.gemini_api_key.strip():
                return "gemini"
            return "local_legal"
        return provider

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
