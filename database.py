"""Quản lý database engine và phiên làm việc SQLAlchemy (SQLite Dev / Supabase PostgreSQL Prod)."""
from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config import get_settings


class Base(DeclarativeBase):
    """Lớp cơ sở khai báo (Declarative Base) cho 08 bảng ORM chuẩn 3NF của VI HOPDONG."""


def _build_engine(database_url: str):
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {}
    if is_sqlite:
        connect_args = {"check_same_thread": False}
    elif "+psycopg" in database_url and ":6543" in database_url:
        # Supabase Transaction Pooler (PgBouncer cổng 6543) yêu cầu tắt prepared statements phía máy chủ
        connect_args = {"prepare_threshold": None}
    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    return engine


settings = get_settings()
engine = _build_engine(settings.normalized_database_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)


def _ensure_additive_columns() -> None:
    """Bổ sung tự động các cột mới của lược đồ 8 bảng cho các bảng cũ đã tồn tại (không gây mất dữ liệu)."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    # Danh sách cột bổ sung an toàn theo chuẩn ERD 8 bảng (tương thích cả PostgreSQL và SQLite)
    migrations = {
        "users": [
            ("phone", "VARCHAR(30) NOT NULL DEFAULT ''"),
            ("job_title", "VARCHAR(120) NOT NULL DEFAULT ''"),
            ("settings_json", "JSON NOT NULL DEFAULT '{}'"),
            ("auth_provider", "VARCHAR(20) NOT NULL DEFAULT 'LOCAL'"),
        ],
        "contract_analyses": [
            ("file_size_bytes", "INTEGER NOT NULL DEFAULT 0"),
            ("summary", "TEXT NOT NULL DEFAULT ''"),
        ],
        "law_documents": [
            ("source_filename", "VARCHAR(255)"),
        ],
    }

    with engine.begin() as conn:
        for table_name, columns in migrations.items():
            if table_name not in existing_tables:
                continue
            current_cols = {col["name"] for col in inspector.get_columns(table_name)}
            for col_name, col_ddl in columns:
                if col_name not in current_cols:
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}"))


def init_db() -> None:
    """Khởi tạo toàn bộ 08 bảng cơ sở dữ liệu và cập nhật cột bổ sung nếu chưa tồn tại."""
    import models  # noqa: F401 — đảm bảo các ORM model được đăng ký vào Base.metadata

    Base.metadata.create_all(bind=engine)
    _ensure_additive_columns()


def get_db() -> Generator[Session, None, None]:
    """Dependency của FastAPI cung cấp phiên SQLAlchemy theo phạm vi từng request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
