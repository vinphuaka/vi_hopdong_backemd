"""Dịch vụ RAG Pháp lý Việt Nam — ChromaDB Singleton + Chỉ mục lai BM25/Token tất định.

Tự động nạp dữ liệu từ bảng `law_documents` trong cơ sở dữ liệu (khởi tạo ban đầu từ
`backend/data/laws_sample.json`) và đồng bộ lại ngay lập tức mỗi khi Quản trị viên thêm,
cập nhật hoặc xóa một điều luật.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger("contractguard.rag")


@dataclass
class RetrievedLaw:
    id: int
    law_name: str
    article_code: str
    title: str
    content: str
    score: float

    @property
    def citation_label(self) -> str:
        return f"{self.article_code} — {self.law_name}"


def _normalize_vi(text: str) -> str:
    """Chuyển chữ thường và chuẩn hóa văn bản tiếng Việt, đồng thời giữ các token bỏ dấu để tăng độ bao phủ truy xuất."""
    s = unicodedata.normalize("NFC", text or "").lower()
    return s


def _strip_accents(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _tokenize(text: str) -> List[str]:
    norm = _normalize_vi(text)
    raw_tokens = re.findall(r"[a-zA-Z0-9àáâãèéêìíòóôõùúăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừỬỮỰỳỵýỷỹ]+", norm)
    # Bổ sung biến thể không dấu để truy vấn không dấu hoặc lỗi chính tả OCR vẫn truy xuất chính xác
    tokens = list(raw_tokens)
    for tok in raw_tokens:
        folded = _strip_accents(tok)
        if folded != tok:
            tokens.append(folded)
    return tokens


class RagService:
    """Kho lưu trữ RAG Singleton an toàn luồng phục vụ truy xuất Luật Thương mại & Dân sự Việt Nam."""

    _instance: Optional["RagService"] = None
    _lock = threading.Lock()

    def __init__(self, persist_dir: str = "./chroma_db") -> None:
        self.persist_dir = persist_dir
        self._docs: List[Dict] = []
        self._doc_tokens: List[List[str]] = []
        self._idf: Dict[str, float] = {}
        self._avg_dl: float = 1.0
        self._chroma_collection = None
        self._backend_name = "bm25_memory"
        self._init_chroma()

    @classmethod
    def get_instance(cls, persist_dir: str = "./chroma_db") -> "RagService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(persist_dir=persist_dir)
        return cls._instance

    def _init_chroma(self) -> None:
        try:
            import chromadb
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction  # noqa: F401

            client = chromadb.PersistentClient(path=self.persist_dir)
            self._chroma_collection = client.get_or_create_collection(
                name="vietnam_b2b_laws",
                metadata={"description": "Luật Thương mại 2005 & Bộ luật Dân sự 2015"},
            )
            self._backend_name = "chromadb+bm25"
            logger.info("ChromaDB PersistentClient ready at %s", self.persist_dir)
        except Exception as exc:
            logger.info("ChromaDB unavailable (%s); using built-in Vietnamese BM25 index.", exc)
            self._chroma_collection = None
            self._backend_name = "bm25_memory"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def docs_count(self) -> int:
        return len(self._docs)

    def sync_documents(self, law_records: Sequence[Dict]) -> int:
        """Đồng bộ chỉ mục BM25 trong bộ nhớ và collection ChromaDB với bảng law_documents trong DB."""
        with self._lock:
            self._docs = [
                {
                    "id": int(rec["id"]),
                    "law_name": str(rec["law_name"]),
                    "article_code": str(rec["article_code"]),
                    "title": str(rec["title"]),
                    "content": str(rec["content"]),
                }
                for rec in law_records
            ]
            self._rebuild_bm25()
            self._sync_chroma_safe()
            return len(self._docs)

    def _rebuild_bm25(self) -> None:
        self._doc_tokens = []
        df: Dict[str, int] = {}
        total_len = 0
        for doc in self._docs:
            combined = f"{doc['law_name']} {doc['article_code']} {doc['title']} {doc['title']} {doc['content']}"
            toks = _tokenize(combined)
            self._doc_tokens.append(toks)
            total_len += len(toks)
            for unique_t in set(toks):
                df[unique_t] = df.get(unique_t, 0) + 1

        n_docs = max(len(self._docs), 1)
        self._avg_dl = max(total_len / n_docs, 1.0)
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _sync_chroma_safe(self) -> None:
        if self._chroma_collection is None:
            return
        try:
            existing = self._chroma_collection.get()
            existing_ids = existing.get("ids") or []
            if existing_ids:
                self._chroma_collection.delete(ids=existing_ids)
            if not self._docs:
                return
            # Lưu embedding bag-of-hash gọn nhẹ, tất định để ChromaDB không bị treo
            # khi cố tải trọng số ONNX từ HuggingFace trong môi trường hạn chế mạng/ngoại tuyến.
            ids = [str(d["id"]) for d in self._docs]
            documents = [
                f"{d['article_code']} {d['law_name']} - {d['title']}: {d['content']}"
                for d in self._docs
            ]
            metadatas = [
                {
                    "law_name": d["law_name"],
                    "article_code": d["article_code"],
                    "title": d["title"],
                }
                for d in self._docs
            ]
            embeddings = [self._hash_embed(doc_str) for doc_str in documents]
            self._chroma_collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        except Exception as exc:
            logger.warning("ChromaDB sync skipped (%s); BM25 index remains active.", exc)

    @staticmethod
    def _hash_embed(text: str, dim: int = 128) -> List[float]:
        vec = [0.0] * dim
        for tok in _tokenize(text):
            h = hash(tok) % dim
            vec[h] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def retrieve(self, query: str, top_k: int = 6) -> List[RetrievedLaw]:
        """Truy xuất top-K điều luật Việt Nam liên quan nhất cho hợp đồng hoặc câu hỏi người dùng."""
        if not self._docs:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return [
                RetrievedLaw(score=1.0, **d) for d in self._docs[:top_k]
            ]

        k1 = 1.5
        b = 0.75
        scored: List[RetrievedLaw] = []
        query_lower = _normalize_vi(query)

        # Cộng điểm tương đồng vector từ ChromaDB (nếu khả dụng)
        chroma_scores: Dict[int, float] = {}
        if self._chroma_collection is not None:
            try:
                q_emb = self._hash_embed(query)
                res = self._chroma_collection.query(
                    query_embeddings=[q_emb],
                    n_results=min(top_k * 2, len(self._docs)),
                )
                ids_list = (res.get("ids") or [[]])[0]
                dists = (res.get("distances") or [[]])[0]
                for doc_id_s, dist in zip(ids_list, dists):
                    chroma_scores[int(doc_id_s)] = max(0.0, 1.5 - float(dist))
            except Exception:
                pass

        for idx, doc in enumerate(self._docs):
            doc_toks = self._doc_tokens[idx]
            dl = max(len(doc_toks), 1)
            tf_map: Dict[str, int] = {}
            for t in doc_toks:
                tf_map[t] = tf_map.get(t, 0) + 1

            bm25 = 0.0
            for qt in set(q_tokens):
                tf = tf_map.get(qt, 0)
                if tf > 0:
                    idf = self._idf.get(qt, 0.5)
                    bm25 += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avg_dl))

            # Tăng điểm khi truy vấn nhắc trực tiếp tên điều luật (ví dụ: "Điều 301" hoặc "phạt")
            art_low = _normalize_vi(doc["article_code"])
            if art_low in query_lower:
                bm25 += 8.0

            total_score = bm25 + chroma_scores.get(doc["id"], 0.0)
            scored.append(
                RetrievedLaw(
                    id=doc["id"],
                    law_name=doc["law_name"],
                    article_code=doc["article_code"],
                    title=doc["title"],
                    content=doc["content"],
                    score=round(total_score, 4),
                )
            )

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]

    def format_context(self, laws: Sequence[RetrievedLaw]) -> str:
        """Định dạng các điều luật đã truy xuất thành khối ngữ cảnh RAG có căn cứ cho prompt."""
        lines = []
        for law in laws:
            lines.append(f"[{law.article_code} — {law.law_name}] {law.title}:\n{law.content}")
        return "\n\n".join(lines)
