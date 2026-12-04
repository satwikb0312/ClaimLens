import hashlib
import io
import math
import re
import uuid
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import chromadb
import pdfplumber
import pymupdf
from chromadb.config import Settings


@dataclass
class ExtractedDocument:
    pages: List[Dict[str, object]]
    vision_bytes: Optional[bytes] = None
    vision_mime_type: Optional[str] = None


def _extract_pdf_pages_with_pymupdf(data: bytes) -> List[str]:
    with pymupdf.open(stream=data, filetype="pdf") as document:
        return [page.get_text("text") or "" for page in document]


def _extract_pdf_pages_with_pdfplumber(data: bytes) -> List[str]:
    with pdfplumber.open(io.BytesIO(data)) as document:
        return [page.extract_text() or "" for page in document.pages]


def extract_pdf_pages(data: bytes) -> List[Dict[str, object]]:
    pymupdf_pages: List[str] = []
    pdfplumber_pages: List[str] = []
    pymupdf_error: Optional[Exception] = None
    pdfplumber_error: Optional[Exception] = None

    try:
        pymupdf_pages = _extract_pdf_pages_with_pymupdf(data)
    except Exception as exc:
        pymupdf_error = exc

    try:
        pdfplumber_pages = _extract_pdf_pages_with_pdfplumber(data)
    except Exception as exc:
        pdfplumber_error = exc

    if pymupdf_error and pdfplumber_error:
        raise ValueError("Unable to read the PDF with either supported text extractor.") from pdfplumber_error

    pages = []
    page_count = max(len(pymupdf_pages), len(pdfplumber_pages))
    for index in range(page_count):
        first = pymupdf_pages[index] if index < len(pymupdf_pages) else ""
        second = pdfplumber_pages[index] if index < len(pdfplumber_pages) else ""
        pages.append(
            {
                "page": index + 1,
                "text": first if len(first.strip()) >= len(second.strip()) else second,
            }
        )
    return pages


def extract_bill_document(filename: str, data: bytes) -> ExtractedDocument:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix in {"png", "jpg", "jpeg"}:
        mime_type = "image/png" if suffix == "png" else "image/jpeg"
        return ExtractedDocument(pages=[], vision_bytes=data, vision_mime_type=mime_type)

    if suffix == "pdf" or data.startswith(b"%PDF"):
        try:
            pages = extract_pdf_pages(data)
        except ValueError:
            return ExtractedDocument(pages=[], vision_bytes=data, vision_mime_type="application/pdf")
        if sum(len(str(page["text"]).strip()) for page in pages) < 50:
            return ExtractedDocument(pages=pages, vision_bytes=data, vision_mime_type="application/pdf")
        return ExtractedDocument(pages=pages)

    if suffix in {"txt", "text"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Text documents must use UTF-8 encoding.") from exc
        return ExtractedDocument(pages=[{"page": 1, "text": text}])

    raise ValueError("Supported bill formats are PDF, PNG, JPG, JPEG, and TXT.")


def extract_policy_document(filename: str, data: bytes) -> List[Dict[str, object]]:
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "pdf" or data.startswith(b"%PDF"):
        return extract_pdf_pages(data)
    if suffix in {"txt", "text"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Text policy documents must use UTF-8 encoding.") from exc
        return [{"page": 1, "text": text}]
    raise ValueError("Supported policy formats are PDF and TXT.")


def _chunks_for_pages(pages: Iterable[Dict[str, object]], chunk_size: int = 1000) -> List[Dict[str, object]]:
    chunks = []
    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        page_number = int(page.get("page", 1))
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
                if boundary > start + chunk_size // 2:
                    end = boundary + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(
                    {
                        "page": page_number,
                        "text": chunk,
                        "source": str(page.get("source", "policy")),
                    }
                )
            if end >= len(text):
                break
            start = max(start + 1, end - 120)
    return chunks


def _embedding(text: str, dimensions: int = 384) -> List[float]:
    vector = [0.0] * dimensions
    tokens = re.findall(r"[\w]+", text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    magnitude = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / magnitude for value in vector]


class RulebookIndex:
    def __init__(self) -> None:
        self.client = chromadb.EphemeralClient(
            Settings(anonymized_telemetry=False, allow_reset=False)
        )
        self.collection = self.client.create_collection(
            name=f"claimlens_{uuid.uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    def add_pages(
        self,
        pages: Sequence[Dict[str, object]],
        custom_notes: str = "",
    ) -> int:
        indexed_pages = list(pages)
        if custom_notes.strip():
            indexed_pages.append({"page": 0, "text": custom_notes.strip(), "source": "custom_notes"})

        chunks = _chunks_for_pages(indexed_pages)
        if not chunks:
            return 0

        self.collection.add(
            ids=[f"chunk_{index}" for index in range(len(chunks))],
            documents=[str(chunk["text"]) for chunk in chunks],
            metadatas=[
                {
                    "page": int(chunk["page"]),
                    "source": str(chunk.get("source", "policy")),
                }
                for chunk in chunks
            ],
            embeddings=[_embedding(str(chunk["text"])) for chunk in chunks],
        )
        return len(chunks)

    def query(self, text: str, count: int = 3) -> List[Dict[str, object]]:
        total = self.collection.count()
        if total == 0:
            return []
        results = self.collection.query(
            query_embeddings=[_embedding(text)],
            n_results=min(count, total),
            include=["documents", "metadatas", "distances"],
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        return [
            {
                "text": documents[index],
                "page": metadatas[index].get("page", 1),
                "source": metadatas[index].get("source", "policy"),
                "distance": distances[index] if index < len(distances) else None,
            }
            for index in range(len(documents))
        ]

    def close(self) -> None:
        self.client.delete_collection(self.collection.name)
