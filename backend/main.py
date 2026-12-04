import ipaddress
import logging
import os
import re
import socket
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from .auditor import extract_policy_image_text, run_audit
    from .rag_engine import extract_bill_document, extract_policy_document
    from .schemas import AuditResponse
except ImportError:
    from auditor import extract_policy_image_text, run_audit
    from rag_engine import extract_bill_document, extract_policy_document
    from schemas import AuditResponse


load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("claimlens")

app = FastAPI(title="ClaimLens Audit API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PolicyUrlRequest(BaseModel):
    url: str


def _validate_public_url(url: str) -> str:
    try:
        parsed = urlparse(url.strip())
    except ValueError as exc:
        raise ValueError("The policy URL is malformed.") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("The policy URL must use http or https and include a hostname.")
    if parsed.username or parsed.password:
        raise ValueError("The policy URL must not include embedded credentials.")

    hostname = parsed.hostname.rstrip(".")
    try:
        addresses = {ipaddress.ip_address(hostname)}
    except ValueError:
        try:
            addresses = {
                ipaddress.ip_address(result[4][0])
                for result in socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
            }
        except OSError as exc:
            raise ValueError("The policy URL hostname could not be resolved.") from exc

    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Policy URLs must resolve only to public IP addresses.")
    return parsed.geturl()


def _clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        element.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    return re.sub(r"\n{3,}", "\n\n", main.get_text("\n", strip=True)).strip()


def _text_from_olostep_response(payload: object) -> str:
    if isinstance(payload, dict):
        for key in ("markdown", "text", "content", "raw_content"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for key in ("result", "data", "scrape"):
            nested = payload.get(key)
            text = _text_from_olostep_response(nested)
            if text:
                return text
    elif isinstance(payload, list):
        for item in payload:
            text = _text_from_olostep_response(item)
            if text:
                return text
    return ""


def _fetch_with_olostep(url: str, api_key: str) -> str:
    response = httpx.post(
        "https://api.olostep.com/v1/scrapes",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"url": url, "formats": ["markdown"]},
        timeout=45.0,
    )
    response.raise_for_status()
    text = _text_from_olostep_response(response.json())
    if not text:
        raise ValueError("Olostep returned no readable policy text.")
    return text


def _fetch_with_httpx(url: str) -> str:
    current_url = url
    with httpx.Client(
        timeout=25.0,
        follow_redirects=False,
        headers={"User-Agent": "ClaimLens/1.0 policy text fetcher"},
    ) as client:
        for _ in range(6):
            current_url = _validate_public_url(current_url)
            response = client.get(current_url)
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise ValueError("The policy site returned an invalid redirect.")
                current_url = urljoin(current_url, location)
                continue
            response.raise_for_status()
            if "application/pdf" in response.headers.get("content-type", "").lower() or response.content.startswith(b"%PDF"):
                pages = extract_policy_document("policy.pdf", response.content)
                return "\n\n".join(
                    f"[Page {page['page']}]\n{str(page['text']).strip()}"
                    for page in pages
                    if str(page["text"]).strip()
                )
            return _clean_text(response.text)
    raise ValueError("The policy URL redirected too many times.")


def fetch_policy_text(url: str) -> str:
    validated_url = _validate_public_url(url)
    api_key = os.getenv("OLOSTEP_API_KEY")
    if api_key:
        try:
            text = _fetch_with_olostep(validated_url, api_key)
            if text:
                return text
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Olostep policy fetch failed; using direct fetch fallback: %s", exc)

    text = _fetch_with_httpx(validated_url)
    if not text:
        raise ValueError("No readable policy text was found at this URL.")
    return text


def _policy_pages_from_text(text: str) -> List[Dict[str, object]]:
    page_parts = re.split(r"(?m)^\[Page\s+(\d+)\]\s*$", text)
    if len(page_parts) > 1:
        pages = []
        for index in range(1, len(page_parts), 2):
            page_number = int(page_parts[index])
            page_text = page_parts[index + 1].strip()
            if page_text:
                pages.append({"page": page_number, "text": page_text})
        if pages:
            return pages

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs and text.strip():
        paragraphs = [text.strip()]
    return [
        {"page": 1, "text": "\n\n".join(paragraphs[index:index + 12])}
        for index in range(0, len(paragraphs), 12)
    ]


def _estimated_clause_count(text: str) -> int:
    headings = re.findall(
        r"(?im)^\s*(?:(?:section|clause|rule|article|annexure|schedule)\s+)?"
        r"\d+(?:\.\d+)*(?:[.)])?\s+\S",
        text,
    )
    return len(headings) or len([part for part in re.split(r"\n\s*\n", text) if part.strip()])


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/fetch-policy-url")
async def fetch_policy_url(request: PolicyUrlRequest) -> Dict[str, object]:
    try:
        text = fetch_policy_text(request.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        logger.warning("Direct policy fetch failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Could not fetch readable policy text from the supplied URL.",
        ) from exc
    return {
        "url": request.url,
        "text": text,
        "clauses_estimated": _estimated_clause_count(text),
    }


@app.post("/extract-policy-file")
async def extract_policy_file(policy_file: UploadFile = File(...)) -> Dict[str, object]:
    if not policy_file.filename:
        raise HTTPException(status_code=400, detail="policy_file must include a filename.")

    policy_bytes = await policy_file.read()
    suffix = policy_file.filename.lower().rsplit(".", 1)[-1]
    if suffix in {"png", "jpg", "jpeg"}:
        mime_type = "image/png" if suffix == "png" else "image/jpeg"
        try:
            text = extract_policy_image_text(policy_bytes, mime_type)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Policy image extraction failed")
            raise HTTPException(status_code=502, detail="Could not extract text from the policy image.") from exc
    else:
        try:
            pages = extract_policy_document(policy_file.filename, policy_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        text = "\n\n".join(
            f"[Page {page['page']}]\n{str(page['text']).strip()}"
            for page in pages
            if str(page["text"]).strip()
        )

    if not text.strip():
        raise HTTPException(status_code=422, detail="No readable policy text was extracted from the file.")

    return {
        "filename": policy_file.filename,
        "text": text,
        "clauses_estimated": _estimated_clause_count(text),
    }


@app.post("/audit", response_model=AuditResponse)
async def audit(
    bill_file: UploadFile = File(...),
    policy_file: Optional[UploadFile] = File(default=None),
    policy_url: Optional[str] = Form(default=None),
    policy_text: Optional[str] = Form(default=None),
    audit_mode: str = Form(default="Healthcare"),
    custom_notes: Optional[str] = Form(default=None),
    profile_name: str = Form(default="ClaimLens Workspace"),
) -> AuditResponse:
    supported_modes = {"Healthcare", "Corporate Expense", "Vendor Contract", "Custom"}
    if audit_mode not in supported_modes:
        raise HTTPException(status_code=422, detail="audit_mode must be Healthcare, Corporate Expense, Vendor Contract, or Custom.")
    if not bill_file.filename:
        raise HTTPException(status_code=400, detail="bill_file must include a filename.")

    bill_bytes = await bill_file.read()
    try:
        bill_document = extract_bill_document(bill_file.filename, bill_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    policy_pages: List[Dict[str, object]] = []
    if policy_file is not None:
        if not policy_file.filename:
            raise HTTPException(status_code=400, detail="policy_file must include a filename.")
        policy_bytes = await policy_file.read()
        suffix = policy_file.filename.lower().rsplit(".", 1)[-1]
        if suffix in {"png", "jpg", "jpeg"}:
            mime_type = "image/png" if suffix == "png" else "image/jpeg"
            try:
                extracted_text = extract_policy_image_text(policy_bytes, mime_type)
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            policy_pages.append({"page": 1, "text": extracted_text})
        else:
            try:
                policy_pages.extend(extract_policy_document(policy_file.filename, policy_bytes))
            except ValueError as exc:
                raise HTTPException(status_code=415, detail=str(exc)) from exc

    if policy_url and policy_url.strip():
        try:
            fetched_text = fetch_policy_text(policy_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            logger.warning("Policy URL fetch failed during audit: %s", exc)
            raise HTTPException(status_code=502, detail="Could not fetch policy text from policy_url.") from exc
        policy_pages.extend(_policy_pages_from_text(fetched_text))

    if policy_text and policy_text.strip():
        policy_pages.extend(_policy_pages_from_text(policy_text.strip()))

    try:
        return run_audit(
            document=bill_document,
            policy_pages=policy_pages,
            custom_notes=custom_notes or "",
            audit_mode=audit_mode,
            profile_name=profile_name or "ClaimLens Workspace",
            bill_name=bill_file.filename,
            rulebook_name=(
                policy_file.filename if policy_file and policy_file.filename
                else (policy_url or "Policy materials")
            ),
        )
    except RuntimeError as exc:
        logger.warning("Audit could not run: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Audit processing failed")
        raise HTTPException(status_code=502, detail=f"Audit processing failed: {exc}") from exc
