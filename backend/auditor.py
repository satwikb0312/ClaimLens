import base64
import json
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Type, TypeVar

import httpx
import pymupdf
from google import genai
from google.genai import types
from pydantic import BaseModel

try:
    from .rag_engine import ExtractedDocument, RulebookIndex
    from .schemas import (
        AuditLineItem,
        AuditLineItems,
        AuditResponse,
        BillExtraction,
        ExtractedBillLineItem,
        PolicyExtraction,
    )
    from .letter_gen import generate_cover_letter
except ImportError:
    from rag_engine import ExtractedDocument, RulebookIndex
    from schemas import (
        AuditLineItem,
        AuditLineItems,
        AuditResponse,
        BillExtraction,
        ExtractedBillLineItem,
        PolicyExtraction,
    )
    from letter_gen import generate_cover_letter


MODEL_FALLBACK_ORDER = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_TEXT_MODEL = "openai/gpt-oss-120b"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
GROQ_MAX_IMAGES_PER_REQUEST = 3
GEMINI_FALLBACK_STATUSES = {401, 403, 404, 429, 503}
AUDIT_BATCH_SIZE = 12

T = TypeVar("T", bound=BaseModel)


class GroqAPIError(RuntimeError):
    def __init__(self, status_code: int, model: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.model = model


def _client() -> genai.Client:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY to enable Gemini audits.")
    return genai.Client(api_key=api_key)


def _http_status(exc: Exception) -> Optional[int]:
    candidates = [
        getattr(exc, "code", None),
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ]
    for candidate in candidates:
        try:
            status = int(candidate)
            if status:
                return status
        except (TypeError, ValueError):
            pass
    match = re.search(r"\b(401|403|404|429|503)\b", str(exc))
    return int(match.group(1)) if match else None


def _part_image_data(part: object) -> Optional[tuple[bytes, str]]:
    inline_data = getattr(part, "inline_data", None)
    data = getattr(inline_data, "data", None)
    mime_type = getattr(inline_data, "mime_type", None)
    if isinstance(data, bytes) and isinstance(mime_type, str):
        return data, mime_type
    return None


def _groq_user_content(contents: object) -> tuple[List[Dict[str, object]], bool]:
    parts = contents if isinstance(contents, (list, tuple)) else [contents]
    text_parts: List[str] = []
    image_parts: List[Dict[str, object]] = []

    for part in parts:
        image_data = _part_image_data(part)
        if image_data is None:
            if isinstance(part, str):
                text_parts.append(part)
            else:
                text_parts.append(str(getattr(part, "text", part)))
            continue

        data, mime_type = image_data
        image_bytes_list: List[tuple[bytes, str]]
        if mime_type == "application/pdf":
            image_bytes_list = []
            with pymupdf.open(stream=data, filetype="pdf") as document:
                for page in document:
                    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
                    image_bytes_list.append((pixmap.tobytes("png"), "image/png"))
        elif mime_type in {"image/png", "image/jpeg"}:
            image_bytes_list = [(data, mime_type)]
        else:
            raise ValueError(f"Groq vision fallback does not support MIME type {mime_type!r}.")

        for image_bytes, image_mime_type in image_bytes_list:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image_mime_type};base64,{encoded}",
                    },
                }
            )

    message_content: List[Dict[str, object]] = []
    if text_parts:
        message_content.append({"type": "text", "text": "\n\n".join(text_parts)})
    message_content.extend(image_parts)
    if not message_content:
        message_content.append({"type": "text", "text": ""})
    return message_content, bool(image_parts)


def _groq_error_message(status_code: int, model: str) -> str:
    reasons = {
        401: "the API key was rejected",
        403: "the key or account is not permitted to use this model",
        404: "the model or endpoint was not found",
        429: "the account is rate-limited or out of quota",
        413: "the request body exceeds the provider's size limit",
        503: "the provider is temporarily unavailable",
    }
    reason = reasons.get(status_code, "the provider rejected the request")
    return f"Groq request using model {model!r} failed with HTTP {status_code}: {reason}."


def _groq_chat_completion(
    model: str,
    messages: List[Dict[str, object]],
    response_schema: Type[T],
    api_key: str,
) -> T:
    schema_json = (
        response_schema.model_json_schema()
        if hasattr(response_schema, "model_json_schema")
        else response_schema.schema()
    )
    system_prompt = (
        "Return only a JSON object that conforms to this JSON schema. "
        "Use the exact field names and required structure shown:\n"
        f"{json.dumps(schema_json, ensure_ascii=False)}"
    )
    try:
        response = httpx.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    *messages,
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0,
            },
            timeout=90.0,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise GroqAPIError(
            exc.response.status_code,
            model,
            _groq_error_message(exc.response.status_code, model),
        ) from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach the Groq API for model {model!r}.") from exc

    payload = response.json()
    try:
        response_text = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Groq returned an invalid chat-completion response.") from exc
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Groq returned an empty structured response.")
    if hasattr(response_schema, "model_validate_json"):
        return response_schema.model_validate_json(response_text)
    return response_schema.parse_raw(response_text)


def _merge_extraction_results(results: Sequence[T], response_schema: Type[T]) -> T:
    if not results:
        raise ValueError("No structured results were returned to combine.")
    if len(results) == 1:
        return results[0]

    merged = (
        results[0].model_dump()
        if hasattr(results[0], "model_dump")
        else results[0].dict()
    )
    for result in results[1:]:
        values = result.model_dump() if hasattr(result, "model_dump") else result.dict()
        if isinstance(merged.get("items"), list) and isinstance(values.get("items"), list):
            merged["items"].extend(values["items"])
        if isinstance(merged.get("text"), str) and isinstance(values.get("text"), str):
            merged["text"] = "\n\n".join(
                text for text in (merged["text"], values["text"]) if text.strip()
            )
        if "patientOrRef" in merged and "patientOrRef" in values:
            if not merged["patientOrRef"]:
                merged["patientOrRef"] = values["patientOrRef"]
        if not any(key in merged for key in ("items", "text", "patientOrRef")):
            raise ValueError(
                f"Cannot combine multi-page Groq vision results for {response_schema.__name__}."
            )

    if hasattr(response_schema, "model_validate"):
        return response_schema.model_validate(merged)
    return response_schema.parse_obj(merged)


def _chunk_text(text: str, max_chars: int) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            newline = text.rfind("\n", start, end)
            if newline > start:
                end = newline
        chunks.append(text[start:end].strip())
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return [chunk for chunk in chunks if chunk]


def _generate_with_groq(contents: object, response_schema: Type[T], api_key: str) -> T:
    user_content, has_images = _groq_user_content(contents)
    model = GROQ_VISION_MODEL if has_images else GROQ_TEXT_MODEL

    if not has_images:
        text_content = "\n\n".join(
            str(part["text"])
            for part in user_content
            if part.get("type") == "text"
        )
        return _groq_chat_completion(
            model,
            [{"role": "user", "content": text_content}],
            response_schema,
            api_key,
        )

    text_parts = [part for part in user_content if part.get("type") == "text"]
    image_parts = [part for part in user_content if part.get("type") == "image_url"]
    results = []
    for start in range(0, len(image_parts), GROQ_MAX_IMAGES_PER_REQUEST):
        page_group = image_parts[start:start + GROQ_MAX_IMAGES_PER_REQUEST]
        messages = [
            {
                "role": "user",
                "content": [
                    *text_parts,
                    *page_group,
                ],
            },
        ]
        results.append(_groq_chat_completion(model, messages, response_schema, api_key))
    return _merge_extraction_results(results, response_schema)


def _parse_response(response: object, schema: Type[T]) -> T:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    text = getattr(response, "text", None)
    if not text:
        raise ValueError("Gemini returned an empty structured response.")
    if hasattr(schema, "model_validate_json"):
        return schema.model_validate_json(text)
    return schema.parse_raw(text)


def generate_with_fallback(
    contents: object,
    response_schema: Type[T],
    client: Optional[genai.Client] = None,
) -> T:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    active_client = client
    last_gemini_error: Optional[Exception] = None

    if active_client is None and api_key:
        active_client = _client()

    if active_client is not None:
        for model in MODEL_FALLBACK_ORDER:
            try:
                response = active_client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=0.0,
                    ),
                )
                return _parse_response(response, response_schema)
            except Exception as exc:
                if _http_status(exc) not in GEMINI_FALLBACK_STATUSES:
                    raise
                last_gemini_error = exc
    else:
        last_gemini_error = RuntimeError(
            "Gemini credentials are missing; trying the configured Groq fallback."
        )

    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        return _generate_with_groq(contents, response_schema, groq_api_key)
    if last_gemini_error and api_key:
        raise RuntimeError(
            "All configured Gemini models failed and GROQ_API_KEY is not set."
        ) from last_gemini_error
    raise RuntimeError("Set GOOGLE_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY to enable audits.") from last_gemini_error


def _format_bill_pages(pages: Sequence[Dict[str, object]]) -> str:
    return "\n\n".join(
        f"[Bill page {page.get('page', 1)}]\n{str(page.get('text', '')).strip()}"
        for page in pages
        if str(page.get("text", "")).strip()
    )


def extract_bill_items(document: ExtractedDocument) -> BillExtraction:
    instructions = (
        "Transcribe every distinct billed line item from this invoice or bill. "
        "Preserve the line-item description and its billed amount as printed. "
        "Do not include totals, subtotals, tax summaries, or payments as line items. "
        "Return the patient, customer, or invoice reference when visible; otherwise use an empty string. "
        "Do not infer missing amounts."
    )
    if document.vision_bytes is not None:
        contents = [
            instructions,
            types.Part.from_bytes(
                data=document.vision_bytes,
                mime_type=document.vision_mime_type or "application/pdf",
            ),
        ]
    else:
        bill_text = _format_bill_pages(document.pages)
        contents = f"{instructions}\n\n{bill_text}"
        try:
            return generate_with_fallback(contents, BillExtraction)
        except GroqAPIError as exc:
            if exc.status_code != 413:
                raise
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise RuntimeError("Groq rejected the bill text and GROQ_API_KEY is unavailable.")
        results = [
            _generate_with_groq(
                f"{instructions}\n\nTranscribe only the bill items visible in this text segment. "
                f"Do not infer items from other pages.\n\n{chunk}",
                BillExtraction,
                groq_api_key,
            )
            for chunk in _chunk_text(bill_text, 8000)
        ]
        return _merge_extraction_results(results, BillExtraction)
    return generate_with_fallback(contents, BillExtraction)


def extract_policy_image_text(data: bytes, mime_type: str) -> str:
    response = generate_with_fallback(
        [
            "Transcribe all readable policy, contract, or rulebook text from this image exactly. "
            "Preserve clause numbers and headings. Do not summarize or add content.",
            types.Part.from_bytes(data=data, mime_type=mime_type),
        ],
        PolicyExtraction,
    )
    return response.text.strip()


def _domain_instructions(audit_mode: str) -> str:
    guidance = {
        "Healthcare": "Assess medical necessity, covered services, room/tariff limits, exclusions, and applicable cumulative benefit caps.",
        "Corporate Expense": "Assess business purpose, receipt/documentation requirements, category limits, per-day or per-person caps, and exclusions.",
        "Vendor Contract": "Assess contracted scope, agreed prices, renewal terms, included services, change-order requirements, and cumulative contract caps.",
        "Custom": "Assess the supplied rules consistently, including individual exclusions and cross-item or cumulative caps.",
    }
    return guidance.get(audit_mode, guidance["Custom"])


def _audit_prompt(
    audit_mode: str,
    extracted: Sequence[ExtractedBillLineItem],
    evidence_by_line: Sequence[Sequence[Dict[str, object]]],
    evidence_limit: int = 3,
    evidence_char_limit: int = 1000,
    bill_context: Optional[str] = None,
    full_policy_text: Optional[str] = None,
) -> str:
    evidence_ids: Dict[tuple[object, object, str], str] = {}
    evidence_blocks: List[str] = []
    line_sections = []
    for index, (line, evidence) in enumerate(zip(extracted, evidence_by_line), start=1):
        line_evidence_ids = []
        for item in evidence[:evidence_limit]:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            text = text[:evidence_char_limit]
            key = (item.get("source", "policy"), item.get("page", 1), text)
            if key not in evidence_ids:
                evidence_id = f"E{len(evidence_ids) + 1}"
                evidence_ids[key] = evidence_id
                evidence_blocks.append(
                    f"[{evidence_id} | Policy page {item.get('page', 1)}]\n{text}"
                )
            line_evidence_ids.append(evidence_ids[key])
        evidence_refs = ", ".join(line_evidence_ids) or "No matching policy evidence"
        line_sections.append(
            f"LINE {index}\nDescription: {line.item}\nBilled amount: {line.billedNum}\n"
            f"Relevant policy evidence IDs: {evidence_refs}"
        )

    bill_context_section = (
        f"Complete bill inventory for cumulative-cap checks:\n{bill_context}\n\n"
        if bill_context
        else ""
    )
    if full_policy_text is not None:
        evidence_section = (
            "COMPLETE POLICY TEXT (use this complete text when evaluating every target line; "
            "quote source_snippet exactly from it):\n"
            + full_policy_text
        )
    else:
        evidence_section = (
            "POLICY EVIDENCE (source_snippet quotes must be copied verbatim):\n"
            + "\n\n".join(evidence_blocks)
            if evidence_blocks
            else "POLICY EVIDENCE:\n[No matching policy evidence was found.]"
        )
    return (
        f"You are auditing a bill in {audit_mode} mode. { _domain_instructions(audit_mode) }\n"
        "Evaluate every target line item in this request. Check individual exclusions "
        "and cross-item or cumulative caps. Never invent policy terms, caps, or clauses. Keep the output "
        "items in the same order as the target lines, include exactly one audit row per target line, and use the "
        "billed amount provided rather than recalculating it. For each line, evaluate against the entire "
        "policy text above. First write concise, auditable reasoning_steps that identify the matching rule, "
        "explain its applicability, and show any cap or amount calculation; "
        "provide a brief rationale rather than hidden chain-of-thought; "
        "only then determine approvedNum and status. Set approvedNum between zero and billedNum. "
        "Use status approved when fully allowed, partial when some amount is allowed, and flagged when "
        "none is allowed or the policy provides no verifiable basis for approval. Use the complete bill "
        "inventory when checking cumulative caps. The source_snippet must be an exact verbatim quotation "
        "from the identified policy evidence; use an empty string if no "
        "relevant policy text exists. Put the policy section identifier in clause where available; otherwise "
        "use a concise clause description. Explain the decision in note.\n\n"
        + bill_context_section
        + evidence_section
        + "\n\nTARGET LINE ITEMS:\n"
        + "\n\n".join(line_sections)
    )


def _finite_nonnegative(value: float) -> float:
    return max(0.0, float(value)) if math.isfinite(float(value)) else 0.0


def _best_verbatim_snippet(
    claimed: str,
    evidence: Sequence[Dict[str, object]],
    item_name: str,
) -> str:
    stop_words = {
        "a", "an", "and", "for", "from", "in", "of", "on", "or", "the", "to", "with",
        "charge", "charges", "fee", "fees", "item", "service",
    }
    keywords = {
        token
        for token in re.findall(r"[\w]+", item_name.lower())
        if token not in stop_words and len(token) > 1
    }
    if not keywords:
        return ""

    candidate = claimed.strip().strip("\"'“”‘’")
    for source in evidence:
        text = str(source["text"])
        candidate_tokens = set(re.findall(r"[\w]+", candidate.lower()))
        if candidate and candidate in text and keywords.intersection(candidate_tokens):
            return candidate

    sentences = []
    for source in evidence:
        text = str(source["text"])
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
            sentence = sentence.strip()
            if sentence:
                sentence_tokens = set(re.findall(r"[\w]+", sentence.lower()))
                score = len(keywords.intersection(sentence_tokens))
                if score:
                    sentences.append((score, sentence))
    if not sentences:
        return ""
    return max(sentences, key=lambda match: match[0])[1]


def _line_match_key(value: str) -> str:
    return re.sub(r"\W+", "", value.lower())


def _audit_rows(
    bill_lines: Sequence[ExtractedBillLineItem],
    generated: Sequence[AuditLineItem],
    evidence_by_line: Sequence[Sequence[Dict[str, object]]],
) -> List[AuditLineItem]:
    available = list(generated)
    rows = []
    for index, line in enumerate(bill_lines):
        matching_index = next(
            (
                candidate_index
                for candidate_index, candidate in enumerate(available)
                if _line_match_key(candidate.item) == _line_match_key(line.item)
            ),
            None,
        )
        if matching_index is None and available:
            matching_index = 0

        model_row = available.pop(matching_index) if matching_index is not None else None
        evidence = evidence_by_line[index]
        billed = _finite_nonnegative(line.billedNum)
        approved = min(
            billed,
            _finite_nonnegative(model_row.approvedNum) if model_row else 0.0,
        )
        source_snippet = _best_verbatim_snippet(
            model_row.source_snippet if model_row else "",
            evidence,
            line.item,
        )
        if approved > 0 and not source_snippet:
            approved = 0.0
        if approved >= billed and billed > 0:
            status = "approved"
        elif approved > 0:
            status = "partial"
        else:
            status = "flagged"

        rows.append(
            AuditLineItem(
                reasoning_steps=(
                    model_row.reasoning_steps.strip()
                    if model_row and model_row.reasoning_steps.strip()
                    else "No supported policy evidence was available to justify a payment."
                ),
                item=line.item.strip() or "Unlabeled bill item",
                clause=model_row.clause.strip() if model_row else "Policy basis not established",
                billedNum=billed,
                approvedNum=approved,
                status=status,
                note=(
                    model_row.note.strip()
                    if model_row and model_row.note.strip()
                    else "No verifiable policy basis was returned for this line item."
                ),
                source_snippet=source_snippet,
            )
        )
    return rows


def _audit_with_size_fallback(
    audit_mode: str,
    bill_lines: Sequence[ExtractedBillLineItem],
    evidence_by_line: Sequence[Sequence[Dict[str, object]]],
    full_policy_text: Optional[str] = None,
) -> AuditLineItems:
    prompt = _audit_prompt(
        audit_mode,
        bill_lines,
        evidence_by_line,
        full_policy_text=full_policy_text,
    )
    try:
        return generate_with_fallback(prompt, AuditLineItems)
    except GroqAPIError as exc:
        if exc.status_code != 413:
            raise

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise RuntimeError("Groq rejected the audit payload and GROQ_API_KEY is unavailable.")

    compact_prompt = _audit_prompt(
        audit_mode,
        bill_lines,
        evidence_by_line,
        evidence_limit=1,
        evidence_char_limit=450,
    )
    try:
        return _generate_with_groq(compact_prompt, AuditLineItems, groq_api_key)
    except GroqAPIError as exc:
        if exc.status_code != 413:
            raise

    bill_context = "\n".join(
        f"{index}. {line.item[:100]} — {line.billedNum}"
        for index, line in enumerate(bill_lines, start=1)
    )

    def audit_range(start: int, end: int) -> List[AuditLineItem]:
        range_prompt = _audit_prompt(
            audit_mode,
            bill_lines[start:end],
            evidence_by_line[start:end],
            evidence_limit=1,
            evidence_char_limit=450,
            bill_context=bill_context,
        )
        try:
            return _generate_with_groq(range_prompt, AuditLineItems, groq_api_key).items
        except GroqAPIError as exc:
            if exc.status_code != 413:
                raise
            if end - start <= 1:
                raise RuntimeError(
                    "Groq still rejects a single-line audit after reducing its policy evidence. "
                    "The bill or policy content may exceed the provider's request limit."
                ) from exc
            midpoint = start + (end - start) // 2
            return audit_range(start, midpoint) + audit_range(midpoint, end)

    batched_items = []
    for start in range(0, len(bill_lines), AUDIT_BATCH_SIZE):
        batched_items.extend(audit_range(start, min(start + AUDIT_BATCH_SIZE, len(bill_lines))))
    return AuditLineItems(items=batched_items)


def run_audit(
    document: ExtractedDocument,
    policy_pages: Sequence[Dict[str, object]],
    custom_notes: str,
    audit_mode: str,
    profile_name: str,
    bill_name: str,
    rulebook_name: str,
) -> AuditResponse:
    extracted = extract_bill_items(document)
    bill_lines = list(extracted.items)
    policy_sections = []
    for page in policy_pages:
        page_text = str(page.get("text", "")).strip()
        if not page_text:
            continue
        page_number = page.get("page", 1)
        policy_sections.append(
            {
                "page": page_number,
                "source": str(page.get("source", "policy")),
                "text": f"[Policy page {page_number}]\n{page_text}",
            }
        )
    if custom_notes.strip():
        policy_sections.append(
            {
                "page": 0,
                "source": "custom_notes",
                "text": f"[Policy page 0 | custom notes]\n{custom_notes.strip()}",
            }
        )
    full_policy_text = "\n\n".join(section["text"] for section in policy_sections)

    if len(full_policy_text) < 25_000:
        all_policy_evidence = [
            {
                "page": section["page"],
                "source": section["source"],
                "text": section["text"],
            }
            for section in policy_sections
        ]
        evidence_by_line = [all_policy_evidence for _ in bill_lines]
        prompt_policy_text: Optional[str] = full_policy_text or None
    else:
        index = RulebookIndex()
        try:
            index.add_pages(policy_pages, custom_notes)
            evidence_by_line = [index.query(line.item, count=8) for line in bill_lines]
        finally:
            index.close()
        prompt_policy_text = None

    if bill_lines and policy_sections:
        audited = _audit_with_size_fallback(
            audit_mode,
            bill_lines,
            evidence_by_line,
            full_policy_text=prompt_policy_text,
        )
        audit_rows = _audit_rows(bill_lines, audited.items, evidence_by_line)
    else:
        audit_rows = [
            AuditLineItem(
                reasoning_steps="No policy text was provided; therefore no amount can be supported.",
                item=line.item.strip() or "Unlabeled bill item",
                clause="No policy provided",
                billedNum=_finite_nonnegative(line.billedNum),
                approvedNum=0.0,
                status="flagged",
                note="No policy or rulebook text was provided to verify this charge.",
                source_snippet="",
            )
            for line in bill_lines
        ]

    total_billed = math.fsum(row.billedNum for row in audit_rows)
    total_approved = math.fsum(row.approvedNum for row in audit_rows)
    total_disputed = max(0.0, total_billed - total_approved)
    letter = generate_cover_letter(
        profile_name=profile_name,
        patient_or_ref=extracted.patientOrRef.strip() or bill_name,
        audit_mode=audit_mode,
        rulebook_name=rulebook_name,
        items=audit_rows,
        total_billed=total_billed,
        approved=total_approved,
        disputed=total_disputed,
    )
    return AuditResponse(
        patientOrRef=extracted.patientOrRef.strip() or bill_name,
        domain=audit_mode,
        totalBilledNum=total_billed,
        approvedNum=total_approved,
        disputedNum=total_disputed,
        items=audit_rows,
        coverLetter=letter,
    )
