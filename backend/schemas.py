from typing import Literal

from pydantic import BaseModel


class AuditLineItem(BaseModel):
    reasoning_steps: str
    item: str
    clause: str
    billedNum: float
    approvedNum: float
    status: Literal["approved", "partial", "flagged"]
    note: str
    source_snippet: str


class AuditResponse(BaseModel):
    patientOrRef: str
    domain: str
    totalBilledNum: float
    approvedNum: float
    disputedNum: float
    items: list[AuditLineItem]
    coverLetter: str


class ExtractedBillLineItem(BaseModel):
    item: str
    billedNum: float


class BillExtraction(BaseModel):
    patientOrRef: str
    items: list[ExtractedBillLineItem]


class PolicyExtraction(BaseModel):
    text: str


class AuditLineItems(BaseModel):
    items: list[AuditLineItem]
