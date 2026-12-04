import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

try:
    from .auditor import run_audit
    from .rag_engine import ExtractedDocument
except ImportError:
    from auditor import run_audit
    from rag_engine import ExtractedDocument


@dataclass(frozen=True)
class GoldLine:
    item: str
    billed: float
    approved: float
    status: str


@dataclass(frozen=True)
class AuditBatch:
    mode: str
    reference: str
    policy_text: str
    lines: Sequence[GoldLine]


BATCHES = [
    AuditBatch(
        mode="Healthcare",
        reference="CL-BENCH-HEALTH-01",
        policy_text=(
            "H-1: Outpatient consultations are covered up to INR 4,000 per visit. "
            "H-2: General ward accommodation is covered up to INR 3,500 per night. "
            "H-3: Hospital registration and administrative fees are excluded and are not reimbursable."
        ),
        lines=(
            GoldLine("Outpatient consultation", 5000.0, 4000.0, "partial"),
            GoldLine("General ward accommodation for two nights", 14000.0, 7000.0, "partial"),
            GoldLine("Hospital registration and administration fee", 1200.0, 0.0, "flagged"),
        ),
    ),
    AuditBatch(
        mode="Corporate Expense",
        reference="CL-BENCH-CORP-02",
        policy_text=(
            "C-1: Domestic economy airfare is reimbursable up to INR 15,000 per trip. "
            "C-2: Airline seat-upgrade fees are excluded and are not reimbursable. "
            "C-3: Client meals are reimbursable up to INR 3,000 per attendee per day."
        ),
        lines=(
            GoldLine("Domestic economy airfare", 9200.0, 9200.0, "approved"),
            GoldLine("Airline seat-upgrade fee", 2800.0, 0.0, "flagged"),
            GoldLine("Client dinner for one attendee", 3600.0, 3000.0, "partial"),
        ),
    ),
    AuditBatch(
        mode="Vendor Contract",
        reference="CL-BENCH-VENDOR-03",
        policy_text=(
            "V-1: An annual renewal activation fee is not payable for an automatic renewal. "
            "V-2: The monthly platform subscription for the contracted 25 seats is INR 75,000."
        ),
        lines=(
            GoldLine("Annual activation fee for automatic renewal", 15000.0, 0.0, "flagged"),
            GoldLine("Monthly platform subscription for 25 seats", 75000.0, 75000.0, "approved"),
        ),
    ),
    AuditBatch(
        mode="Custom",
        reference="CL-BENCH-CUSTOM-04",
        policy_text=(
            "X-1: On-site maintenance visits are eligible up to INR 2,000 per visit. "
            "X-2: Late-payment penalty fees are excluded and are not reimbursable."
        ),
        lines=(
            GoldLine("On-site maintenance visit", 2500.0, 2000.0, "partial"),
            GoldLine("Late-payment penalty fee", 800.0, 0.0, "flagged"),
        ),
    ),
]


def _normalized_item(value: str) -> str:
    return re.sub(r"\W+", "", value.lower())


def _close(actual: float, expected: float) -> bool:
    return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=0.01)


def _match_lines(gold_lines: Sequence[GoldLine], actual_lines: Sequence[object]) -> Dict[str, object]:
    unmatched = list(actual_lines)
    matches = {}
    for gold in gold_lines:
        expected = _normalized_item(gold.item)
        match_index = next(
            (
                index
                for index, actual in enumerate(unmatched)
                if _normalized_item(actual.item)
                and (
                    expected == _normalized_item(actual.item)
                    or expected in _normalized_item(actual.item)
                    or _normalized_item(actual.item) in expected
                )
            ),
            None,
        )
        matches[gold.item] = unmatched.pop(match_index) if match_index is not None else None
    return matches


def run_benchmark() -> None:
    status_matches = 0
    payout_matches = 0
    citation_matches = 0
    total_cases = sum(len(batch.lines) for batch in BATCHES)
    latencies: List[float] = []

    for batch in BATCHES:
        bill_text = (
            f"Invoice reference: {batch.reference}\n"
            "BILLED LINE ITEMS:\n"
            + "\n".join(
                f"{index}. {line.item} - INR {line.billed:,.2f}"
                for index, line in enumerate(batch.lines, start=1)
            )
        )
        document = ExtractedDocument(
            pages=[{"page": 1, "text": bill_text}]
        )
        policy_pages = [{"page": 1, "text": batch.policy_text}]

        started = time.perf_counter()
        result = run_audit(
            document=document,
            policy_pages=policy_pages,
            custom_notes="",
            audit_mode=batch.mode,
            profile_name="ClaimLens Benchmark",
            bill_name=f"{batch.reference}.txt",
            rulebook_name=f"{batch.mode} benchmark rules",
        )
        latencies.append(time.perf_counter() - started)

        actual_by_item = _match_lines(batch.lines, result.items)
        expected_billed = math.fsum(line.billed for line in batch.lines)
        expected_approved = math.fsum(line.approved for line in batch.lines)
        expected_disputed = expected_billed - expected_approved
        batch_totals_match = (
            _close(result.totalBilledNum, expected_billed)
            and _close(result.approvedNum, expected_approved)
            and _close(result.disputedNum, expected_disputed)
        )

        for expected_line in batch.lines:
            actual_line = actual_by_item[expected_line.item]
            if actual_line is None:
                continue
            if actual_line.status == expected_line.status:
                status_matches += 1
            if (
                batch_totals_match
                and _close(actual_line.billedNum, expected_line.billed)
                and _close(actual_line.approvedNum, expected_line.approved)
            ):
                payout_matches += 1
            citation = actual_line.source_snippet.strip()
            if citation and citation in batch.policy_text:
                citation_matches += 1

    rows = (
        ("Status Match %", status_matches),
        ("Exact Payout Math Match %", payout_matches),
        ("Verbatim Citation Faithfulness %", citation_matches),
    )
    print(f"{'Metric':<40} {'Result':>16}")
    print("-" * 58)
    for label, matches in rows:
        print(f"{label:<40} {matches:>3}/{total_cases} ({matches / total_cases * 100:5.1f}%)")
    average_latency = math.fsum(latencies) / len(latencies) if latencies else 0.0
    print(f"{'Average Latency in seconds':<40} {average_latency:>10.2f} s")
    print(f"Evaluated {total_cases} line items in {len(latencies)} batched audits.")


if __name__ == "__main__":
    run_benchmark()
