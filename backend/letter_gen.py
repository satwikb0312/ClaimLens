from typing import Sequence

try:
    from .schemas import AuditLineItem
except ImportError:
    from schemas import AuditLineItem


def _money(amount: float) -> str:
    return f"₹{amount:,.2f}"


def generate_cover_letter(
    profile_name: str,
    patient_or_ref: str,
    audit_mode: str,
    rulebook_name: str,
    items: Sequence[AuditLineItem],
    total_billed: float,
    approved: float,
    disputed: float,
) -> str:
    disputed_lines = [item for item in items if item.approvedNum < item.billedNum]
    details = "\n".join(
        (
            f"- {item.item} ({item.clause}): billed {_money(item.billedNum)}, "
            f"recommended {_money(item.approvedNum)}, disputed "
            f"{_money(max(0.0, item.billedNum - item.approvedNum))}. "
            f"Basis: {item.note}"
        )
        for item in disputed_lines
    )
    if not details:
        details = "No line-item deductions were identified in this review."

    return (
        "To,\n"
        "Claims and Billing Adjudication Desk\n\n"
        f"Subject: Formal {audit_mode} Audit and Reconciliation — {patient_or_ref}\n\n"
        "Dear Adjudication Team,\n\n"
        f"Please review the attached line-by-line assessment prepared by {profile_name} "
        f"against {rulebook_name or 'the supplied policy materials'}.\n\n"
        "FINANCIAL SUMMARY\n"
        f"Total billed: {_money(total_billed)}\n"
        f"Recommended approved amount: {_money(approved)}\n"
        f"Amount in dispute: {_money(disputed)}\n\n"
        "ITEMS REQUIRING REVIEW\n"
        f"{details}\n\n"
        f"Kindly process the supported amount of {_money(approved)} and provide an "
        "itemized explanation for any amount not accepted. The cited policy excerpts "
        "are reproduced verbatim in the accompanying audit for verification.\n\n"
        "Sincerely,\n"
        f"{profile_name}\n"
        "Generated via ClaimLens"
    )
