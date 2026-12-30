"""Deterministic business rules for refund eligibility.

These rules are enforced strictly in Python code and cannot be overridden by the LLM.
"""

from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, Literal

MAX_REFUND_DAYS = 7
AUTO_APPROVE_LIMIT_RS = 1000.0
MAX_RECENT_AUTO_REFUNDS = 2
FRAUD_LOOKBACK_DAYS = 30
BLOCKING_REFUND_STATUSES = frozenset(
    {"approved", "pending_human", "human_approved", "human_rejected"}
)

DecisionType = Literal["approve", "reject", "human_approval"]


@dataclass(frozen=True)
class RefundDecision:
    """Structured result of evaluating refund eligibility."""

    decision: DecisionType
    reason: str
    rule_triggered: str
    days_since_delivery: int | None = None
    amount: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_refund_eligibility(
    order: dict[str, Any],
    customer_id: str,
    existing_refund: dict[str, Any] | None = None,
    today: date | None = None,
    refund_amount: float | None = None,
    recent_refund_count: int = 0,
) -> RefundDecision:
    """Evaluate all refund rules for a given order and customer.

    Checks in order:
    1. Customer ownership
    2. One refund per order
    3. Order delivered status
    4. 7-day delivery window
    5. Valid refund amount (supports partial refunds up to order total)
    6. Fraud / repeat-refunder check (escalates to human if >= 2 recent refunds)
    7. Rs 1,000 auto-approval vs human-approval threshold
    """
    clean_customer_id = customer_id.strip().upper()
    order_customer_id = str(order.get("customer_id", "")).strip().upper()

    if not clean_customer_id or order_customer_id != clean_customer_id:
        return RefundDecision(
            decision="reject",
            reason="Access denied: you can only request a refund for your own order.",
            rule_triggered="customer_ownership",
        )

    if existing_refund and existing_refund.get("status") in BLOCKING_REFUND_STATUSES:
        existing_status = existing_refund["status"]
        return RefundDecision(
            decision="reject",
            reason=f"This order already has a refund record (status: {existing_status}). Only one refund is allowed per order.",
            rule_triggered="single_refund_per_order",
            amount=float(order.get("amount", 0.0)),
        )

    order_status = str(order.get("status", "")).lower()
    delivered_date_raw = order.get("delivered_date")
    if order_status != "delivered" or not delivered_date_raw:
        return RefundDecision(
            decision="reject",
            reason=f"Order is not eligible for a refund because its status is '{order_status}'. Only delivered orders can be refunded.",
            rule_triggered="order_not_delivered",
            amount=float(order.get("amount", 0.0)),
        )

    delivered_date = date.fromisoformat(str(delivered_date_raw))
    ref_date = today or date.today()
    days_since_delivery = (ref_date - delivered_date).days
    order_total = float(order.get("amount", 0.0))
    amount = float(refund_amount) if refund_amount is not None else order_total

    if amount <= 0 or amount > order_total:
        return RefundDecision(
            decision="reject",
            reason=f"Invalid refund amount Rs {amount:.2f}: must be greater than Rs 0 and at most Rs {order_total:.2f}.",
            rule_triggered="invalid_refund_amount",
            days_since_delivery=days_since_delivery,
            amount=amount,
        )

    if days_since_delivery < 0:
        return RefundDecision(
            decision="reject",
            reason="Invalid delivery date: delivery date cannot be in the future.",
            rule_triggered="invalid_delivery_date",
            days_since_delivery=days_since_delivery,
            amount=amount,
        )

    if days_since_delivery > MAX_REFUND_DAYS:
        return RefundDecision(
            decision="reject",
            reason=f"Refund window expired: order was delivered {days_since_delivery} days ago (maximum allowed is {MAX_REFUND_DAYS} days).",
            rule_triggered="delivery_window_expired",
            days_since_delivery=days_since_delivery,
            amount=amount,
        )

    if recent_refund_count >= MAX_RECENT_AUTO_REFUNDS:
        return RefundDecision(
            decision="human_approval",
            reason=(
                f"Escalated for human approval: customer already has {recent_refund_count} "
                f"refund(s) in the last {FRAUD_LOOKBACK_DAYS} days "
                f"(auto-approval limit is {MAX_RECENT_AUTO_REFUNDS})."
            ),
            rule_triggered="fraud_repeat_refunder",
            days_since_delivery=days_since_delivery,
            amount=amount,
        )

    if amount <= AUTO_APPROVE_LIMIT_RS:
        return RefundDecision(
            decision="approve",
            reason=f"Eligible for automatic refund: Rs {amount:.2f} is within the Rs {AUTO_APPROVE_LIMIT_RS:.0f} limit and delivered {days_since_delivery} day(s) ago.",
            rule_triggered="auto_approve_limit",
            days_since_delivery=days_since_delivery,
            amount=amount,
        )

    return RefundDecision(
        decision="human_approval",
        reason=f"Escalated for human approval: Rs {amount:.2f} exceeds the Rs {AUTO_APPROVE_LIMIT_RS:.0f} auto-approval limit (delivered {days_since_delivery} day(s) ago).",
        rule_triggered="human_approval_required",
        days_since_delivery=days_since_delivery,
        amount=amount,
    )
