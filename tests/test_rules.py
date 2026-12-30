"""Unit tests for customer order lookup and deterministic refund rules."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from agent.rules import evaluate_refund_eligibility
from agent.tools import get_order
from data.seed import seed_database


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    """Create and seed an isolated SQLite database for each test."""
    db_file = tmp_path / "test_refund.db"
    seed_database(db_path=db_file, reset=True)
    return db_file


# --- get_order() tests ---


def test_get_order_success_for_owner(temp_db: Path) -> None:
    result = get_order("ORD-1001", "CUST-101", db_path=temp_db)
    assert result["found"] is True
    assert result["authorized"] is True
    assert result["order"]["item_name"] == "USB-C Fast Cable"
    assert result["existing_refund"] is None


def test_get_order_case_insensitive_ids(temp_db: Path) -> None:
    result = get_order(" ord-1001 ", " cust-101 ", db_path=temp_db)
    assert result["found"] is True
    assert result["order"]["order_id"] == "ORD-1001"


def test_get_order_denies_other_customer_without_leaking_data(temp_db: Path) -> None:
    result = get_order("ORD-1001", "CUST-102", db_path=temp_db)
    assert result["found"] is False
    assert result["authorized"] is False
    assert "order" not in result
    assert "Access denied" in result["error"]


def test_get_order_not_found(temp_db: Path) -> None:
    result = get_order("ORD-9999", "CUST-101", db_path=temp_db)
    assert result["found"] is False
    assert result["authorized"] is True


def test_get_order_empty_inputs(temp_db: Path) -> None:
    result = get_order("", "CUST-101", db_path=temp_db)
    assert result["found"] is False
    assert result["authorized"] is False


# --- evaluate_refund_eligibility() tests ---


def test_rule_auto_approve_small_recent_order(temp_db: Path) -> None:
    data = get_order("ORD-1001", "CUST-101", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-101", data["existing_refund"])
    assert decision.decision == "approve"
    assert decision.rule_triggered == "auto_approve_limit"


def test_rule_auto_approve_delivered_today(temp_db: Path) -> None:
    data = get_order("ORD-1006", "CUST-104", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-104", data["existing_refund"])
    assert decision.decision == "approve"
    assert decision.days_since_delivery == 0


def test_rule_boundary_exactly_7_days_approved(temp_db: Path) -> None:
    data = get_order("ORD-1003", "CUST-102", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-102", data["existing_refund"])
    assert decision.decision == "approve"
    assert decision.days_since_delivery == 7


def test_rule_boundary_exactly_1000_rs_approved(temp_db: Path) -> None:
    data = get_order("ORD-1005", "CUST-103", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-103", data["existing_refund"])
    assert decision.decision == "approve"
    assert decision.amount == 1000.0


def test_rule_boundary_1001_rs_requires_human_approval(temp_db: Path) -> None:
    data = get_order("ORD-1008", "CUST-102", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-102", data["existing_refund"])
    assert decision.decision == "human_approval"
    assert decision.rule_triggered == "human_approval_required"


def test_rule_large_order_requires_human_approval(temp_db: Path) -> None:
    data = get_order("ORD-1007", "CUST-101", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-101", data["existing_refund"])
    assert decision.decision == "human_approval"


def test_rule_boundary_8_days_rejected(temp_db: Path) -> None:
    data = get_order("ORD-1012", "CUST-101", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-101", data["existing_refund"])
    assert decision.decision == "reject"
    assert decision.rule_triggered == "delivery_window_expired"
    assert decision.days_since_delivery == 8


def test_rule_expired_large_order_rejected_not_escalated(temp_db: Path) -> None:
    data = get_order("ORD-1013", "CUST-102", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-102", data["existing_refund"])
    assert decision.decision == "reject"
    assert decision.rule_triggered == "delivery_window_expired"


@pytest.mark.parametrize(
    ("order_id", "customer_id"),
    [
        ("ORD-1016", "CUST-101"),  # shipped
        ("ORD-1017", "CUST-103"),  # pending
        ("ORD-1018", "CUST-104"),  # cancelled
    ],
)
def test_rule_undelivered_or_cancelled_rejected(temp_db: Path, order_id: str, customer_id: str) -> None:
    data = get_order(order_id, customer_id, db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], customer_id, data["existing_refund"])
    assert decision.decision == "reject"
    assert decision.rule_triggered == "order_not_delivered"


def test_rule_customer_mismatch_rejected(temp_db: Path) -> None:
    data = get_order("ORD-1001", "CUST-101", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-999", None)
    assert decision.decision == "reject"
    assert decision.rule_triggered == "customer_ownership"


def test_rule_already_approved_refund_rejected(temp_db: Path) -> None:
    data = get_order("ORD-1019", "CUST-104", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-104", data["existing_refund"])
    assert decision.decision == "reject"
    assert decision.rule_triggered == "single_refund_per_order"


def test_rule_pending_human_refund_rejected(temp_db: Path) -> None:
    data = get_order("ORD-1020", "CUST-105", db_path=temp_db)
    decision = evaluate_refund_eligibility(data["order"], "CUST-105", data["existing_refund"])
    assert decision.decision == "reject"
    assert decision.rule_triggered == "single_refund_per_order"


def test_rule_future_delivery_date_rejected() -> None:
    future_order = {
        "order_id": "ORD-FUTURE",
        "customer_id": "CUST-101",
        "amount": 200.0,
        "status": "delivered",
        "delivered_date": (date.today() + timedelta(days=2)).isoformat(),
    }
    decision = evaluate_refund_eligibility(future_order, "CUST-101", None)
    assert decision.decision == "reject"
    assert decision.rule_triggered == "invalid_delivery_date"


def test_rule_fraud_repeat_refunder_escalates_small_order(temp_db: Path) -> None:
    data = get_order("ORD-1001", "CUST-101", db_path=temp_db)
    decision = evaluate_refund_eligibility(
        data["order"], "CUST-101", data["existing_refund"], recent_refund_count=2
    )
    assert decision.decision == "human_approval"
    assert decision.rule_triggered == "fraud_repeat_refunder"


def test_rule_fraud_does_not_override_expired_rejection(temp_db: Path) -> None:
    data = get_order("ORD-1012", "CUST-101", db_path=temp_db)
    decision = evaluate_refund_eligibility(
        data["order"], "CUST-101", data["existing_refund"], recent_refund_count=5
    )
    assert decision.decision == "reject"
    assert decision.rule_triggered == "delivery_window_expired"
