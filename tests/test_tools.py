"""Tests for create_refund() and rule enforcement in agent/tools.py."""

from pathlib import Path

import pytest

from agent.rag import search_policy
from agent.tools import (
    create_refund,
    get_order,
    list_pending_refunds,
    resolve_human_refund,
)
from data.seed import seed_database


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    """Create and seed an isolated SQLite database for each test."""
    db_file = tmp_path / "test_refund_tools.db"
    seed_database(db_path=db_file, reset=True)
    return db_file


def test_create_refund_auto_approves_small_order(temp_db: Path) -> None:
    result = create_refund("ORD-1001", "CUST-101", "Item arrived broken", db_path=temp_db)
    assert result["created"] is True
    assert result["decision"] == "approve"
    assert result["status"] == "approved"
    assert result["amount"] == 499.0

    # Second attempt for the same order must be rejected
    second = create_refund("ORD-1001", "CUST-101", "Trying again", db_path=temp_db)
    assert second["created"] is False
    assert second["decision"] == "reject"
    assert second["rule_triggered"] == "single_refund_per_order"


def test_create_refund_sends_large_order_to_human(temp_db: Path) -> None:
    result = create_refund("ORD-1007", "CUST-101", "Keyboard keys stuck", db_path=temp_db)
    assert result["created"] is True
    assert result["decision"] == "human_approval"
    assert result["status"] == "pending_human"

    order_check = get_order("ORD-1007", "CUST-101", db_path=temp_db)
    assert order_check["existing_refund"]["status"] == "pending_human"


def test_create_refund_rejects_expired_order_without_saving(temp_db: Path) -> None:
    result = create_refund("ORD-1012", "CUST-101", "Stopped working", db_path=temp_db)
    assert result["created"] is False
    assert result["decision"] == "reject"
    assert result["rule_triggered"] == "delivery_window_expired"

    order_check = get_order("ORD-1012", "CUST-101", db_path=temp_db)
    assert order_check["existing_refund"] is None


def test_create_refund_blocks_other_customer(temp_db: Path) -> None:
    result = create_refund("ORD-1001", "CUST-102", "Want refund", db_path=temp_db)
    assert result["created"] is False
    assert result["decision"] == "reject"
    assert result["rule_triggered"] == "order_lookup_failed"


def test_create_refund_requires_reason(temp_db: Path) -> None:
    result = create_refund("ORD-1001", "CUST-101", "   ", db_path=temp_db)
    assert result["created"] is False
    assert result["rule_triggered"] == "missing_reason"


def test_search_policy_finds_window_and_limit_sections() -> None:
    window_hits = search_policy("how many days after delivery can I get a refund")
    assert len(window_hits) > 0
    assert any("Eligibility Window" in hit["title"] for hit in window_hits)

    limit_hits = search_policy("Rs 1000 human approval limit")
    assert len(limit_hits) > 0
    assert any("Refund Approval Limits" in hit["title"] for hit in limit_hits)


def test_search_policy_empty_query_returns_empty() -> None:
    assert search_policy("   ") == []


def test_list_and_approve_human_refund(temp_db: Path) -> None:
    pending = list_pending_refunds(db_path=temp_db)
    assert any(item["order_id"] == "ORD-1020" for item in pending)
    target = next(item for item in pending if item["order_id"] == "ORD-1020")

    res = resolve_human_refund(
        refund_id=target["refund_id"],
        approve=True,
        reviewer_note="Verified photo of broken zipper.",
        db_path=temp_db,
    )
    assert res["updated"] is True
    assert res["status"] == "human_approved"

    # Should no longer appear in pending list
    assert all(item["order_id"] != "ORD-1020" for item in list_pending_refunds(db_path=temp_db))

    # Cannot decide the same refund twice
    again = resolve_human_refund(refund_id=target["refund_id"], approve=False, db_path=temp_db)
    assert again["updated"] is False


def test_reject_human_refund_blocks_resubmission(temp_db: Path) -> None:
    created = create_refund("ORD-1007", "CUST-101", "Keys feel loud", db_path=temp_db)
    assert created["status"] == "pending_human"

    rejected = resolve_human_refund(
        refund_id=created["refund_id"],
        approve=False,
        reviewer_note="Normal mechanical keyboard sound, not defective.",
        db_path=temp_db,
    )
    assert rejected["updated"] is True
    assert rejected["status"] == "human_rejected"

    retry = create_refund("ORD-1007", "CUST-101", "Please try again", db_path=temp_db)
    assert retry["created"] is False
    assert retry["decision"] == "reject"
    assert retry["rule_triggered"] == "single_refund_per_order"


def test_resolve_human_refund_not_found(temp_db: Path) -> None:
    res = resolve_human_refund(refund_id=99999, approve=True, db_path=temp_db)
    assert res["updated"] is False


def test_partial_refund_small_item_auto_approves_on_large_order(temp_db: Path) -> None:
    # ORD-1007 total is Rs 2,499, but Keycap Puller alone is Rs 300 (<= Rs 1,000)
    order_data = get_order("ORD-1007", "CUST-101", db_path=temp_db)
    assert len(order_data["items"]) == 2

    res = create_refund(
        "ORD-1007",
        "CUST-101",
        "Keycap puller was missing from the box",
        db_path=temp_db,
        item_names=["Keycap Puller"],
    )
    assert res["created"] is True
    assert res["decision"] == "approve"
    assert res["status"] == "approved"
    assert res["amount"] == 300.0
    assert "Keycap Puller" in res["refunded_items"]


def test_partial_refund_unknown_item_rejected(temp_db: Path) -> None:
    res = create_refund(
        "ORD-1007",
        "CUST-101",
        "Missing item",
        db_path=temp_db,
        item_names=["Nonexistent Gadget"],
    )
    assert res["created"] is False
    assert res["decision"] == "reject"
    assert res["rule_triggered"] == "invalid_refund_items"


def test_fraud_repeat_refunder_escalates_third_small_refund(temp_db: Path) -> None:
    from datetime import date, timedelta
    from data.db import get_connection

    today = date.today()
    with get_connection(temp_db) as conn:
        conn.execute(
            """
            INSERT INTO orders (
                order_id, customer_id, customer_name, item_name, amount, status, order_date, delivered_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "ORD-1099",
                "CUST-101",
                "Aarav Sharma",
                "Charging Brick",
                350.0,
                "delivered",
                (today - timedelta(days=2)).isoformat(),
                (today - timedelta(days=1)).isoformat(),
            ),
        )

    # First 2 small refunds auto-approve
    r1 = create_refund("ORD-1001", "CUST-101", "Broken cable", db_path=temp_db)
    r2 = create_refund("ORD-1002", "CUST-101", "Broken mouse", db_path=temp_db)
    assert r1["status"] == "approved"
    assert r2["status"] == "approved"

    # 3rd small refund within 30 days must go to human approval
    r3 = create_refund("ORD-1099", "CUST-101", "Broken brick", db_path=temp_db)
    assert r3["created"] is True
    assert r3["decision"] == "human_approval"
    assert r3["status"] == "pending_human"
    assert r3["rule_triggered"] == "fraud_repeat_refunder"
