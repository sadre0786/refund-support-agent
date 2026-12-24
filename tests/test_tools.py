"""Tests for create_refund() and rule enforcement in agent/tools.py."""

from pathlib import Path

import pytest

from agent.tools import create_refund, get_order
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
