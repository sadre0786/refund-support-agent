"""Agent tools for looking up orders, searching policy, and creating refunds."""

from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from agent.rag import DEFAULT_POLICY_PATH, search_policy
from agent.rules import FRAUD_LOOKBACK_DAYS, evaluate_refund_eligibility
from data.db import DEFAULT_DB_PATH, get_connection


def count_recent_customer_refunds(
    customer_id: str,
    days: int = FRAUD_LOOKBACK_DAYS,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Count approved or pending refunds for a customer within the last N days."""
    clean_customer_id = customer_id.strip().upper()
    if not clean_customer_id:
        return 0

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM refunds
            WHERE UPPER(customer_id) = ?
              AND status IN ('approved', 'pending_human', 'human_approved')
              AND created_at >= datetime('now', ?);
            """,
            (clean_customer_id, f"-{int(days)} days"),
        ).fetchone()
    return int(row["cnt"]) if row else 0


def get_order(
    order_id: str,
    customer_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Fetch an order by ID only if it belongs to the given customer.

    Never returns order details when the order belongs to another customer.
    """
    clean_order_id = order_id.strip().upper()
    clean_customer_id = customer_id.strip().upper()

    if not clean_order_id or not clean_customer_id:
        return {
            "found": False,
            "authorized": False,
            "error": "Both order_id and customer_id are required.",
        }

    with get_connection(db_path) as conn:
        order_row = conn.execute(
            """
            SELECT order_id, customer_id, customer_name, item_name, amount,
                   status, order_date, delivered_date
            FROM orders
            WHERE order_id = ?;
            """,
            (clean_order_id,),
        ).fetchone()

        if order_row is None:
            return {
                "found": False,
                "authorized": True,
                "error": f"Order {clean_order_id} was not found.",
            }

        if order_row["customer_id"].upper() != clean_customer_id:
            return {
                "found": False,
                "authorized": False,
                "error": "Access denied: you can only view your own orders.",
            }

        refund_row = conn.execute(
            """
            SELECT refund_id, order_id, customer_id, amount, refunded_items, reason,
                   status, decided_by, decision_note, created_at, updated_at
            FROM refunds
            WHERE order_id = ?
            ORDER BY refund_id DESC
            LIMIT 1;
            """,
            (clean_order_id,),
        ).fetchone()

        item_rows = conn.execute(
            """
            SELECT item_id, order_id, item_name, quantity, unit_price,
                   (quantity * unit_price) AS line_total
            FROM order_items
            WHERE order_id = ?
            ORDER BY item_id ASC;
            """,
            (clean_order_id,),
        ).fetchall()

    return {
        "found": True,
        "authorized": True,
        "order": dict(order_row),
        "items": [dict(row) for row in item_rows],
        "existing_refund": dict(refund_row) if refund_row else None,
    }


def make_get_order_tool(customer_id: str, db_path: str | Path = DEFAULT_DB_PATH):
    """Create a LangChain tool for get_order bound to a specific customer_id.

    Binding customer_id in Python prevents the LLM from spoofing another customer.
    """

    @tool("get_order")
    def get_order_tool(order_id: str) -> dict[str, Any]:
        """Look up details and refund status for a customer's order by order_id (e.g. ORD-1001)."""
        return get_order(order_id=order_id, customer_id=customer_id, db_path=db_path)

    return get_order_tool


def _resolve_partial_refund_items(
    order_items: list[dict[str, Any]],
    requested_names: list[str],
) -> tuple[float | None, str | None, str | None]:
    """Match requested item names against order_items and compute partial refund total."""
    cleaned_requests = [name.strip() for name in requested_names if name and name.strip()]
    if not cleaned_requests:
        return None, None, "No valid item names were provided for partial refund."

    matched_items: list[dict[str, Any]] = []
    matched_ids: set[int] = set()
    missing_names: list[str] = []

    for req in cleaned_requests:
        req_lower = req.lower()
        found = next(
            (
                item
                for item in order_items
                if item["item_id"] not in matched_ids
                and (req_lower == item["item_name"].lower() or req_lower in item["item_name"].lower())
            ),
            None,
        )
        if found is None:
            missing_names.append(req)
        else:
            matched_ids.add(found["item_id"])
            matched_items.append(found)

    if missing_names:
        available = ", ".join(item["item_name"] for item in order_items) or "none"
        return (
            None,
            None,
            f"Item(s) not found in this order: {', '.join(missing_names)}. Available items: {available}.",
        )

    total = round(sum(float(item["line_total"]) for item in matched_items), 2)
    summary = ", ".join(
        f"{item['item_name']} (Rs {float(item['line_total']):.0f})" for item in matched_items
    )
    return total, summary, None


def create_refund(
    order_id: str,
    customer_id: str,
    reason: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    today: date | None = None,
    item_names: list[str] | None = None,
) -> dict[str, Any]:
    """Create a full or partial refund record only after running all deterministic refund rules.

    - If item_names is provided, refunds only those matching items from order_items.
    - If rules reject: no refund is created.
    - If rules approve: creates an 'approved' refund.
    - If rules require human review: creates a 'pending_human' refund.
    """
    clean_reason = reason.strip()
    if not clean_reason:
        return {
            "created": False,
            "decision": "reject",
            "rule_triggered": "missing_reason",
            "reason": "A refund reason is required.",
        }

    order_result = get_order(order_id=order_id, customer_id=customer_id, db_path=db_path)
    if not order_result["found"]:
        return {
            "created": False,
            "decision": "reject",
            "rule_triggered": "order_lookup_failed",
            "reason": order_result["error"],
        }

    order = order_result["order"]
    refund_amount: float | None = None
    refunded_items_summary: str | None = None

    if item_names:
        refund_amount, refunded_items_summary, item_err = _resolve_partial_refund_items(
            order_result.get("items", []), item_names
        )
        if item_err:
            return {
                "created": False,
                "decision": "reject",
                "rule_triggered": "invalid_refund_items",
                "reason": item_err,
            }

    recent_refund_count = count_recent_customer_refunds(customer_id=customer_id, db_path=db_path)
    decision = evaluate_refund_eligibility(
        order=order,
        customer_id=customer_id,
        existing_refund=order_result["existing_refund"],
        today=today,
        refund_amount=refund_amount,
        recent_refund_count=recent_refund_count,
    )

    if decision.decision == "reject":
        return {
            "created": False,
            "decision": "reject",
            "rule_triggered": decision.rule_triggered,
            "reason": decision.reason,
        }

    final_amount = decision.amount if decision.amount is not None else float(order["amount"])
    refund_status = "approved" if decision.decision == "approve" else "pending_human"

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO refunds (
                order_id, customer_id, amount, refunded_items, reason, status, decided_by, decision_note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                order["order_id"],
                order["customer_id"],
                final_amount,
                refunded_items_summary,
                clean_reason,
                refund_status,
                "auto",
                decision.reason,
            ),
        )
        refund_id = cursor.lastrowid

    return {
        "created": True,
        "refund_id": refund_id,
        "order_id": order["order_id"],
        "decision": decision.decision,
        "status": refund_status,
        "amount": final_amount,
        "refunded_items": refunded_items_summary,
        "rule_triggered": decision.rule_triggered,
        "reason": decision.reason,
    }


def make_create_refund_tool(customer_id: str, db_path: str | Path = DEFAULT_DB_PATH):
    """Create a LangChain tool for create_refund bound to a specific customer_id."""

    @tool("create_refund")
    def create_refund_tool(
        order_id: str,
        reason: str,
        item_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Request a full or partial refund for a customer's order.

        Pass item_names (e.g. ["Keycap Puller"]) only when the customer asks to refund
        specific item(s) instead of the whole order. Runs all policy rules before saving.
        """
        return create_refund(
            order_id=order_id,
            customer_id=customer_id,
            reason=reason,
            db_path=db_path,
            item_names=item_names,
        )

    return create_refund_tool


def make_search_policy_tool(policy_path: str | Path = DEFAULT_POLICY_PATH):
    """Create a LangChain tool for searching the refund policy."""

    @tool("search_policy")
    def search_policy_tool(query: str) -> list[dict[str, Any]]:
        """Search the company refund policy for rules on windows, limits, reasons, and timelines."""
        return search_policy(query=query, top_k=3, policy_path=policy_path)

    return search_policy_tool


def list_pending_refunds(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all refund requests waiting for human approval, with order details."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT r.refund_id, r.order_id, r.customer_id, o.customer_name,
                   o.item_name, r.amount, r.reason, r.status,
                   o.order_date, o.delivered_date, r.created_at
            FROM refunds r
            JOIN orders o ON r.order_id = o.order_id
            WHERE r.status = 'pending_human'
            ORDER BY r.refund_id ASC;
            """
        ).fetchall()
    return [dict(row) for row in rows]


def resolve_human_refund(
    refund_id: int,
    approve: bool,
    reviewer_note: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Approve or reject a pending_human refund request."""
    new_status = "human_approved" if approve else "human_rejected"
    note = reviewer_note.strip() or (
        "Approved by human reviewer." if approve else "Rejected by human reviewer."
    )

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT refund_id, order_id, status FROM refunds WHERE refund_id = ?;",
            (refund_id,),
        ).fetchone()

        if existing is None:
            return {"updated": False, "error": f"Refund #{refund_id} was not found."}

        if existing["status"] != "pending_human":
            return {
                "updated": False,
                "error": f"Refund #{refund_id} is already '{existing['status']}' and cannot be changed.",
            }

        conn.execute(
            """
            UPDATE refunds
            SET status = ?,
                decided_by = 'human',
                decision_note = ?,
                updated_at = datetime('now')
            WHERE refund_id = ?;
            """,
            (new_status, note, refund_id),
        )

    return {
        "updated": True,
        "refund_id": refund_id,
        "order_id": existing["order_id"],
        "status": new_status,
        "decided_by": "human",
        "decision_note": note,
    }
