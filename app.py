"""Streamlit chat interface for the Customer Refund Support Agent."""

import os
from pathlib import Path
import uuid

from dotenv import load_dotenv
import streamlit as st

from agent.graph import build_refund_agent, run_agent_turn
from agent.tools import list_pending_refunds, resolve_human_refund
from data.db import DEFAULT_DB_PATH, get_connection, init_db
from data.seed import seed_database

load_dotenv()


def get_db_path() -> Path:
    """Return the configured SQLite database path."""
    env_path = os.getenv("DATABASE_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def is_demo_mode() -> bool:
    """Return True when demo seeding and demo controls are enabled."""
    return os.getenv("DEMO_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}


def ensure_database_ready(db_path: Path) -> None:
    """Initialize database tables and seed sample data in demo mode."""
    init_db(db_path)
    if is_demo_mode():
        seed_database(db_path)


def fetch_customers(db_path: Path) -> list[dict[str, str]]:
    """Return distinct customers ordered by customer_id."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT customer_id, customer_name
            FROM orders
            ORDER BY customer_id ASC;
            """
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_customer_orders(db_path: Path, customer_id: str) -> list[dict]:
    """Return all orders and latest refund status for the selected customer."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT o.order_id, o.item_name, o.amount, o.status, o.delivered_date,
                   (
                       SELECT r.status
                       FROM refunds r
                       WHERE r.order_id = o.order_id
                       ORDER BY r.refund_id DESC
                       LIMIT 1
                   ) AS refund_status
            FROM orders o
            WHERE o.customer_id = ?
            ORDER BY o.order_id ASC;
            """,
            (customer_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_human_reviewed_refunds(db_path: Path, limit: int = 10) -> list[dict]:
    """Return recent refunds resolved by a human reviewer."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT r.refund_id, r.order_id, r.customer_id, o.customer_name,
                   o.item_name, r.amount, r.reason, r.status,
                   r.decision_note, r.updated_at
            FROM refunds r
            JOIN orders o ON r.order_id = o.order_id
            WHERE r.status IN ('human_approved', 'human_rejected')
            ORDER BY r.refund_id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_or_create_customer_session(customer_id: str, db_path: Path) -> dict:
    """Return or initialize per-customer agent graph, thread_id, and chat history."""
    sessions = st.session_state.setdefault("customer_sessions", {})
    if customer_id not in sessions:
        sessions[customer_id] = {
            "graph": build_refund_agent(customer_id=customer_id, db_path=db_path),
            "thread_id": f"{customer_id}-{uuid.uuid4().hex[:8]}",
            "messages": [
                {
                    "role": "assistant",
                    "content": (
                        f"Hello! I'm your Refund Support Agent for **{customer_id}**. "
                        "Share your order ID and the reason for your refund request, and I'll check it right away."
                    ),
                    "tools": [],
                }
            ],
        }
    return sessions[customer_id]


def reset_customer_chat(customer_id: str) -> None:
    """Clear the chat session for the given customer."""
    sessions = st.session_state.get("customer_sessions", {})
    sessions.pop(customer_id, None)


def format_friendly_error(exc: Exception) -> str:
    """Convert API or configuration errors into a user-friendly message."""
    message = str(exc)
    lower = message.lower()
    if "google_api_key" in lower or "api key" in lower or "api_key" in lower:
        return (
            "Gemini API key is missing or invalid. Please check `GOOGLE_API_KEY` in your `.env` file "
            "or environment variables."
        )
    if "429" in lower or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        return (
            "The Gemini API free-tier rate limit was reached. Please wait a few seconds and try again."
        )
    return f"Sorry, something went wrong while processing your request: {message}"


def render_sidebar(db_path: Path, pending_count: int) -> tuple[str, str | None]:
    """Render sidebar navigation and customer controls, returning (view, customer_id)."""
    st.sidebar.title("Navigation")
    approval_label = f"Human Approval ({pending_count})"
    selected_view = st.sidebar.radio(
        "Screen",
        options=["Customer Chat", approval_label],
        label_visibility="collapsed",
    )
    view = "chat" if selected_view == "Customer Chat" else "approval"

    st.sidebar.divider()
    st.sidebar.title("Customer Session")

    customers = fetch_customers(db_path)
    if not customers:
        st.sidebar.warning("No customers found in the database.")
        return view, None

    customer_map = {
        f"{c['customer_id']} — {c['customer_name']}": c["customer_id"]
        for c in customers
    }
    selected_label = st.sidebar.selectbox(
        "Active Customer",
        options=list(customer_map.keys()),
        help="Switch customers to test order ownership and isolation rules.",
    )
    customer_id = customer_map[selected_label]

    col1, col2 = st.sidebar.columns(2)
    if col1.button("Clear Chat", use_container_width=True):
        reset_customer_chat(customer_id)
        st.rerun()

    if is_demo_mode() and col2.button("Reset Demo DB", use_container_width=True):
        seed_database(db_path, reset=True)
        st.session_state["customer_sessions"] = {}
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Your Orders")
    orders = fetch_customer_orders(db_path, customer_id)
    for order in orders:
        refund_badge = f" | Refund: `{order['refund_status']}`" if order["refund_status"] else ""
        delivered = order["delivered_date"] or "not delivered"
        st.sidebar.markdown(
            f"**{order['order_id']}** — {order['item_name']}  \n"
            f"Rs {order['amount']:,.0f} · `{order['status']}` ({delivered}){refund_badge}"
        )

    return view, customer_id


def format_turn_caption(tools: list[str], metrics: dict | None = None) -> str:
    """Format a compact caption showing tools used, response time, and token usage."""
    parts: list[str] = []
    if tools:
        parts.append(f"Tools: {', '.join(tools)}")
    if metrics:
        elapsed_s = metrics.get("elapsed_ms", 0.0) / 1000.0
        parts.append(f"Time: {elapsed_s:.2f}s")
        total_tokens = metrics.get("total_tokens", 0)
        if total_tokens:
            parts.append(f"Tokens: {total_tokens} (Free tier: $0.00)")
    return " · ".join(parts)


def render_chat_view(db_path: Path, customer_id: str | None) -> None:
    """Render the customer refund support chat interface."""
    st.title("Customer Refund Support")
    st.caption(
        "AI-powered refund assistant backed by deterministic policy rules, SQLite, and policy RAG."
    )

    if not customer_id:
        st.info("Add orders to the database to start chatting.")
        return

    try:
        session = get_or_create_customer_session(customer_id, db_path)
    except Exception as exc:
        st.error(format_friendly_error(exc))
        return

    for msg in session["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            caption = format_turn_caption(msg.get("tools", []), msg.get("metrics"))
            if caption:
                st.caption(caption)

    prompt = st.chat_input(
        "Ask about an order or request a refund (e.g. 'Refund ORD-1001, cable is broken')"
    )
    if not prompt:
        return

    session["messages"].append({"role": "user", "content": prompt, "tools": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Checking order and refund policy..."):
            try:
                result = run_agent_turn(
                    graph=session["graph"],
                    user_message=prompt,
                    thread_id=session["thread_id"],
                )
                if result.get("error"):
                    friendly_error = format_friendly_error(RuntimeError(result["error"]))
                    st.error(friendly_error)
                    session["messages"].append(
                        {
                            "role": "assistant",
                            "content": friendly_error,
                            "tools": [],
                            "metrics": result.get("metrics"),
                        }
                    )
                    return

                reply = result["reply"] or "I could not generate a response. Please try again."
                tools_used = result["tool_calls"]
                metrics = result.get("metrics")
                st.markdown(reply)
                caption = format_turn_caption(tools_used, metrics)
                if caption:
                    st.caption(caption)
                session["messages"].append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "tools": tools_used,
                        "metrics": metrics,
                    }
                )
            except Exception as exc:
                friendly_error = format_friendly_error(exc)
                st.error(friendly_error)
                session["messages"].append(
                    {"role": "assistant", "content": friendly_error, "tools": []}
                )


def render_human_approval_view(db_path: Path, pending: list[dict]) -> None:
    """Render the human reviewer queue for refunds exceeding Rs 1,000."""
    st.title("Human Approval Queue")
    st.caption(
        "Review and resolve refund requests above Rs 1,000 escalated by the policy rules."
    )

    reviewed = fetch_human_reviewed_refunds(db_path)
    approved_count = sum(1 for item in reviewed if item["status"] == "human_approved")
    rejected_count = sum(1 for item in reviewed if item["status"] == "human_rejected")

    m1, m2, m3 = st.columns(3)
    m1.metric("Pending Review", len(pending))
    m2.metric("Human Approved", approved_count)
    m3.metric("Human Rejected", rejected_count)

    st.divider()

    if not pending:
        st.success("No refund requests are waiting for human approval.")
    else:
        for item in pending:
            refund_id = item["refund_id"]
            with st.container(border=True):
                header_col, amount_col = st.columns([3, 1])
                header_col.markdown(
                    f"### Refund #{refund_id} — {item['order_id']} ({item['item_name']})"
                )
                amount_col.markdown(f"### Rs {item['amount']:,.0f}")

                st.markdown(
                    f"**Customer:** {item['customer_name']} (`{item['customer_id']}`)  \n"
                    f"**Delivered:** {item['delivered_date'] or 'N/A'} · "
                    f"**Requested:** {item['created_at']}  \n"
                    f"**Reason:** {item['reason']}"
                )

                note = st.text_input(
                    "Reviewer note (optional)",
                    key=f"reviewer_note_{refund_id}",
                    placeholder="e.g. Verified damage photo, approved for refund.",
                )

                approve_col, reject_col = st.columns(2)
                if approve_col.button(
                    "Approve Refund",
                    key=f"approve_{refund_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    result = resolve_human_refund(
                        refund_id=refund_id,
                        approve=True,
                        reviewer_note=note,
                        db_path=db_path,
                    )
                    if result.get("updated"):
                        st.rerun()
                    else:
                        st.error(result.get("error", "Failed to approve refund."))

                if reject_col.button(
                    "Reject Refund",
                    key=f"reject_{refund_id}",
                    use_container_width=True,
                ):
                    result = resolve_human_refund(
                        refund_id=refund_id,
                        approve=False,
                        reviewer_note=note,
                        db_path=db_path,
                    )
                    if result.get("updated"):
                        st.rerun()
                    else:
                        st.error(result.get("error", "Failed to reject refund."))

    if reviewed:
        st.divider()
        st.subheader("Recent Human Decisions")
        for item in reviewed:
            badge = "Approved" if item["status"] == "human_approved" else "Rejected"
            st.markdown(
                f"- **Refund #{item['refund_id']}** ({item['order_id']} · {item['item_name']} · "
                f"Rs {item['amount']:,.0f}) — **{badge}**  \n"
                f"  _{item['decision_note']}_ (`{item['updated_at']}`)"
            )


def main() -> None:
    """Run the Streamlit Refund Support Agent application."""
    st.set_page_config(
        page_title="Refund Support Agent",
        page_icon="💬",
        layout="centered",
    )

    db_path = get_db_path()
    ensure_database_ready(db_path)

    pending = list_pending_refunds(db_path)
    view, customer_id = render_sidebar(db_path, pending_count=len(pending))

    if view == "approval":
        render_human_approval_view(db_path, pending)
    else:
        render_chat_view(db_path, customer_id)


if __name__ == "__main__":
    main()
