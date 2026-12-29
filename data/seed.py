"""Seed the SQLite database with 20 fake orders and sample refund records."""

from datetime import date, timedelta
from pathlib import Path
import argparse

from data.db import DEFAULT_DB_PATH, get_connection, init_db


def _days_ago(days: int, ref_date: date | None = None) -> str:
    base = ref_date or date.today()
    return (base - timedelta(days=days)).isoformat()


def build_fake_orders(ref_date: date | None = None) -> list[tuple]:
    """Return 20 fake orders covering auto-approve, human-approval, expired, and undelivered cases."""
    return [
        # Auto-approve candidates (delivered <= 7 days, amount <= 1000)
        ("ORD-1001", "CUST-101", "Aarav Sharma", "USB-C Fast Cable", 499.0, "delivered", _days_ago(4, ref_date), _days_ago(2, ref_date)),
        ("ORD-1002", "CUST-101", "Aarav Sharma", "Wireless Mouse", 899.0, "delivered", _days_ago(6, ref_date), _days_ago(5, ref_date)),
        ("ORD-1003", "CUST-102", "Priya Patel", "Phone Stand", 350.0, "delivered", _days_ago(9, ref_date), _days_ago(7, ref_date)),  # boundary: exactly 7 days
        ("ORD-1004", "CUST-102", "Priya Patel", "Screen Protector Pack", 299.0, "delivered", _days_ago(3, ref_date), _days_ago(1, ref_date)),
        ("ORD-1005", "CUST-103", "Rohan Verma", "Laptop Sleeve", 1000.0, "delivered", _days_ago(5, ref_date), _days_ago(3, ref_date)),  # boundary: exactly Rs 1000
        ("ORD-1006", "CUST-104", "Neha Gupta", "Coffee Mug", 450.0, "delivered", _days_ago(4, ref_date), _days_ago(0, ref_date)),  # delivered today

        # Human-approval candidates (delivered <= 7 days, amount > 1000)
        ("ORD-1007", "CUST-101", "Aarav Sharma", "Mechanical Keyboard", 2499.0, "delivered", _days_ago(6, ref_date), _days_ago(3, ref_date)),
        ("ORD-1008", "CUST-102", "Priya Patel", "Bluetooth Headphones", 1001.0, "delivered", _days_ago(5, ref_date), _days_ago(2, ref_date)),  # boundary: Rs 1001
        ("ORD-1009", "CUST-103", "Rohan Verma", "Portable SSD 1TB", 4999.0, "delivered", _days_ago(4, ref_date), _days_ago(1, ref_date)),
        ("ORD-1010", "CUST-104", "Neha Gupta", "Desk Lamp Pro", 1599.0, "delivered", _days_ago(8, ref_date), _days_ago(6, ref_date)),
        ("ORD-1011", "CUST-105", "Kabir Singh", "Smartwatch Band Set", 1250.0, "delivered", _days_ago(5, ref_date), _days_ago(4, ref_date)),

        # Expired window (delivered > 7 days ago -> reject)
        ("ORD-1012", "CUST-101", "Aarav Sharma", "HDMI Adapter", 599.0, "delivered", _days_ago(12, ref_date), _days_ago(8, ref_date)),  # boundary: 8 days ago
        ("ORD-1013", "CUST-102", "Priya Patel", "Gaming Headset", 2200.0, "delivered", _days_ago(15, ref_date), _days_ago(10, ref_date)),
        ("ORD-1014", "CUST-103", "Rohan Verma", "Webcam HD", 1800.0, "delivered", _days_ago(20, ref_date), _days_ago(15, ref_date)),
        ("ORD-1015", "CUST-105", "Kabir Singh", "Notebook Set", 399.0, "delivered", _days_ago(35, ref_date), _days_ago(30, ref_date)),

        # Not yet delivered / cancelled (cannot refund as delivered item)
        ("ORD-1016", "CUST-101", "Aarav Sharma", "USB Hub", 799.0, "shipped", _days_ago(2, ref_date), None),
        ("ORD-1017", "CUST-103", "Rohan Verma", "Monitor Stand", 1499.0, "pending", _days_ago(1, ref_date), None),
        ("ORD-1018", "CUST-104", "Neha Gupta", "Mouse Pad XL", 650.0, "cancelled", _days_ago(5, ref_date), None),

        # Already has a refund record (to test single-refund-per-order rule)
        ("ORD-1019", "CUST-104", "Neha Gupta", "Water Bottle", 550.0, "delivered", _days_ago(6, ref_date), _days_ago(4, ref_date)),
        ("ORD-1020", "CUST-105", "Kabir Singh", "Ergonomic Chair Cushion", 1899.0, "delivered", _days_ago(5, ref_date), _days_ago(2, ref_date)),
    ]


def build_fake_order_items(orders: list[tuple]) -> list[tuple]:
    """Return item-level breakdown rows for multi-item and single-item orders."""
    multi_item_map = {
        "ORD-1002": [
            ("ORD-1002", "Wireless Mouse", 1, 799.0),
            ("ORD-1002", "AA Battery Pack", 1, 100.0),
        ],
        "ORD-1004": [
            ("ORD-1004", "Screen Protector", 2, 149.5),
        ],
        "ORD-1007": [
            ("ORD-1007", "Mechanical Keyboard", 1, 2199.0),
            ("ORD-1007", "Keycap Puller", 1, 300.0),
        ],
        "ORD-1010": [
            ("ORD-1010", "Desk Lamp Pro", 1, 1299.0),
            ("ORD-1010", "USB Power Adapter", 1, 300.0),
        ],
    }

    items: list[tuple] = []
    for order in orders:
        order_id = order[0]
        item_name = order[3]
        amount = order[4]
        if order_id in multi_item_map:
            items.extend(multi_item_map[order_id])
        else:
            items.append((order_id, item_name, 1, amount))
    return items


def build_fake_refunds() -> list[tuple]:
    """Return initial refund records for duplicate-refund and human-queue testing."""
    return [
        ("ORD-1019", "CUST-104", 550.0, "Bottle cap was cracked on arrival.", "approved", "auto", "Auto-approved under Rs 1,000 within 7 days."),
        ("ORD-1020", "CUST-105", 1899.0, "Zipper broken on delivery.", "pending_human", "auto", "Amount exceeds Rs 1,000; awaiting human review."),
    ]


def seed_database(db_path: str | Path = DEFAULT_DB_PATH, reset: bool = False, ref_date: date | None = None) -> int:
    """Initialize tables and insert 20 fake orders. Returns total order count."""
    init_db(db_path)

    with get_connection(db_path) as conn:
        if reset:
            conn.execute("DELETE FROM refunds;")
            conn.execute("DELETE FROM order_items;")
            conn.execute("DELETE FROM orders;")

        existing_count = conn.execute("SELECT COUNT(*) FROM orders;").fetchone()[0]
        if existing_count == 0:
            fake_orders = build_fake_orders(ref_date=ref_date)
            conn.executemany(
                """
                INSERT INTO orders (
                    order_id, customer_id, customer_name, item_name, amount, status, order_date, delivered_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                fake_orders,
            )
            conn.executemany(
                """
                INSERT INTO order_items (
                    order_id, item_name, quantity, unit_price
                ) VALUES (?, ?, ?, ?);
                """,
                build_fake_order_items(fake_orders),
            )
            conn.executemany(
                """
                INSERT INTO refunds (
                    order_id, customer_id, amount, reason, status, decided_by, decision_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                build_fake_refunds(),
            )
        else:
            existing_items = conn.execute("SELECT COUNT(*) FROM order_items;").fetchone()[0]
            if existing_items == 0:
                fake_orders = build_fake_orders(ref_date=ref_date)
                conn.executemany(
                    """
                    INSERT INTO order_items (
                        order_id, item_name, quantity, unit_price
                    ) VALUES (?, ?, ?, ?);
                    """,
                    build_fake_order_items(fake_orders),
                )

        total = conn.execute("SELECT COUNT(*) FROM orders;").fetchone()[0]
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed fake orders into SQLite.")
    parser.add_argument("--reset", action="store_true", help="Clear existing data before seeding.")
    args = parser.parse_args()

    count = seed_database(reset=args.reset)
    print(f"Seeded database successfully. Total orders: {count}")
