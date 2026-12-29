"""SQLite database setup and connection helpers for orders, items, and refunds."""

from pathlib import Path
import sqlite3

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "refund_support.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row access by column name and FKs enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create orders, order_items, and refunds tables if they do not already exist."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(db_file) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                item_name TEXT NOT NULL,
                amount REAL NOT NULL CHECK (amount >= 0),
                status TEXT NOT NULL CHECK (status IN ('pending', 'shipped', 'delivered', 'cancelled')),
                order_date TEXT NOT NULL,
                delivered_date TEXT
            );

            CREATE TABLE IF NOT EXISTS order_items (
                item_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                item_name TEXT NOT NULL,
                quantity INTEGER NOT NULL DEFAULT 1 CHECK (quantity > 0),
                unit_price REAL NOT NULL CHECK (unit_price >= 0),
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            );

            CREATE TABLE IF NOT EXISTS refunds (
                refund_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                customer_id TEXT NOT NULL,
                amount REAL NOT NULL CHECK (amount >= 0),
                refunded_items TEXT,
                reason TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('approved', 'rejected', 'pending_human', 'human_approved', 'human_rejected')
                ),
                decided_by TEXT NOT NULL DEFAULT 'auto',
                decision_note TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now')),
                FOREIGN KEY (order_id) REFERENCES orders(order_id)
            );

            CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);
            CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON order_items(order_id);
            CREATE INDEX IF NOT EXISTS idx_refunds_order_id ON refunds(order_id);
            CREATE INDEX IF NOT EXISTS idx_refunds_status ON refunds(status);
            """
        )

        # Safe migration for existing databases created before refunded_items existed
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(refunds);").fetchall()}
        if "refunded_items" not in cols:
            conn.execute("ALTER TABLE refunds ADD COLUMN refunded_items TEXT;")


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DEFAULT_DB_PATH}")
