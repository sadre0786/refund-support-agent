# Production & Go-Live Checklist

This file tracks everything created for local testing/demo that should be **removed, replaced, or configured** before deploying live for public/real use.

---

## 1. Files & Data to Remove or Replace Before Real Production
- [ ] **`data/seed.py`**: Contains 20 fake orders and 2 sample refunds. Remove or disable auto-seeding when connecting to real customer orders.
- [ ] **`data/refund_support.db`**: Local SQLite file with test data (already in `.gitignore`). Delete and re-initialize clean tables (or migrate to a persistent DB).
- [ ] **`data/policy.md`**: Remove the `Demo Notice` banner at the top and replace with the official company refund policy.
- [ ] **Mock/Demo Customer Selector (in future `app.py`)**: If we add a demo customer dropdown (`CUST-101`..`CUST-105`) so anyone can test the live demo easily, replace it with real authentication (login/session) before real production.

---

## 2. Public Live Demo Setup (Free Hosting Ready)
When deploying as a **public interactive demo** (e.g. **Streamlit Community Cloud**, **Hugging Face Spaces**, or **Render** — all have free tiers):
- [ ] **Secrets:** Set `GOOGLE_API_KEY` in the hosting platform's Secrets / Environment Variables (never commit `.env`).
- [ ] **Auto-init on startup:** Ensure `app.py` calls `init_db()` (and optionally `seed_database()` only when `DEMO_MODE=true`) so the live app works immediately on a fresh container.
- [ ] **Configurable DB path:** Use `DATABASE_PATH` env var (defaults to `data/refund_support.db`).
- [ ] **Rate limits & Error handling:** Handle free-tier Gemini API quota/rate-limit errors gracefully with a friendly message to the user.
- [ ] **Reset Demo button:** Optionally allow visitors to reset their demo session/DB state cleanly.

---

## 3. Code Architecture Rules (Followed During Build)
1. **Strict separation:** Test/seed logic stays in `data/seed.py` and `tests/` — never mixed into `agent/rules.py` or `agent/tools.py`.
2. **No hardcoded paths or keys:** Always use `pathlib.Path` relative to project root and `os.getenv()`.
3. **Deterministic guardrails:** Business rules in `agent/rules.py` always override LLM output.
