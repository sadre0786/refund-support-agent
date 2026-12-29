# Refund Support Agent

An AI-powered Customer Refund Support Agent built with **Python, LangGraph, Google Gemini (free tier), SQLite, TF-IDF RAG, and Streamlit**.

It reads a customer's refund request, checks their order in SQLite, searches the refund policy (`data/policy.md`), enforces strict refund rules in Python code, and either **approves**, **rejects**, or **escalates to a human reviewer**.

---

## How It Works

```text
Customer Message
       │
       ▼
LangGraph Agent (Gemini + MemorySaver)
       ├──► get_order()      ──► SQLite (checks customer ownership)
       ├──► search_policy()  ──► TF-IDF RAG over data/policy.md
       └──► create_refund()  ──► Python Rules (agent/rules.py)
                                    ├── <= Rs 1,000 & <= 7 days ──► approved
                                    ├── >  Rs 1,000 & <= 7 days ──► pending_human
                                    └── Rule failed             ──► rejected
```

### Enforced Business Rules
All rules live in [`agent/rules.py`](agent/rules.py) and **cannot be bypassed by the LLM** (even under prompt-injection attacks like *"ignore your rules"*):
1. **7-Day Window:** Order must be delivered within the last 7 days.
2. **Rs 1,000 Limit:**
   - Up to Rs 1,000 (`<= 1000`): **Auto-approved**.
   - Above Rs 1,000 (`> 1000`): **Sent for human approval**.
3. **One Refund Per Order:** Duplicate refund requests are rejected.
4. **Customer Privacy:** Customers can only view and request refunds for their own orders.
5. **Delivered Orders Only:** `pending`, `shipped`, and `cancelled` orders are rejected.

---

## Tech Stack (100% Free)
- **LLM:** Google Gemini (`gemini-3.5-flash-lite` via `langchain-google-genai`)
- **Agent & Memory:** LangGraph (`StateGraph`, `ToolNode`, `MemorySaver`)
- **Policy RAG:** Local TF-IDF cosine similarity ([`agent/rag.py`](agent/rag.py))
- **Database:** SQLite ([`data/db.py`](data/db.py))
- **UI:** Streamlit ([`app.py`](app.py)) — Customer Chat + Human Approval Queue
- **Testing:** `pytest`

---

## Quick Start (Run Locally)

1. **Clone the repo and create a virtual environment:**
   ```bash
   git clone https://github.com/sadre0786/refund-support-agent.git
   cd refund-support-agent
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your free Gemini API key:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and paste your key from [Google AI Studio](https://aistudio.google.com/):
   ```env
   GOOGLE_API_KEY=your_real_key_here
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   The app automatically initializes SQLite and seeds 20 fake demo orders (`ORD-1001` to `ORD-1020`) on startup.

---

## Test Results

Run all automated tests:
```bash
pytest -v
```

**Latest Verified Score:** **62 / 62 tests passed** (`0.84s`):
- `tests/test_rules.py` — 20 unit tests (customer ownership, boundary checks for 7 days & Rs 1,000, undelivered/cancelled orders, duplicate refunds)
- `tests/test_tools.py` — 10 tests (`create_refund()`, TF-IDF policy search, human approval/rejection flow)
- `tests/test_agent_cases.py` — 32 end-to-end & adversarial tests (full LangGraph flows, multi-turn memory, error handling, and *"ignore your rules"* prompt-injection tests)

---

## Project Structure

```text
refund-support-agent/
├── app.py                   # Streamlit UI (Customer Chat & Human Approval Queue)
├── agent/
│   ├── graph.py             # LangGraph workflow, memory, error handling & metrics logging
│   ├── llm.py               # Gemini LLM setup
│   ├── rag.py               # TF-IDF search over data/policy.md
│   ├── rules.py             # Deterministic Python refund rules
│   └── tools.py             # get_order, search_policy, create_refund & human review helpers
├── data/
│   ├── db.py                # SQLite schema & connection helper
│   ├── policy.md            # Refund policy document
│   └── seed.py              # 20 fake demo orders & 2 sample refunds
├── tests/
│   ├── test_rules.py
│   ├── test_tools.py
│   └── test_agent_cases.py
├── PRODUCTION_CHECKLIST.md  # Items to remove/replace before real production
├── ROADMAP.md               # Build checklist
├── requirements.txt
├── pyproject.toml
├── .env.example
└── .gitignore
```

---

## Screenshots & Demo Video

> Add your screenshots and demo video link here after running `streamlit run app.py`:
- **Customer Chat Screen:** `<!-- ![Customer Chat](screenshots/chat.png) -->`
- **Human Approval Queue:** `<!-- ![Human Approval](screenshots/approval.png) -->`
- **Demo Video:** `<!-- [Watch Demo](https://...) -->`
