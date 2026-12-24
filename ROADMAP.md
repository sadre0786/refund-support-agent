# Refund Support Agent: Idea and Roadmap

## Problem
Support teams answer the same refund requests again and again. Checking the order and the policy by hand takes time.

## Solution
An AI agent that reads the customer's message, checks the order and the refund policy, and takes the next step.

## Flow
1. Customer writes: `"My order arrived broken. I want a refund."`
2. Agent finds the order.
3. Agent searches the refund policy (RAG).
4. Code checks the rules.
5. Result: **approve**, **reject**, or **send to a human**.
6. Agent replies with the reason.

## Demo rules (change them if you like)
- Refund request must be within 7 days of delivery.
- Up to Rs 1,000: approve automatically.
- Above Rs 1,000: human approval.
- One order can be refunded only once.
- A customer can see only their own order.
- All data and money are fake.

> **Note:** The code enforces these rules. The LLM cannot change them.

## 100% Free Tech Stack
- **Language:** Python 3.11+
- **LLM API (Free Tier / Local with Tool Calling):**
  - **Google Gemini API** (Google AI Studio free tier, e.g. `gemini-2.5-flash` via `langchain-google-genai`) **or**
  - **Groq** (free tier, e.g. `llama-3.3-70b-versatile` via `langchain-groq`) **or**
  - **Ollama** (100% local & offline, e.g. `llama3.1` / `qwen2.5` via `langchain-ollama`)
- **RAG / Embeddings (Free & Local):** `sentence-transformers` (`all-MiniLM-L6-v2`) or `fastembed` + **ChromaDB** or **FAISS** (local vector store, no paid API needed)
- **Database:** SQLite (built into Python)
- **Agent Framework:** LangGraph + LangChain (open-source)
- **Frontend / UI:** Streamlit (open-source, runs locally)
- **Testing:** pytest (open-source)

## Folder structure
```text
refund-support-agent/
  app.py            # Streamlit screen
  agent/
    graph.py        # agent steps
    tools.py        # get_order, search_policy, create_refund
    rules.py        # refund checks
  data/
    seed.py         # fake orders
    policy.md       # refund policy
  tests/
  .env.example      # key names only, never real keys
  .gitignore        # must include .env
  requirements.txt
  README.md
  ROADMAP.md        # this file (daily tracker)
```

## Daily plan (1 to 2 hours a day)

### Week 1: Base without AI
- [x] Day 1: Create folders, virtual environment, `.gitignore`
- [x] Day 2: Write `policy.md`
- [x] Day 3: Create SQLite tables for orders and refunds
- [x] Day 4: Add 20 fake orders in `seed.py`
- [x] Day 5: Write `get_order()` with a customer check
- [x] Day 6: Write the refund rules in `rules.py`
- [x] Day 7: Test the rules with pytest

### Week 2: Add the agent
- [x] Day 8: Make your first LLM API call
- [x] Day 9: Let the LLM call `get_order()`
- [x] Day 10: Add `create_refund()`, which must run the rules first
- [ ] Day 11: Add policy search (RAG)
- [ ] Day 12: Build the flow in LangGraph
- [ ] Day 13: Add human approval for big refunds
- [ ] Day 14: Add conversation memory

### Week 3: Make it interview ready
- [ ] Day 15: Build the Streamlit chat screen
- [ ] Day 16: Add the human approval screen
- [ ] Day 17: Write 30 test cases, including "ignore your rules"
- [ ] Day 18: Run the tests and record the score
- [ ] Day 19: Fix failures, add error handling
- [ ] Day 20: Log every step, time taken and token cost
- [ ] Day 21: Complete README with screenshots and a demo video

## Daily push
```bash
git status                      # check what changed
git add .                       # stage the changes
git commit -m "Day 1: project setup"
git push
```

## Done means
- Approve, reject and human approval cases all work.
- No refund can skip the rules.
- README shows your real test score.
