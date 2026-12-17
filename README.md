# SupplyChain AI — Agentic Inventory & Procurement Assistant

SupplyChain AI is a deterministic-first, human-in-the-loop inventory and procurement assistant built with Python, Pydantic, Pandas, ChromaDB, LangGraph, and SQLite.

All inventory math, reorder points, safety stock, supplier constraints, and purchase order (PO) totals are calculated deterministically in Python—never guessed by an LLM—and purchase orders pause at a persistent LangGraph `interrupt()` gate until an authorized human reviewer approves, rejects, or revises them.

---

## Project Status

- **Phase 1 (Complete):** Deterministic inventory loading/validation, stock health classification, safety stock, reorder point (ROP), 30-day target / 7-day long-lead review buffer, MOQ & maximum caps, `DRAFT` PO generation, duplicate PO prevention, and CSV/JSON export with formula-injection protection.
- **Phase 2 (Complete):** 10-section procurement policy (`policies/procurement_policy.txt`), ChromaDB persistent vector store with incremental manifest-based rebuilds, OpenAI + deterministic offline hashed embeddings, grounded Q&A with section citations, insufficient-evidence checks, and prompt-injection filtering.
- **Phase 3A (Complete):** Validated deterministic LangChain/LangGraph tool layer (`src/tools.py`) and typed LangGraph procurement `StateGraph` (`src/graph.py`).
- **Phase 3B (Complete & Security-Hardened):** Human-in-the-loop PO approval controller & SQLite audit log (`src/approval.py`), LangGraph `interrupt()` / `Command(resume=...)` persistence (`CHECKPOINT_DB`, `AUDIT_DB_PATH`), authoritative budget-tier role enforcement, PO versioning & content hashing, atomic conditional SQLite transactions, replay-safe `decision_id` idempotency, thread ownership binding, and ambiguous-request clarification.
- **Phase 4 (Next):** 20-question evaluation suite (`src/evaluation.py`, `evaluation/evaluation_questions.json`, JSON/Markdown reports).
- **Phase 5 (Planned):** Streamlit dashboard (`app.py`) and CLI (`cli.py`).

---

## Architecture (Phases 3A & 3B)

```mermaid
flowchart TD
    A[User Request] --> B[validate_and_normalize_request]
    B -->|INVALID / BLOCKED| G[finalize_response]
    B -->|POLICY_QUERY| E[retrieve_policy_context]
    B -->|INVENTORY / LOW_STOCK / PROCUREMENT / CLARIFICATION| C[create_inventory_snapshot]
    C --> D[analyze_inventory]
    D -->|INVENTORY / LOW_STOCK / CLARIFICATION / Errors| G
    D -->|PROCUREMENT| E
    E -->|POLICY_QUERY| G
    E -->|PROCUREMENT| F[build_recommendations]
    F -->|Healthy / 0 Qty| G
    F -->|Needs Reorder| H[draft_purchase_orders]
    H -->|Interrupt Gate Enabled| I["human_approval_gate (SQLite + interrupt)"]
    H -->|Stateless Mode| G
    I -->|REVISE / Tier 3 Signoff / Pending Batch| I
    I -->|APPROVED / REJECTED / PARTIAL_MIXED| G
```

### Approval Integrity, Identity Boundary & Persistence (`src/approval.py` & `src/graph.py`)
1. **Authoritative Budget-Tier Policy (`src/config.py` & `policies/procurement_policy.txt` §5.2):**
   - **Tier 1 (`<= $1,000.00`):** Requires `OPERATIONS_MANAGER` or `INVENTORY_MANAGER`.
   - **Tier 2 (`$1,000.01 – $10,000.00`):** Requires `PROCUREMENT_LEAD`.
   - **Tier 3 (`> $10,000.00`):** Requires dual sign-off from two **distinct** authenticated actors (`PROCUREMENT_LEAD` + `FINANCE_DIRECTOR`).
   - Fails closed if the policy file is missing/corrupted or if authoritative product/supplier/cost data cannot be verified.
2. **Trusted Identity & Thread Ownership Integration Boundary:**
   - `AuthenticatedActor` (`authenticated=True`, `actor_id`, `roles`) is passed as a trusted application-layer parameter—never parsed from LLM output or payload `reviewer` strings.
   - Workflow threads are bound to `owner_id` on creation (`assert_new_thread`), disallowing unsafe thread reuse and authorizing checkpoint reads, PO queries, audit queries, and resumes.
3. **PO Versioning, Content Hashes & Stale Catalog Detection:**
   - Every `PurchaseOrder` carries `version` and a SHA-256 `content_hash`. Revisions and catalog price/supplier changes increment `version`, recompute `content_hash`, clear prior sign-offs, preserve `original_reason` with appended revision notes, and force fresh `PENDING_APPROVAL` review.
4. **Atomic Conditional Transactions, Replay Safety & Batch Atomicity:**
   - `ApprovalStore` executes state updates, `po_signoffs`, `decision_records`, and `audit_log` writes inside `BEGIN IMMEDIATE` transactions with `WHERE po_id = ? AND approval_status = ? AND version = ?` and `rowcount == 1` checks.
   - Pre-resume validation (`prevalidate_batch_decisions`) runs **before** consuming LangGraph `interrupt()` checkpoints so invalid revisions or forged payloads never poison paused workflows.
   - Batch payloads forbid duplicate `po_id`s and `REVISE` + `APPROVE` combinations, validate all items upfront, execute atomically, and report mixed outcomes as `PARTIAL_MIXED`.
   - `audit_log` enforces SQLite `BEFORE UPDATE` and `BEFORE DELETE` abort triggers.

---

## Prototype-Only Security Limitations

- **No Production Identity Provider (IdP / SSO):** `AuthenticatedActor` and `local_prototype_actor()` define an explicit **integration boundary** for trusted host callers, not cryptographic authentication or session management. In production, an external SSO/JWT/OAuth gateway must construct `AuthenticatedActor`.
- **SQLite Trust Boundary:** SQLite `BEFORE UPDATE` / `BEFORE DELETE` triggers prevent accidental application-level edits to `audit_log`, but SQLite is a local file database and is **not** tamper-proof against an OS administrator or user with direct filesystem/SQLite write privileges.
- **No External Purchasing (By Design):** Approved orders are recorded locally in SQLite only; no supplier emails, payments, or external API calls are executed.

---

## Setup & Testing (Windows PowerShell)

```powershell
cd supplychain-ai
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m pytest -v
```

### Latest Test Results
- Command: `python -m pytest -v`
- Result: **100 passed in 12.35s** (0 failed, 0 skipped; 1 third-party `anyio.pytest_plugin` deprecation warning).

---

## Remaining Work (Phases 4 & 5)
- **Phase 4:** 20-question evaluation dataset and automated scoring (`src/evaluation.py`, `evaluation/evaluation_questions.json`, `evaluation/results.json`, `evaluation/report.md`, `tests/test_evaluation.py`).
- **Phase 5:** Interactive Streamlit dashboard (`app.py`) and CLI (`cli.py`).
