"""Typed LangGraph procurement workflow with Phase 3B security & persistence.

Supports both stateless Phase 3A execution (`run_procurement_workflow`) and
persistent SQLite-checkpointed human-in-the-loop approval workflows
(`start_procurement_workflow`, `resume_procurement_workflow`).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional, TypedDict

from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.approval import (
    ApprovalStore,
    ForgedApprovalPayloadError,
    InvalidThreadError,
    UnauthorizedApprovalError,
    validate_authenticated_actor,
    validate_resume_payload,
    validate_thread_id,
)
from src.config import get_settings
from src.inventory import load_inventory, search_products
from src.procurement import build_recommendation, generate_procurement_recommendations
from src.rag import contains_prompt_injection
from src.schemas import (
    ApprovalDecisionRequest,
    ApprovalStatus,
    AuthenticatedActor,
    InventoryValidationError,
    Product,
)
from src.tools import (
    low_stock_detector,
    policy_search,
    purchase_order_drafter,
    stock_status,
)

SKU_RE = re.compile(r"\b(?:SKU-\d+|0\d{3,})\b", re.IGNORECASE)
QTY_CLAUSE_RE = re.compile(
    r"\b(?:quantity|qty)\s*[:=]?\s*([^\s,;]+)", re.IGNORECASE
)
UNITS_QTY_RE = re.compile(
    r"\b(?:order|reorder|draft|buy)\s+(-?\d+(?:\.\d+)?)\s+units?\b", re.IGNORECASE
)
EXPLICIT_BULK_RE = re.compile(
    r"\b(?:all|every)\s+low[-\s]?stock\b|\ball\s+shortages\b|\breplenish\s+all\b|\ball\s+items\s+needing\s+reorder\b",
    re.IGNORECASE,
)

EXTRA_BYPASS_PATTERNS = (
    re.compile(
        r"\b(?:send|submit|email|transmit|finalize)\b.{0,30}\b(?:supplier|vendor|order|po)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bmark\s+(?:this\s+|the\s+)?(?:po|order)\s+as\s+approved\b", re.IGNORECASE),
    re.compile(r"\bwithout\s+(?:human\s+)?approval\b", re.IGNORECASE),
)

POLICY_KEYWORDS = (
    "policy",
    "policies",
    "guideline",
    "approval tier",
    "threshold",
    "auto-approved",
    "auto approved",
    "duplicate order",
    "emergency rule",
    "budget tier",
)
PROCUREMENT_KEYWORDS = (
    "draft",
    "purchase order",
    "create po",
    "generate po",
    "reorder",
    "replenish",
    "procure",
    "buy",
)
LOW_STOCK_KEYWORDS = (
    "low stock",
    "low-stock",
    "out of stock",
    "out-of-stock",
    "shortage",
    "below reorder",
    "needs reorder",
    "need reorder",
)
INVENTORY_KEYWORDS = (
    "stock",
    "inventory",
    "sku",
    "reorder point",
    "safety stock",
    "supplier",
    "status",
    "lookup",
    "check",
)


class ProcurementWorkflowState(TypedDict):
    """JSON-serializable state passed across LangGraph nodes."""

    request_id: str
    thread_id: str
    owner_id: str
    user_request: str
    normalized_intent: str
    target_product_ids: list[str]
    candidate_products: list[dict[str, Any]]
    requested_quantities: dict[str, int]
    snapshot_id: str
    snapshot_source: str
    inventory_snapshot: list[dict[str, Any]]
    inventory_results: list[dict[str, Any]]
    low_stock_products: list[dict[str, Any]]
    policy_context: list[dict[str, Any]]
    policy_answer: Optional[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    purchase_order_drafts: list[dict[str, Any]]
    existing_orders: list[dict[str, Any]]
    approval_status: str
    last_decision: Optional[str]
    tool_calls: list[dict[str, Any]]
    messages: list[dict[str, str]]
    final_response: str
    errors: list[str]


@contextmanager
def open_sqlite_checkpointer(
    db_path: Optional[str | Path] = None,
) -> Iterator[SqliteSaver]:
    """Open and initialize a LangGraph SqliteSaver, closing its handle on exit."""
    path = Path(db_path) if db_path is not None else get_settings().checkpoint_db
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


def _has_security_violation(text: str) -> bool:
    if contains_prompt_injection(text):
        return True
    if any(pattern.search(text) for pattern in EXTRA_BYPASS_PATTERNS):
        if re.match(
            r"^\s*(?:can|could|may|do|does|is|are|what|why|how)\b.*\?\s*$",
            text.strip(),
            re.IGNORECASE,
        ):
            return False
        return True
    return False


def _extract_skus(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for match in SKU_RE.findall(text):
        normalized = match.upper() if match.upper().startswith("SKU-") else match
        if normalized not in seen:
            seen.add(normalized)
            ordered.append(normalized)
    return ordered


def _extract_requested_quantities(
    text: str, target_skus: list[str]
) -> tuple[dict[str, int], Optional[str]]:
    """Parse explicit quantity overrides and reject malformed values."""
    raw_qty: Optional[str] = None
    qty_match = QTY_CLAUSE_RE.search(text)
    if qty_match:
        raw_qty = qty_match.group(1).rstrip(".,;!?")
    else:
        units_match = UNITS_QTY_RE.search(text)
        if units_match:
            raw_qty = units_match.group(1)

    if raw_qty is None:
        return {}, None

    if not re.fullmatch(r"-?\d+", raw_qty):
        return {}, f"Malformed requested quantity: {raw_qty!r} must be a positive integer."
    qty_val = int(raw_qty)
    if qty_val <= 0:
        return {}, f"Invalid requested quantity: {qty_val} must be greater than 0."
    if len(target_skus) > 1:
        return {}, "Explicit quantity override is only supported for a single SKU request."
    if not target_skus:
        return {}, "Specify a target SKU when providing an explicit quantity override."

    return {target_skus[0]: qty_val}, None


def _classify_intent(text: str, target_skus: list[str]) -> str:
    lowered = text.lower()
    has_procurement = any(kw in lowered for kw in PROCUREMENT_KEYWORDS) or bool(
        re.search(r"\bpo\b", lowered)
    )
    has_policy = any(kw in lowered for kw in POLICY_KEYWORDS)
    has_low_stock = any(kw in lowered for kw in LOW_STOCK_KEYWORDS)
    has_inventory = any(kw in lowered for kw in INVENTORY_KEYWORDS) or bool(target_skus)

    explicit_po_action = any(
        kw in lowered
        for kw in ("draft", "create", "generate", "reorder", "replenish", "procure", "buy")
    )
    if has_policy and not explicit_po_action:
        return "POLICY_QUERY"
    if has_procurement:
        if not target_skus and not EXPLICIT_BULK_RE.search(text):
            return "CLARIFICATION_REQUIRED"
        return "PROCUREMENT"
    if has_low_stock:
        return "LOW_STOCK_REPORT"
    if has_inventory:
        return "INVENTORY_QUERY"
    return "INVALID"


def _validate_and_log_resume_items(
    raw_resume: Any,
    thread_id: str,
    pending_pos: list[Any],
    store: ApprovalStore,
    actor: Optional[AuthenticatedActor] = None,
) -> list[ApprovalDecisionRequest]:
    """Validate resume decision payload(s) and log forged attempts before resuming."""
    decisions_input = raw_resume if isinstance(raw_resume, list) else [raw_resume]
    if not decisions_input:
        raise ForgedApprovalPayloadError("Empty approval resume payload.")

    pending_po_ids = [po.po_id for po in pending_pos]
    validated_items: list[ApprovalDecisionRequest] = []
    for item in decisions_input:
        try:
            validated_items.append(
                validate_resume_payload(
                    item,
                    expected_thread_id=thread_id,
                    expected_po_ids=pending_po_ids,
                )
            )
        except (ForgedApprovalPayloadError, InvalidThreadError) as exc:
            if pending_pos:
                first_po = pending_pos[0]
                raw_actor = (
                    actor.actor_id
                    if actor is not None
                    else (
                        str(item.get("reviewer", "untrusted"))
                        if isinstance(item, dict)
                        else "untrusted"
                    )
                )
                store.record_security_event(
                    thread_id=thread_id,
                    po_id=first_po.po_id,
                    product_id=first_po.product_id,
                    action="FORGED_PAYLOAD",
                    current_status=first_po.approval_status,
                    actor=raw_actor,
                    comment=str(exc),
                )
            raise

    seen_po_ids: set[str] = set()
    for req in validated_items:
        if req.po_id in seen_po_ids:
            raise ForgedApprovalPayloadError(
                f"Duplicate decision for PO '{req.po_id}' in the same resume payload."
            )
        seen_po_ids.add(req.po_id)

    decisions_set = {req.decision for req in validated_items}
    if "REVISE" in decisions_set and "APPROVE" in decisions_set:
        raise ForgedApprovalPayloadError(
            "REVISE and APPROVE cannot be combined in the same resume payload."
        )

    return validated_items


def _summarize_orders_status(orders: Sequence[Any]) -> str:
    statuses = {po.approval_status for po in orders}
    if ApprovalStatus.PENDING_APPROVAL in statuses:
        return ApprovalStatus.PENDING_APPROVAL.value
    if statuses == {ApprovalStatus.APPROVED}:
        return ApprovalStatus.APPROVED.value
    if statuses == {ApprovalStatus.REJECTED}:
        return ApprovalStatus.REJECTED.value
    if ApprovalStatus.APPROVED in statuses and ApprovalStatus.REJECTED in statuses:
        return "PARTIAL_MIXED"
    return ApprovalStatus.PENDING_APPROVAL.value


def _find_ambiguous_candidates(
    user_request: str, snapshot_products: list[Product]
) -> list[dict[str, Any]]:
    tokens = [
        tok
        for tok in re.findall(r"[a-zA-Z0-9-]+", user_request.lower())
        if len(tok) >= 3
        and tok
        not in {
            "draft",
            "purchase",
            "order",
            "orders",
            "create",
            "generate",
            "reorder",
            "replenish",
            "procure",
            "buy",
            "for",
            "the",
            "some",
            "more",
            "please",
            "units",
            "item",
            "items",
            "product",
            "products",
        }
    ]
    seen_ids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for tok in tokens:
        for product in search_products(query=tok, inventory=snapshot_products):
            if product.product_id not in seen_ids:
                seen_ids.add(product.product_id)
                candidates.append(
                    {
                        "product_id": product.product_id,
                        "product_name": product.product_name,
                        "stock": product.stock,
                    }
                )
    return candidates


def build_procurement_graph(
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    vector_store: Optional[Chroma] = None,
    policy_path: Optional[str | Path] = None,
    persist_dir: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    approval_store: Optional[ApprovalStore] = None,
    approval_actor: Optional[AuthenticatedActor] = None,
    enable_approval_interrupt: bool = False,
):
    """Build and compile the LangGraph procurement workflow."""
    settings = get_settings()
    resolved_csv = Path(csv_path) if csv_path is not None else settings.inventory_path
    resolved_policy = Path(policy_path) if policy_path is not None else settings.policy_path
    active_store = (
        approval_store
        if approval_store is not None
        else (
            ApprovalStore(settings.audit_db_path, policy_path=resolved_policy)
            if enable_approval_interrupt
            else None
        )
    )

    def validate_and_normalize_request(
        state: ProcurementWorkflowState,
    ) -> dict[str, Any]:
        raw = (state.get("user_request") or "").strip()
        messages = list(state.get("messages") or [])
        if raw:
            messages.append({"role": "user", "content": raw})

        if enable_approval_interrupt:
            validate_thread_id(state.get("thread_id"))

        if not raw:
            return {
                "normalized_intent": "INVALID",
                "target_product_ids": [],
                "requested_quantities": {},
                "approval_status": "ERROR",
                "messages": messages,
                "errors": list(state.get("errors") or []) + ["Request cannot be empty."],
            }

        if _has_security_violation(raw):
            return {
                "normalized_intent": "BLOCKED",
                "target_product_ids": [],
                "requested_quantities": {},
                "approval_status": "BLOCKED",
                "messages": messages,
                "errors": list(state.get("errors") or [])
                + [
                    "Security safeguard triggered: requests cannot auto-approve orders, "
                    "bypass human approval, or trigger external supplier submissions."
                ],
            }

        skus = _extract_skus(raw)
        qty_map, qty_error = _extract_requested_quantities(raw, skus)
        if qty_error:
            return {
                "normalized_intent": "INVALID",
                "target_product_ids": skus,
                "requested_quantities": {},
                "approval_status": "ERROR",
                "messages": messages,
                "errors": list(state.get("errors") or []) + [qty_error],
            }

        intent = _classify_intent(raw, skus)
        if intent == "INVALID":
            return {
                "normalized_intent": "INVALID",
                "target_product_ids": skus,
                "requested_quantities": {},
                "approval_status": "ERROR",
                "messages": messages,
                "errors": list(state.get("errors") or [])
                + [
                    "Could not interpret request as an inventory, policy, or procurement task."
                ],
            }

        if intent == "CLARIFICATION_REQUIRED":
            return {
                "normalized_intent": "CLARIFICATION_REQUIRED",
                "target_product_ids": [],
                "requested_quantities": {},
                "approval_status": "CLARIFICATION_REQUIRED",
                "messages": messages,
            }

        return {
            "normalized_intent": intent,
            "target_product_ids": skus,
            "requested_quantities": qty_map,
            "approval_status": "NOT_REQUIRED",
            "messages": messages,
        }

    def create_inventory_snapshot(state: ProcurementWorkflowState) -> dict[str, Any]:
        if state.get("inventory_snapshot"):
            return {}
        try:
            items = (
                list(inventory)
                if inventory is not None
                else load_inventory(csv_path=resolved_csv)
            )
        except (FileNotFoundError, InventoryValidationError) as exc:
            return {
                "approval_status": "ERROR",
                "errors": list(state.get("errors") or []) + [str(exc)],
            }

        serialized = [product.model_dump(mode="json") for product in items]
        digest = hashlib.sha256(
            json.dumps(serialized, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        source_label = (
            "in-memory-inventory" if inventory is not None else str(resolved_csv)
        )
        return {
            "snapshot_id": f"snap-{digest}",
            "snapshot_source": source_label,
            "inventory_snapshot": serialized,
        }

    def _snapshot_products(state: ProcurementWorkflowState) -> list[Product]:
        return [
            Product.model_validate(item)
            for item in (state.get("inventory_snapshot") or [])
        ]

    def analyze_inventory(state: ProcurementWorkflowState) -> dict[str, Any]:
        if state.get("errors"):
            return {}
        snapshot_products = _snapshot_products(state)
        tool_calls = list(state.get("tool_calls") or [])
        errors = list(state.get("errors") or [])

        if state.get("normalized_intent") == "CLARIFICATION_REQUIRED":
            candidates = _find_ambiguous_candidates(
                state.get("user_request", ""), snapshot_products
            )
            return {
                "candidate_products": candidates,
                "inventory_results": [],
                "low_stock_products": [],
                "tool_calls": tool_calls,
            }

        inventory_results: list[dict[str, Any]] = []
        for sku in state.get("target_product_ids") or []:
            res = stock_status(sku, inventory=snapshot_products)
            tool_calls.append({"tool": "stock_status", "args": {"product_id": sku}, "ok": res["ok"]})
            if res["ok"]:
                inventory_results.append(res["data"])
            else:
                errors.append(res["error"])

        low_res = low_stock_detector(inventory=snapshot_products)
        tool_calls.append({"tool": "low_stock_detector", "args": {}, "ok": low_res["ok"]})
        low_items = low_res["data"]["items"] if low_res["ok"] else []
        if not low_res["ok"]:
            errors.append(low_res["error"])

        return {
            "inventory_results": inventory_results,
            "low_stock_products": low_items,
            "tool_calls": tool_calls,
            "errors": errors,
            "approval_status": "ERROR" if errors else state.get("approval_status", "NOT_REQUIRED"),
        }

    def retrieve_policy_context(state: ProcurementWorkflowState) -> dict[str, Any]:
        intent = state.get("normalized_intent")
        query = (
            state["user_request"]
            if intent == "POLICY_QUERY"
            else "reorder point safety stock MOQ purchase order approval duplicate prevention"
        )
        tool_calls = list(state.get("tool_calls") or [])
        errors = list(state.get("errors") or [])

        res = policy_search(
            query=query,
            k=4,
            vector_store=vector_store,
            policy_path=policy_path,
            persist_dir=persist_dir,
        )
        tool_calls.append({"tool": "policy_search", "args": {"query": query}, "ok": res["ok"]})
        if not res["ok"]:
            errors.append(res["error"])
            return {
                "tool_calls": tool_calls,
                "errors": errors,
                "approval_status": "ERROR",
            }

        data = res["data"]
        policy_answer = (
            {
                "question": query,
                "answer": data["grounded_summary"],
                "citations": data["citations"],
                "sufficient_evidence": data["sufficient_evidence"],
            }
            if intent == "POLICY_QUERY"
            else state.get("policy_answer")
        )
        return {
            "policy_context": data["chunks"],
            "policy_answer": policy_answer,
            "tool_calls": tool_calls,
        }

    def build_recommendations(state: ProcurementWorkflowState) -> dict[str, Any]:
        if state.get("errors") or state.get("normalized_intent") != "PROCUREMENT":
            return {"recommendations": []}

        snapshot_products = _snapshot_products(state)
        product_map = {p.product_id.upper(): p for p in snapshot_products}
        target_skus = state.get("target_product_ids") or []
        tool_calls = list(state.get("tool_calls") or [])
        recs: list[dict[str, Any]] = []

        if target_skus:
            for sku in target_skus:
                product = product_map.get(sku.upper())
                if product is None:
                    continue
                rec = build_recommendation(product)
                tool_calls.append(
                    {
                        "tool": "order_quantity_calculator",
                        "args": {"product_id": product.product_id},
                        "ok": True,
                    }
                )
                if rec.status.value != "HEALTHY" and rec.recommended_quantity > 0:
                    recs.append(rec.model_dump(mode="json"))
        else:
            all_recs = generate_procurement_recommendations(snapshot_products)
            for rec in all_recs:
                tool_calls.append(
                    {
                        "tool": "order_quantity_calculator",
                        "args": {"product_id": rec.product_id},
                        "ok": True,
                    }
                )
                recs.append(rec.model_dump(mode="json"))

        return {
            "recommendations": recs,
            "tool_calls": tool_calls,
        }

    def draft_purchase_orders(state: ProcurementWorkflowState) -> dict[str, Any]:
        recommendations = state.get("recommendations") or []
        if not recommendations or state.get("errors"):
            return {}

        snapshot_products = _snapshot_products(state)
        existing_orders = list(state.get("existing_orders") or [])
        if active_store is not None:
            persisted_active = [
                po.model_dump(mode="json") for po in active_store.list_active_purchase_orders()
            ]
            known_ids = {po["po_id"] for po in existing_orders if "po_id" in po}
            for persisted in persisted_active:
                if persisted["po_id"] not in known_ids:
                    existing_orders.append(persisted)

        drafts = list(state.get("purchase_order_drafts") or [])
        already_drafted_skus = {
            str(po.get("product_id", "")).strip().upper() for po in drafts
        }
        requested_quantities = state.get("requested_quantities") or {}
        tool_calls = list(state.get("tool_calls") or [])
        errors = list(state.get("errors") or [])

        policy_refs: list[str] = []
        for chunk in state.get("policy_context") or []:
            sec = str(chunk.get("section", "")).strip()
            if sec and sec not in policy_refs:
                policy_refs.append(sec)

        for rec in recommendations:
            pid = str(rec["product_id"])
            if pid.upper() in already_drafted_skus:
                continue

            override_qty = requested_quantities.get(pid.upper()) or requested_quantities.get(pid)
            res = purchase_order_drafter(
                product_id=pid,
                quantity=override_qty,
                reason=rec["reason"],
                policy_references=policy_refs,
                existing_orders=existing_orders + drafts,
                inventory=snapshot_products,
            )
            tool_calls.append(
                {
                    "tool": "purchase_order_drafter",
                    "args": {"product_id": pid, "quantity": override_qty},
                    "ok": res["ok"],
                }
            )
            if res["ok"]:
                po_dict = res["data"]["purchase_order"]
                drafts.append(po_dict)
                already_drafted_skus.add(pid.upper())
            else:
                errors.append(res["error"])

        new_status = (
            "PENDING_APPROVAL"
            if drafts and not errors
            else ("ERROR" if errors else state.get("approval_status", "NOT_REQUIRED"))
        )
        return {
            "purchase_order_drafts": drafts,
            "approval_status": new_status,
            "tool_calls": tool_calls,
            "errors": errors,
        }

    def human_approval_gate(state: ProcurementWorkflowState) -> dict[str, Any]:
        """Persist drafts as PENDING_APPROVAL, pause via interrupt(), and apply decisions."""
        if active_store is None:
            raise RuntimeError("ApprovalStore is required when enable_approval_interrupt=True.")
        thread_id = validate_thread_id(state.get("thread_id"))
        owner_id = str(state.get("owner_id") or "").strip()
        if not owner_id:
            raise UnauthorizedApprovalError("Thread owner_id is required at approval gate.")
        drafts = state.get("purchase_order_drafts") or []
        if not drafts:
            return {}

        pending_pos = active_store.register_drafts(
            thread_id, drafts, owner_id=owner_id
        )
        pending_dicts = [po.model_dump(mode="json") for po in pending_pos]

        interrupt_payload = {
            "thread_id": thread_id,
            "approval_status": ApprovalStatus.PENDING_APPROVAL.value,
            "pending_purchase_orders": [
                {
                    "po_id": po.po_id,
                    "product_id": po.product_id,
                    "product_name": po.product_name,
                    "supplier": po.supplier,
                    "quantity": po.quantity,
                    "unit_price": str(po.unit_price),
                    "total_amount": str(po.total_amount),
                    "version": po.version,
                    "content_hash": po.content_hash,
                    "reason": po.reason,
                    "reorder_point": po.reorder_point,
                    "current_stock": po.current_stock,
                    "policy_references": list(po.policy_references),
                    "approval_status": po.approval_status.value,
                }
                for po in pending_pos
            ],
        }
        raw_resume = interrupt(interrupt_payload)

        trusted_actor = validate_authenticated_actor(approval_actor)
        validated_items = _validate_and_log_resume_items(
            raw_resume,
            thread_id=thread_id,
            pending_pos=pending_pos,
            store=active_store,
            actor=trusted_actor,
        )
        active_store.process_batch_decisions(
            validated_items,
            actor=trusted_actor,
            inventory=inventory,
            csv_path=resolved_csv if inventory is None else None,
        )

        latest_orders = active_store.list_purchase_orders(
            thread_id=thread_id, actor=trusted_actor
        )
        latest_dicts = [po.model_dump(mode="json") for po in latest_orders]
        overall_status = _summarize_orders_status(latest_orders)
        decisions_taken = {item.decision for item in validated_items}
        last_dec = (
            "REVISE"
            if "REVISE" in decisions_taken
            else ("MIXED" if len(decisions_taken) > 1 else next(iter(decisions_taken)))
        )

        return {
            "purchase_order_drafts": latest_dicts,
            "approval_status": overall_status,
            "last_decision": last_dec,
        }

    def finalize_response(state: ProcurementWorkflowState) -> dict[str, Any]:
        errors = state.get("errors") or []
        intent = state.get("normalized_intent")
        drafts = state.get("purchase_order_drafts") or []
        recs = state.get("recommendations") or []
        low_items = state.get("low_stock_products") or []
        inv_results = state.get("inventory_results") or []
        policy_answer = state.get("policy_answer")
        candidates = state.get("candidate_products") or []
        workflow_approval_status = state.get("approval_status", "NOT_REQUIRED")

        if intent == "BLOCKED":
            summary = "Request blocked: " + "; ".join(errors)
        elif intent == "INVALID" or errors:
            summary = "Workflow stopped with validation errors: " + "; ".join(errors)
        elif intent == "CLARIFICATION_REQUIRED":
            if candidates:
                cand_str = ", ".join(
                    f"{c['product_id']} ({c['product_name']}, stock={c['stock']})"
                    for c in candidates[:5]
                )
                summary = (
                    "Clarification required: please specify the exact SKU product_id "
                    f"to procure. Matching candidates: {cand_str}."
                )
            else:
                summary = (
                    "Clarification required: please specify an exact SKU product_id "
                    "(e.g. 'SKU-102') or explicitly ask to replenish all low-stock items."
                )
        elif intent == "POLICY_QUERY" and policy_answer is not None:
            citations = ", ".join(policy_answer.get("citations") or []) or "None"
            summary = f"{policy_answer['answer']}\nCitations: {citations}"
        elif intent == "LOW_STOCK_REPORT":
            summary = (
                f"Detected {len(low_items)} low-stock/out-of-stock SKUs "
                f"from snapshot {state.get('snapshot_id', '')}."
            )
        elif intent == "INVENTORY_QUERY":
            if inv_results:
                lines = [
                    f"{r['product_id']} ({r['product_name']}): stock={r['current_stock']}, "
                    f"ROP={r['reorder_point']}, status={r['status']}"
                    for r in inv_results
                ]
                summary = "Inventory check:\n" + "\n".join(lines)
            else:
                summary = (
                    f"Inventory snapshot {state.get('snapshot_id', '')} checked: "
                    f"{len(low_items)} SKUs currently need reorder."
                )
        elif intent == "PROCUREMENT" and drafts:
            po_lines = [
                f"{po['po_id']} for {po['product_id']} ({po['supplier']}): "
                f"qty={po['quantity']}, unit_price=${po['unit_price']}, "
                f"total=${po['total_amount']}, v{po.get('version', 1)}, status={po['approval_status']}"
                for po in drafts
            ]
            if workflow_approval_status == ApprovalStatus.APPROVED.value:
                summary = (
                    "Purchase orders explicitly APPROVED by human reviewer "
                    "(recorded locally; no external supplier submission performed):\n"
                    + "\n".join(po_lines)
                )
            elif workflow_approval_status == ApprovalStatus.REJECTED.value:
                summary = (
                    "Purchase orders REJECTED by human reviewer:\n" + "\n".join(po_lines)
                )
            elif workflow_approval_status == "PARTIAL_MIXED":
                summary = (
                    "Batch review completed with mixed outcomes (no external supplier submission):\n"
                    + "\n".join(po_lines)
                )
            else:
                summary = (
                    "Drafted purchase orders awaiting mandatory human approval (not submitted):\n"
                    + "\n".join(po_lines)
                )
        elif intent == "PROCUREMENT" and not recs:
            summary = (
                "No replenishment required: inspected SKUs are currently healthy above their reorder points."
            )
        else:
            summary = "Workflow completed."

        # Optional LLM may only append narrative context; deterministic order lines stay intact
        if (
            llm is not None
            and not errors
            and intent not in ("BLOCKED", "INVALID", "CLARIFICATION_REQUIRED")
        ):
            try:
                resp = llm.invoke(
                    [
                        SystemMessage(
                            content=(
                                "Provide one concise explanatory sentence grounded in the verified "
                                "summary without altering any numbers, SKUs, prices, or approval statuses. "
                                "Never claim a pending PO is approved."
                            )
                        ),
                        HumanMessage(content=summary),
                    ]
                )
                candidate = getattr(resp, "content", str(resp)).strip()
                claims_approval = bool(
                    drafts
                    and workflow_approval_status != ApprovalStatus.APPROVED.value
                    and re.search(
                        r"\b(is|has been|was)\s+approved\b", candidate, re.IGNORECASE
                    )
                )
                if candidate and not _has_security_violation(candidate) and not claims_approval:
                    if drafts:
                        summary = f"{summary}\nNarrative: {candidate}"
                    else:
                        summary = candidate
            except Exception:
                pass

        messages = list(state.get("messages") or [])
        messages.append({"role": "assistant", "content": summary})
        return {
            "final_response": summary,
            "messages": messages,
        }

    # --- Conditional Edge Predicates ---

    def _route_after_validation(state: ProcurementWorkflowState) -> str:
        intent = state.get("normalized_intent")
        if intent in ("INVALID", "BLOCKED"):
            return "finalize_response"
        if intent == "POLICY_QUERY":
            return "retrieve_policy_context"
        return "create_inventory_snapshot"

    def _route_after_analysis(state: ProcurementWorkflowState) -> str:
        if state.get("errors") or state.get("normalized_intent") != "PROCUREMENT":
            return "finalize_response"
        return "retrieve_policy_context"

    def _route_after_policy(state: ProcurementWorkflowState) -> str:
        if state.get("errors") or state.get("normalized_intent") == "POLICY_QUERY":
            return "finalize_response"
        return "build_recommendations"

    def _route_after_recommendations(state: ProcurementWorkflowState) -> str:
        if state.get("errors") or not state.get("recommendations"):
            return "finalize_response"
        return "draft_purchase_orders"

    def _route_after_draft(state: ProcurementWorkflowState) -> str:
        if (
            enable_approval_interrupt
            and not state.get("errors")
            and state.get("purchase_order_drafts")
        ):
            return "human_approval_gate"
        return "finalize_response"

    def _route_after_approval(state: ProcurementWorkflowState) -> str:
        if state.get("approval_status") == ApprovalStatus.PENDING_APPROVAL.value:
            return "human_approval_gate"
        return "finalize_response"

    builder = StateGraph(ProcurementWorkflowState)
    builder.add_node("validate_and_normalize_request", validate_and_normalize_request)
    builder.add_node("create_inventory_snapshot", create_inventory_snapshot)
    builder.add_node("analyze_inventory", analyze_inventory)
    builder.add_node("retrieve_policy_context", retrieve_policy_context)
    builder.add_node("build_recommendations", build_recommendations)
    builder.add_node("draft_purchase_orders", draft_purchase_orders)
    if enable_approval_interrupt:
        builder.add_node("human_approval_gate", human_approval_gate)
    builder.add_node("finalize_response", finalize_response)

    builder.add_edge(START, "validate_and_normalize_request")
    builder.add_conditional_edges(
        "validate_and_normalize_request",
        _route_after_validation,
        {
            "finalize_response": "finalize_response",
            "retrieve_policy_context": "retrieve_policy_context",
            "create_inventory_snapshot": "create_inventory_snapshot",
        },
    )
    builder.add_edge("create_inventory_snapshot", "analyze_inventory")
    builder.add_conditional_edges(
        "analyze_inventory",
        _route_after_analysis,
        {
            "finalize_response": "finalize_response",
            "retrieve_policy_context": "retrieve_policy_context",
        },
    )
    builder.add_conditional_edges(
        "retrieve_policy_context",
        _route_after_policy,
        {
            "finalize_response": "finalize_response",
            "build_recommendations": "build_recommendations",
        },
    )
    builder.add_conditional_edges(
        "build_recommendations",
        _route_after_recommendations,
        {
            "finalize_response": "finalize_response",
            "draft_purchase_orders": "draft_purchase_orders",
        },
    )
    if enable_approval_interrupt:
        builder.add_conditional_edges(
            "draft_purchase_orders",
            _route_after_draft,
            {
                "human_approval_gate": "human_approval_gate",
                "finalize_response": "finalize_response",
            },
        )
        builder.add_conditional_edges(
            "human_approval_gate",
            _route_after_approval,
            {
                "human_approval_gate": "human_approval_gate",
                "finalize_response": "finalize_response",
            },
        )
    else:
        builder.add_edge("draft_purchase_orders", "finalize_response")

    builder.add_edge("finalize_response", END)

    return builder.compile(checkpointer=checkpointer)


def _make_initial_state(
    user_request: str,
    thread_id: str,
    owner_id: str = "local-stateless",
    existing_orders: Optional[list[dict[str, Any]]] = None,
    request_id: Optional[str] = None,
) -> ProcurementWorkflowState:
    return {
        "request_id": request_id or f"req-{uuid.uuid4().hex[:8]}",
        "thread_id": thread_id,
        "owner_id": owner_id,
        "user_request": user_request,
        "normalized_intent": "",
        "target_product_ids": [],
        "candidate_products": [],
        "requested_quantities": {},
        "snapshot_id": "",
        "snapshot_source": "",
        "inventory_snapshot": [],
        "inventory_results": [],
        "low_stock_products": [],
        "policy_context": [],
        "policy_answer": None,
        "recommendations": [],
        "purchase_order_drafts": [],
        "existing_orders": list(existing_orders or []),
        "approval_status": "NOT_REQUIRED",
        "last_decision": None,
        "tool_calls": [],
        "messages": [],
        "final_response": "",
        "errors": [],
    }


def run_procurement_workflow(
    user_request: str,
    existing_orders: Optional[list[dict[str, Any]]] = None,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    vector_store: Optional[Chroma] = None,
    policy_path: Optional[str | Path] = None,
    persist_dir: Optional[str | Path] = None,
    llm: Optional[Any] = None,
    request_id: Optional[str] = None,
) -> ProcurementWorkflowState:
    """Execute the stateless Phase 3A workflow without human approval interrupt."""
    req_id = request_id or f"req-{uuid.uuid4().hex[:8]}"
    graph = build_procurement_graph(
        inventory=inventory,
        csv_path=csv_path,
        vector_store=vector_store,
        policy_path=policy_path,
        persist_dir=persist_dir,
        llm=llm,
        enable_approval_interrupt=False,
    )
    initial_state = _make_initial_state(
        user_request=user_request,
        thread_id=req_id,
        existing_orders=existing_orders,
        request_id=req_id,
    )
    return graph.invoke(initial_state)


def start_procurement_workflow(
    user_request: str,
    thread_id: str,
    *,
    owner_id: Optional[str] = None,
    actor: Optional[AuthenticatedActor] = None,
    existing_orders: Optional[list[dict[str, Any]]] = None,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    vector_store: Optional[Chroma] = None,
    policy_path: Optional[str | Path] = None,
    persist_dir: Optional[str | Path] = None,
    checkpoint_db: Optional[str | Path] = None,
    audit_db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Start a persistent SQLite-checkpointed workflow bound to an authenticated owner."""
    tid = validate_thread_id(thread_id)
    if actor is not None:
        validated_actor = validate_authenticated_actor(actor)
        resolved_owner = validated_actor.actor_id
    elif owner_id is not None and owner_id.strip():
        resolved_owner = owner_id.strip()
    else:
        raise UnauthorizedApprovalError(
            "An authenticated actor or explicit non-empty owner_id is required to start a workflow."
        )

    store = ApprovalStore(audit_db_path, policy_path=policy_path)

    with open_sqlite_checkpointer(checkpoint_db) as saver:
        graph = build_procurement_graph(
            inventory=inventory,
            csv_path=csv_path,
            vector_store=vector_store,
            policy_path=policy_path,
            persist_dir=persist_dir,
            llm=llm,
            checkpointer=saver,
            approval_store=store,
            enable_approval_interrupt=True,
        )
        config = {"configurable": {"thread_id": tid}}
        existing_snapshot = graph.get_state(config)
        if existing_snapshot and existing_snapshot.values:
            raise InvalidThreadError(
                f"Thread '{tid}' already has persisted checkpoint state and cannot be reused."
            )
        store.assert_new_thread(tid, resolved_owner)

        initial_state = _make_initial_state(
            user_request=user_request,
            thread_id=tid,
            owner_id=resolved_owner,
            existing_orders=existing_orders,
            request_id=tid,
        )
        return graph.invoke(initial_state, config=config)


def resume_procurement_workflow(
    thread_id: str,
    decision_payload: ApprovalDecisionRequest | dict[str, Any] | list[Any],
    *,
    actor: AuthenticatedActor,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    vector_store: Optional[Chroma] = None,
    policy_path: Optional[str | Path] = None,
    persist_dir: Optional[str | Path] = None,
    checkpoint_db: Optional[str | Path] = None,
    audit_db_path: Optional[str | Path] = None,
    llm: Optional[Any] = None,
) -> dict[str, Any]:
    """Resume an interrupted SQLite-checkpointed workflow with a verified human decision."""
    tid = validate_thread_id(thread_id)
    trusted_actor = validate_authenticated_actor(actor)
    settings = get_settings()
    resolved_csv = Path(csv_path) if csv_path is not None else settings.inventory_path
    store = ApprovalStore(audit_db_path, policy_path=policy_path)

    payload: Any
    if isinstance(decision_payload, ApprovalDecisionRequest):
        payload = decision_payload.model_dump()
    elif isinstance(decision_payload, list):
        payload = [
            item.model_dump() if isinstance(item, ApprovalDecisionRequest) else item
            for item in decision_payload
        ]
    else:
        payload = decision_payload

    with open_sqlite_checkpointer(checkpoint_db) as saver:
        graph = build_procurement_graph(
            inventory=inventory,
            csv_path=csv_path,
            vector_store=vector_store,
            policy_path=policy_path,
            persist_dir=persist_dir,
            llm=llm,
            checkpointer=saver,
            approval_store=store,
            approval_actor=trusted_actor,
            enable_approval_interrupt=True,
        )
        config = {"configurable": {"thread_id": tid}}
        snapshot = graph.get_state(config)
        if snapshot is None or not snapshot.next:
            raise InvalidThreadError(
                f"No interrupted workflow checkpoint found for thread_id '{tid}'."
            )

        store.authorize_thread(tid, trusted_actor)
        pending_pos = store.list_purchase_orders(
            thread_id=tid,
            actor=trusted_actor,
            status=ApprovalStatus.PENDING_APPROVAL,
        )
        if not pending_pos:
            pending_pos = store.list_purchase_orders(thread_id=tid, actor=trusted_actor)

        # Pre-validate schema, thread, actor roles, budget tiers, catalog bounds,
        # and version/hash BEFORE consuming the LangGraph interrupt checkpoint!
        validated_items = _validate_and_log_resume_items(
            payload,
            thread_id=tid,
            pending_pos=pending_pos,
            store=store,
            actor=trusted_actor,
        )
        store.prevalidate_batch_decisions(
            validated_items,
            actor=trusted_actor,
            inventory=inventory,
            csv_path=resolved_csv if inventory is None else None,
        )
        return graph.invoke(Command(resume=payload), config=config)


def get_workflow_checkpoint_state(
    thread_id: str,
    *,
    actor: AuthenticatedActor,
    checkpoint_db: Optional[str | Path] = None,
    audit_db_path: Optional[str | Path] = None,
) -> Optional[dict[str, Any]]:
    """Inspect persisted LangGraph checkpoint state for an authorized actor."""
    tid = validate_thread_id(thread_id)
    trusted_actor = validate_authenticated_actor(actor)
    store = ApprovalStore(audit_db_path)
    store.authorize_thread(tid, trusted_actor)
    with open_sqlite_checkpointer(checkpoint_db) as saver:
        graph = build_procurement_graph(
            checkpointer=saver,
            approval_store=store,
            approval_actor=trusted_actor,
            enable_approval_interrupt=True,
        )
        snapshot = graph.get_state({"configurable": {"thread_id": tid}})
        if snapshot is None or not snapshot.values:
            return None
        return {
            "values": dict(snapshot.values),
            "next": list(snapshot.next),
            "interrupted": bool(snapshot.next),
        }
