"""Tests for Phase 3B human approval state machine, security boundaries, and SQLite audit."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.approval import (
    ApprovalError,
    ApprovalStore,
    ConcurrentModificationError,
    DuplicateApprovalError,
    ForgedApprovalPayloadError,
    InvalidApprovalTransitionError,
    InvalidThreadError,
    PurchaseOrderNotFoundError,
    StalePurchaseOrderError,
    UnauthorizedApprovalError,
    validate_resume_payload,
    validate_thread_id,
)
from src.config import get_settings
from src.inventory import get_product, load_inventory
from src.procurement import draft_purchase_order
from src.schemas import (
    ApprovalDecisionRequest,
    ApprovalRole,
    ApprovalStatus,
    AuthenticatedActor,
    DuplicatePurchaseOrderError,
    InventoryValidationError,
    local_prototype_actor,
)


@pytest.fixture(autouse=True)
def _isolate_openai_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _actors() -> dict[str, AuthenticatedActor]:
    return {
        "requester": local_prototype_actor("user-req", "Req User", {ApprovalRole.REQUESTER}),
        "other_req": local_prototype_actor("user-other", "Other User", {ApprovalRole.REQUESTER}),
        "ops": local_prototype_actor("user-ops", "Ops Mgr", {ApprovalRole.OPERATIONS_MANAGER}),
        "lead": local_prototype_actor("user-lead", "Alice Chen", {ApprovalRole.PROCUREMENT_LEAD}),
        "finance": local_prototype_actor("user-fin", "Bob Patel", {ApprovalRole.FINANCE_DIRECTOR}),
        "dual_role": local_prototype_actor(
            "user-dual",
            "Dual Role User",
            {ApprovalRole.PROCUREMENT_LEAD, ApprovalRole.FINANCE_DIRECTOR},
        ),
        "unauth": AuthenticatedActor(
            actor_id="user-unauth",
            display_name="Unauthenticated",
            roles=frozenset({ApprovalRole.PROCUREMENT_LEAD}),
            authenticated=False,
        ),
    }


def _make_store_and_draft(
    tmp_path: Path, sku: str = "SKU-102", quantity: int | None = None
):
    store = ApprovalStore(tmp_path / "audit.sqlite")
    products = load_inventory()
    product = get_product(sku, inventory=products)
    draft = draft_purchase_order(product, existing_orders=[], quantity=quantity)
    return store, product, draft


def test_tier3_dual_approval_happy_path_and_audit_trail(tmp_path: Path) -> None:
    actors = _actors()
    store, _, draft = _make_store_and_draft(tmp_path, sku="SKU-102")  # $14,790 -> Tier 3
    pending = store.register_drafts("thread-1", [draft], owner_id=actors["requester"].actor_id)
    assert len(pending) == 1
    assert pending[0].approval_status == ApprovalStatus.PENDING_APPROVAL
    assert pending[0].version == 1
    assert len(pending[0].content_hash) == 64

    # First sign-off by Procurement Lead keeps PO in PENDING_APPROVAL
    partial = store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-1",
            decision="APPROVE",
            reviewer="Alice Chen",
            comment="Lead sign-off.",
            expected_version=1,
            expected_hash=pending[0].content_hash,
        ),
        actor=actors["lead"],
    )
    assert partial.approval_status == ApprovalStatus.PENDING_APPROVAL

    # Same actor cannot satisfy second Tier 3 sign-off even if holding both roles
    with pytest.raises(DuplicateApprovalError):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-1",
                decision="APPROVE",
                reviewer="Alice Chen",
            ),
            actor=actors["lead"],
        )

    # Distinct Finance Director completes Tier 3 dual sign-off
    approved = store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-1",
            decision="APPROVE",
            reviewer="Bob Patel",
            comment="Finance Tier 3 sign-off.",
            expected_version=1,
            expected_hash=pending[0].content_hash,
        ),
        actor=actors["finance"],
    )
    assert approved.approval_status == ApprovalStatus.APPROVED
    assert approved.total_amount == Decimal("14790.00")

    history = store.get_audit_history(po_id=draft.po_id, actor=actors["lead"])
    assert [h.action for h in history] == [
        "SUBMIT_FOR_APPROVAL",
        "PARTIAL_SIGNOFF",
        "DUPLICATE_SIGNOFF",
        "APPROVE",
    ]
    assert history[-1].new_status == ApprovalStatus.APPROVED


def test_budget_tier_roles_and_authenticated_identity_boundary(tmp_path: Path) -> None:
    actors = _actors()
    store, _, tier1_draft = _make_store_and_draft(
        tmp_path, sku="SKU-101", quantity=10  # 10 * 89.50 = $895.00 (Tier 1)
    )
    store.register_drafts("thread-t1", [tier1_draft], owner_id=actors["requester"].actor_id)

    # Unauthenticated actor fails closed
    with pytest.raises(UnauthorizedApprovalError, match="not authenticated"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=tier1_draft.po_id,
                thread_id="thread-t1",
                decision="APPROVE",
                reviewer="Fake",
            ),
            actor=actors["unauth"],
        )

    # Requester or Finance Director cannot approve Tier 1 (requires Ops/Inventory Mgr)
    with pytest.raises(UnauthorizedApprovalError):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=tier1_draft.po_id,
                thread_id="thread-t1",
                decision="APPROVE",
                reviewer="Req User",
            ),
            actor=actors["requester"],
        )
    with pytest.raises(UnauthorizedApprovalError):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=tier1_draft.po_id,
                thread_id="thread-t1",
                decision="APPROVE",
                reviewer="Bob Patel",
            ),
            actor=actors["finance"],
        )

    # Operations Manager approves Tier 1 cleanly
    approved_t1 = store.process_decision(
        ApprovalDecisionRequest(
            po_id=tier1_draft.po_id,
            thread_id="thread-t1",
            decision="APPROVE",
            reviewer="Ops Mgr",
        ),
        actor=actors["ops"],
    )
    assert approved_t1.approval_status == ApprovalStatus.APPROVED

    # Dual-role single actor cannot satisfy Tier 3 alone
    _, _, tier3_draft = _make_store_and_draft(tmp_path, sku="SKU-102")
    store.register_drafts("thread-t3", [tier3_draft], owner_id=actors["requester"].actor_id)
    partial = store.process_decision(
        ApprovalDecisionRequest(
            po_id=tier3_draft.po_id,
            thread_id="thread-t3",
            decision="APPROVE",
            reviewer="Dual Role User",
        ),
        actor=actors["dual_role"],
    )
    assert partial.approval_status == ApprovalStatus.PENDING_APPROVAL
    with pytest.raises(DuplicateApprovalError):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=tier3_draft.po_id,
                thread_id="thread-t3",
                decision="APPROVE",
                reviewer="Dual Role User",
            ),
            actor=actors["dual_role"],
        )

    # Corrupted / missing policy fails closed on budget tier check
    bad_policy = tmp_path / "bad_policy.txt"
    bad_policy.write_text("No tiers here.", encoding="utf-8")
    bad_store = ApprovalStore(tmp_path / "bad_policy_audit.sqlite", policy_path=bad_policy)
    bad_store.register_drafts("thread-bad-pol", [tier1_draft], owner_id="user-req")
    with pytest.raises(ValueError, match="missing valid Tier 1"):
        bad_store.process_decision(
            ApprovalDecisionRequest(
                po_id=tier1_draft.po_id,
                thread_id="thread-bad-pol",
                decision="APPROVE",
                reviewer="Ops Mgr",
            ),
            actor=actors["ops"],
        )


def test_missing_product_fails_closed(tmp_path: Path) -> None:
    actors = _actors()
    store, _, draft = _make_store_and_draft(tmp_path, sku="SKU-102")
    store.register_drafts("thread-miss", [draft], owner_id=actors["requester"].actor_id)

    other_csv = tmp_path / "other_inventory.csv"
    other_csv.write_text(
        "product_id,product_name,category,stock,daily_demand,lead_time_days,"
        "supplier,unit_cost,minimum_order_quantity,maximum_order_quantity\n"
        "SKU-999,Other Item,Cat,5,1,2,Sup,10.00,1,10\n",
        encoding="utf-8",
    )

    with pytest.raises(ApprovalError, match="Cannot verify authoritative product"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-miss",
                decision="APPROVE",
                reviewer="Alice Chen",
            ),
            actor=actors["lead"],
            csv_path=other_csv,
        )

    with pytest.raises(ApprovalError, match="Cannot verify authoritative product"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-miss",
                decision="REVISE",
                reviewer="Alice Chen",
                revised_quantity=50,
            ),
            actor=actors["lead"],
            csv_path=other_csv,
        )


def test_duplicate_approval_and_approval_after_rejection_blocked(tmp_path: Path) -> None:
    actors = _actors()
    store, _, draft = _make_store_and_draft(tmp_path, sku="SKU-102", quantity=50)  # $7,250 Tier 2
    store.register_drafts("thread-dup", [draft], owner_id=actors["requester"].actor_id)

    store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-dup",
            decision="APPROVE",
            reviewer="Alice Chen",
        ),
        actor=actors["lead"],
    )
    with pytest.raises(DuplicateApprovalError):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-dup",
                decision="APPROVE",
                reviewer="Alice Chen",
            ),
            actor=actors["lead"],
        )

    product2 = get_product("SKU-103")
    draft2 = draft_purchase_order(product2, existing_orders=[])  # 180 * 42 = $7,560 Tier 2
    store.register_drafts("thread-rej", [draft2], owner_id=actors["requester"].actor_id)
    rejected = store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft2.po_id,
            thread_id="thread-rej",
            decision="REJECT",
            reviewer="Alice Chen",
            comment="Hold sensor order until next quarter.",
        ),
        actor=actors["lead"],
    )
    assert rejected.approval_status == ApprovalStatus.REJECTED

    with pytest.raises(InvalidApprovalTransitionError):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft2.po_id,
                thread_id="thread-rej",
                decision="APPROVE",
                reviewer="Alice Chen",
            ),
            actor=actors["lead"],
        )

    rej_history = store.get_audit_history(po_id=draft2.po_id, actor=actors["lead"])
    assert [h.action for h in rej_history] == [
        "SUBMIT_FOR_APPROVAL",
        "REJECT",
        "INVALID_TRANSITION",
    ]
    assert rej_history[-1].success is False


def test_revision_bounds_stale_version_hash_and_reason_preservation(
    tmp_path: Path,
) -> None:
    actors = _actors()
    store, product, draft = _make_store_and_draft(tmp_path, sku="SKU-102", quantity=50)
    pending = store.register_drafts("thread-rev", [draft], owner_id=actors["requester"].actor_id)
    v1_hash = pending[0].content_hash
    orig_reason = pending[0].reason

    with pytest.raises(InventoryValidationError, match="outside supplier bounds"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-rev",
                decision="REVISE",
                reviewer="Alice Chen",
                revised_quantity=5,
                comment="Too small",
            ),
            actor=actors["lead"],
        )

    # Approve v1, then revise to v2 -> invalidates prior approval, preserves original reason
    approved = store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-rev",
            decision="APPROVE",
            reviewer="Alice Chen",
            expected_version=1,
            expected_hash=v1_hash,
        ),
        actor=actors["lead"],
    )
    assert approved.approval_status == ApprovalStatus.APPROVED

    revised = store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-rev",
            decision="REVISE",
            reviewer="Alice Chen",
            revised_quantity=60,
            comment="Increased to 60 units.",
        ),
        actor=actors["lead"],
    )
    assert revised.version == 2
    assert revised.quantity == 60
    assert revised.total_amount == product.unit_cost * Decimal(60)
    assert revised.approval_status == ApprovalStatus.PENDING_APPROVAL
    assert revised.content_hash != v1_hash
    assert orig_reason in revised.reason
    assert "Increased to 60 units." in revised.reason

    # Stale v1 version or hash is rejected after revision
    with pytest.raises(StalePurchaseOrderError, match="version mismatch"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-rev",
                decision="APPROVE",
                reviewer="Alice Chen",
                expected_version=1,
            ),
            actor=actors["lead"],
        )
    with pytest.raises(StalePurchaseOrderError, match="content hash mismatch"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-rev",
                decision="APPROVE",
                reviewer="Alice Chen",
                expected_version=2,
                expected_hash=v1_hash,
            ),
            actor=actors["lead"],
        )

    # Fresh approval with v2 hash succeeds
    reapproved = store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-rev",
            decision="APPROVE",
            reviewer="Alice Chen",
            expected_version=2,
            expected_hash=revised.content_hash,
        ),
        actor=actors["lead"],
    )
    assert reapproved.approval_status == ApprovalStatus.APPROVED


def test_stale_catalog_price_forces_refresh_and_new_review(tmp_path: Path) -> None:
    actors = _actors()
    store, product, draft = _make_store_and_draft(tmp_path, sku="SKU-102", quantity=50)
    store.register_drafts("thread-price", [draft], owner_id=actors["requester"].actor_id)

    updated_product = product.model_copy(update={"unit_cost": Decimal("160.00")})
    with pytest.raises(StalePurchaseOrderError, match="Catalog price/supplier changed"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-price",
                decision="APPROVE",
                reviewer="Alice Chen",
            ),
            actor=actors["lead"],
            inventory=[updated_product],
        )

    refreshed, _ = store.get_purchase_order(draft.po_id, actor=actors["lead"])
    assert refreshed.version == 2
    assert refreshed.unit_price == Decimal("160.00")
    assert refreshed.total_amount == Decimal("8000.00")
    assert refreshed.approval_status == ApprovalStatus.PENDING_APPROVAL


def test_idempotent_decision_replay_and_conflicting_replay_rejected(tmp_path: Path) -> None:
    actors = _actors()
    store, _, draft = _make_store_and_draft(tmp_path, sku="SKU-102", quantity=50)
    store.register_drafts("thread-replay", [draft], owner_id=actors["requester"].actor_id)

    req = ApprovalDecisionRequest(
        po_id=draft.po_id,
        thread_id="thread-replay",
        decision="APPROVE",
        reviewer="Alice Chen",
        decision_id="dec-unique-1",
    )
    first = store.process_decision(req, actor=actors["lead"])
    # Identical replay returns original committed result idempotently
    replayed = store.process_decision(req, actor=actors["lead"])
    assert replayed.po_id == first.po_id
    assert replayed.approval_status == ApprovalStatus.APPROVED

    # Conflicting payload with same decision_id is rejected and audited
    with pytest.raises(ForgedApprovalPayloadError, match="different payload"):
        store.process_decision(
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-replay",
                decision="REJECT",
                reviewer="Alice Chen",
                decision_id="dec-unique-1",
            ),
            actor=actors["lead"],
        )


def test_atomic_batch_rollback_and_revise_approve_combination_rejected(
    tmp_path: Path,
) -> None:
    actors = _actors()
    store = ApprovalStore(tmp_path / "batch_audit.sqlite")
    p1 = get_product("SKU-102")
    p2 = get_product("SKU-103")
    d1 = draft_purchase_order(p1, existing_orders=[], quantity=50)  # Tier 2
    d2 = draft_purchase_order(p2, existing_orders=[], quantity=50)  # Tier 2
    store.register_drafts("thread-batch", [d1, d2], owner_id=actors["requester"].actor_id)

    # Batch combining REVISE and APPROVE must be rejected with zero mutations
    with pytest.raises(ForgedApprovalPayloadError, match="cannot be combined"):
        store.process_batch_decisions(
            [
                ApprovalDecisionRequest(
                    po_id=d1.po_id,
                    thread_id="thread-batch",
                    decision="APPROVE",
                    reviewer="Alice Chen",
                ),
                ApprovalDecisionRequest(
                    po_id=d2.po_id,
                    thread_id="thread-batch",
                    decision="REVISE",
                    reviewer="Alice Chen",
                    revised_quantity=60,
                ),
            ],
            actor=actors["lead"],
        )

    # Batch where 2nd item fails stale-version check rolls back 1st item too
    with pytest.raises(StalePurchaseOrderError, match="version mismatch"):
        store.process_batch_decisions(
            [
                ApprovalDecisionRequest(
                    po_id=d1.po_id,
                    thread_id="thread-batch",
                    decision="APPROVE",
                    reviewer="Alice Chen",
                ),
                ApprovalDecisionRequest(
                    po_id=d2.po_id,
                    thread_id="thread-batch",
                    decision="APPROVE",
                    reviewer="Alice Chen",
                    expected_version=99,
                ),
            ],
            actor=actors["lead"],
        )
    po1_after, _ = store.get_purchase_order(d1.po_id, actor=actors["lead"])
    po2_after, _ = store.get_purchase_order(d2.po_id, actor=actors["lead"])
    assert po1_after.approval_status == ApprovalStatus.PENDING_APPROVAL
    assert po2_after.approval_status == ApprovalStatus.PENDING_APPROVAL


def test_concurrent_conditional_update_and_immutable_audit_triggers(
    tmp_path: Path,
) -> None:
    actors = _actors()
    store, _, draft = _make_store_and_draft(tmp_path, sku="SKU-102", quantity=50)
    store.register_drafts("thread-conc", [draft], owner_id=actors["requester"].actor_id)

    # Simulate concurrent modification between validation and update using direct SQLite trigger/connection
    with store._connect(immediate=True) as conn:
        plan = store._validate_single_decision(
            conn,
            ApprovalDecisionRequest(
                po_id=draft.po_id,
                thread_id="thread-conc",
                decision="REJECT",
                reviewer="Alice Chen",
            ),
            actors["lead"],
            inventory=None,
            csv_path=None,
        )
        # Another transaction modifies status/version before _apply_validated_plan commits
        conn.execute(
            "UPDATE purchase_orders SET approval_status = 'APPROVED' WHERE po_id = ?",
            (draft.po_id,),
        )
        with pytest.raises(ConcurrentModificationError):
            store._apply_validated_plan(conn, plan, actors["lead"])

    # Audit log triggers block application-level UPDATE and DELETE
    conn_raw = sqlite3.connect(str(store.db_path))
    try:
        with pytest.raises(sqlite3.DatabaseError, match="audit_log is append-only"):
            conn_raw.execute("UPDATE audit_log SET comment = 'tampered'")
        with pytest.raises(sqlite3.DatabaseError, match="audit_log is append-only"):
            conn_raw.execute("DELETE FROM audit_log")
    finally:
        conn_raw.close()


def test_strict_bool_irrelevant_qty_unauthorized_thread_and_closure(
    tmp_path: Path,
) -> None:
    actors = _actors()
    store, product, draft = _make_store_and_draft(tmp_path, sku="SKU-102", quantity=50)
    store.register_drafts("thread-authz", [draft], owner_id=actors["requester"].actor_id)

    # Bool revised_quantity rejected
    with pytest.raises(ValidationError):
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-authz",
            decision="REVISE",
            reviewer="Alice Chen",
            revised_quantity=True,  # type: ignore[arg-type]
        )

    # Irrelevant revised_quantity on APPROVE rejected
    with pytest.raises(ValidationError, match="only permitted when decision is 'REVISE'"):
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-authz",
            decision="APPROVE",
            reviewer="Alice Chen",
            revised_quantity=50,
        )

    # Another requester cannot read PO, list thread POs, or view audit history
    with pytest.raises(UnauthorizedApprovalError):
        store.get_purchase_order(draft.po_id, actor=actors["other_req"])
    with pytest.raises(UnauthorizedApprovalError):
        store.list_purchase_orders(thread_id="thread-authz", actor=actors["other_req"])
    with pytest.raises(UnauthorizedApprovalError):
        store.get_audit_history(thread_id="thread-authz", actor=actors["other_req"])

    # Owner requester CAN read their own thread's PO and audit history
    own_pos = store.list_purchase_orders(thread_id="thread-authz", actor=actors["requester"])
    assert len(own_pos) == 1

    # Approve then transition to FULFILLED -> releases active duplicate lock
    store.process_decision(
        ApprovalDecisionRequest(
            po_id=draft.po_id,
            thread_id="thread-authz",
            decision="APPROVE",
            reviewer="Alice Chen",
        ),
        actor=actors["lead"],
    )
    fulfilled = store.transition_approved_order(
        draft.po_id,
        "thread-authz",
        ApprovalStatus.FULFILLED,
        actor=actors["lead"],
        comment="Received at warehouse.",
    )
    assert fulfilled.approval_status == ApprovalStatus.FULFILLED
    assert store.list_active_purchase_orders() == []

    # Invalid thread_id / forged payload checks
    with pytest.raises(InvalidThreadError):
        validate_thread_id("")
    with pytest.raises(PurchaseOrderNotFoundError):
        store.get_purchase_order("PO-NONE", actor=actors["lead"])
    with pytest.raises(ForgedApprovalPayloadError):
        validate_resume_payload(
            {
                "po_id": draft.po_id,
                "thread_id": "thread-authz",
                "decision": "APPROVE",
                "reviewer": "Alice",
                "approval_status": "APPROVED",
            },
            expected_thread_id="thread-authz",
            expected_po_ids=[draft.po_id],
        )

    # Duplicate active PO across threads blocked
    d2 = draft_purchase_order(product, existing_orders=[])
    store.register_drafts("thread-dup-1", [d2], owner_id=actors["requester"].actor_id)
    d3 = draft_purchase_order(product, existing_orders=[])
    with pytest.raises(DuplicatePurchaseOrderError):
        store.register_drafts("thread-dup-2", [d3], owner_id=actors["requester"].actor_id)
