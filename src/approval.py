"""Human-in-the-loop PO approval controller and persistent SQLite audit store.

SECURITY & TRUST BOUNDARY NOTICE:
This module implements an explicit trusted actor/role integration boundary
(`AuthenticatedActor`) and parameterized SQLite persistence with atomic
conditional updates and append-only audit triggers. However, this project is a
local prototype without a production IdP/SSO server, hardware signing, or OS-level
database access control; SQLite triggers guard against accidental application-level
edits but do not prevent tampering by a privileged OS/database administrator.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.config import get_settings, load_budget_tier_thresholds
from src.inventory import get_product
from src.procurement import ACTIVE_PO_STATUSES
from src.schemas import (
    ApprovalDecisionRequest,
    ApprovalRole,
    ApprovalStatus,
    AuditLogEntry,
    AuthenticatedActor,
    DuplicatePurchaseOrderError,
    InventoryValidationError,
    Product,
    ProductNotFoundError,
    PurchaseOrder,
    _reject_bool_int,
    quantize_currency,
)

UNTRUSTED_ACTORS = frozenset(
    {"llm", "ai", "assistant", "agent", "system", "auto", "autopilot", "bot"}
)

APPROVABLE_STATUSES = frozenset({ApprovalStatus.PENDING_APPROVAL})
REJECTABLE_STATUSES = frozenset(
    {ApprovalStatus.DRAFT, ApprovalStatus.PENDING_APPROVAL, ApprovalStatus.REVISION_REQUESTED}
)
REVISABLE_BY_HUMAN_STATUSES = frozenset(
    {
        ApprovalStatus.DRAFT,
        ApprovalStatus.PENDING_APPROVAL,
        ApprovalStatus.REVISION_REQUESTED,
        ApprovalStatus.APPROVED,
    }
)
REVIEW_CAPABLE_ROLES = frozenset(
    {
        ApprovalRole.OPERATIONS_MANAGER,
        ApprovalRole.INVENTORY_MANAGER,
        ApprovalRole.PROCUREMENT_LEAD,
        ApprovalRole.FINANCE_DIRECTOR,
    }
)
OVERSIGHT_ROLES = REVIEW_CAPABLE_ROLES | frozenset({ApprovalRole.ADMIN})


class ApprovalError(ValueError):
    """Base error for approval workflow and validation failures."""


class InvalidThreadError(ApprovalError):
    """Raised when a workflow thread ID is missing, blank, reused, or mismatched."""


class UnauthorizedApprovalError(ApprovalError):
    """Raised when an actor is unauthenticated, lacks budget-tier role, or lacks thread access."""


class InvalidApprovalTransitionError(ApprovalError):
    """Raised on illegal PO approval state transitions."""


class DuplicateApprovalError(InvalidApprovalTransitionError):
    """Raised when attempting to approve an already-approved PO or repeat a Tier 3 sign-off."""


class ConcurrentModificationError(ApprovalError):
    """Raised when a conditional SQLite update detects a concurrent state/version change."""


class StalePurchaseOrderError(ApprovalError):
    """Raised when PO version, content hash, or catalog price/supplier is stale."""


class ForgedApprovalPayloadError(ApprovalError):
    """Raised when a resume or approval payload fails security or schema checks."""


class PurchaseOrderNotFoundError(KeyError):
    """Raised when a PO ID is not found in the persistent store."""


@dataclass(frozen=True)
class BudgetTierRequirement:
    """Authoritative approval role requirements derived from procurement policy §5.2."""

    tier: int
    required_role_groups: tuple[frozenset[ApprovalRole], ...]
    description: str


def get_budget_tier_requirement(
    total_amount: Decimal,
    policy_path: Optional[Path] = None,
) -> BudgetTierRequirement:
    """Resolve required approval roles for a PO total from authoritative policy."""
    tier1_max, tier2_max = load_budget_tier_thresholds(policy_path=policy_path)
    if total_amount <= tier1_max:
        return BudgetTierRequirement(
            tier=1,
            required_role_groups=(
                frozenset({ApprovalRole.OPERATIONS_MANAGER, ApprovalRole.INVENTORY_MANAGER}),
            ),
            description=f"Tier 1 (<= ${tier1_max}): Operations or Inventory Manager required.",
        )
    if total_amount <= tier2_max:
        return BudgetTierRequirement(
            tier=2,
            required_role_groups=(frozenset({ApprovalRole.PROCUREMENT_LEAD}),),
            description=f"Tier 2 (${tier1_max} < total <= ${tier2_max}): Procurement Lead required.",
        )
    return BudgetTierRequirement(
        tier=3,
        required_role_groups=(
            frozenset({ApprovalRole.PROCUREMENT_LEAD}),
            frozenset({ApprovalRole.FINANCE_DIRECTOR}),
        ),
        description=(
            f"Tier 3 (> ${tier2_max}): Dual sign-off from distinct Procurement Lead "
            "and Finance Director actors required."
        ),
    )


class StrictResumePayload(BaseModel):
    """Strict resume payload forbidding forged fields such as approval_status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    po_id: str = Field(..., min_length=1)
    thread_id: str = Field(..., min_length=1)
    decision: Literal["APPROVE", "REJECT", "REVISE"]
    reviewer: str = Field(..., min_length=1)
    comment: str = ""
    revised_quantity: Optional[int] = Field(default=None)
    decision_id: Optional[str] = None
    expected_version: Optional[int] = Field(default=None, ge=1)
    expected_hash: Optional[str] = None

    @field_validator("revised_quantity", "expected_version", mode="before")
    @classmethod
    def _reject_bool_fields(cls, value: object, info: object) -> object:
        field_name = getattr(info, "field_name", "integer field")
        return _reject_bool_int(value, field_name)

    @model_validator(mode="after")
    def _validate_decision_rules(self) -> "StrictResumePayload":
        if self.decision != "REVISE" and self.revised_quantity is not None:
            raise ValueError(
                "revised_quantity is only permitted when decision is 'REVISE'."
            )
        return self


class AuditRecord(AuditLogEntry):
    """Extended immutable audit record including action and outcome."""

    action: str
    success: bool = True


def validate_thread_id(thread_id: Optional[str]) -> str:
    """Validate that a workflow thread_id is a non-empty string."""
    if thread_id is None or not isinstance(thread_id, str) or not thread_id.strip():
        raise InvalidThreadError("A non-empty thread_id is required.")
    return thread_id.strip()


def validate_authenticated_actor(
    actor: Optional[AuthenticatedActor],
) -> AuthenticatedActor:
    """Fail closed unless an explicit authenticated trusted actor is provided."""
    if actor is None or not isinstance(actor, AuthenticatedActor):
        raise UnauthorizedApprovalError(
            "An authenticated application-layer actor is required."
        )
    if not actor.authenticated:
        raise UnauthorizedApprovalError(
            f"Actor '{actor.actor_id}' is not authenticated."
        )
    if (
        actor.actor_id.strip().lower() in UNTRUSTED_ACTORS
        or actor.display_name.strip().lower() in UNTRUSTED_ACTORS
    ):
        raise UnauthorizedApprovalError(
            f"Untrusted actor '{actor.actor_id}' is not permitted."
        )
    return actor


def validate_reviewer(reviewer: Optional[str]) -> str:
    """Validate payload reviewer display label (never used for authentication)."""
    if reviewer is None or not isinstance(reviewer, str) or not reviewer.strip():
        raise ForgedApprovalPayloadError("A non-empty reviewer label is required.")
    cleaned = reviewer.strip()
    if cleaned.lower() in UNTRUSTED_ACTORS:
        raise ForgedApprovalPayloadError(
            f"Reviewer label '{cleaned}' is not permitted."
        )
    return cleaned


def validate_resume_payload(
    payload: Any,
    expected_thread_id: str,
    expected_po_ids: Sequence[str],
) -> ApprovalDecisionRequest:
    """Strictly validate a LangGraph Command(resume=...) approval payload."""
    expected_tid = validate_thread_id(expected_thread_id)
    if isinstance(payload, ApprovalDecisionRequest):
        raw_dict = payload.model_dump()
    elif isinstance(payload, dict):
        raw_dict = dict(payload)
    else:
        raise ForgedApprovalPayloadError(
            f"Resume payload must be a dict or ApprovalDecisionRequest, got {type(payload).__name__}"
        )

    try:
        strict = StrictResumePayload.model_validate(raw_dict)
    except ValidationError as exc:
        raise ForgedApprovalPayloadError(f"Invalid or forged resume payload: {exc}") from exc

    if strict.thread_id.strip() != expected_tid:
        raise InvalidThreadError(
            f"Resume thread_id '{strict.thread_id}' does not match active thread '{expected_tid}'."
        )

    reviewer = validate_reviewer(strict.reviewer)

    po_id = strict.po_id.strip()
    if po_id not in expected_po_ids:
        raise ForgedApprovalPayloadError(
            f"PO '{po_id}' is not pending in thread '{expected_tid}'."
        )

    if strict.revised_quantity is not None:
        if isinstance(strict.revised_quantity, bool) or not isinstance(
            strict.revised_quantity, int
        ):
            raise ForgedApprovalPayloadError("revised_quantity must be an integer.")
        if strict.revised_quantity <= 0:
            raise ForgedApprovalPayloadError("revised_quantity must be greater than 0.")

    return ApprovalDecisionRequest(
        po_id=po_id,
        thread_id=expected_tid,
        decision=strict.decision,
        reviewer=reviewer,
        comment=strict.comment.strip(),
        revised_quantity=strict.revised_quantity,
        decision_id=strict.decision_id,
        expected_version=strict.expected_version,
        expected_hash=strict.expected_hash,
    )


def _compute_decision_fingerprint(
    req: ApprovalDecisionRequest,
    actor: AuthenticatedActor,
) -> str:
    payload = {
        "po_id": req.po_id,
        "thread_id": req.thread_id,
        "decision": req.decision,
        "revised_quantity": req.revised_quantity,
        "expected_version": req.expected_version,
        "expected_hash": req.expected_hash,
        "actor_id": actor.actor_id,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ApprovalStore:
    """SQLite-backed PO persistence, state machine, and append-only audit trail."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        policy_path: Optional[str | Path] = None,
    ) -> None:
        resolved = Path(db_path) if db_path is not None else get_settings().audit_db_path
        self.db_path = resolved
        self.policy_path = Path(policy_path) if policy_path is not None else None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), isolation_level=None, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect(immediate=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_threads (
                    thread_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS purchase_orders (
                    po_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    supplier TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    unit_price TEXT NOT NULL,
                    total_amount TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    original_reason TEXT NOT NULL,
                    reorder_point INTEGER NOT NULL,
                    current_stock INTEGER NOT NULL,
                    approval_status TEXT NOT NULL,
                    policy_references_json TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    content_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS po_signoffs (
                    po_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    actor_name TEXT NOT NULL,
                    signed_at TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    PRIMARY KEY (po_id, version, role)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decision_records (
                    decision_id TEXT PRIMARY KEY,
                    request_fingerprint TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    po_id TEXT NOT NULL,
                    result_po_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    po_id TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    previous_status TEXT,
                    new_status TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    comment TEXT NOT NULL,
                    success INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS prevent_audit_update
                BEFORE UPDATE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log is append-only');
                END
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS prevent_audit_delete
                BEFORE DELETE ON audit_log
                BEGIN
                    SELECT RAISE(ABORT, 'audit_log is append-only');
                END
                """
            )

    @staticmethod
    def _row_to_po(row: sqlite3.Row) -> PurchaseOrder:
        return PurchaseOrder.model_validate(
            {
                "po_id": row["po_id"],
                "product_id": row["product_id"],
                "product_name": row["product_name"],
                "supplier": row["supplier"],
                "quantity": row["quantity"],
                "unit_price": row["unit_price"],
                "total_amount": row["total_amount"],
                "created_at": row["created_at"],
                "reason": row["reason"],
                "reorder_point": row["reorder_point"],
                "current_stock": row["current_stock"],
                "approval_status": row["approval_status"],
                "policy_references": json.loads(row["policy_references_json"]),
                "version": row["version"],
                "content_hash": row["content_hash"],
            }
        )

    def _append_audit(
        self,
        conn: sqlite3.Connection,
        *,
        thread_id: str,
        po_id: str,
        product_id: str,
        action: str,
        previous_status: Optional[ApprovalStatus],
        new_status: ApprovalStatus,
        actor: str,
        comment: str,
        success: bool = True,
    ) -> AuditRecord:
        now = datetime.now(timezone.utc)
        event_id = f"evt-{uuid.uuid4().hex[:12]}"
        prev_str = previous_status.value if previous_status is not None else None
        conn.execute(
            """
            INSERT INTO audit_log (
                event_id, timestamp, thread_id, po_id, product_id, action,
                previous_status, new_status, actor, comment, success
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                now.isoformat(),
                thread_id,
                po_id,
                product_id,
                action,
                prev_str,
                new_status.value,
                actor,
                comment,
                1 if success else 0,
            ),
        )
        return AuditRecord(
            event_id=event_id,
            timestamp=now,
            thread_id=thread_id,
            po_id=po_id,
            product_id=product_id,
            action=action,
            previous_status=previous_status,
            new_status=new_status,
            actor=actor,
            comment=comment,
            success=success,
        )

    def _authorize_thread_conn(
        self,
        conn: sqlite3.Connection,
        thread_id: str,
        actor: AuthenticatedActor,
    ) -> str:
        """Verify authenticated actor owns the thread or holds an oversight/review role."""
        validated_actor = validate_authenticated_actor(actor)
        tid = validate_thread_id(thread_id)
        row = conn.execute(
            "SELECT owner_id FROM workflow_threads WHERE thread_id = ?",
            (tid,),
        ).fetchone()
        if row is None:
            raise InvalidThreadError(f"Unknown workflow thread_id '{tid}'.")
        owner_id = str(row["owner_id"])
        if validated_actor.actor_id != owner_id and not (
            validated_actor.roles & OVERSIGHT_ROLES
        ):
            raise UnauthorizedApprovalError(
                f"Actor '{validated_actor.actor_id}' is not authorized to access thread '{tid}'."
            )
        return owner_id

    def authorize_thread(self, thread_id: str, actor: AuthenticatedActor) -> str:
        """Verify that an authenticated actor may access the given workflow thread."""
        with self._connect() as conn:
            return self._authorize_thread_conn(conn, thread_id, actor)

    def record_security_event(
        self,
        *,
        thread_id: str,
        po_id: str,
        product_id: str,
        action: str,
        current_status: ApprovalStatus,
        actor: str,
        comment: str,
    ) -> AuditRecord:
        """Persist a failed/forged approval attempt in a standalone transaction."""
        with self._connect(immediate=True) as conn:
            return self._append_audit(
                conn,
                thread_id=thread_id,
                po_id=po_id,
                product_id=product_id,
                action=action,
                previous_status=current_status,
                new_status=current_status,
                actor=actor,
                comment=comment,
                success=False,
            )

    def assert_new_thread(self, thread_id: str, owner_id: str) -> None:
        """Fail closed if a thread_id already exists or owner_id is blank."""
        tid = validate_thread_id(thread_id)
        if not owner_id or not owner_id.strip():
            raise UnauthorizedApprovalError("A non-empty owner_id is required to start a thread.")
        with self._connect(immediate=True) as conn:
            existing = conn.execute(
                "SELECT owner_id, status FROM workflow_threads WHERE thread_id = ?",
                (tid,),
            ).fetchone()
            if existing is not None:
                raise InvalidThreadError(
                    f"Thread '{tid}' already exists and cannot be reused."
                )
            conn.execute(
                """
                INSERT INTO workflow_threads (thread_id, owner_id, created_at, status)
                VALUES (?, ?, ?, ?)
                """,
                (tid, owner_id.strip(), datetime.now(timezone.utc).isoformat(), "ACTIVE"),
            )

    def register_drafts(
        self,
        thread_id: str,
        orders: Sequence[PurchaseOrder | dict[str, Any]],
        *,
        owner_id: str,
    ) -> list[PurchaseOrder]:
        """Idempotently register drafted POs for an owned thread and move DRAFT -> PENDING_APPROVAL."""
        tid = validate_thread_id(thread_id)
        if not owner_id or not owner_id.strip():
            raise UnauthorizedApprovalError("owner_id is required when registering drafts.")
        clean_owner = owner_id.strip()
        now_iso = datetime.now(timezone.utc).isoformat()
        parsed_orders = [
            o if isinstance(o, PurchaseOrder) else PurchaseOrder.model_validate(o)
            for o in orders
        ]

        stored: list[PurchaseOrder] = []
        with self._connect(immediate=True) as conn:
            thread_row = conn.execute(
                "SELECT owner_id, status FROM workflow_threads WHERE thread_id = ?",
                (tid,),
            ).fetchone()
            if thread_row is None:
                conn.execute(
                    """
                    INSERT INTO workflow_threads (thread_id, owner_id, created_at, status)
                    VALUES (?, ?, ?, ?)
                    """,
                    (tid, clean_owner, now_iso, "PENDING_APPROVAL"),
                )
            else:
                if str(thread_row["owner_id"]) != clean_owner:
                    raise UnauthorizedApprovalError(
                        f"Thread '{tid}' is owned by another user."
                    )
                conn.execute(
                    "UPDATE workflow_threads SET status = ? WHERE thread_id = ?",
                    ("PENDING_APPROVAL", tid),
                )

            for po in parsed_orders:
                existing_row = conn.execute(
                    "SELECT * FROM purchase_orders WHERE po_id = ?",
                    (po.po_id,),
                ).fetchone()

                if existing_row is not None:
                    if existing_row["thread_id"] != tid:
                        raise InvalidThreadError(
                            f"PO '{po.po_id}' already belongs to thread '{existing_row['thread_id']}'."
                        )
                    stored.append(self._row_to_po(existing_row))
                    continue

                active_statuses = tuple(s.value for s in ACTIVE_PO_STATUSES)
                placeholders = ",".join("?" for _ in active_statuses)
                dup_row = conn.execute(
                    f"""
                    SELECT po_id, thread_id FROM purchase_orders
                    WHERE UPPER(product_id) = UPPER(?)
                      AND approval_status IN ({placeholders})
                    """,
                    (po.product_id, *active_statuses),
                ).fetchone()
                if dup_row is not None:
                    raise DuplicatePurchaseOrderError(
                        f"Active PO '{dup_row['po_id']}' already exists for product '{po.product_id}'."
                    )

                pending_po = po.with_validated_update(
                    approval_status=ApprovalStatus.PENDING_APPROVAL
                )
                conn.execute(
                    """
                    INSERT INTO purchase_orders (
                        po_id, thread_id, product_id, product_name, supplier,
                        quantity, unit_price, total_amount, created_at, reason,
                        original_reason, reorder_point, current_stock,
                        approval_status, policy_references_json, version,
                        content_hash, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pending_po.po_id,
                        tid,
                        pending_po.product_id,
                        pending_po.product_name,
                        pending_po.supplier,
                        pending_po.quantity,
                        str(pending_po.unit_price),
                        str(pending_po.total_amount),
                        pending_po.created_at.isoformat(),
                        pending_po.reason,
                        pending_po.reason,
                        pending_po.reorder_point,
                        pending_po.current_stock,
                        pending_po.approval_status.value,
                        json.dumps(pending_po.policy_references),
                        pending_po.version,
                        pending_po.content_hash,
                        now_iso,
                    ),
                )
                self._append_audit(
                    conn,
                    thread_id=tid,
                    po_id=pending_po.po_id,
                    product_id=pending_po.product_id,
                    action="SUBMIT_FOR_APPROVAL",
                    previous_status=po.approval_status,
                    new_status=ApprovalStatus.PENDING_APPROVAL,
                    actor="workflow_gate",
                    comment="PO drafted and paused for mandatory human approval.",
                    success=True,
                )
                stored.append(pending_po)

        return stored

    def get_purchase_order(
        self,
        po_id: str,
        *,
        actor: AuthenticatedActor,
    ) -> tuple[PurchaseOrder, str]:
        """Return (PurchaseOrder, owning_thread_id) for an authorized actor."""
        validated_actor = validate_authenticated_actor(actor)
        if not po_id or not po_id.strip():
            raise PurchaseOrderNotFoundError("po_id cannot be empty")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM purchase_orders WHERE po_id = ?",
                (po_id.strip(),),
            ).fetchone()
            if row is None:
                raise PurchaseOrderNotFoundError(f"Unknown po_id: '{po_id}'")
            tid = str(row["thread_id"])
            self._authorize_thread_conn(conn, tid, validated_actor)
            return self._row_to_po(row), tid

    def list_purchase_orders(
        self,
        *,
        actor: AuthenticatedActor,
        thread_id: Optional[str] = None,
        status: Optional[ApprovalStatus] = None,
    ) -> list[PurchaseOrder]:
        """List purchase orders visible to an authorized actor."""
        validated_actor = validate_authenticated_actor(actor)
        with self._connect() as conn:
            if thread_id is not None:
                self._authorize_thread_conn(conn, thread_id, validated_actor)

            query = (
                "SELECT po.* FROM purchase_orders po "
                "JOIN workflow_threads wt ON po.thread_id = wt.thread_id WHERE 1=1"
            )
            params: list[Any] = []
            if not (validated_actor.roles & OVERSIGHT_ROLES):
                query += " AND wt.owner_id = ?"
                params.append(validated_actor.actor_id)
            if thread_id is not None:
                query += " AND po.thread_id = ?"
                params.append(thread_id.strip())
            if status is not None:
                query += " AND po.approval_status = ?"
                params.append(status.value)
            query += " ORDER BY po.created_at ASC, po.po_id ASC"
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_po(row) for row in rows]

    def list_active_purchase_orders(self) -> list[PurchaseOrder]:
        """Internal system helper returning open POs for duplicate-PO checks."""
        active_statuses = tuple(s.value for s in ACTIVE_PO_STATUSES)
        placeholders = ",".join("?" for _ in active_statuses)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM purchase_orders WHERE approval_status IN ({placeholders}) ORDER BY created_at ASC",
                active_statuses,
            ).fetchall()
        return [self._row_to_po(row) for row in rows]

    def get_signoffs(self, po_id: str, version: int) -> list[dict[str, str]]:
        """Return recorded role sign-offs for a specific PO version."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, actor_id, actor_name, signed_at, comment FROM po_signoffs WHERE po_id = ? AND version = ? ORDER BY signed_at ASC",
                (po_id.strip(), version),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_audit_history(
        self,
        *,
        actor: AuthenticatedActor,
        po_id: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> list[AuditRecord]:
        """Return immutable audit log entries authorized for the actor."""
        validated_actor = validate_authenticated_actor(actor)
        with self._connect() as conn:
            if thread_id is not None:
                self._authorize_thread_conn(conn, thread_id, validated_actor)
            if po_id is not None:
                po_row = conn.execute(
                    "SELECT thread_id FROM purchase_orders WHERE po_id = ?",
                    (po_id.strip(),),
                ).fetchone()
                if po_row is None:
                    raise PurchaseOrderNotFoundError(f"Unknown po_id: '{po_id}'")
                self._authorize_thread_conn(conn, str(po_row["thread_id"]), validated_actor)

            query = (
                "SELECT al.* FROM audit_log al "
                "JOIN workflow_threads wt ON al.thread_id = wt.thread_id WHERE 1=1"
            )
            params: list[Any] = []
            if not (validated_actor.roles & OVERSIGHT_ROLES):
                query += " AND wt.owner_id = ?"
                params.append(validated_actor.actor_id)
            if po_id is not None:
                query += " AND al.po_id = ?"
                params.append(po_id.strip())
            if thread_id is not None:
                query += " AND al.thread_id = ?"
                params.append(thread_id.strip())
            query += " ORDER BY al.seq ASC"
            rows = conn.execute(query, params).fetchall()

        return [
            AuditRecord(
                event_id=row["event_id"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                thread_id=row["thread_id"],
                po_id=row["po_id"],
                product_id=row["product_id"],
                action=row["action"],
                previous_status=(
                    ApprovalStatus(row["previous_status"])
                    if row["previous_status"]
                    else None
                ),
                new_status=ApprovalStatus(row["new_status"]),
                actor=row["actor"],
                comment=row["comment"],
                success=bool(row["success"]),
            )
            for row in rows
        ]

    def _normalize_request(
        self, request: ApprovalDecisionRequest | dict[str, Any]
    ) -> ApprovalDecisionRequest:
        if isinstance(request, ApprovalDecisionRequest):
            return request
        if isinstance(request, dict):
            try:
                strict = StrictResumePayload.model_validate(request)
            except ValidationError as exc:
                raise ForgedApprovalPayloadError(f"Invalid approval payload: {exc}") from exc
            return ApprovalDecisionRequest(
                po_id=strict.po_id.strip(),
                thread_id=strict.thread_id.strip(),
                decision=strict.decision,
                reviewer=validate_reviewer(strict.reviewer),
                comment=strict.comment.strip(),
                revised_quantity=strict.revised_quantity,
                decision_id=strict.decision_id,
                expected_version=strict.expected_version,
                expected_hash=strict.expected_hash,
            )
        raise ForgedApprovalPayloadError("Approval request must be a model or dict.")

    def _validate_single_decision(
        self,
        conn: sqlite3.Connection,
        req: ApprovalDecisionRequest,
        validated_actor: AuthenticatedActor,
        *,
        inventory: Optional[list[Product]],
        csv_path: Optional[str | Path],
    ) -> dict[str, Any]:
        """Validate one decision against DB state, catalog, version, and budget tiers.

        Returns a plan dict or `{"replay": PurchaseOrder}` if `decision_id` was
        already committed identically. Raises and commits security audit events
        on violations.
        """
        tid = validate_thread_id(req.thread_id)
        fingerprint = _compute_decision_fingerprint(req, validated_actor)

        if req.decision_id:
            rec = conn.execute(
                "SELECT request_fingerprint, result_po_json FROM decision_records WHERE decision_id = ?",
                (req.decision_id,),
            ).fetchone()
            if rec is not None:
                if str(rec["request_fingerprint"]) == fingerprint:
                    return {
                        "replay": PurchaseOrder.model_validate_json(rec["result_po_json"])
                    }
                return {
                    "fail_event": (
                        "CONFLICTING_REPLAY",
                        ApprovalStatus.PENDING_APPROVAL,
                        req.po_id,
                        "UNKNOWN",
                        f"Conflicting decision_id '{req.decision_id}' reuse rejected.",
                    ),
                    "exc": ForgedApprovalPayloadError(
                        f"decision_id '{req.decision_id}' was already used with a different payload."
                    ),
                }

        row = conn.execute(
            "SELECT * FROM purchase_orders WHERE po_id = ?",
            (req.po_id,),
        ).fetchone()
        if row is None:
            raise PurchaseOrderNotFoundError(f"Unknown po_id: '{req.po_id}'")

        po = self._row_to_po(row)
        owning_thread = str(row["thread_id"])
        original_reason = str(row["original_reason"])

        if owning_thread != tid:
            return {
                "fail_event": (
                    "INVALID_THREAD",
                    po.approval_status,
                    po.po_id,
                    po.product_id,
                    f"Thread mismatch: expected '{owning_thread}', got '{tid}'.",
                ),
                "exc": InvalidThreadError(
                    f"PO '{po.po_id}' does not belong to thread '{tid}'."
                ),
            }

        self._authorize_thread_conn(conn, tid, validated_actor)

        # Fail closed if authoritative product/catalog data cannot be verified
        try:
            product = get_product(po.product_id, inventory=inventory, csv_path=csv_path)
        except (ProductNotFoundError, FileNotFoundError, InventoryValidationError) as exc:
            return {
                "fail_event": (
                    "MISSING_PRODUCT_DATA",
                    po.approval_status,
                    po.po_id,
                    po.product_id,
                    f"Fail-closed: authoritative product verification failed ({exc}).",
                ),
                "exc": ApprovalError(
                    f"Cannot verify authoritative product '{po.product_id}': {exc}"
                ),
            }

        # Stale version / content hash check
        if req.expected_version is not None and req.expected_version != po.version:
            return {
                "fail_event": (
                    "STALE_VERSION",
                    po.approval_status,
                    po.po_id,
                    po.product_id,
                    f"Stale version: expected {req.expected_version}, current {po.version}.",
                ),
                "exc": StalePurchaseOrderError(
                    f"PO '{po.po_id}' version mismatch: expected {req.expected_version}, current {po.version}."
                ),
            }
        if req.expected_hash is not None and req.expected_hash != po.content_hash:
            return {
                "fail_event": (
                    "STALE_HASH",
                    po.approval_status,
                    po.po_id,
                    po.product_id,
                    "Stale content hash does not match current PO.",
                ),
                "exc": StalePurchaseOrderError(
                    f"PO '{po.po_id}' content hash mismatch; refresh and review current terms."
                ),
            }

        # Stale catalog price or supplier detection (only relevant for open/pending review)
        if po.approval_status in {
            ApprovalStatus.DRAFT,
            ApprovalStatus.PENDING_APPROVAL,
            ApprovalStatus.REVISION_REQUESTED,
        } and (po.unit_price != product.unit_cost or po.supplier != product.supplier):
            return {
                "stale_refresh": {
                    "po": po,
                    "product": product,
                    "thread_id": tid,
                    "original_reason": original_reason,
                },
                "exc": StalePurchaseOrderError(
                    f"Catalog price/supplier changed for '{po.product_id}' "
                    f"(PO price={po.unit_price} vs catalog={product.unit_cost}). "
                    "PO refreshed to new version for fresh human review."
                ),
            }

        if req.decision == "APPROVE":
            if po.approval_status == ApprovalStatus.APPROVED:
                return {
                    "fail_event": (
                        "INVALID_TRANSITION",
                        po.approval_status,
                        po.po_id,
                        po.product_id,
                        "Duplicate approval attempted on already APPROVED PO.",
                    ),
                    "exc": DuplicateApprovalError(
                        f"PO '{po.po_id}' is already APPROVED; duplicate approval is forbidden."
                    ),
                }
            if po.approval_status not in APPROVABLE_STATUSES:
                return {
                    "fail_event": (
                        "INVALID_TRANSITION",
                        po.approval_status,
                        po.po_id,
                        po.product_id,
                        f"Illegal APPROVE transition from status '{po.approval_status.value}'.",
                    ),
                    "exc": InvalidApprovalTransitionError(
                        f"Cannot APPROVE PO '{po.po_id}' from status '{po.approval_status.value}'."
                    ),
                }

            expected_total = quantize_currency(po.unit_price * Decimal(po.quantity))
            if po.total_amount != expected_total:
                raise ApprovalError(f"PO '{po.po_id}' total_amount mismatch before approval.")
            if (
                po.quantity < product.minimum_order_quantity
                or po.quantity > product.maximum_order_quantity
            ):
                raise InventoryValidationError(
                    f"PO '{po.po_id}' quantity {po.quantity} violates supplier bounds."
                )

            tier_req = get_budget_tier_requirement(
                po.total_amount, policy_path=self.policy_path
            )
            existing_signoffs = conn.execute(
                "SELECT role, actor_id FROM po_signoffs WHERE po_id = ? AND version = ?",
                (po.po_id, po.version),
            ).fetchall()
            signed_roles = {ApprovalRole(r["role"]) for r in existing_signoffs}
            signed_actors = {str(r["actor_id"]) for r in existing_signoffs}

            if validated_actor.actor_id in signed_actors:
                return {
                    "fail_event": (
                        "DUPLICATE_SIGNOFF",
                        po.approval_status,
                        po.po_id,
                        po.product_id,
                        f"Actor '{validated_actor.actor_id}' already signed off on PO version {po.version}.",
                    ),
                    "exc": DuplicateApprovalError(
                        f"Actor '{validated_actor.actor_id}' cannot satisfy multiple required sign-offs for Tier {tier_req.tier}."
                    ),
                }

            matched_role: Optional[ApprovalRole] = None
            for role_group in tier_req.required_role_groups:
                if role_group & signed_roles:
                    continue
                eligible = sorted(
                    (role_group & validated_actor.roles),
                    key=lambda r: r.value,
                )
                if eligible:
                    matched_role = eligible[0]
                    break

            if matched_role is None:
                return {
                    "fail_event": (
                        "UNAUTHORIZED_ROLE",
                        po.approval_status,
                        po.po_id,
                        po.product_id,
                        f"Actor roles {sorted(r.value for r in validated_actor.roles)} insufficient for {tier_req.description}",
                    ),
                    "exc": UnauthorizedApprovalError(
                        f"Actor '{validated_actor.actor_id}' lacks required role for {tier_req.description}"
                    ),
                }

            all_roles_satisfied = len(signed_roles | {matched_role}) >= len(
                tier_req.required_role_groups
            )
            return {
                "action": "APPROVE",
                "req": req,
                "po": po,
                "thread_id": tid,
                "original_reason": original_reason,
                "matched_role": matched_role,
                "finalizes_approval": all_roles_satisfied,
                "tier_req": tier_req,
                "fingerprint": fingerprint,
            }

        # REJECT or REVISE requires a review-capable role
        if not (validated_actor.roles & REVIEW_CAPABLE_ROLES):
            return {
                "fail_event": (
                    "UNAUTHORIZED_ROLE",
                    po.approval_status,
                    po.po_id,
                    po.product_id,
                    f"Actor '{validated_actor.actor_id}' lacks review role for {req.decision}.",
                ),
                "exc": UnauthorizedApprovalError(
                    f"Actor '{validated_actor.actor_id}' is not authorized to {req.decision} POs."
                ),
            }

        if req.decision == "REJECT":
            if po.approval_status not in REJECTABLE_STATUSES:
                return {
                    "fail_event": (
                        "INVALID_TRANSITION",
                        po.approval_status,
                        po.po_id,
                        po.product_id,
                        f"Illegal REJECT transition from status '{po.approval_status.value}'.",
                    ),
                    "exc": InvalidApprovalTransitionError(
                        f"Cannot REJECT PO '{po.po_id}' from status '{po.approval_status.value}'."
                    ),
                }
            return {
                "action": "REJECT",
                "req": req,
                "po": po,
                "thread_id": tid,
                "original_reason": original_reason,
                "fingerprint": fingerprint,
            }

        # req.decision == "REVISE"
        if po.approval_status not in REVISABLE_BY_HUMAN_STATUSES:
            return {
                "fail_event": (
                    "INVALID_TRANSITION",
                    po.approval_status,
                    po.po_id,
                    po.product_id,
                    f"Illegal REVISE transition from status '{po.approval_status.value}'.",
                ),
                "exc": InvalidApprovalTransitionError(
                    f"Cannot REVISE PO '{po.po_id}' from status '{po.approval_status.value}'."
                ),
            }

        new_qty = po.quantity if req.revised_quantity is None else req.revised_quantity
        if isinstance(new_qty, bool) or not isinstance(new_qty, int) or new_qty <= 0:
            raise InventoryValidationError(
                f"Revised quantity must be a positive integer, got {new_qty!r}"
            )
        if (
            new_qty < product.minimum_order_quantity
            or new_qty > product.maximum_order_quantity
        ):
            return {
                "fail_event": (
                    "INVALID_REVISION_BOUNDS",
                    po.approval_status,
                    po.po_id,
                    po.product_id,
                    (
                        f"Revised quantity {new_qty} outside bounds "
                        f"[{product.minimum_order_quantity}, {product.maximum_order_quantity}]."
                    ),
                ),
                "exc": InventoryValidationError(
                    f"Revised quantity {new_qty} outside supplier bounds "
                    f"[{product.minimum_order_quantity}, {product.maximum_order_quantity}]"
                ),
            }

        return {
            "action": "REVISE",
            "req": req,
            "po": po,
            "product": product,
            "new_qty": new_qty,
            "thread_id": tid,
            "original_reason": original_reason,
            "fingerprint": fingerprint,
        }

    def _commit_failure_side_effects(
        self,
        plan: dict[str, Any],
        actor_label: str,
    ) -> None:
        """Persist failure audit events or stale catalog refreshes in an isolated tx."""
        if "fail_event" in plan:
            action, status, po_id, pid, comment = plan["fail_event"]
            # Use thread_id from PO if available, else 'security'
            with self._connect(immediate=True) as conn:
                row = conn.execute(
                    "SELECT thread_id FROM purchase_orders WHERE po_id = ?", (po_id,)
                ).fetchone()
                tid = str(row["thread_id"]) if row is not None else "security"
                self._append_audit(
                    conn,
                    thread_id=tid,
                    po_id=po_id,
                    product_id=pid,
                    action=action,
                    previous_status=status,
                    new_status=status,
                    actor=actor_label,
                    comment=comment,
                    success=False,
                )
        elif "stale_refresh" in plan:
            info = plan["stale_refresh"]
            po: PurchaseOrder = info["po"]
            product: Product = info["product"]
            tid: str = info["thread_id"]
            now_iso = datetime.now(timezone.utc).isoformat()
            refreshed = po.with_validated_update(
                unit_price=product.unit_cost,
                supplier=product.supplier,
                approval_status=ApprovalStatus.PENDING_APPROVAL,
                version=po.version + 1,
                reason=f"{info['original_reason']} | [Catalog refresh v{po.version + 1}: price={product.unit_cost}, supplier={product.supplier}]",
            )
            with self._connect(immediate=True) as conn:
                cursor = conn.execute(
                    """
                    UPDATE purchase_orders
                    SET unit_price = ?, total_amount = ?, supplier = ?,
                        reason = ?, approval_status = ?, version = ?,
                        content_hash = ?, updated_at = ?
                    WHERE po_id = ? AND approval_status = ? AND version = ?
                    """,
                    (
                        str(refreshed.unit_price),
                        str(refreshed.total_amount),
                        refreshed.supplier,
                        refreshed.reason,
                        ApprovalStatus.PENDING_APPROVAL.value,
                        refreshed.version,
                        refreshed.content_hash,
                        now_iso,
                        po.po_id,
                        po.approval_status.value,
                        po.version,
                    ),
                )
                if cursor.rowcount == 1:
                    self._append_audit(
                        conn,
                        thread_id=tid,
                        po_id=po.po_id,
                        product_id=po.product_id,
                        action="STALE_CATALOG_PRICE",
                        previous_status=po.approval_status,
                        new_status=ApprovalStatus.PENDING_APPROVAL,
                        actor=actor_label,
                        comment=(
                            f"Refreshed PO to version {refreshed.version} after catalog change "
                            f"(unit_price {po.unit_price} -> {product.unit_cost})."
                        ),
                        success=False,
                    )

    def _apply_validated_plan(
        self,
        conn: sqlite3.Connection,
        plan: dict[str, Any],
        validated_actor: AuthenticatedActor,
    ) -> PurchaseOrder:
        if "replay" in plan:
            return plan["replay"]

        req: ApprovalDecisionRequest = plan["req"]
        po: PurchaseOrder = plan["po"]
        tid: str = plan["thread_id"]
        now_iso = datetime.now(timezone.utc).isoformat()
        action = plan["action"]

        if action == "APPROVE":
            matched_role: ApprovalRole = plan["matched_role"]
            finalizes: bool = plan["finalizes_approval"]
            tier_req: BudgetTierRequirement = plan["tier_req"]

            conn.execute(
                """
                INSERT INTO po_signoffs (po_id, version, role, actor_id, actor_name, signed_at, comment)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    po.po_id,
                    po.version,
                    matched_role.value,
                    validated_actor.actor_id,
                    validated_actor.display_name,
                    now_iso,
                    req.comment or f"Signed off as {matched_role.value}",
                ),
            )

            if finalizes:
                updated = po.with_validated_update(approval_status=ApprovalStatus.APPROVED)
                cursor = conn.execute(
                    """
                    UPDATE purchase_orders
                    SET approval_status = ?, updated_at = ?
                    WHERE po_id = ? AND approval_status = ? AND version = ?
                    """,
                    (
                        ApprovalStatus.APPROVED.value,
                        now_iso,
                        po.po_id,
                        po.approval_status.value,
                        po.version,
                    ),
                )
                if cursor.rowcount != 1:
                    raise ConcurrentModificationError(
                        f"Concurrent modification detected while approving PO '{po.po_id}'."
                    )
                conn.execute(
                    "UPDATE workflow_threads SET status = ? WHERE thread_id = ?",
                    ("APPROVED", tid),
                )
                self._append_audit(
                    conn,
                    thread_id=tid,
                    po_id=updated.po_id,
                    product_id=updated.product_id,
                    action="APPROVE",
                    previous_status=po.approval_status,
                    new_status=ApprovalStatus.APPROVED,
                    actor=f"{validated_actor.actor_id} ({matched_role.value})",
                    comment=req.comment or f"Tier {tier_req.tier} approval completed.",
                    success=True,
                )
            else:
                updated = po
                self._append_audit(
                    conn,
                    thread_id=tid,
                    po_id=po.po_id,
                    product_id=po.product_id,
                    action="PARTIAL_SIGNOFF",
                    previous_status=po.approval_status,
                    new_status=ApprovalStatus.PENDING_APPROVAL,
                    actor=f"{validated_actor.actor_id} ({matched_role.value})",
                    comment=req.comment
                    or f"Recorded Tier {tier_req.tier} sign-off ({matched_role.value}); awaiting second distinct approver.",
                    success=True,
                )

        elif action == "REJECT":
            updated = po.with_validated_update(approval_status=ApprovalStatus.REJECTED)
            cursor = conn.execute(
                """
                UPDATE purchase_orders
                SET approval_status = ?, updated_at = ?
                WHERE po_id = ? AND approval_status = ? AND version = ?
                """,
                (
                    ApprovalStatus.REJECTED.value,
                    now_iso,
                    po.po_id,
                    po.approval_status.value,
                    po.version,
                ),
            )
            if cursor.rowcount != 1:
                raise ConcurrentModificationError(
                    f"Concurrent modification detected while rejecting PO '{po.po_id}'."
                )
            conn.execute(
                "UPDATE workflow_threads SET status = ? WHERE thread_id = ?",
                ("REJECTED", tid),
            )
            self._append_audit(
                conn,
                thread_id=tid,
                po_id=updated.po_id,
                product_id=updated.product_id,
                action="REJECT",
                previous_status=po.approval_status,
                new_status=ApprovalStatus.REJECTED,
                actor=validated_actor.actor_id,
                comment=req.comment or "Rejected by human reviewer.",
                success=True,
            )

        else:  # REVISE
            new_qty: int = plan["new_qty"]
            new_version = po.version + 1
            orig_reason: str = plan["original_reason"]
            rev_note = req.comment or f"Quantity adjusted from {po.quantity} to {new_qty}"
            prior_notes = (
                po.reason[len(orig_reason) :] if po.reason.startswith(orig_reason) else ""
            )
            combined_reason = (
                f"{orig_reason}{prior_notes} | [Rev v{new_version} by {validated_actor.display_name}: {rev_note}]"
            )
            updated = po.with_validated_update(
                quantity=new_qty,
                reason=combined_reason,
                approval_status=ApprovalStatus.PENDING_APPROVAL,
                version=new_version,
            )
            cursor = conn.execute(
                """
                UPDATE purchase_orders
                SET quantity = ?, total_amount = ?, reason = ?,
                    approval_status = ?, version = ?, content_hash = ?, updated_at = ?
                WHERE po_id = ? AND approval_status = ? AND version = ?
                """,
                (
                    updated.quantity,
                    str(updated.total_amount),
                    updated.reason,
                    ApprovalStatus.PENDING_APPROVAL.value,
                    updated.version,
                    updated.content_hash,
                    now_iso,
                    po.po_id,
                    po.approval_status.value,
                    po.version,
                ),
            )
            if cursor.rowcount != 1:
                raise ConcurrentModificationError(
                    f"Concurrent modification detected while revising PO '{po.po_id}'."
                )
            conn.execute(
                "UPDATE workflow_threads SET status = ? WHERE thread_id = ?",
                ("PENDING_APPROVAL", tid),
            )
            self._append_audit(
                conn,
                thread_id=tid,
                po_id=updated.po_id,
                product_id=updated.product_id,
                action="REVISE",
                previous_status=po.approval_status,
                new_status=ApprovalStatus.REVISION_REQUESTED,
                actor=validated_actor.actor_id,
                comment=rev_note,
                success=True,
            )
            self._append_audit(
                conn,
                thread_id=tid,
                po_id=updated.po_id,
                product_id=updated.product_id,
                action="RESUBMIT",
                previous_status=ApprovalStatus.REVISION_REQUESTED,
                new_status=ApprovalStatus.PENDING_APPROVAL,
                actor=validated_actor.actor_id,
                comment=f"PO updated to version {updated.version} and returned to PENDING_APPROVAL.",
                success=True,
            )

        if req.decision_id:
            conn.execute(
                """
                INSERT INTO decision_records (
                    decision_id, request_fingerprint, thread_id, po_id, result_po_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    req.decision_id,
                    plan["fingerprint"],
                    tid,
                    updated.po_id,
                    updated.model_dump_json(),
                    now_iso,
                ),
            )
        return updated

    def process_decision(
        self,
        request: ApprovalDecisionRequest | dict[str, Any],
        *,
        actor: AuthenticatedActor,
        inventory: Optional[list[Product]] = None,
        csv_path: Optional[str | Path] = None,
    ) -> PurchaseOrder:
        """Atomically validate and apply one human approval decision."""
        results = self.process_batch_decisions(
            [request],
            actor=actor,
            inventory=inventory,
            csv_path=csv_path,
        )
        return results[0]

    def prevalidate_batch_decisions(
        self,
        requests: Sequence[ApprovalDecisionRequest | dict[str, Any]],
        *,
        actor: AuthenticatedActor,
        inventory: Optional[list[Product]] = None,
        csv_path: Optional[str | Path] = None,
    ) -> list[ApprovalDecisionRequest]:
        """Validate an entire decision batch without mutating normal workflow state.

        If a security/stale/domain failure occurs, persists the security audit or
        stale-price refresh in an isolated transaction and raises before LangGraph
        advances past its interrupt checkpoint.
        """
        validated_actor = validate_authenticated_actor(actor)
        if not requests:
            raise ForgedApprovalPayloadError("Decision batch cannot be empty.")

        normalized = [self._normalize_request(item) for item in requests]
        seen_po_ids: set[str] = set()
        for req in normalized:
            if req.po_id in seen_po_ids:
                raise ForgedApprovalPayloadError(
                    f"Duplicate decision for PO '{req.po_id}' in the same batch is forbidden."
                )
            seen_po_ids.add(req.po_id)

        decisions_set = {req.decision for req in normalized}
        if "REVISE" in decisions_set and "APPROVE" in decisions_set:
            raise ForgedApprovalPayloadError(
                "REVISE and APPROVE cannot be combined in the same resume payload."
            )

        failed_plan: Optional[dict[str, Any]] = None
        try:
            with self._connect() as conn:
                for req in normalized:
                    plan = self._validate_single_decision(
                        conn,
                        req,
                        validated_actor,
                        inventory=inventory,
                        csv_path=csv_path,
                    )
                    if "exc" in plan:
                        failed_plan = plan
                        raise plan["exc"]
        except Exception:
            if failed_plan is not None:
                self._commit_failure_side_effects(
                    failed_plan, validated_actor.actor_id
                )
            raise
        return normalized

    def process_batch_decisions(
        self,
        requests: Sequence[ApprovalDecisionRequest | dict[str, Any]],
        *,
        actor: AuthenticatedActor,
        inventory: Optional[list[Product]] = None,
        csv_path: Optional[str | Path] = None,
    ) -> list[PurchaseOrder]:
        """Validate all decisions upfront, then apply the entire batch atomically."""
        validated_actor = validate_authenticated_actor(actor)
        if not requests:
            raise ForgedApprovalPayloadError("Decision batch cannot be empty.")

        normalized = [self._normalize_request(item) for item in requests]

        seen_po_ids: set[str] = set()
        for req in normalized:
            if req.po_id in seen_po_ids:
                raise ForgedApprovalPayloadError(
                    f"Duplicate decision for PO '{req.po_id}' in the same batch is forbidden."
                )
            seen_po_ids.add(req.po_id)

        decisions_set = {req.decision for req in normalized}
        if "REVISE" in decisions_set and "APPROVE" in decisions_set:
            raise ForgedApprovalPayloadError(
                "REVISE and APPROVE cannot be combined in the same resume payload."
            )

        plans: list[dict[str, Any]] = []
        failed_plan: Optional[dict[str, Any]] = None
        try:
            with self._connect(immediate=True) as conn:
                for req in normalized:
                    plan = self._validate_single_decision(
                        conn,
                        req,
                        validated_actor,
                        inventory=inventory,
                        csv_path=csv_path,
                    )
                    if "exc" in plan:
                        failed_plan = plan
                        raise plan["exc"]
                    plans.append(plan)

                results: list[PurchaseOrder] = []
                for plan in plans:
                    results.append(
                        self._apply_validated_plan(conn, plan, validated_actor)
                    )
                return results
        except Exception:
            if failed_plan is not None:
                self._commit_failure_side_effects(
                    failed_plan, validated_actor.actor_id
                )
            raise

    def transition_approved_order(
        self,
        po_id: str,
        thread_id: str,
        target_status: Literal[ApprovalStatus.FULFILLED, ApprovalStatus.CANCELLED],
        *,
        actor: AuthenticatedActor,
        comment: str = "",
    ) -> PurchaseOrder:
        """Transition an APPROVED PO atomically to FULFILLED or CANCELLED."""
        validated_actor = validate_authenticated_actor(actor)
        if not (validated_actor.roles & (REVIEW_CAPABLE_ROLES | {ApprovalRole.ADMIN})):
            raise UnauthorizedApprovalError(
                f"Actor '{validated_actor.actor_id}' lacks authorization for closure transition."
            )
        tid = validate_thread_id(thread_id)
        if target_status not in (ApprovalStatus.FULFILLED, ApprovalStatus.CANCELLED):
            raise InvalidApprovalTransitionError(
                f"Closure target must be FULFILLED or CANCELLED, got {target_status}."
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect(immediate=True) as conn:
            self._authorize_thread_conn(conn, tid, validated_actor)
            row = conn.execute(
                "SELECT * FROM purchase_orders WHERE po_id = ?",
                (po_id.strip(),),
            ).fetchone()
            if row is None:
                raise PurchaseOrderNotFoundError(f"Unknown po_id: '{po_id}'")
            po = self._row_to_po(row)
            if str(row["thread_id"]) != tid:
                raise InvalidThreadError(
                    f"PO '{po.po_id}' does not belong to thread '{tid}'."
                )
            if po.approval_status != ApprovalStatus.APPROVED:
                raise InvalidApprovalTransitionError(
                    f"Only APPROVED POs can transition to {target_status.value}; current={po.approval_status.value}."
                )

            updated = po.with_validated_update(approval_status=target_status)
            cursor = conn.execute(
                """
                UPDATE purchase_orders
                SET approval_status = ?, updated_at = ?
                WHERE po_id = ? AND approval_status = ? AND version = ?
                """,
                (
                    target_status.value,
                    now_iso,
                    po.po_id,
                    ApprovalStatus.APPROVED.value,
                    po.version,
                ),
            )
            if cursor.rowcount != 1:
                raise ConcurrentModificationError(
                    f"Concurrent modification detected on PO '{po.po_id}'."
                )
            action = "FULFILL" if target_status == ApprovalStatus.FULFILLED else "CANCEL"
            self._append_audit(
                conn,
                thread_id=tid,
                po_id=updated.po_id,
                product_id=updated.product_id,
                action=action,
                previous_status=ApprovalStatus.APPROVED,
                new_status=target_status,
                actor=validated_actor.actor_id,
                comment=comment.strip() or f"PO marked {target_status.value}.",
                success=True,
            )
            return updated
