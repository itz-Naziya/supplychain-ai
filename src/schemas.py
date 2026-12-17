"""Shared Pydantic schemas, enums, and domain exceptions for SupplyChain AI.

This module serves as the single source of truth for data contracts across
inventory, procurement, RAG policy retrieval, human approval, and evaluation.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CURRENCY_QUANT = Decimal("0.01")


def quantize_currency(value: Decimal) -> Decimal:
    """Round a finite monetary Decimal to 2 decimal places using half-up."""
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"Monetary value must be finite, got {value!r}")
    try:
        return value.quantize(CURRENCY_QUANT, rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ValueError(
            f"Monetary value exceeds supported decimal precision: {value!r}"
        ) from exc


def _parse_finite_decimal(value: object, field_name: str) -> Decimal:
    """Parse an arbitrary input into a quantized finite Decimal or raise ValueError."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a valid finite number, got {value!r}")
    if isinstance(value, float) and str(value).lower() in {"nan", "inf", "-inf"}:
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid {field_name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return quantize_currency(dec)


def _reject_bool_int(value: object, field_name: str) -> object:
    """Reject booleans before Pydantic int coercion."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be boolean")
    return value


def compute_po_content_hash(
    *,
    po_id: str,
    product_id: str,
    supplier: str,
    quantity: int,
    unit_price: Decimal,
    total_amount: Decimal,
    policy_references: list[str],
    version: int,
) -> str:
    """Compute a deterministic SHA-256 hash over approval-relevant PO fields."""
    payload = {
        "po_id": po_id,
        "product_id": product_id,
        "supplier": supplier,
        "quantity": quantity,
        "unit_price": str(quantize_currency(unit_price)),
        "total_amount": str(quantize_currency(total_amount)),
        "policy_references": list(policy_references),
        "version": version,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class InventoryValidationError(ValueError):
    """Raised when inventory CSV data or product attributes fail validation."""


class ProductNotFoundError(KeyError):
    """Raised when a requested product ID does not exist in inventory."""


class DuplicatePurchaseOrderError(ValueError):
    """Raised when an active PO already exists for the same product shortage."""


class StockStatus(str, Enum):
    """Inventory health classification relative to reorder point."""

    HEALTHY = "HEALTHY"
    AT_REORDER_POINT = "AT_REORDER_POINT"
    LOW_STOCK = "LOW_STOCK"
    OUT_OF_STOCK = "OUT_OF_STOCK"


class ApprovalStatus(str, Enum):
    """Human-in-the-loop purchase order lifecycle states."""

    DRAFT = "DRAFT"
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    REVISION_REQUESTED = "REVISION_REQUESTED"
    FULFILLED = "FULFILLED"
    CANCELLED = "CANCELLED"


class ApprovalRole(str, Enum):
    """Authorized functional roles aligned with procurement policy §5.2."""

    REQUESTER = "REQUESTER"
    OPERATIONS_MANAGER = "OPERATIONS_MANAGER"
    INVENTORY_MANAGER = "INVENTORY_MANAGER"
    PROCUREMENT_LEAD = "PROCUREMENT_LEAD"
    FINANCE_DIRECTOR = "FINANCE_DIRECTOR"
    ADMIN = "ADMIN"


class AuthenticatedActor(BaseModel):
    """Trusted application-layer identity context (never parsed from LLM/user text).

    NOTE: This project is a local prototype without an external IdP/SSO server.
    Callers must construct AuthenticatedActor at a trusted host/UI boundary;
    `authenticated=True` must never be inferred from payload strings.
    """

    model_config = ConfigDict(frozen=True)

    actor_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    roles: frozenset[ApprovalRole] = Field(default_factory=frozenset)
    authenticated: bool = False
    auth_method: str = "unauthenticated"

    @field_validator("actor_id", "display_name", "auth_method", mode="before")
    @classmethod
    def _strip_actor_fields(cls, value: object) -> str:
        if value is None:
            raise ValueError("Actor field cannot be None")
        text = str(value).strip()
        if not text:
            raise ValueError("Actor field cannot be empty")
        return text


def local_prototype_actor(
    actor_id: str,
    display_name: str,
    roles: set[ApprovalRole] | frozenset[ApprovalRole] | list[ApprovalRole],
) -> AuthenticatedActor:
    """Explicit local-prototype trust-boundary helper for tests and local CLI/UI."""
    return AuthenticatedActor(
        actor_id=actor_id,
        display_name=display_name,
        roles=frozenset(roles),
        authenticated=True,
        auth_method="local_prototype_boundary",
    )


class Product(BaseModel):
    """Immutable, validated SKU record loaded from the inventory dataset."""

    model_config = ConfigDict(frozen=True)

    product_id: str = Field(..., min_length=1)
    product_name: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    stock: int = Field(..., ge=0)
    daily_demand: float = Field(..., gt=0, allow_inf_nan=False)
    lead_time_days: int = Field(..., gt=0)
    supplier: str = Field(..., min_length=1)
    unit_cost: Decimal = Field(..., gt=Decimal("0"))
    minimum_order_quantity: int = Field(..., ge=1)
    maximum_order_quantity: int = Field(..., ge=1)

    @field_validator("product_id", "product_name", "category", "supplier", mode="before")
    @classmethod
    def _strip_non_empty(cls, value: object) -> str:
        if value is None:
            raise ValueError("Field cannot be None")
        text = str(value).strip()
        if not text:
            raise ValueError("Field cannot be empty or whitespace")
        return text

    @field_validator(
        "stock",
        "lead_time_days",
        "minimum_order_quantity",
        "maximum_order_quantity",
        mode="before",
    )
    @classmethod
    def _reject_bool_ints(cls, value: object, info: object) -> object:
        field_name = getattr(info, "field_name", "integer field")
        return _reject_bool_int(value, field_name)

    @field_validator("daily_demand", mode="before")
    @classmethod
    def _validate_demand(cls, value: object) -> float:
        if value is None or isinstance(value, bool):
            raise ValueError("daily_demand must be a positive finite number")
        try:
            dec = Decimal(str(value).strip())
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Invalid daily_demand: {value!r}") from exc
        if not dec.is_finite() or dec <= Decimal("0"):
            raise ValueError("daily_demand must be finite and greater than 0")
        return float(dec)

    @field_validator("unit_cost", mode="before")
    @classmethod
    def _parse_unit_cost(cls, value: object) -> Decimal:
        return _parse_finite_decimal(value, "unit_cost")

    @model_validator(mode="after")
    def _validate_order_bounds(self) -> "Product":
        if self.maximum_order_quantity < self.minimum_order_quantity:
            raise ValueError(
                "maximum_order_quantity must be >= minimum_order_quantity"
            )
        return self


class StockCheckResult(BaseModel):
    """Deterministic stock evaluation for a single product."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    product_name: str
    category: str
    supplier: str
    current_stock: int = Field(..., ge=0)
    daily_demand: float = Field(..., gt=0, allow_inf_nan=False)
    lead_time_days: int = Field(..., gt=0)
    safety_stock: int = Field(..., ge=0)
    reorder_point: int = Field(..., ge=0)
    target_stock: int = Field(..., ge=0)
    status: StockStatus
    needs_reorder: bool
    days_of_supply: float = Field(..., ge=0, allow_inf_nan=False)


class ProcurementRecommendation(BaseModel):
    """Deterministic reorder recommendation with effective target and MOQ/max details."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    product_name: str
    supplier: str
    current_stock: int = Field(..., ge=0)
    safety_stock: int = Field(..., ge=0)
    reorder_point: int = Field(..., ge=0)
    target_stock: int = Field(..., ge=0)
    effective_target_stock: int = Field(..., ge=0)
    raw_suggested_quantity: int = Field(..., ge=0)
    recommended_quantity: int = Field(..., ge=0)
    minimum_order_quantity: int = Field(..., ge=1)
    maximum_order_quantity: int = Field(..., ge=1)
    unit_cost: Decimal = Field(..., gt=Decimal("0"))
    estimated_total_cost: Decimal = Field(..., ge=Decimal("0"))
    status: StockStatus
    reason: str
    constraints_applied: list[str] = Field(default_factory=list)


class InventorySummary(BaseModel):
    """Portfolio-level summary metrics across all inventory SKUs."""

    model_config = ConfigDict(frozen=True)

    total_skus: int = Field(..., ge=0)
    total_units_in_stock: int = Field(..., ge=0)
    total_inventory_value: Decimal = Field(..., ge=Decimal("0"))
    healthy_count: int = Field(..., ge=0)
    at_reorder_point_count: int = Field(..., ge=0)
    low_stock_count: int = Field(..., ge=0)
    out_of_stock_count: int = Field(..., ge=0)
    needs_reorder_count: int = Field(..., ge=0)
    categories: list[str] = Field(default_factory=list)
    suppliers: list[str] = Field(default_factory=list)


class PurchaseOrder(BaseModel):
    """Immutable, versioned purchase order draft/record subject to human approval."""

    model_config = ConfigDict(frozen=True)

    po_id: str = Field(..., min_length=1)
    product_id: str = Field(..., min_length=1)
    product_name: str = Field(..., min_length=1)
    supplier: str = Field(..., min_length=1)
    quantity: int = Field(..., gt=0)
    unit_price: Decimal = Field(..., gt=Decimal("0"))
    total_amount: Decimal = Field(..., gt=Decimal("0"))
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    reason: str = Field(..., min_length=1)
    reorder_point: int = Field(..., ge=0)
    current_stock: int = Field(..., ge=0)
    approval_status: ApprovalStatus = ApprovalStatus.DRAFT
    policy_references: list[str] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)
    content_hash: str = ""

    @field_validator("po_id", "product_id", "product_name", "supplier", "reason", mode="before")
    @classmethod
    def _strip_non_empty(cls, value: object) -> str:
        if value is None:
            raise ValueError("Field cannot be None")
        text = str(value).strip()
        if not text:
            raise ValueError("Field cannot be empty or whitespace")
        return text

    @field_validator("quantity", "reorder_point", "current_stock", "version", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: object, info: object) -> object:
        field_name = getattr(info, "field_name", "integer field")
        return _reject_bool_int(value, field_name)

    @field_validator("unit_price", "total_amount", mode="before")
    @classmethod
    def _quantize_money(cls, value: object, info: object) -> Decimal:
        field_name = getattr(info, "field_name", "money")
        return _parse_finite_decimal(value, field_name)

    @model_validator(mode="after")
    def _verify_total_and_hash(self) -> "PurchaseOrder":
        expected_total = quantize_currency(self.unit_price * Decimal(self.quantity))
        if self.total_amount != expected_total:
            raise ValueError(
                f"total_amount ({self.total_amount}) must equal unit_price * quantity ({expected_total})"
            )
        expected_hash = compute_po_content_hash(
            po_id=self.po_id,
            product_id=self.product_id,
            supplier=self.supplier,
            quantity=self.quantity,
            unit_price=self.unit_price,
            total_amount=self.total_amount,
            policy_references=self.policy_references,
            version=self.version,
        )
        if not self.content_hash:
            object.__setattr__(self, "content_hash", expected_hash)
        elif self.content_hash != expected_hash:
            raise ValueError("content_hash does not match PO fields.")
        return self

    def with_validated_update(self, **updates: object) -> "PurchaseOrder":
        """Return a new fully validated PurchaseOrder with updated fields."""
        payload = self.model_dump()
        payload.update(updates)
        if "quantity" in updates or "unit_price" in updates:
            if "total_amount" not in updates:
                qty = payload["quantity"]
                price = _parse_finite_decimal(payload["unit_price"], "unit_price")
                if not isinstance(qty, bool) and isinstance(qty, int) and qty > 0:
                    payload["total_amount"] = quantize_currency(price * Decimal(qty))
        if "content_hash" not in updates:
            payload["content_hash"] = ""
        return PurchaseOrder.model_validate(payload)


# --- Shared Contracts for RAG, Approval, and Evaluation ---


class PolicyChunk(BaseModel):
    """A section-tagged policy text chunk stored in ChromaDB."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    section: str
    content: str
    source: str
    score: Optional[float] = None


class PolicyRetrievalResult(BaseModel):
    """Structured output of semantic policy retrieval."""

    model_config = ConfigDict(frozen=True)

    query: str
    chunks: list[PolicyChunk] = Field(default_factory=list)
    sufficient_evidence: bool = False


class PolicyAnswer(BaseModel):
    """Grounded policy answer with explicit citations."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    retrieved_chunks: list[PolicyChunk] = Field(default_factory=list)
    sufficient_evidence: bool = False


class ApprovalDecisionRequest(BaseModel):
    """Explicit human decision submitted to resume an interrupted PO workflow."""

    model_config = ConfigDict(frozen=True)

    po_id: str = Field(..., min_length=1)
    thread_id: str = Field(..., min_length=1)
    decision: Literal["APPROVE", "REJECT", "REVISE"]
    reviewer: str = Field(..., min_length=1)
    comment: str = ""
    revised_quantity: Optional[int] = Field(default=None, gt=0)
    decision_id: Optional[str] = None
    expected_version: Optional[int] = Field(default=None, ge=1)
    expected_hash: Optional[str] = None

    @field_validator("revised_quantity", "expected_version", mode="before")
    @classmethod
    def _reject_bool_fields(cls, value: object, info: object) -> object:
        field_name = getattr(info, "field_name", "integer field")
        return _reject_bool_int(value, field_name)

    @field_validator("decision_id", "expected_hash", mode="before")
    @classmethod
    def _strip_optional_ids(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            raise ValueError("Optional identifier cannot be blank whitespace")
        return text

    @model_validator(mode="after")
    def _validate_decision_fields(self) -> "ApprovalDecisionRequest":
        if self.decision != "REVISE" and self.revised_quantity is not None:
            raise ValueError(
                "revised_quantity is only permitted when decision is 'REVISE'."
            )
        return self


class AuditLogEntry(BaseModel):
    """Immutable audit record for PO state transitions."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    thread_id: str
    po_id: str
    product_id: str
    previous_status: Optional[ApprovalStatus] = None
    new_status: ApprovalStatus
    actor: str
    comment: str = ""
