"""Deterministic procurement calculations, recommendations, and PO drafting.

All business calculations use exact arithmetic and explicit formulas, completely
independent of any LLM. Purchase orders are always created in DRAFT status and
must pass through explicit human approval before finalization.
"""

from __future__ import annotations

import csv
import json
import math
import uuid
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional, Sequence

from src.config import get_settings
from src.schemas import (
    ApprovalStatus,
    DuplicatePurchaseOrderError,
    InventoryValidationError,
    ProcurementRecommendation,
    Product,
    PurchaseOrder,
    StockStatus,
    quantize_currency,
)

ACTIVE_PO_STATUSES = {
    ApprovalStatus.DRAFT,
    ApprovalStatus.PENDING_APPROVAL,
    ApprovalStatus.REVISION_REQUESTED,
    ApprovalStatus.APPROVED,
}

CLOSED_PO_STATUSES = {
    ApprovalStatus.REJECTED,
    ApprovalStatus.FULFILLED,
    ApprovalStatus.CANCELLED,
}

REVISABLE_PO_STATUSES = {
    ApprovalStatus.DRAFT,
    ApprovalStatus.PENDING_APPROVAL,
    ApprovalStatus.REVISION_REQUESTED,
}

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _validate_positive_demand(daily_demand: float) -> Decimal:
    if isinstance(daily_demand, bool) or daily_demand is None:
        raise InventoryValidationError("daily_demand must be a positive finite number")
    try:
        dec = Decimal(str(daily_demand).strip())
    except (InvalidOperation, ValueError) as exc:
        raise InventoryValidationError(f"Invalid daily_demand: {daily_demand!r}") from exc
    if not dec.is_finite() or dec <= Decimal("0"):
        raise InventoryValidationError("daily_demand must be finite and greater than 0")
    return dec


def _validate_int_arg(value: int, name: str, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InventoryValidationError(f"{name} must be an integer, got {value!r}")
    if value < min_value:
        raise InventoryValidationError(f"{name} must be >= {min_value}, got {value}")
    return value


def calculate_safety_stock(daily_demand: float, safety_stock_days: int = 3) -> int:
    """Calculate safety stock: ceil(Daily Demand * Safety Stock Days)."""
    demand_dec = _validate_positive_demand(daily_demand)
    days = _validate_int_arg(safety_stock_days, "safety_stock_days", 0)
    return int(math.ceil(demand_dec * Decimal(days)))


def calculate_reorder_point(
    daily_demand: float,
    lead_time_days: int,
    safety_stock_days: int = 3,
) -> int:
    """Calculate reorder point: ceil(Daily Demand * Lead Time) + Safety Stock."""
    demand_dec = _validate_positive_demand(daily_demand)
    lt_days = _validate_int_arg(lead_time_days, "lead_time_days", 1)
    safety_stock = calculate_safety_stock(daily_demand, safety_stock_days)
    lead_time_demand = int(math.ceil(demand_dec * Decimal(lt_days)))
    return lead_time_demand + safety_stock


def calculate_target_stock(daily_demand: float, target_stock_days: int = 30) -> int:
    """Calculate target stock: ceil(Daily Demand * Target Stock Days)."""
    demand_dec = _validate_positive_demand(daily_demand)
    days = _validate_int_arg(target_stock_days, "target_stock_days", 1)
    return int(math.ceil(demand_dec * Decimal(days)))


def calculate_effective_target_stock(
    daily_demand: float,
    lead_time_days: int,
    safety_stock_days: int = 3,
    target_stock_days: int = 30,
    review_period_days: int = 7,
) -> tuple[int, int, bool]:
    """Return (base_target_stock, effective_target_stock, rop_exceeded_base).

    When reorder_point >= base_target_stock (long lead times), an explicit review
    period buffer is added above ROP so replenishment restores stock above ROP.
    """
    base_target = calculate_target_stock(daily_demand, target_stock_days)
    rop = calculate_reorder_point(daily_demand, lead_time_days, safety_stock_days)
    rev_days = _validate_int_arg(review_period_days, "review_period_days", 1)

    if rop >= base_target:
        review_buffer = calculate_target_stock(daily_demand, rev_days)
        return base_target, rop + review_buffer, True
    return base_target, base_target, False


def classify_stock_status(current_stock: int, reorder_point: int) -> tuple[StockStatus, bool]:
    """Return (StockStatus, needs_reorder) for a product's current stock and ROP."""
    stock_val = _validate_int_arg(current_stock, "current_stock", 0)
    rop_val = _validate_int_arg(reorder_point, "reorder_point", 0)
    if stock_val == 0:
        return StockStatus.OUT_OF_STOCK, True
    if stock_val < rop_val:
        return StockStatus.LOW_STOCK, True
    if stock_val == rop_val:
        return StockStatus.AT_REORDER_POINT, True
    return StockStatus.HEALTHY, False


def calculate_order_quantity_with_details(
    product: Product,
    target_stock_days: Optional[int] = None,
    safety_stock_days: Optional[int] = None,
    review_period_days: Optional[int] = None,
) -> tuple[int, int, list[str]]:
    """Compute (raw_suggested_qty, bounded_order_qty, applied_constraints).

    Uses effective_target_stock so long-lead-time products where ROP >= base target
    replenish above ROP. Returns 0 when stock already meets effective_target_stock.
    Enforces MOQ and maximum order quantity, and flags if the max cap prevents
    post-order stock from reaching ROP.
    """
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days
    rev_days = settings.review_period_days if review_period_days is None else review_period_days

    rop = calculate_reorder_point(product.daily_demand, product.lead_time_days, ss_days)
    base_target, effective_target, rop_exceeded = calculate_effective_target_stock(
        product.daily_demand,
        product.lead_time_days,
        safety_stock_days=ss_days,
        target_stock_days=target_days,
        review_period_days=rev_days,
    )

    raw_suggested = max(0, effective_target - product.stock)
    if raw_suggested == 0:
        return 0, 0, []

    qty = raw_suggested
    constraints: list[str] = []

    if rop_exceeded:
        constraints.append(
            f"Effective target raised from {base_target} to {effective_target} "
            f"because ROP ({rop}) >= {target_days}-day target ({base_target}) "
            f"({rev_days}-day review period)"
        )

    if qty < product.minimum_order_quantity:
        qty = product.minimum_order_quantity
        constraints.append(
            f"Raised from {raw_suggested} to MOQ ({product.minimum_order_quantity})"
        )
    if qty > product.maximum_order_quantity:
        qty = product.maximum_order_quantity
        constraints.append(
            f"Capped from {raw_suggested} to max order quantity ({product.maximum_order_quantity})"
        )
        if product.stock + qty < rop:
            constraints.append(
                f"Warning: maximum order quantity ({product.maximum_order_quantity}) "
                f"prevents post-order stock ({product.stock + qty}) from reaching ROP ({rop})"
            )

    return raw_suggested, qty, constraints


def calculate_order_quantity(
    product: Product,
    target_stock_days: Optional[int] = None,
    safety_stock_days: Optional[int] = None,
    review_period_days: Optional[int] = None,
) -> int:
    """Return deterministic bounded order quantity (never negative)."""
    _, qty, _ = calculate_order_quantity_with_details(
        product,
        target_stock_days=target_stock_days,
        safety_stock_days=safety_stock_days,
        review_period_days=review_period_days,
    )
    return qty


def build_recommendation(
    product: Product,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
    review_period_days: Optional[int] = None,
) -> ProcurementRecommendation:
    """Build a structured procurement recommendation for a single product."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days
    rev_days = settings.review_period_days if review_period_days is None else review_period_days

    safety_stock = calculate_safety_stock(product.daily_demand, ss_days)
    reorder_point = calculate_reorder_point(
        product.daily_demand, product.lead_time_days, ss_days
    )
    base_target, effective_target, _ = calculate_effective_target_stock(
        product.daily_demand,
        product.lead_time_days,
        safety_stock_days=ss_days,
        target_stock_days=target_days,
        review_period_days=rev_days,
    )
    status, _ = classify_stock_status(product.stock, reorder_point)
    raw_qty, recommended_qty, constraints = calculate_order_quantity_with_details(
        product,
        target_stock_days=target_days,
        safety_stock_days=ss_days,
        review_period_days=rev_days,
    )
    estimated_cost = quantize_currency(product.unit_cost * Decimal(recommended_qty))

    if status == StockStatus.OUT_OF_STOCK:
        reason = f"Out of stock (0 units) against reorder point {reorder_point}."
    elif status == StockStatus.LOW_STOCK:
        reason = (
            f"Current stock ({product.stock}) is below reorder point ({reorder_point})."
        )
    elif status == StockStatus.AT_REORDER_POINT:
        reason = (
            f"Current stock ({product.stock}) has reached reorder point ({reorder_point})."
        )
    else:
        reason = (
            f"Stock ({product.stock}) is healthy above reorder point ({reorder_point})."
        )

    return ProcurementRecommendation(
        product_id=product.product_id,
        product_name=product.product_name,
        supplier=product.supplier,
        current_stock=product.stock,
        safety_stock=safety_stock,
        reorder_point=reorder_point,
        target_stock=base_target,
        effective_target_stock=effective_target,
        raw_suggested_quantity=raw_qty,
        recommended_quantity=recommended_qty,
        minimum_order_quantity=product.minimum_order_quantity,
        maximum_order_quantity=product.maximum_order_quantity,
        unit_cost=product.unit_cost,
        estimated_total_cost=estimated_cost,
        status=status,
        reason=reason,
        constraints_applied=constraints,
    )


def generate_procurement_recommendations(
    inventory: list[Product],
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
    review_period_days: Optional[int] = None,
) -> list[ProcurementRecommendation]:
    """Generate sorted reorder recommendations for all products at or below ROP."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days
    rev_days = settings.review_period_days if review_period_days is None else review_period_days

    recommendations: list[ProcurementRecommendation] = []
    for product in inventory:
        rop = calculate_reorder_point(product.daily_demand, product.lead_time_days, ss_days)
        _, needs_reorder = classify_stock_status(product.stock, rop)
        if not needs_reorder:
            continue
        rec = build_recommendation(
            product,
            safety_stock_days=ss_days,
            target_stock_days=target_days,
            review_period_days=rev_days,
        )
        if rec.recommended_quantity > 0:
            recommendations.append(rec)

    status_priority = {
        StockStatus.OUT_OF_STOCK: 0,
        StockStatus.LOW_STOCK: 1,
        StockStatus.AT_REORDER_POINT: 2,
        StockStatus.HEALTHY: 3,
    }
    recommendations.sort(key=lambda r: (status_priority[r.status], r.current_stock, r.product_id))
    return recommendations


def generate_po_id() -> str:
    """Generate a unique purchase order identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"PO-{stamp}-{uuid.uuid4().hex[:8].upper()}"


def has_active_purchase_order(
    product_id: str,
    existing_orders: Sequence[PurchaseOrder],
) -> bool:
    """Return True if an open/active PO already exists for the product."""
    target_id = product_id.strip().upper()
    return any(
        order.product_id.strip().upper() == target_id
        and order.approval_status in ACTIVE_PO_STATUSES
        for order in existing_orders
    )


def _validate_override_quantity(quantity: int, product: Product) -> int:
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        raise InventoryValidationError(
            f"Purchase order quantity must be an integer, got {quantity!r}"
        )
    if quantity <= 0:
        raise InventoryValidationError("Purchase order quantity must be greater than 0")
    if quantity < product.minimum_order_quantity or quantity > product.maximum_order_quantity:
        raise InventoryValidationError(
            f"Quantity {quantity} outside supplier bounds "
            f"[{product.minimum_order_quantity}, {product.maximum_order_quantity}]"
        )
    return quantity


def draft_purchase_order(
    product: Product,
    existing_orders: Optional[Sequence[PurchaseOrder]] = None,
    quantity: Optional[int] = None,
    reason: Optional[str] = None,
    policy_references: Optional[list[str]] = None,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
    review_period_days: Optional[int] = None,
) -> PurchaseOrder:
    """Create a DRAFT PurchaseOrder using deterministic product pricing and bounds.

    Requires explicit `existing_orders` context (pass `[]` if none exist) so
    duplicate-PO prevention cannot be silently bypassed.
    """
    if existing_orders is None:
        raise InventoryValidationError(
            "existing_orders context is required for duplicate PO checks (pass [] if none exist)."
        )
    if has_active_purchase_order(product.product_id, existing_orders):
        raise DuplicatePurchaseOrderError(
            f"An active purchase order already exists for product '{product.product_id}'."
        )

    rec = build_recommendation(
        product,
        safety_stock_days=safety_stock_days,
        target_stock_days=target_stock_days,
        review_period_days=review_period_days,
    )
    order_qty = rec.recommended_quantity if quantity is None else quantity
    order_qty = _validate_override_quantity(order_qty, product)

    total_amount = quantize_currency(product.unit_cost * Decimal(order_qty))
    return PurchaseOrder(
        po_id=generate_po_id(),
        product_id=product.product_id,
        product_name=product.product_name,
        supplier=product.supplier,
        quantity=order_qty,
        unit_price=product.unit_cost,
        total_amount=total_amount,
        reason=reason.strip() if reason and reason.strip() else rec.reason,
        reorder_point=rec.reorder_point,
        current_stock=product.stock,
        approval_status=ApprovalStatus.DRAFT,
        policy_references=list(policy_references or []),
    )


def revise_purchase_order(
    order: PurchaseOrder,
    product: Product,
    quantity: Optional[int] = None,
    reason: Optional[str] = None,
    policy_references: Optional[list[str]] = None,
) -> PurchaseOrder:
    """Return a validated revised PurchaseOrder for an open, revisable PO."""
    if order.product_id.strip().upper() != product.product_id.strip().upper():
        raise InventoryValidationError(
            f"Product '{product.product_id}' does not match PO product '{order.product_id}'."
        )
    if order.approval_status not in REVISABLE_PO_STATUSES:
        raise InventoryValidationError(
            f"Cannot revise PO '{order.po_id}' in status '{order.approval_status.value}'."
        )

    updates: dict[str, object] = {}
    if quantity is not None:
        updates["quantity"] = _validate_override_quantity(quantity, product)
    if reason is not None:
        cleaned_reason = reason.strip()
        if not cleaned_reason:
            raise InventoryValidationError("Revision reason cannot be empty")
        updates["reason"] = cleaned_reason
    if policy_references is not None:
        updates["policy_references"] = list(policy_references)
    if order.approval_status == ApprovalStatus.PENDING_APPROVAL:
        updates["approval_status"] = ApprovalStatus.REVISION_REQUESTED

    return order.with_validated_update(**updates)


def sanitize_csv_cell(value: object) -> str:
    """Escape spreadsheet formula-injection prefixes in exported CSV text cells."""
    text = str(value)
    if not text:
        return text
    stripped = text.lstrip(" \t\r\n")
    if text.startswith(FORMULA_PREFIXES) or stripped.startswith(("=", "+", "-", "@")):
        return f"'{text}"
    return text


def export_purchase_orders_json(
    orders: list[PurchaseOrder],
    output_path: str | Path,
) -> Path:
    """Export purchase orders to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [order.model_dump(mode="json") for order in orders]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def export_purchase_orders_csv(
    orders: list[PurchaseOrder],
    output_path: str | Path,
) -> Path:
    """Export purchase orders to a flat CSV file with formula-injection protection."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "po_id",
        "product_id",
        "product_name",
        "supplier",
        "quantity",
        "unit_price",
        "total_amount",
        "created_at",
        "reason",
        "reorder_point",
        "current_stock",
        "approval_status",
        "policy_references",
        "version",
        "content_hash",
    ]
    text_fields = {
        "po_id",
        "product_id",
        "product_name",
        "supplier",
        "reason",
        "approval_status",
        "policy_references",
        "content_hash",
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for order in orders:
            row = order.model_dump(mode="json")
            row["policy_references"] = "; ".join(order.policy_references)
            for field in text_fields:
                row[field] = sanitize_csv_cell(row[field])
            writer.writerow(row)
    return path
