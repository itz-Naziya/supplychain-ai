"""Unit tests for deterministic procurement math, bounds, and PO drafting."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.inventory import get_product, load_inventory
from src.procurement import (
    build_recommendation,
    calculate_order_quantity,
    calculate_order_quantity_with_details,
    calculate_reorder_point,
    calculate_safety_stock,
    calculate_target_stock,
    draft_purchase_order,
    export_purchase_orders_csv,
    export_purchase_orders_json,
    generate_procurement_recommendations,
    revise_purchase_order,
    sanitize_csv_cell,
)
from src.schemas import (
    ApprovalStatus,
    DuplicatePurchaseOrderError,
    InventoryValidationError,
    Product,
    PurchaseOrder,
)


def _sample_product(**overrides: object) -> Product:
    data: dict[str, object] = {
        "product_id": "SKU-TEST",
        "product_name": "Test Component",
        "category": "Electronics",
        "stock": 20,
        "daily_demand": 5,
        "lead_time_days": 4,
        "supplier": "Test Supplier",
        "unit_cost": Decimal("12.50"),
        "minimum_order_quantity": 10,
        "maximum_order_quantity": 200,
    }
    data.update(overrides)
    return Product(**data)


def test_safety_stock_and_reorder_point_formulas() -> None:
    assert calculate_safety_stock(10, safety_stock_days=3) == 30
    assert calculate_safety_stock(2.5, safety_stock_days=3) == 8
    assert calculate_reorder_point(10, lead_time_days=5, safety_stock_days=3) == 80
    assert calculate_target_stock(2.3, target_stock_days=30) == 69


def test_invalid_formula_inputs_raise_validation_error() -> None:
    with pytest.raises(InventoryValidationError):
        calculate_safety_stock(0)
    with pytest.raises(InventoryValidationError):
        calculate_safety_stock(float("nan"))
    with pytest.raises(InventoryValidationError):
        calculate_safety_stock(float("inf"))
    with pytest.raises(InventoryValidationError):
        calculate_safety_stock(5, safety_stock_days=-1)
    with pytest.raises(InventoryValidationError):
        calculate_reorder_point(5, lead_time_days=0)


def test_order_quantity_respects_moq_max_and_non_negative() -> None:
    # Target = 5 * 30 = 150, stock = 20 -> raw = 130 (within [10, 200])
    normal = _sample_product(stock=20)
    assert calculate_order_quantity(normal) == 130

    # Target = 1 * 30 = 30, stock = 20 -> raw = 10 < MOQ 25 -> 25
    moq_clamped = _sample_product(stock=20, daily_demand=1, minimum_order_quantity=25)
    raw, qty, constraints = calculate_order_quantity_with_details(moq_clamped)
    assert raw == 10
    assert qty == 25
    assert len(constraints) == 1

    # Target = 50 * 30 = 1500, stock = 0 -> raw = 1500 > Max 1000 -> 1000
    max_clamped = _sample_product(stock=0, daily_demand=50, maximum_order_quantity=1000)
    raw2, qty2, constraints2 = calculate_order_quantity_with_details(max_clamped)
    assert raw2 == 1500
    assert qty2 == 1000
    assert any("Capped" in c for c in constraints2)

    # Overstocked: stock >= target -> 0 (never negative, never bumped to MOQ)
    overstocked = _sample_product(stock=200, daily_demand=5)
    assert calculate_order_quantity(overstocked) == 0


def test_rop_exceeding_target_stock_regression() -> None:
    # daily_demand=5, lead_time=30, SS=15 -> ROP=165 > 30-day target=150.
    # With 7-day review period, effective_target_stock = 165 + 35 = 200.
    above_rop = _sample_product(
        stock=170, daily_demand=5, lead_time_days=30, maximum_order_quantity=500
    )
    assert generate_procurement_recommendations([above_rop]) == []
    above_effective = _sample_product(
        stock=210, daily_demand=5, lead_time_days=30, maximum_order_quantity=500
    )
    assert calculate_order_quantity(above_effective) == 0

    at_rop = _sample_product(
        stock=165, daily_demand=5, lead_time_days=30, maximum_order_quantity=500
    )
    recs_at_rop = generate_procurement_recommendations([at_rop])
    assert len(recs_at_rop) == 1
    assert recs_at_rop[0].target_stock == 150
    assert recs_at_rop[0].effective_target_stock == 200
    assert recs_at_rop[0].recommended_quantity == 35

    zero_stock = _sample_product(
        stock=0, daily_demand=5, lead_time_days=30, maximum_order_quantity=500
    )
    rec_zero = build_recommendation(zero_stock)
    assert rec_zero.effective_target_stock == 200
    assert rec_zero.recommended_quantity == 200

    # Max cap preventing post-order stock from reaching ROP must be documented
    capped_below_rop = _sample_product(
        stock=0, daily_demand=5, lead_time_days=30, maximum_order_quantity=100
    )
    rec_capped = build_recommendation(capped_below_rop)
    assert rec_capped.recommended_quantity == 100
    assert any("prevents post-order stock" in note for note in rec_capped.constraints_applied)


def test_dataset_moq_and_max_clamping_and_recommendations() -> None:
    products = load_inventory()

    pda = get_product("SKU-120", inventory=products)
    assert calculate_order_quantity(pda) == 20  # raw 16 raised to MOQ 20

    mailer = get_product("SKU-107", inventory=products)
    assert calculate_order_quantity(mailer) == 1000  # raw 1500 capped at Max 1000

    recs = generate_procurement_recommendations(products)
    assert len(recs) == 13
    assert all(r.recommended_quantity > 0 for r in recs)
    assert all(
        r.estimated_total_cost == r.unit_cost * Decimal(r.recommended_quantity)
        for r in recs
    )


def test_draft_purchase_order_requires_context_and_validates_overrides() -> None:
    products = load_inventory()
    printer = get_product("SKU-102", inventory=products)

    with pytest.raises(InventoryValidationError, match="existing_orders context is required"):
        draft_purchase_order(printer)

    with pytest.raises(InventoryValidationError, match="must be an integer"):
        draft_purchase_order(printer, existing_orders=[], quantity=25.5)  # type: ignore[arg-type]

    with pytest.raises(InventoryValidationError, match="must be an integer"):
        draft_purchase_order(printer, existing_orders=[], quantity=True)  # type: ignore[arg-type]

    with pytest.raises(InventoryValidationError, match="outside supplier bounds"):
        draft_purchase_order(printer, existing_orders=[], quantity=5)

    po = draft_purchase_order(
        printer,
        existing_orders=[],
        policy_references=["Section 3: Reorder Thresholds"],
    )
    assert po.po_id.startswith("PO-")
    assert po.approval_status == ApprovalStatus.DRAFT
    assert po.quantity == 102
    assert po.unit_price == Decimal("145.00")
    assert po.total_amount == Decimal("14790.00")

    # Active DRAFT or APPROVED PO blocks duplicate creation for same product
    with pytest.raises(DuplicatePurchaseOrderError):
        draft_purchase_order(printer, existing_orders=[po])

    approved_po = po.with_validated_update(approval_status=ApprovalStatus.APPROVED)
    with pytest.raises(DuplicatePurchaseOrderError):
        draft_purchase_order(printer, existing_orders=[approved_po])

    # Terminal closed statuses (REJECTED, FULFILLED, CANCELLED) allow a new draft
    for closed_status in (
        ApprovalStatus.REJECTED,
        ApprovalStatus.FULFILLED,
        ApprovalStatus.CANCELLED,
    ):
        closed_po = po.with_validated_update(approval_status=closed_status)
        replacement = draft_purchase_order(printer, existing_orders=[closed_po])
        assert replacement.po_id != po.po_id


def test_purchase_order_immutability_and_validated_revision() -> None:
    products = load_inventory()
    printer = get_product("SKU-102", inventory=products)
    po = draft_purchase_order(printer, existing_orders=[])

    with pytest.raises(ValidationError):
        po.quantity = 1  # type: ignore[misc]

    revised = revise_purchase_order(
        po,
        printer,
        quantity=50,
        reason="Adjusted for quarterly budget",
    )
    assert revised.quantity == 50
    assert revised.total_amount == Decimal("7250.00")
    assert revised.reason == "Adjusted for quarterly budget"

    approved = po.with_validated_update(approval_status=ApprovalStatus.APPROVED)
    with pytest.raises(InventoryValidationError, match="Cannot revise PO"):
        revise_purchase_order(approved, printer, quantity=50)


def test_purchase_order_total_and_non_finite_validation() -> None:
    with pytest.raises(ValueError, match="total_amount"):
        PurchaseOrder(
            po_id="PO-1",
            product_id="SKU-102",
            product_name="Thermal Label Printer",
            supplier="Apex Components",
            quantity=10,
            unit_price=Decimal("10.00"),
            total_amount=Decimal("99.00"),
            reason="Low stock",
            reorder_point=32,
            current_stock=18,
        )

    with pytest.raises(ValidationError):
        PurchaseOrder(
            po_id="PO-1",
            product_id="SKU-102",
            product_name="Thermal Label Printer",
            supplier="Apex Components",
            quantity=10,
            unit_price=Decimal("Infinity"),
            total_amount=Decimal("Infinity"),
            reason="Low stock",
            reorder_point=32,
            current_stock=18,
        )


def test_export_purchase_orders_json_and_csv_with_formula_escaping(tmp_path: Path) -> None:
    assert sanitize_csv_cell("=CMD()") == "'=CMD()"
    assert sanitize_csv_cell(" +SUM(A1)") == "' +SUM(A1)"
    assert sanitize_csv_cell("\t=CMD()") == "'\t=CMD()"
    assert sanitize_csv_cell("@evil") == "'@evil"
    assert sanitize_csv_cell("-1+1") == "'-1+1"
    assert sanitize_csv_cell("Safe Supplier") == "Safe Supplier"

    malicious_product = _sample_product(
        product_id="SKU-INJ",
        product_name="=HYPERLINK(\"http://bad.example\")",
        supplier="+Supplier",
        stock=0,
    )
    po = draft_purchase_order(
        malicious_product,
        existing_orders=[],
        reason=" @calc()",
        policy_references=["-Section 1: Policy"],
    )

    json_path = export_purchase_orders_json([po], tmp_path / "orders.json")
    csv_path = export_purchase_orders_csv([po], tmp_path / "orders.csv")

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed_json) == 1
    assert parsed_json[0]["po_id"] == po.po_id
    assert parsed_json[0]["approval_status"] == "DRAFT"

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["product_name"].startswith("'=")
    assert rows[0]["supplier"].startswith("'+")
    assert rows[0]["reason"].startswith("'@")
    assert rows[0]["policy_references"].startswith("'-")
