"""Unit tests for deterministic inventory loading, validation, and stock checks."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.inventory import (
    check_stock,
    find_low_stock,
    get_inventory,
    get_product,
    get_products_by_supplier,
    inventory_summary,
    load_inventory,
    search_products,
)
from src.schemas import (
    InventoryValidationError,
    Product,
    ProductNotFoundError,
    PurchaseOrder,
    StockStatus,
    quantize_currency,
)

CSV_HEADER = (
    "product_id,product_name,category,stock,daily_demand,lead_time_days,"
    "supplier,unit_cost,minimum_order_quantity,maximum_order_quantity"
)


def _write_csv(tmp_path: Path, body: str) -> Path:
    csv_file = tmp_path / "inventory.csv"
    csv_file.write_text(body.strip() + "\n", encoding="utf-8")
    return csv_file


def test_load_default_inventory_has_expected_skus_and_scenarios() -> None:
    products = load_inventory()
    assert len(products) == 22
    assert get_inventory()[0].product_id == "SKU-101"

    summary = inventory_summary(products)
    assert summary.total_skus == 22
    assert summary.healthy_count == 9
    assert summary.low_stock_count == 7
    assert summary.at_reorder_point_count == 3
    assert summary.out_of_stock_count == 3
    assert summary.needs_reorder_count == 13
    assert summary.total_inventory_value > Decimal("0.00")


def test_get_product_case_insensitive_and_unknown_error() -> None:
    products = load_inventory()
    scanner = get_product("sku-101", inventory=products)
    assert scanner.product_id == "SKU-101"
    assert scanner.unit_cost == Decimal("89.50")

    with pytest.raises(ProductNotFoundError):
        get_product("SKU-999", inventory=products)

    with pytest.raises(ProductNotFoundError):
        get_product("", inventory=products)


def test_check_stock_healthy_low_exact_rop_and_zero() -> None:
    products = load_inventory()

    healthy = check_stock("SKU-101", inventory=products)
    assert healthy.safety_stock == 15
    assert healthy.reorder_point == 50
    assert healthy.target_stock == 150
    assert healthy.status == StockStatus.HEALTHY
    assert healthy.needs_reorder is False

    low = check_stock("SKU-102", inventory=products)
    assert low.safety_stock == 12
    assert low.reorder_point == 32
    assert low.status == StockStatus.LOW_STOCK
    assert low.needs_reorder is True

    exact_rop = check_stock("SKU-105", inventory=products)
    assert exact_rop.current_stock == 400
    assert exact_rop.safety_stock == 240
    assert exact_rop.reorder_point == 400
    assert exact_rop.status == StockStatus.AT_REORDER_POINT
    assert exact_rop.needs_reorder is True

    zero_stock = check_stock("SKU-103", inventory=products)
    assert zero_stock.current_stock == 0
    assert zero_stock.status == StockStatus.OUT_OF_STOCK
    assert zero_stock.needs_reorder is True


def test_find_low_stock_sorting_and_rop_toggle() -> None:
    products = load_inventory()
    all_low = find_low_stock(inventory=products)
    assert len(all_low) == 13
    assert all(r.status == StockStatus.OUT_OF_STOCK for r in all_low[:3])

    strict_low = find_low_stock(inventory=products, include_at_reorder_point=False)
    assert len(strict_low) == 10
    assert all(r.status != StockStatus.AT_REORDER_POINT for r in strict_low)


def test_search_and_supplier_lookup() -> None:
    products = load_inventory()
    scanners = search_products(query="barcode", inventory=products)
    assert [p.product_id for p in scanners] == ["SKU-101"]

    apex = get_products_by_supplier("apex components", inventory=products)
    assert len(apex) == 5
    assert all(p.supplier == "Apex Components" for p in apex)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_inventory(tmp_path / "does_not_exist.csv")


def test_missing_columns_raises_validation_error(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, "product_id,product_name\nSKU-1,Widget")
    with pytest.raises(InventoryValidationError, match="missing required columns"):
        load_inventory(path)


def test_empty_csv_raises_validation_error(tmp_path: Path) -> None:
    path = _write_csv(tmp_path, CSV_HEADER)
    with pytest.raises(InventoryValidationError, match="no product rows"):
        load_inventory(path)


def test_csv_preserves_leading_zero_ids_and_literal_na(tmp_path: Path) -> None:
    row = "00123,Widget,Electronics,10,5,3,NA,12.50,5,50"
    path = _write_csv(tmp_path, f"{CSV_HEADER}\n{row}")
    products = load_inventory(path)
    assert len(products) == 1
    assert products[0].product_id == "00123"
    assert products[0].supplier == "NA"


def test_malformed_csv_short_row_extra_fields_and_duplicate_headers(tmp_path: Path) -> None:
    short_row = "SKU-1,Item,Cat,10,5"
    path_short = _write_csv(tmp_path, f"{CSV_HEADER}\n{short_row}")
    with pytest.raises(InventoryValidationError, match="malformed CSV row"):
        load_inventory(path_short)

    extra_fields = "SKU-1,Item,Cat,10,5,3,Sup,10.00,5,50,EXTRA_VALUE"
    path_extra = _write_csv(tmp_path, f"{CSV_HEADER}\n{extra_fields}")
    with pytest.raises(InventoryValidationError, match="unexpected extra fields"):
        load_inventory(path_extra)

    dup_header = CSV_HEADER.replace("supplier", "stock")
    path_dup_header = _write_csv(tmp_path, f"{dup_header}\nSKU-1,Item,Cat,10,5,3,Sup,10.00,5,50")
    with pytest.raises(InventoryValidationError, match="duplicate column headers"):
        load_inventory(path_dup_header)


@pytest.mark.parametrize(
    "bad_row",
    [
        "SKU-1,Item,Cat,-1,5,3,Sup,10.00,5,50",  # negative stock
        "SKU-1,Item,Cat,10,0,3,Sup,10.00,5,50",  # zero demand
        "SKU-1,Item,Cat,10,-2,3,Sup,10.00,5,50",  # negative demand
        "SKU-1,Item,Cat,10,5,0,Sup,10.00,5,50",  # zero lead time
        "SKU-1,Item,Cat,10,5,3,Sup,0,5,50",  # zero unit cost
        "SKU-1,Item,Cat,10,5,3,Sup,10.00,50,10",  # max < min
        "SKU-1,Item,Cat,10.5,5,3,Sup,10.00,5,50",  # fractional stock
        "SKU-1,,Cat,10,5,3,Sup,10.00,5,50",  # missing value
        "SKU-1,Item,Cat,Infinity,5,3,Sup,10.00,5,50",  # non-finite integer
        "SKU-1,Item,Cat,NaN,5,3,Sup,10.00,5,50",  # NaN integer
        "SKU-1,Item,Cat,10,inf,3,Sup,10.00,5,50",  # infinite demand
        "SKU-1,Item,Cat,10,nan,3,Sup,10.00,5,50",  # NaN demand
        "SKU-1,Item,Cat,10,5,3,Sup,Infinity,5,50",  # infinite unit cost
        "SKU-1,Item,Cat,10,5,3,Sup,abc,5,50",  # invalid unit cost
    ],
)
def test_invalid_rows_raise_validation_error(tmp_path: Path, bad_row: str) -> None:
    path = _write_csv(tmp_path, f"{CSV_HEADER}\n{bad_row}")
    with pytest.raises(InventoryValidationError):
        load_inventory(path)


def test_duplicate_product_id_raises_validation_error(tmp_path: Path) -> None:
    rows = (
        f"{CSV_HEADER}\n"
        "SKU-1,Item A,Cat,10,5,3,Sup,10.00,5,50\n"
        "sku-1,Item B,Cat,15,5,3,Sup,12.00,5,50"
    )
    path = _write_csv(tmp_path, rows)
    with pytest.raises(InventoryValidationError, match="duplicate product_id"):
        load_inventory(path)


@pytest.mark.parametrize(
    "bad_cost",
    ["abc", "NaN", "Infinity", "-Infinity", float("nan"), float("inf"), True, None],
)
def test_product_rejects_invalid_and_non_finite_costs(bad_cost: object) -> None:
    with pytest.raises(ValidationError):
        Product(
            product_id="SKU-1",
            product_name="Item",
            category="Cat",
            stock=10,
            daily_demand=5,
            lead_time_days=3,
            supplier="Sup",
            unit_cost=bad_cost,  # type: ignore[arg-type]
            minimum_order_quantity=1,
            maximum_order_quantity=10,
        )


@pytest.mark.parametrize(
    "bad_demand",
    ["nan", "inf", "-inf", float("nan"), float("inf"), True, 0, -5],
)
def test_product_rejects_invalid_and_non_finite_demand(bad_demand: object) -> None:
    with pytest.raises(ValidationError):
        Product(
            product_id="SKU-1",
            product_name="Item",
            category="Cat",
            stock=10,
            daily_demand=bad_demand,  # type: ignore[arg-type]
            lead_time_days=3,
            supplier="Sup",
            unit_cost=Decimal("10.00"),
            minimum_order_quantity=1,
            maximum_order_quantity=10,
        )


def test_csv_skips_blank_rows_and_preserves_row_numbers(tmp_path: Path) -> None:
    csv_text = (
        f"{CSV_HEADER}\n"
        "SKU-1,Item A,Cat,10,5,3,Sup,10.00,5,50\n"
        "\n"
        "SKU-2,Item B,Cat,15,5,3,Sup,12.00,5,50\n"
        "\n"
    )
    path = tmp_path / "with_blanks.csv"
    path.write_text(csv_text, encoding="utf-8")
    products = load_inventory(path)
    assert [p.product_id for p in products] == ["SKU-1", "SKU-2"]

    bad_csv_text = (
        f"{CSV_HEADER}\n"
        "\n"
        "SKU-1,Item A,Cat,-1,5,3,Sup,10.00,5,50\n"
    )
    bad_path = tmp_path / "blank_then_bad.csv"
    bad_path.write_text(bad_csv_text, encoding="utf-8")
    with pytest.raises(InventoryValidationError, match="Row 3"):
        load_inventory(bad_path)


def test_oversized_money_values_raise_validation_error() -> None:
    with pytest.raises(ValueError):
        quantize_currency(Decimal("1e30"))

    with pytest.raises(ValidationError):
        Product(
            product_id="SKU-1",
            product_name="Item",
            category="Cat",
            stock=10,
            daily_demand=5,
            lead_time_days=3,
            supplier="Sup",
            unit_cost="1e30",  # type: ignore[arg-type]
            minimum_order_quantity=1,
            maximum_order_quantity=10,
        )

    with pytest.raises(ValidationError):
        PurchaseOrder(
            po_id="PO-1",
            product_id="SKU-1",
            product_name="Item",
            supplier="Sup",
            quantity=1,
            unit_price=Decimal("1e30"),
            total_amount=Decimal("1e30"),
            reason="Low stock",
            reorder_point=10,
            current_stock=5,
        )

