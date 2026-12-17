"""Deterministic inventory loading, validation, querying, and stock status checks."""

from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Optional

import pandas as pd
from pydantic import ValidationError

from src.config import get_settings
from src.procurement import (
    calculate_reorder_point,
    calculate_safety_stock,
    calculate_target_stock,
    classify_stock_status,
)
from src.schemas import (
    InventorySummary,
    InventoryValidationError,
    Product,
    ProductNotFoundError,
    StockCheckResult,
    StockStatus,
    quantize_currency,
)

REQUIRED_COLUMNS = (
    "product_id",
    "product_name",
    "category",
    "stock",
    "daily_demand",
    "lead_time_days",
    "supplier",
    "unit_cost",
    "minimum_order_quantity",
    "maximum_order_quantity",
)

INTEGER_COLUMNS = (
    "stock",
    "lead_time_days",
    "minimum_order_quantity",
    "maximum_order_quantity",
)


def _parse_strict_int(value: object, column: str, row_num: int) -> int:
    """Parse an integer column strictly, rejecting booleans, non-finite, and fractional inputs."""
    if isinstance(value, bool):
        raise InventoryValidationError(f"Row {row_num}: '{column}' cannot be boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if pd.isna(value) or not value.is_integer():
            raise InventoryValidationError(
                f"Row {row_num}: '{column}' must be a whole integer, got {value}"
            )
        return int(value)

    text = str(value).strip()
    if not text:
        raise InventoryValidationError(f"Row {row_num}: missing value in column '{column}'")
    try:
        dec = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise InventoryValidationError(
            f"Row {row_num}: '{column}' is not a valid integer: {value!r}"
        ) from exc
    if not dec.is_finite():
        raise InventoryValidationError(
            f"Row {row_num}: '{column}' must be finite, got {value!r}"
        )
    if dec != dec.to_integral_value():
        raise InventoryValidationError(
            f"Row {row_num}: '{column}' must be a whole integer, got {value!r}"
        )
    return int(dec)


def load_inventory(csv_path: Optional[str | Path] = None) -> list[Product]:
    """Load and strictly validate inventory SKUs from a CSV file.

    Uses `csv.reader` rather than type-inferring CSV readers so leading-zero
    product IDs (e.g. '00123') and literal strings like 'NA' are preserved,
    and malformed rows with missing or extra fields are explicitly rejected.
    """
    path = Path(csv_path) if csv_path is not None else get_settings().inventory_path
    if not path.exists():
        raise FileNotFoundError(f"Inventory CSV not found: {path}")

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except Exception as exc:
        raise InventoryValidationError(
            f"Failed to read inventory CSV '{path}': {exc}"
        ) from exc

    if not rows:
        raise InventoryValidationError("Inventory CSV is empty.")

    header = [col.strip() for col in rows[0]]
    if any(not col for col in header):
        raise InventoryValidationError("Inventory CSV contains an empty column header.")
    if len(set(header)) != len(header):
        raise InventoryValidationError("Inventory CSV contains duplicate column headers.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in header]
    if missing_cols:
        raise InventoryValidationError(
            f"Inventory CSV is missing required columns: {', '.join(missing_cols)}"
        )

    data_rows = rows[1:]
    if not data_rows:
        raise InventoryValidationError("Inventory CSV contains no product rows.")

    col_index = {col: header.index(col) for col in REQUIRED_COLUMNS}
    expected_len = len(header)
    products: list[Product] = []
    seen_ids: set[str] = set()

    for idx, raw_row in enumerate(data_rows):
        row_num = idx + 2  # 1-based line number after header row
        if not raw_row or (len(raw_row) == 1 and raw_row[0].strip() == ""):
            continue
        if len(raw_row) < expected_len:
            raise InventoryValidationError(
                f"Row {row_num}: malformed CSV row (expected {expected_len} fields, got {len(raw_row)})"
            )
        if len(raw_row) > expected_len:
            raise InventoryValidationError(
                f"Row {row_num}: malformed CSV row with unexpected extra fields "
                f"(expected {expected_len} fields, got {len(raw_row)})"
            )

        row_data: dict[str, object] = {}
        for col in REQUIRED_COLUMNS:
            cell = raw_row[col_index[col]]
            if cell is None or cell.strip() == "":
                raise InventoryValidationError(
                    f"Row {row_num}: missing value in column '{col}'"
                )
            row_data[col] = cell.strip()

        for int_col in INTEGER_COLUMNS:
            row_data[int_col] = _parse_strict_int(row_data[int_col], int_col, row_num)

        try:
            product = Product(**row_data)
        except ValidationError as exc:
            raise InventoryValidationError(
                f"Row {row_num} validation failed: {exc}"
            ) from exc

        normalized_id = product.product_id.upper()
        if normalized_id in seen_ids:
            raise InventoryValidationError(
                f"Row {row_num}: duplicate product_id '{product.product_id}'"
            )
        seen_ids.add(normalized_id)
        products.append(product)

    if not products:
        raise InventoryValidationError("Inventory CSV contains no product rows.")

    return products


def get_inventory(csv_path: Optional[str | Path] = None) -> list[Product]:
    """Return all validated products from the configured or given CSV path."""
    return load_inventory(csv_path=csv_path)


def inventory_to_dataframe(inventory: list[Product]) -> pd.DataFrame:
    """Convert validated Product records into a pandas DataFrame for display/analysis."""
    return pd.DataFrame([product.model_dump() for product in inventory])


def _resolve_inventory(
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> list[Product]:
    return inventory if inventory is not None else load_inventory(csv_path=csv_path)


def get_product(
    product_id: str,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> Product:
    """Look up a single product by product_id (case-insensitive)."""
    if not product_id or not str(product_id).strip():
        raise ProductNotFoundError("product_id cannot be empty")
    target = str(product_id).strip().upper()
    items = _resolve_inventory(inventory, csv_path)
    for product in items:
        if product.product_id.upper() == target:
            return product
    raise ProductNotFoundError(f"Unknown product_id: '{product_id}'")


def _build_stock_check(
    product: Product,
    safety_stock_days: int,
    target_stock_days: int,
) -> StockCheckResult:
    safety_stock = calculate_safety_stock(product.daily_demand, safety_stock_days)
    reorder_point = calculate_reorder_point(
        product.daily_demand, product.lead_time_days, safety_stock_days
    )
    target_stock = calculate_target_stock(product.daily_demand, target_stock_days)
    status, needs_reorder = classify_stock_status(product.stock, reorder_point)
    days_of_supply = round(product.stock / product.daily_demand, 2)

    return StockCheckResult(
        product_id=product.product_id,
        product_name=product.product_name,
        category=product.category,
        supplier=product.supplier,
        current_stock=product.stock,
        daily_demand=product.daily_demand,
        lead_time_days=product.lead_time_days,
        safety_stock=safety_stock,
        reorder_point=reorder_point,
        target_stock=target_stock,
        status=status,
        needs_reorder=needs_reorder,
        days_of_supply=days_of_supply,
    )


def check_stock(
    product_id: str,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
) -> StockCheckResult:
    """Evaluate stock status, safety stock, reorder point, and days of supply."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days

    product = get_product(product_id, inventory=inventory, csv_path=csv_path)
    return _build_stock_check(product, ss_days, target_days)


def find_low_stock(
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
    include_at_reorder_point: bool = True,
) -> list[StockCheckResult]:
    """Return products whose stock is at or below reorder point, sorted by urgency."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days

    items = _resolve_inventory(inventory, csv_path)
    results: list[StockCheckResult] = []
    for product in items:
        check = _build_stock_check(product, ss_days, target_days)
        if check.status == StockStatus.HEALTHY:
            continue
        if check.status == StockStatus.AT_REORDER_POINT and not include_at_reorder_point:
            continue
        results.append(check)

    priority = {
        StockStatus.OUT_OF_STOCK: 0,
        StockStatus.LOW_STOCK: 1,
        StockStatus.AT_REORDER_POINT: 2,
        StockStatus.HEALTHY: 3,
    }
    results.sort(key=lambda r: (priority[r.status], r.days_of_supply, r.product_id))
    return results


def search_products(
    query: str = "",
    category: Optional[str] = None,
    supplier: Optional[str] = None,
    status: Optional[StockStatus] = None,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
) -> list[Product]:
    """Filter products by substring query, category, supplier, and stock status."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days

    items = _resolve_inventory(inventory, csv_path)
    q = query.strip().lower()
    cat = category.strip().lower() if category else None
    sup = supplier.strip().lower() if supplier else None

    matches: list[Product] = []
    for product in items:
        if q and q not in product.product_id.lower() and q not in product.product_name.lower():
            continue
        if cat and product.category.lower() != cat:
            continue
        if sup and product.supplier.lower() != sup:
            continue
        if status is not None:
            check = _build_stock_check(product, ss_days, target_days)
            if check.status != status:
                continue
        matches.append(product)
    return matches


def get_products_by_supplier(
    supplier: str,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> list[Product]:
    """Return all products supplied by the given supplier name (case-insensitive)."""
    if not supplier or not supplier.strip():
        return []
    return search_products(supplier=supplier, inventory=inventory, csv_path=csv_path)


def inventory_summary(
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
) -> InventorySummary:
    """Compute aggregate inventory health and valuation metrics across all SKUs."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days

    items = _resolve_inventory(inventory, csv_path)
    total_units = 0
    total_value = Decimal("0.00")
    healthy = 0
    at_rop = 0
    low = 0
    out = 0
    categories: set[str] = set()
    suppliers: set[str] = set()

    for product in items:
        total_units += product.stock
        total_value += product.unit_cost * Decimal(product.stock)
        categories.add(product.category)
        suppliers.add(product.supplier)

        check = _build_stock_check(product, ss_days, target_days)
        if check.status == StockStatus.HEALTHY:
            healthy += 1
        elif check.status == StockStatus.AT_REORDER_POINT:
            at_rop += 1
        elif check.status == StockStatus.LOW_STOCK:
            low += 1
        elif check.status == StockStatus.OUT_OF_STOCK:
            out += 1

    return InventorySummary(
        total_skus=len(items),
        total_units_in_stock=total_units,
        total_inventory_value=quantize_currency(total_value),
        healthy_count=healthy,
        at_reorder_point_count=at_rop,
        low_stock_count=low,
        out_of_stock_count=out,
        needs_reorder_count=at_rop + low + out,
        categories=sorted(categories),
        suppliers=sorted(suppliers),
    )
