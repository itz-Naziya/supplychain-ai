# SupplyChain AI — Phase 1 Independent Code Review Bundle

This document packages the complete Phase 1 source and test files along with the verified business rules, formulas, edge-case behavior, and clearly separated planned (unimplemented) architecture for independent review.

---

## Part 1: Complete Contents of Phase 1 Files

### File: `src/config.py`

```python
"""Application configuration for SupplyChain AI.

Loads settings from environment variables and `.env` while keeping
deterministic inventory and procurement features usable without API keys.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application settings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="OPENAI_EMBEDDING_MODEL",
    )

    inventory_path: Path = Field(
        default=PROJECT_ROOT / "data" / "inventory.csv",
        alias="INVENTORY_PATH",
    )
    policy_path: Path = Field(
        default=PROJECT_ROOT / "policies" / "procurement_policy.txt",
        alias="POLICY_PATH",
    )
    chroma_persist_dir: Path = Field(
        default=PROJECT_ROOT / "storage" / "chroma",
        alias="CHROMA_PERSIST_DIR",
    )
    checkpoint_db: Path = Field(
        default=PROJECT_ROOT / "storage" / "checkpoints.sqlite",
        alias="CHECKPOINT_DB",
    )
    audit_db_path: Path = Field(
        default=PROJECT_ROOT / "storage" / "audit.sqlite",
        alias="AUDIT_DB_PATH",
    )

    safety_stock_days: int = Field(default=3, ge=0)
    target_stock_days: int = Field(default=30, ge=1)

    def resolve_path(self, path_value: Path) -> Path:
        """Resolve relative paths against the repository root."""
        if path_value.is_absolute():
            return path_value
        return (PROJECT_ROOT / path_value).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.inventory_path = settings.resolve_path(settings.inventory_path)
    settings.policy_path = settings.resolve_path(settings.policy_path)
    settings.chroma_persist_dir = settings.resolve_path(settings.chroma_persist_dir)
    settings.checkpoint_db = settings.resolve_path(settings.checkpoint_db)
    settings.audit_db_path = settings.resolve_path(settings.audit_db_path)
    return settings
```

---

### File: `src/schemas.py`

```python
"""Shared Pydantic schemas, enums, and domain exceptions for SupplyChain AI.

This module serves as the single source of truth for data contracts across
inventory, procurement, RAG policy retrieval, human approval, and evaluation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

CURRENCY_QUANT = Decimal("0.01")


def quantize_currency(value: Decimal) -> Decimal:
    """Round a monetary Decimal to 2 decimal places using standard half-up."""
    return value.quantize(CURRENCY_QUANT, rounding=ROUND_HALF_UP)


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


class Product(BaseModel):
    """Validated SKU record loaded from the inventory dataset."""

    product_id: str = Field(..., min_length=1)
    product_name: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    stock: int = Field(..., ge=0)
    daily_demand: float = Field(..., gt=0)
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

    @field_validator("unit_cost", mode="before")
    @classmethod
    def _parse_unit_cost(cls, value: object) -> Decimal:
        if isinstance(value, bool):
            raise ValueError("unit_cost cannot be boolean")
        dec = Decimal(str(value))
        return quantize_currency(dec)

    @model_validator(mode="after")
    def _validate_order_bounds(self) -> "Product":
        if self.maximum_order_quantity < self.minimum_order_quantity:
            raise ValueError(
                "maximum_order_quantity must be >= minimum_order_quantity"
            )
        return self


class StockCheckResult(BaseModel):
    """Deterministic stock evaluation for a single product."""

    product_id: str
    product_name: str
    category: str
    supplier: str
    current_stock: int = Field(..., ge=0)
    daily_demand: float = Field(..., gt=0)
    lead_time_days: int = Field(..., gt=0)
    safety_stock: int = Field(..., ge=0)
    reorder_point: int = Field(..., ge=0)
    target_stock: int = Field(..., ge=0)
    status: StockStatus
    needs_reorder: bool
    days_of_supply: float = Field(..., ge=0)


class ProcurementRecommendation(BaseModel):
    """Deterministic reorder recommendation with MOQ/max-cap details."""

    product_id: str
    product_name: str
    supplier: str
    current_stock: int = Field(..., ge=0)
    safety_stock: int = Field(..., ge=0)
    reorder_point: int = Field(..., ge=0)
    target_stock: int = Field(..., ge=0)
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
    """Purchase order draft/record subject to mandatory human approval."""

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

    @field_validator("unit_price", "total_amount", mode="before")
    @classmethod
    def _quantize_money(cls, value: object) -> Decimal:
        return quantize_currency(Decimal(str(value)))

    @model_validator(mode="after")
    def _verify_total_amount(self) -> "PurchaseOrder":
        expected = quantize_currency(self.unit_price * Decimal(self.quantity))
        if self.total_amount != expected:
            raise ValueError(
                f"total_amount ({self.total_amount}) must equal unit_price * quantity ({expected})"
            )
        return self


# --- Shared Contracts for Upcoming Phases (RAG, Approval, Evaluation) ---


class PolicyChunk(BaseModel):
    """A section-tagged policy text chunk stored in ChromaDB."""

    chunk_id: str
    section: str
    content: str
    source: str
    score: Optional[float] = None


class PolicyRetrievalResult(BaseModel):
    """Structured output of semantic policy retrieval."""

    query: str
    chunks: list[PolicyChunk] = Field(default_factory=list)
    sufficient_evidence: bool = False


class PolicyAnswer(BaseModel):
    """Grounded policy answer with explicit citations."""

    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    retrieved_chunks: list[PolicyChunk] = Field(default_factory=list)
    sufficient_evidence: bool = False


class ApprovalDecisionRequest(BaseModel):
    """Explicit human decision submitted to resume an interrupted PO workflow."""

    po_id: str = Field(..., min_length=1)
    thread_id: str = Field(..., min_length=1)
    decision: Literal["APPROVE", "REJECT", "REVISE"]
    reviewer: str = Field(..., min_length=1)
    comment: str = ""
    revised_quantity: Optional[int] = Field(default=None, gt=0)


class AuditLogEntry(BaseModel):
    """Immutable audit record for PO state transitions."""

    event_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    thread_id: str
    po_id: str
    product_id: str
    previous_status: Optional[ApprovalStatus] = None
    new_status: ApprovalStatus
    actor: str
    comment: str = ""
```

---

### File: `src/inventory.py`

```python
"""Deterministic inventory loading, validation, querying, and stock status checks."""

from __future__ import annotations

from decimal import Decimal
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
    """Parse an integer column strictly, rejecting fractional floats or booleans."""
    if isinstance(value, bool):
        raise InventoryValidationError(f"Row {row_num}: '{column}' cannot be boolean")
    if isinstance(value, float):
        if pd.isna(value) or not value.is_integer():
            raise InventoryValidationError(
                f"Row {row_num}: '{column}' must be a whole integer, got {value}"
            )
        return int(value)
    if isinstance(value, int):
        return value
    text = str(value).strip()
    try:
        dec = Decimal(text)
    except Exception as exc:
        raise InventoryValidationError(
            f"Row {row_num}: '{column}' is not a valid integer: {value!r}"
        ) from exc
    if dec != dec.to_integral_value():
        raise InventoryValidationError(
            f"Row {row_num}: '{column}' must be a whole integer, got {value!r}"
        )
    return int(dec)


def load_inventory(csv_path: Optional[str | Path] = None) -> list[Product]:
    """Load and strictly validate inventory SKUs from a CSV file."""
    path = Path(csv_path) if csv_path is not None else get_settings().inventory_path
    if not path.exists():
        raise FileNotFoundError(f"Inventory CSV not found: {path}")

    try:
        df = pd.read_csv(path, keep_default_na=True)
    except Exception as exc:
        raise InventoryValidationError(f"Failed to read inventory CSV '{path}': {exc}") from exc

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise InventoryValidationError(
            f"Inventory CSV is missing required columns: {', '.join(missing_cols)}"
        )

    if df.empty:
        raise InventoryValidationError("Inventory CSV contains no product rows.")

    products: list[Product] = []
    seen_ids: set[str] = set()

    for idx, row in df.iterrows():
        row_num = int(idx) + 2  # Account for 1-based indexing + header row
        for col in REQUIRED_COLUMNS:
            if pd.isna(row[col]) or str(row[col]).strip() == "":
                raise InventoryValidationError(
                    f"Row {row_num}: missing value in column '{col}'"
                )

        row_data: dict[str, object] = {
            col: row[col] for col in REQUIRED_COLUMNS
        }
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

    return products


def get_inventory(csv_path: Optional[str | Path] = None) -> list[Product]:
    """Return all validated products from the configured or given CSV path."""
    return load_inventory(csv_path=csv_path)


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
```

---

### File: `src/procurement.py`

```python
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
from decimal import Decimal
from pathlib import Path
from typing import Optional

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


def _validate_positive_demand(daily_demand: float) -> Decimal:
    if isinstance(daily_demand, bool) or daily_demand is None:
        raise InventoryValidationError("daily_demand must be a positive number")
    try:
        dec = Decimal(str(daily_demand))
    except Exception as exc:
        raise InventoryValidationError(f"Invalid daily_demand: {daily_demand}") from exc
    if not dec.is_finite() or dec <= Decimal("0"):
        raise InventoryValidationError("daily_demand must be greater than 0")
    return dec


def calculate_safety_stock(daily_demand: float, safety_stock_days: int = 3) -> int:
    """Calculate safety stock: ceil(Daily Demand * Safety Stock Days)."""
    demand_dec = _validate_positive_demand(daily_demand)
    if isinstance(safety_stock_days, bool) or safety_stock_days < 0:
        raise InventoryValidationError("safety_stock_days must be >= 0")
    return int(math.ceil(demand_dec * Decimal(safety_stock_days)))


def calculate_reorder_point(
    daily_demand: float,
    lead_time_days: int,
    safety_stock_days: int = 3,
) -> int:
    """Calculate reorder point: ceil(Daily Demand * Lead Time) + Safety Stock."""
    demand_dec = _validate_positive_demand(daily_demand)
    if isinstance(lead_time_days, bool) or lead_time_days <= 0:
        raise InventoryValidationError("lead_time_days must be greater than 0")
    safety_stock = calculate_safety_stock(daily_demand, safety_stock_days)
    lead_time_demand = int(math.ceil(demand_dec * Decimal(lead_time_days)))
    return lead_time_demand + safety_stock


def calculate_target_stock(daily_demand: float, target_stock_days: int = 30) -> int:
    """Calculate target stock: ceil(Daily Demand * Target Stock Days)."""
    demand_dec = _validate_positive_demand(daily_demand)
    if isinstance(target_stock_days, bool) or target_stock_days <= 0:
        raise InventoryValidationError("target_stock_days must be greater than 0")
    return int(math.ceil(demand_dec * Decimal(target_stock_days)))


def classify_stock_status(current_stock: int, reorder_point: int) -> tuple[StockStatus, bool]:
    """Return (StockStatus, needs_reorder) for a product's current stock and ROP."""
    if current_stock < 0:
        raise InventoryValidationError("current_stock cannot be negative")
    if current_stock == 0:
        return StockStatus.OUT_OF_STOCK, True
    if current_stock < reorder_point:
        return StockStatus.LOW_STOCK, True
    if current_stock == reorder_point:
        return StockStatus.AT_REORDER_POINT, True
    return StockStatus.HEALTHY, False


def calculate_order_quantity_with_details(
    product: Product,
    target_stock_days: int = 30,
) -> tuple[int, int, list[str]]:
    """Compute (raw_suggested_qty, bounded_order_qty, applied_constraints).

    Returns 0 if current stock already meets or exceeds target stock.
    Otherwise enforces supplier minimum_order_quantity and maximum_order_quantity.
    """
    target_stock = calculate_target_stock(product.daily_demand, target_stock_days)
    raw_suggested = max(0, target_stock - product.stock)
    if raw_suggested == 0:
        return 0, 0, []

    qty = raw_suggested
    constraints: list[str] = []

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

    return raw_suggested, qty, constraints


def calculate_order_quantity(product: Product, target_stock_days: int = 30) -> int:
    """Return deterministic bounded order quantity (never negative)."""
    _, qty, _ = calculate_order_quantity_with_details(product, target_stock_days)
    return qty


def build_recommendation(
    product: Product,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
) -> ProcurementRecommendation:
    """Build a structured procurement recommendation for a single product."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days

    safety_stock = calculate_safety_stock(product.daily_demand, ss_days)
    reorder_point = calculate_reorder_point(
        product.daily_demand, product.lead_time_days, ss_days
    )
    target_stock = calculate_target_stock(product.daily_demand, target_days)
    status, _ = classify_stock_status(product.stock, reorder_point)
    raw_qty, recommended_qty, constraints = calculate_order_quantity_with_details(
        product, target_days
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
        target_stock=target_stock,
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
) -> list[ProcurementRecommendation]:
    """Generate sorted reorder recommendations for all products at or below ROP."""
    settings = get_settings()
    ss_days = settings.safety_stock_days if safety_stock_days is None else safety_stock_days
    target_days = settings.target_stock_days if target_stock_days is None else target_stock_days

    recommendations: list[ProcurementRecommendation] = []
    for product in inventory:
        rop = calculate_reorder_point(product.daily_demand, product.lead_time_days, ss_days)
        _, needs_reorder = classify_stock_status(product.stock, rop)
        if not needs_reorder:
            continue
        rec = build_recommendation(product, ss_days, target_days)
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
    existing_orders: list[PurchaseOrder],
) -> bool:
    """Return True if an active (non-rejected) PO already exists for the product."""
    target_id = product_id.strip().upper()
    return any(
        order.product_id.strip().upper() == target_id
        and order.approval_status in ACTIVE_PO_STATUSES
        for order in existing_orders
    )


def draft_purchase_order(
    product: Product,
    quantity: Optional[int] = None,
    reason: Optional[str] = None,
    policy_references: Optional[list[str]] = None,
    existing_orders: Optional[list[PurchaseOrder]] = None,
    safety_stock_days: Optional[int] = None,
    target_stock_days: Optional[int] = None,
) -> PurchaseOrder:
    """Create a DRAFT PurchaseOrder using deterministic product pricing and bounds.

    Enforces duplicate active PO prevention and validates quantity bounds.
    """
    if existing_orders and has_active_purchase_order(product.product_id, existing_orders):
        raise DuplicatePurchaseOrderError(
            f"An active purchase order already exists for product '{product.product_id}'."
        )

    rec = build_recommendation(product, safety_stock_days, target_stock_days)
    order_qty = rec.recommended_quantity if quantity is None else quantity
    if isinstance(order_qty, bool) or order_qty <= 0:
        raise InventoryValidationError("Purchase order quantity must be greater than 0")
    if order_qty < product.minimum_order_quantity or order_qty > product.maximum_order_quantity:
        raise InventoryValidationError(
            f"Quantity {order_qty} outside supplier bounds "
            f"[{product.minimum_order_quantity}, {product.maximum_order_quantity}]"
        )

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
    """Export purchase orders to a flat CSV file."""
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
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for order in orders:
            row = order.model_dump(mode="json")
            row["policy_references"] = "; ".join(order.policy_references)
            writer.writerow(row)
    return path
```

---

### File: `tests/test_inventory.py`

```python
"""Unit tests for deterministic inventory loading, validation, and stock checks."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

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
    ProductNotFoundError,
    StockStatus,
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
    header = (
        "product_id,product_name,category,stock,daily_demand,lead_time_days,"
        "supplier,unit_cost,minimum_order_quantity,maximum_order_quantity"
    )
    path = _write_csv(tmp_path, header)
    with pytest.raises(InventoryValidationError, match="no product rows"):
        load_inventory(path)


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
    ],
)
def test_invalid_rows_raise_validation_error(tmp_path: Path, bad_row: str) -> None:
    header = (
        "product_id,product_name,category,stock,daily_demand,lead_time_days,"
        "supplier,unit_cost,minimum_order_quantity,maximum_order_quantity"
    )
    path = _write_csv(tmp_path, f"{header}\n{bad_row}")
    with pytest.raises(InventoryValidationError):
        load_inventory(path)


def test_duplicate_product_id_raises_validation_error(tmp_path: Path) -> None:
    header = (
        "product_id,product_name,category,stock,daily_demand,lead_time_days,"
        "supplier,unit_cost,minimum_order_quantity,maximum_order_quantity"
    )
    rows = (
        f"{header}\n"
        "SKU-1,Item A,Cat,10,5,3,Sup,10.00,5,50\n"
        "sku-1,Item B,Cat,15,5,3,Sup,12.00,5,50"
    )
    path = _write_csv(tmp_path, rows)
    with pytest.raises(InventoryValidationError, match="duplicate product_id"):
        load_inventory(path)
```

---

### File: `tests/test_procurement.py`

```python
"""Unit tests for deterministic procurement math, bounds, and PO drafting."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest

from src.inventory import get_product, load_inventory
from src.procurement import (
    calculate_order_quantity,
    calculate_order_quantity_with_details,
    calculate_reorder_point,
    calculate_safety_stock,
    calculate_target_stock,
    draft_purchase_order,
    export_purchase_orders_csv,
    export_purchase_orders_json,
    generate_procurement_recommendations,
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
    assert len(constraints2) == 1

    # Overstocked: stock >= target -> 0 (never negative, never bumped to MOQ)
    overstocked = _sample_product(stock=200, daily_demand=5)
    assert calculate_order_quantity(overstocked) == 0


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


def test_draft_purchase_order_and_duplicate_prevention() -> None:
    products = load_inventory()
    printer = get_product("SKU-102", inventory=products)

    po = draft_purchase_order(
        printer,
        policy_references=["Section 3: Reorder Thresholds"],
    )
    assert po.po_id.startswith("PO-")
    assert po.approval_status == ApprovalStatus.DRAFT
    assert po.quantity == 102
    assert po.unit_price == Decimal("145.00")
    assert po.total_amount == Decimal("14790.00")

    # Active DRAFT PO blocks duplicate creation for same product
    with pytest.raises(DuplicatePurchaseOrderError):
        draft_purchase_order(printer, existing_orders=[po])

    # Rejected PO does NOT block creating a replacement draft
    rejected_po = po.model_copy(update={"approval_status": ApprovalStatus.REJECTED})
    replacement = draft_purchase_order(printer, existing_orders=[rejected_po])
    assert replacement.po_id != po.po_id


def test_purchase_order_total_validation() -> None:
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


def test_export_purchase_orders_json_and_csv(tmp_path: Path) -> None:
    products = load_inventory()
    po = draft_purchase_order(
        get_product("SKU-103", inventory=products),
        policy_references=["Section 5: Emergency Procurement"],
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
    assert rows[0]["product_id"] == "SKU-103"
    assert rows[0]["policy_references"] == "Section 5: Emergency Procurement"
```

---

## Part 2: Actual Implemented Business Rules & Contracts

### 2. Intended Business Rules Confirmed by the Implementation
- **CSV Schema & Validation (`src/inventory.py`, `src/schemas.py`):**
  - Requires exact header presence for 10 columns: `product_id`, `product_name`, `category`, `stock`, `daily_demand`, `lead_time_days`, `supplier`, `unit_cost`, `minimum_order_quantity`, `maximum_order_quantity`.
  - Rejects missing files (`FileNotFoundError`), missing columns, empty CSVs (0 rows), blank/NaN cells, duplicate `product_id` values (case-insensitive), booleans, and fractional floats in integer columns (`stock`, `lead_time_days`, `minimum_order_quantity`, `maximum_order_quantity`).
  - `Product` enforces: non-empty stripped strings for identifiers/names/categories/suppliers; `stock >= 0`; `daily_demand > 0`; `lead_time_days > 0`; `unit_cost > 0`; `minimum_order_quantity >= 1`; `maximum_order_quantity >= minimum_order_quantity`.
- **Inventory Queries (`src/inventory.py`):**
  - `get_product()` performs case-insensitive lookup on `product_id` and raises `ProductNotFoundError` for blank or unknown IDs.
  - `search_products()` filters by substring match on `product_id` or `product_name`, exact case-insensitive match on `category` and `supplier`, and optional `StockStatus`.
  - `find_low_stock()` returns items needing reorder sorted by urgency (`OUT_OF_STOCK`, `LOW_STOCK`, `AT_REORDER_POINT`), then ascending `days_of_supply` (`round(stock / daily_demand, 2)`), then `product_id`.
  - `inventory_summary()` computes total SKUs, total stock units, total inventory valuation (`sum(unit_cost * stock)`), status counts, and sorted unique categories/suppliers.
- **Deterministic Procurement & PO Drafting (`src/procurement.py`):**
  - All calculations run deterministically in Python without LLM calls or API keys.
  - `generate_procurement_recommendations()` returns recommendations only for SKUs where `needs_reorder` is `True` and `recommended_quantity > 0`.
  - `draft_purchase_order()` creates a `PurchaseOrder` with a generated `PO-YYYYMMDD-<8HEX>` ID, validates quantity against `[minimum_order_quantity, maximum_order_quantity]` and `> 0`, computes `total_amount` deterministically, and checks for duplicate active POs when `existing_orders` is provided.
  - `export_purchase_orders_json()` and `export_purchase_orders_csv()` serialize PO lists to JSON and flat CSV.

### 3. Reorder Point and Order Quantity Formulas
- **Safety Stock (`calculate_safety_stock`):**
  $$\text{safety\_stock} = \lceil \text{Decimal}(\text{str}(\text{daily\_demand})) \times \text{Decimal}(\text{safety\_stock\_days}) \rceil$$
  Default `safety_stock_days = 3` (via `Settings.safety_stock_days` and function default).
- **Reorder Point (`calculate_reorder_point`):**
  $$\text{reorder\_point} = \lceil \text{Decimal}(\text{str}(\text{daily\_demand})) \times \text{Decimal}(\text{lead\_time\_days}) \rceil + \text{safety\_stock}$$
- **Target Stock (`calculate_target_stock`):**
  $$\text{target\_stock} = \lceil \text{Decimal}(\text{str}(\text{daily\_demand})) \times \text{Decimal}(\text{target\_stock\_days}) \rceil$$
  Default `target_stock_days = 30` (via `Settings.target_stock_days` and function default).
- **Order Quantity (`calculate_order_quantity_with_details`):**
  1. `raw_suggested = max(0, target_stock - product.stock)`
  2. If `raw_suggested == 0`, return `0` (never negative, no forced MOQ when already at/above target stock).
  3. Otherwise:
     - If `raw_suggested < minimum_order_quantity`, clamp up to `minimum_order_quantity`.
     - If resulting quantity `> maximum_order_quantity`, clamp down to `maximum_order_quantity`.

### 4. Reorder Trigger Threshold (`<=` vs `<` ROP)
- **Implemented trigger: `<= ROP` (`current_stock <= reorder_point`).**
- `classify_stock_status(current_stock, reorder_point)` assigns:
  - `current_stock == 0` -> `(StockStatus.OUT_OF_STOCK, True)`
  - `0 < current_stock < reorder_point` -> `(StockStatus.LOW_STOCK, True)`
  - `current_stock == reorder_point` -> `(StockStatus.AT_REORDER_POINT, True)`
  - `current_stock > reorder_point` -> `(StockStatus.HEALTHY, False)`
- Both `generate_procurement_recommendations()` and `find_low_stock()` (default `include_at_reorder_point=True`) trigger on `<= ROP`. Callers of `find_low_stock(..., include_at_reorder_point=False)` can opt into `< ROP` filtering.

### 5. Treatment of Safety Stock, Lead Time, On-Order, and Reserved Stock
- **Safety stock:** Included directly in `reorder_point` (`safety_stock_days = 3` by default, must be `>= 0`).
- **Lead time:** Required positive integer (`lead_time_days > 0`) per product; used directly in `reorder_point`.
- **On-order stock:** **Not implemented / not tracked.** Inventory position is evaluated solely against `product.stock`. Open POs prevent duplicate PO drafting via `has_active_purchase_order()`, rather than offsetting `target_stock - current_stock` with incoming PO quantities.
- **Reserved stock:** **Not implemented / not tracked.** `Product` has no `reserved_stock` or `allocated_stock` field; all `product.stock` is treated as available stock. Whether future phases add on-order or reserved stock adjustments is **unknown / not yet specified**.

### 6. MOQ, Pack-Size, and Quantity Rounding Rules
- **MOQ (`minimum_order_quantity`):** Integer `>= 1` per SKU. Enforced when `raw_suggested > 0` (raises order quantity up to MOQ) and when an explicit `quantity` is passed to `draft_purchase_order()`. Not applied when `raw_suggested == 0`.
- **Maximum Order Quantity (`maximum_order_quantity`):** Integer `>= minimum_order_quantity` per SKU. Caps `raw_suggested` and rejects explicit `draft_purchase_order()` overrides exceeding the cap.
- **Pack-size / case-lot rounding:** **Not implemented / unknown.** No `pack_size` or `order_multiple` field exists in `Product` or `inventory.csv`.
- **Quantity rounding:** Demand-based unit targets (`safety_stock`, lead-time demand in `reorder_point`, `target_stock`) convert `daily_demand` via `Decimal(str(daily_demand))` to avoid binary float drift and apply `math.ceil(...)` to produce whole integer units.

### 7. Currency Precision and Rounding
- All monetary values use `decimal.Decimal` quantized to `Decimal("0.01")` (`CURRENCY_QUANT`) with `ROUND_HALF_UP` via `quantize_currency()` in `src/schemas.py`.
- Enforced on:
  - `Product.unit_cost` (field validator `_parse_unit_cost`)
  - `ProcurementRecommendation.estimated_total_cost`
  - `InventorySummary.total_inventory_value`
  - `PurchaseOrder.unit_price` and `PurchaseOrder.total_amount` (field validator `_quantize_money` + model validator `_verify_total_amount` asserting `total_amount == quantize_currency(unit_price * Decimal(quantity))`).

### 8. Duplicate PO Definition and Statuses Considered Open
- **Duplicate PO Definition (`src/procurement.py`):** `has_active_purchase_order(product_id, existing_orders)` matches `order.product_id.strip().upper() == product_id.strip().upper()` against `ACTIVE_PO_STATUSES`.
- **Statuses Considered Open (`ACTIVE_PO_STATUSES`):**
  - `ApprovalStatus.DRAFT`
  - `ApprovalStatus.PENDING_APPROVAL`
  - `ApprovalStatus.REVISION_REQUESTED`
  - `ApprovalStatus.APPROVED`
- **Status Allowing Replacement PO:** `ApprovalStatus.REJECTED`.
- **Current Scope & Known Review Question:** In Phase 1, `draft_purchase_order()` only checks an in-memory `existing_orders` list supplied by the caller; cross-session persistent PO lookup is not yet implemented. Also, keeping `APPROVED` in `ACTIVE_PO_STATUSES` assumes an approved PO remains open until stock is replenished above ROP (or fulfilled POs are archived/excluded from active queries); whether an `APPROVED` status should instead transition to a separate `FULFILLED`/`CLOSED` state later is **an open question for review**.

### 9. Approval Requirements (Implemented vs. Unknown)
- **Implemented in Phase 1:**
  - `draft_purchase_order()` hardcodes `approval_status = ApprovalStatus.DRAFT`.
  - No function in Phase 1 transitions a PO to `APPROVED`, submits orders, or communicates with suppliers.
  - `src/schemas.py` defines shared contract types `ApprovalStatus`, `ApprovalDecisionRequest`, and `AuditLogEntry`, but no state-machine transitions or persistence exist yet.
- **Not Implemented / Unknown in Phase 1:**
  - Budget approval thresholds, role-based approver permissions, emergency procurement overrides, and policy-driven approval rules (these depend on `policies/procurement_policy.txt` in Phase 2 and `src/approval.py` in Phase 3, and are **unknown/unimplemented** in Phase 1).

---

## Part 3: Planned Architecture (PLANNED — NOT YET IMPLEMENTED)

> [!NOTE]
> Everything in Part 3 describes **planned** Phase 2–3 work derived from the project specification and the placeholder config/schema contracts in `src/config.py` and `src/schemas.py`. **None of the components below exist in code yet.**

### 10. Planned LangGraph Tools, Nodes, Persistence, and Human Approval Design
- **Planned Agent Tools (`src/tools.py` — NOT IMPLEMENTED):**
  - `inventory_lookup`, `stock_status`, `reorder_point_calculator`, `low_stock_detector`, `order_quantity_calculator`, `supplier_lookup`, `policy_search`, `purchase_order_drafter`.
  - Intended to wrap the deterministic Python functions in `src/inventory.py`, `src/procurement.py`, and planned `src/rag.py` with validated Pydantic arguments so the LLM never invents prices, quantities, or supplier names.
- **Planned LangGraph State & Workflow (`src/graph.py`, `src/agent.py` — NOT IMPLEMENTED):**
  - Planned typed state fields: `user_request`, `inventory_results`, `low_stock_products`, `policy_context`, `recommendations`, `purchase_order_drafts`, `approval_status`, `messages`, `errors`.
  - Planned flow: `Request Analysis -> Inventory Inspection -> Low Stock Detection -> Policy Retrieval -> Recommendation -> PO Draft -> Human Approval Interrupt -> Approve / Reject / Revise -> Audit Logging -> Final Response`.
  - Conditional routing planned so informational queries do not draft POs, and circular graph loops are prevented. Exact LangGraph node signatures and conditional edge predicates are **TBD in Phase 3**.
- **Planned Persistence (`src/config.py` targets — NOT IMPLEMENTED):**
  - `CHROMA_PERSIST_DIR` (`./storage/chroma`) for persistent policy vector embeddings (Phase 2).
  - `CHECKPOINT_DB` (`./storage/checkpoints.sqlite`) for persistent LangGraph thread state & interrupt/resume (Phase 3; exact SQLite checkpointer package/setup **TBD after compatibility check**).
  - `AUDIT_DB_PATH` (`./storage/audit.sqlite`) for persistent `AuditLogEntry` records and local PO storage (Phase 3; exact table schema **TBD in Phase 3**).
- **Planned Human-in-the-Loop Approval (`src/approval.py` — NOT IMPLEMENTED):**
  - Mandatory LangGraph interrupt before any PO leaves `DRAFT`/`PENDING_APPROVAL`.
  - Thread-based resume using `ApprovalDecisionRequest` (`APPROVE`, `REJECT`, `REVISE`).
  - Planned guards against duplicate approvals, invalid state transitions (e.g., approving a `REJECTED` order), invalid `thread_id`, and LLM-generated prompt-injection bypasses. Exact transition table and revision-loop limits are **TBD in Phase 3**.
