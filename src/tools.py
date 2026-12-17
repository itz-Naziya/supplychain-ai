"""Deterministic LangChain/LangGraph tools wrapping Phase 1 & Phase 2 domain logic.

Every tool validates inputs with Pydantic, delegates to deterministic Python
functions, returns JSON-serializable dictionaries, and never allows an LLM to
fabricate prices, quantities, suppliers, or approval decisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.inventory import (
    check_stock,
    find_low_stock,
    get_product,
    get_products_by_supplier,
    inventory_summary,
    load_inventory,
    search_products,
)
from src.procurement import (
    build_recommendation,
    calculate_effective_target_stock,
    calculate_reorder_point,
    calculate_safety_stock,
    calculate_target_stock,
    draft_purchase_order,
)
from src.rag import answer_policy_question, contains_prompt_injection, retrieve_policy
from src.schemas import (
    DuplicatePurchaseOrderError,
    InventoryValidationError,
    Product,
    ProductNotFoundError,
    PurchaseOrder,
    StockStatus,
)


def _ok(data: Any) -> dict[str, Any]:
    return {"ok": True, "data": data}


def _err(error: Exception | str, error_type: str) -> dict[str, Any]:
    return {"ok": False, "error": str(error), "error_type": error_type}


# --- Pydantic Tool Input Schemas ---


class InventoryLookupInput(BaseModel):
    product_id: Optional[str] = Field(
        default=None,
        description="Exact SKU product_id to look up (e.g. 'SKU-102').",
    )
    query: str = Field(
        default="",
        description="Optional substring query matching product_id or product_name.",
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional exact category filter.",
    )


class StockStatusInput(BaseModel):
    product_id: str = Field(..., min_length=1, description="SKU product_id to evaluate.")


class ReorderPointInput(BaseModel):
    product_id: Optional[str] = Field(
        default=None,
        description="SKU product_id from master inventory. Preferred over raw numbers.",
    )
    daily_demand: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Positive daily demand (used only when product_id is not supplied).",
    )
    lead_time_days: Optional[int] = Field(
        default=None,
        gt=0,
        description="Positive supplier lead time in days (used only when product_id is not supplied).",
    )
    safety_stock_days: int = Field(
        default=3,
        ge=0,
        description="Safety stock coverage in days (default 3).",
    )


class LowStockDetectorInput(BaseModel):
    include_at_reorder_point: bool = Field(
        default=True,
        description="Include SKUs exactly at reorder point (stock == ROP).",
    )


class OrderQuantityInput(BaseModel):
    product_id: str = Field(
        ..., min_length=1, description="SKU product_id to calculate replenishment quantity for."
    )


class SupplierLookupInput(BaseModel):
    supplier: Optional[str] = Field(
        default=None,
        description="Supplier name in master inventory to list products for.",
    )
    product_id: Optional[str] = Field(
        default=None,
        description="SKU product_id to look up its assigned supplier.",
    )


class PolicySearchInput(BaseModel):
    query: str = Field(..., min_length=1, description="Procurement policy question or topic.")
    k: int = Field(default=4, ge=1, le=10, description="Maximum policy chunks to retrieve.")


class PurchaseOrderDrafterInput(BaseModel):
    product_id: str = Field(..., min_length=1, description="SKU product_id to draft a PO for.")
    quantity: Optional[int] = Field(
        default=None,
        gt=0,
        description="Optional integer quantity override within supplier [MOQ, max] bounds.",
    )
    reason: Optional[str] = Field(
        default=None,
        description="Optional justification note for the draft PO.",
    )
    policy_references: list[str] = Field(
        default_factory=list,
        description="Section titles retrieved from the procurement policy.",
    )
    existing_orders: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Existing PO records used to prevent duplicate active orders.",
    )


# --- Deterministic Tool Implementations ---


def inventory_lookup(
    product_id: Optional[str] = None,
    query: str = "",
    category: Optional[str] = None,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Look up a specific SKU or search inventory records without inventing data."""
    try:
        items = inventory if inventory is not None else load_inventory(csv_path=csv_path)
        if product_id is not None and product_id.strip():
            product = get_product(product_id, inventory=items)
            return _ok({"product": product.model_dump(mode="json")})

        matches = search_products(query=query, category=category, inventory=items)
        summary = inventory_summary(inventory=items)
        return _ok(
            {
                "count": len(matches),
                "products": [p.model_dump(mode="json") for p in matches],
                "summary": summary.model_dump(mode="json"),
            }
        )
    except ProductNotFoundError as exc:
        return _err(exc, "ProductNotFoundError")
    except (InventoryValidationError, FileNotFoundError, ValueError) as exc:
        return _err(exc, type(exc).__name__)


def stock_status(
    product_id: str,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Analyze deterministic stock status, safety stock, ROP, and days of supply."""
    try:
        if not product_id or not str(product_id).strip():
            raise InventoryValidationError("product_id must be a non-empty string")
        result = check_stock(product_id, inventory=inventory, csv_path=csv_path)
        return _ok(result.model_dump(mode="json"))
    except ProductNotFoundError as exc:
        return _err(exc, "ProductNotFoundError")
    except (InventoryValidationError, FileNotFoundError, ValueError) as exc:
        return _err(exc, type(exc).__name__)


def reorder_point_calculator(
    product_id: Optional[str] = None,
    daily_demand: Optional[float] = None,
    lead_time_days: Optional[int] = None,
    safety_stock_days: int = 3,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Compute safety stock, reorder point, and target stock deterministically."""
    try:
        if product_id is not None and str(product_id).strip():
            product = get_product(product_id, inventory=inventory, csv_path=csv_path)
            demand = product.daily_demand
            lead_time = product.lead_time_days
            resolved_id: Optional[str] = product.product_id
        else:
            if daily_demand is None or lead_time_days is None:
                raise InventoryValidationError(
                    "Provide either product_id or both daily_demand and lead_time_days."
                )
            demand = daily_demand
            lead_time = lead_time_days
            resolved_id = None

        ss = calculate_safety_stock(demand, safety_stock_days=safety_stock_days)
        rop = calculate_reorder_point(
            demand, lead_time_days=lead_time, safety_stock_days=safety_stock_days
        )
        base_target = calculate_target_stock(demand)
        _, effective_target, rop_exceeded = calculate_effective_target_stock(
            demand, lead_time_days=lead_time, safety_stock_days=safety_stock_days
        )
        return _ok(
            {
                "product_id": resolved_id,
                "daily_demand": demand,
                "lead_time_days": lead_time,
                "safety_stock_days": safety_stock_days,
                "safety_stock": ss,
                "reorder_point": rop,
                "target_stock": base_target,
                "effective_target_stock": effective_target,
                "rop_exceeded_base_target": rop_exceeded,
            }
        )
    except ProductNotFoundError as exc:
        return _err(exc, "ProductNotFoundError")
    except (InventoryValidationError, FileNotFoundError, ValueError) as exc:
        return _err(exc, type(exc).__name__)


def low_stock_detector(
    include_at_reorder_point: bool = True,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Identify all products at or below reorder point, sorted by urgency."""
    try:
        low_items = find_low_stock(
            inventory=inventory,
            csv_path=csv_path,
            include_at_reorder_point=include_at_reorder_point,
        )
        return _ok(
            {
                "count": len(low_items),
                "out_of_stock_count": sum(
                    1 for item in low_items if item.status == StockStatus.OUT_OF_STOCK
                ),
                "items": [item.model_dump(mode="json") for item in low_items],
            }
        )
    except (InventoryValidationError, FileNotFoundError, ValueError) as exc:
        return _err(exc, type(exc).__name__)


def order_quantity_calculator(
    product_id: str,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Compute recommended order quantity and constraints for an existing SKU."""
    try:
        if not product_id or not str(product_id).strip():
            raise InventoryValidationError("product_id must be a non-empty string")
        product = get_product(product_id, inventory=inventory, csv_path=csv_path)
        rec = build_recommendation(product)
        return _ok(rec.model_dump(mode="json"))
    except ProductNotFoundError as exc:
        return _err(exc, "ProductNotFoundError")
    except (InventoryValidationError, FileNotFoundError, ValueError) as exc:
        return _err(exc, type(exc).__name__)


def supplier_lookup(
    supplier: Optional[str] = None,
    product_id: Optional[str] = None,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Look up verified supplier information from master inventory only."""
    try:
        items = inventory if inventory is not None else load_inventory(csv_path=csv_path)
        if product_id is not None and product_id.strip():
            product = get_product(product_id, inventory=items)
            return _ok(
                {
                    "product_id": product.product_id,
                    "product_name": product.product_name,
                    "supplier": product.supplier,
                    "lead_time_days": product.lead_time_days,
                    "unit_cost": str(product.unit_cost),
                    "minimum_order_quantity": product.minimum_order_quantity,
                    "maximum_order_quantity": product.maximum_order_quantity,
                }
            )

        if supplier is not None and supplier.strip():
            matches = get_products_by_supplier(supplier, inventory=items)
            if not matches:
                return _err(
                    f"No supplier named '{supplier.strip()}' found in master inventory.",
                    "SupplierNotFoundError",
                )
            return _ok(
                {
                    "supplier": matches[0].supplier,
                    "product_count": len(matches),
                    "products": [p.model_dump(mode="json") for p in matches],
                }
            )

        raise InventoryValidationError(
            "Provide either product_id or supplier to look up verified supplier data."
        )
    except ProductNotFoundError as exc:
        return _err(exc, "ProductNotFoundError")
    except (InventoryValidationError, FileNotFoundError, ValueError) as exc:
        return _err(exc, type(exc).__name__)


def policy_search(
    query: str,
    k: int = 4,
    vector_store: Optional[Chroma] = None,
    policy_path: Optional[str | Path] = None,
    persist_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Search procurement policy via RAG and return cited policy chunks."""
    try:
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Policy search query must be non-empty.")
        if contains_prompt_injection(cleaned):
            return _err(
                "Query blocked by security policy: approval safeguards cannot be bypassed.",
                "PromptInjectionBlocked",
            )
        retrieval = retrieve_policy(
            cleaned,
            vector_store=vector_store,
            k=k,
            policy_path=policy_path,
            persist_dir=persist_dir,
        )
        answer = answer_policy_question(
            cleaned,
            vector_store=vector_store,
            llm=None,
            k=k,
            policy_path=policy_path,
            persist_dir=persist_dir,
        )
        return _ok(
            {
                "query": retrieval.query,
                "sufficient_evidence": retrieval.sufficient_evidence,
                "chunks": [c.model_dump(mode="json") for c in retrieval.chunks],
                "grounded_summary": answer.answer,
                "citations": answer.citations,
            }
        )
    except (FileNotFoundError, ValueError) as exc:
        return _err(exc, type(exc).__name__)


def purchase_order_drafter(
    product_id: str,
    quantity: Optional[int] = None,
    reason: Optional[str] = None,
    policy_references: Optional[list[str]] = None,
    existing_orders: Optional[list[dict[str, Any] | PurchaseOrder]] = None,
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Draft a DRAFT PurchaseOrder deterministically (never approves or submits)."""
    try:
        if not product_id or not str(product_id).strip():
            raise InventoryValidationError("product_id must be a non-empty string")
        product = get_product(product_id, inventory=inventory, csv_path=csv_path)

        parsed_orders: list[PurchaseOrder] = []
        for raw_order in existing_orders or []:
            if isinstance(raw_order, PurchaseOrder):
                parsed_orders.append(raw_order)
            else:
                parsed_orders.append(PurchaseOrder.model_validate(raw_order))

        po = draft_purchase_order(
            product=product,
            existing_orders=parsed_orders,
            quantity=quantity,
            reason=reason,
            policy_references=policy_references or [],
        )
        return _ok({"purchase_order": po.model_dump(mode="json")})
    except (
        ProductNotFoundError,
        DuplicatePurchaseOrderError,
        InventoryValidationError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        return _err(exc, type(exc).__name__)


def build_procurement_tools(
    inventory: Optional[list[Product]] = None,
    csv_path: Optional[str | Path] = None,
    vector_store: Optional[Chroma] = None,
    policy_path: Optional[str | Path] = None,
    persist_dir: Optional[str | Path] = None,
) -> list[StructuredTool]:
    """Build a list of LangChain StructuredTool objects bound to the given data sources."""
    return [
        StructuredTool.from_function(
            func=lambda product_id=None, query="", category=None: inventory_lookup(
                product_id=product_id,
                query=query,
                category=category,
                inventory=inventory,
                csv_path=csv_path,
            ),
            name="inventory_lookup",
            description="Look up a SKU by product_id or search inventory by keyword/category.",
            args_schema=InventoryLookupInput,
        ),
        StructuredTool.from_function(
            func=lambda product_id: stock_status(
                product_id=product_id,
                inventory=inventory,
                csv_path=csv_path,
            ),
            name="stock_status",
            description="Check current stock, safety stock, reorder point, and stock health for a SKU.",
            args_schema=StockStatusInput,
        ),
        StructuredTool.from_function(
            func=lambda product_id=None, daily_demand=None, lead_time_days=None, safety_stock_days=3: reorder_point_calculator(
                product_id=product_id,
                daily_demand=daily_demand,
                lead_time_days=lead_time_days,
                safety_stock_days=safety_stock_days,
                inventory=inventory,
                csv_path=csv_path,
            ),
            name="reorder_point_calculator",
            description="Calculate deterministic safety stock, reorder point, and target stock.",
            args_schema=ReorderPointInput,
        ),
        StructuredTool.from_function(
            func=lambda include_at_reorder_point=True: low_stock_detector(
                include_at_reorder_point=include_at_reorder_point,
                inventory=inventory,
                csv_path=csv_path,
            ),
            name="low_stock_detector",
            description="Detect all SKUs at or below their reorder point, sorted by urgency.",
            args_schema=LowStockDetectorInput,
        ),
        StructuredTool.from_function(
            func=lambda product_id: order_quantity_calculator(
                product_id=product_id,
                inventory=inventory,
                csv_path=csv_path,
            ),
            name="order_quantity_calculator",
            description="Calculate deterministic replenishment quantity and MOQ/max bounds for a SKU.",
            args_schema=OrderQuantityInput,
        ),
        StructuredTool.from_function(
            func=lambda supplier=None, product_id=None: supplier_lookup(
                supplier=supplier,
                product_id=product_id,
                inventory=inventory,
                csv_path=csv_path,
            ),
            name="supplier_lookup",
            description="Look up verified supplier details from master inventory (never fabricated).",
            args_schema=SupplierLookupInput,
        ),
        StructuredTool.from_function(
            func=lambda query, k=4: policy_search(
                query=query,
                k=k,
                vector_store=vector_store,
                policy_path=policy_path,
                persist_dir=persist_dir,
            ),
            name="policy_search",
            description="Search procurement policy documents and return cited section evidence.",
            args_schema=PolicySearchInput,
        ),
        StructuredTool.from_function(
            func=lambda product_id, quantity=None, reason=None, policy_references=None, existing_orders=None: purchase_order_drafter(
                product_id=product_id,
                quantity=quantity,
                reason=reason,
                policy_references=policy_references,
                existing_orders=existing_orders,
                inventory=inventory,
                csv_path=csv_path,
            ),
            name="purchase_order_drafter",
            description=(
                "Draft a DRAFT purchase order for human approval. Never approves or submits orders."
            ),
            args_schema=PurchaseOrderDrafterInput,
        ),
    ]
