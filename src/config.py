"""Application configuration and authoritative budget-tier policy loader.

Loads settings from environment variables and `.env` while keeping
deterministic inventory and procurement features usable without API keys.
"""

from __future__ import annotations

import re
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TIER1_POLICY_RE = re.compile(r"Tier\s+1\s*\(Up\s+to\s+\$([\d,]+(?:\.\d{2})?)\)", re.IGNORECASE)
TIER2_POLICY_RE = re.compile(
    r"Tier\s+2\s*\(\$([\d,]+(?:\.\d{2})?)\s+to\s+\$([\d,]+(?:\.\d{2})?)\)",
    re.IGNORECASE,
)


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
    review_period_days: int = Field(default=7, ge=1)
    tier1_max_amount: Decimal = Field(default=Decimal("1000.00"), gt=Decimal("0"))
    tier2_max_amount: Decimal = Field(default=Decimal("10000.00"), gt=Decimal("0"))

    def resolve_path(self, path_value: Path) -> Path:
        """Resolve relative paths against the repository root."""
        if path_value.is_absolute():
            return path_value
        return (PROJECT_ROOT / path_value).resolve()


def load_budget_tier_thresholds(
    policy_path: Optional[Path] = None,
) -> tuple[Decimal, Decimal]:
    """Read authoritative budget-tier limits from policy text, failing closed on corruption."""
    settings = get_settings()
    path = Path(policy_path) if policy_path is not None else settings.policy_path
    if not path.exists():
        raise FileNotFoundError(
            f"Authoritative procurement policy file not found: {path}"
        )

    text = path.read_text(encoding="utf-8")
    m1 = TIER1_POLICY_RE.search(text)
    m2 = TIER2_POLICY_RE.search(text)
    if not m1 or not m2:
        raise ValueError(
            f"Procurement policy '{path}' is missing valid Tier 1 / Tier 2 budget thresholds."
        )

    tier1_max = Decimal(m1.group(1).replace(",", ""))
    tier2_max = Decimal(m2.group(2).replace(",", ""))
    if tier1_max <= Decimal("0") or tier2_max <= tier1_max:
        raise ValueError(
            f"Invalid policy budget tier thresholds: tier1={tier1_max}, tier2={tier2_max}"
        )
    return tier1_max, tier2_max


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
