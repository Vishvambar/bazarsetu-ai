"""
BazarSetu V3.0 - System 6 Deterministic Pricing Intelligence.

Pure arithmetic cost, minimum sustainable price, margin, and optional
bulk-tier calculations (no LLM arithmetic).
"""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


PRICING_ASSUMPTIONS_VERSION = "pricing_rules_v1"


class CostBreakdownInput(BaseModel):
    material_cost_inr: float = Field(..., ge=0.0)
    labor_cost_inr: float = Field(default=0.0, ge=0.0)
    packaging_cost_inr: float = Field(default=0.0, ge=0.0)
    overhead_cost_inr: float = Field(default=0.0, ge=0.0)
    other_selling_expense_inr: float = Field(default=0.0, ge=0.0)
    desired_margin_pct: float = Field(default=20.0, ge=0.0, lt=95.0)


class PricingSummary(BaseModel):
    assumptions_version: str = PRICING_ASSUMPTIONS_VERSION
    total_production_cost_inr: float
    minimum_sustainable_price_inr: float
    recommended_price_inr: float
    expected_profit_inr: float
    gross_margin_pct: float
    breakdown: CostBreakdownInput

    @property
    def minimum_sustainable_price(self) -> float:
        return self.minimum_sustainable_price_inr

    @property
    def recommended_price(self) -> float:
        return self.recommended_price_inr


class BulkTier(BaseModel):
    min_qty: int = Field(..., ge=1)
    unit_price_inr: float = Field(..., gt=0.0)
    discount_pct: float = Field(..., ge=0.0, lt=100.0)


def calculate_pricing(cost_input: CostBreakdownInput) -> PricingSummary:
    """
    Deterministic cost & margin calculation:
      total_production_cost = material + labor + packaging + overhead
      minimum_sustainable_price = total_production_cost + other_selling_expense
      recommended_price = minimum_sustainable_price / (1 - desired_margin_pct / 100)
    """
    total_prod = round(
        cost_input.material_cost_inr
        + cost_input.labor_cost_inr
        + cost_input.packaging_cost_inr
        + cost_input.overhead_cost_inr,
        2,
    )
    min_sustainable = round(total_prod + cost_input.other_selling_expense_inr, 2)
    divisor = 1.0 - (cost_input.desired_margin_pct / 100.0)
    recommended = round(min_sustainable / divisor, 2)
    expected_profit = round(recommended - min_sustainable, 2)
    gross_margin = round((expected_profit / recommended) * 100.0, 2) if recommended > 0 else 0.0

    return PricingSummary(
        assumptions_version=PRICING_ASSUMPTIONS_VERSION,
        total_production_cost_inr=total_prod,
        minimum_sustainable_price_inr=min_sustainable,
        recommended_price_inr=recommended,
        expected_profit_inr=expected_profit,
        gross_margin_pct=gross_margin,
        breakdown=cost_input,
    )


def calculate_bulk_tiers(
    unit_price_inr: float,
    minimum_sustainable_price_inr: float,
    tier_discounts: List[tuple[int, float]] | None = None,
) -> List[BulkTier]:
    """
    Optional bulk tier suggestions kept separate from the minimum listing flow.
    Never suggests a unit price below minimum_sustainable_price_inr.
    """
    tiers_cfg = tier_discounts if tier_discounts is not None else [(1, 0.0), (10, 10.0), (50, 18.0)]
    results: List[BulkTier] = []
    for min_qty, disc_pct in tiers_cfg:
        raw_price = round(unit_price_inr * (1.0 - disc_pct / 100.0), 2)
        safe_price = max(minimum_sustainable_price_inr, raw_price)
        effective_disc = round((1.0 - (safe_price / unit_price_inr)) * 100.0, 2) if unit_price_inr > 0 else 0.0
        results.append(
            BulkTier(min_qty=min_qty, unit_price_inr=safe_price, discount_pct=max(0.0, effective_disc))
        )
    return results


def validate_price_band(floor_price: float, fair_price: float, premium_price: float) -> None:
    if not (floor_price <= fair_price <= premium_price):
        raise ValueError(
            f"Invalid price band: floor_price ({floor_price}) <= fair_price ({fair_price}) "
            f"<= premium_price ({premium_price}) is required."
        )

