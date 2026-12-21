# Level 6.0a — System 6: Deterministic Pricing (`system6/pricing.py`)

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.0a — System 6: Deterministic Cost, Floor & Margin Pricing`
- **Strict Prerequisites:** `L1.1` (Pydantic v2)
- **Exact Source Scope:** `system6/pricing.py` (Lines 1–108) — `PRICING_ASSUMPTIONS_VERSION`, `CostBreakdownInput`, `PricingSummary`, `BulkTier`, `calculate_pricing`, `calculate_bulk_tiers`, `validate_price_band`
- **What You Will Own After This Level:**
  - Explain why pricing uses pure arithmetic (`recommended = min_sustainable / (1 - margin)`) rather than LLM guessing.
  - Distinguish **markup** vs **gross margin** math and verify bulk tiers never dip below cost floor.
  - Trace `validate_price_band` enforcement inside `ArtisanListingPayload`.

### Section 2: Plain-English Mental Model (Zero Jargon First)
Never ask a poet (an LLM) to do an accountant's job. If a weaver spends ₹800 on silk, ₹500 on labor, ₹100 on packaging, and ₹100 on overhead, their break-even floor is **₹1,500**. If they want a **25% gross margin** (keep 25% of the selling price), multiplying by `1.25` gives `₹1,875` — which is *wrong* (only a 20% gross margin!). Dividing by `1 - 0.25 = 0.75` gives **₹2,000**, where `₹500 / ₹2,000 = 25%` exactly.

*What breaks without it:* Artisans accidentally underprice handmade goods below break-even cost, or AI hallucinates impossible prices (`floor > fair`).

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Gross Margin vs Markup:** `gross_margin = (price - cost) / price`, so solving for `price` yields `price = cost / (1 - margin)`. Note `desired_margin_pct < 95.0` prevents division by zero (`1 - 1.0 = 0`) or absurd prices.
- **Pydantic `@property` helpers:** `minimum_sustainable_price` and `recommended_price` expose clean aliases without duplicating fields in serialized JSON.
- **Floor Clamping (`max(min_sustainable, raw_price)`):** Bulk discounts (`10%`, `18%`) are clamped so a seller never loses money on large wholesale orders.

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Input (`CostBreakdownInput`):** `material_cost_inr >= 0`, `labor_cost_inr >= 0`, `packaging_cost_inr >= 0`, `overhead_cost_inr >= 0`, `other_selling_expense_inr >= 0`, `0 <= desired_margin_pct < 95`.
- **Output (`PricingSummary`):** `assumptions_version` (`"pricing_rules_v1"`), `total_production_cost_inr`, `minimum_sustainable_price_inr`, `recommended_price_inr`, `expected_profit_inr`, `gross_margin_pct`, `breakdown`.
- **Optional Output (`List[BulkTier]`):** `min_qty >= 1`, `unit_price_inr > 0`, `0 <= discount_pct < 100`.

### Section 5: Exhaustive Block-by-Block Code Walkthrough
- **Lines 15–48 (Models):** Defines `PRICING_ASSUMPTIONS_VERSION = "pricing_rules_v1"` for auditability. Constraints (`ge=0.0`, `lt=95.0`, `gt=0.0`) reject negative costs and division-by-zero margins at schema validation time.
- **Lines 51–79 (`calculate_pricing`):** Sums the 4 production costs → `total_prod`, adds `other_selling_expense_inr` → `min_sustainable`, divides by `1.0 - desired_margin_pct / 100.0` → `recommended`, computes `expected_profit` and realized `gross_margin` (with a `> 0` guard when all costs are zero). Rounds each figure to 2 decimal places (`paise`).
- **Lines 82–100 (`calculate_bulk_tiers`):** Keeps bulk tiers strictly **separate** from the core listing flow. Defaults to `(1, 0%), (10, 10%), (50, 18%)`. Clamps `safe_price = max(minimum_sustainable_price_inr, raw_price)` and recomputes the **effective** discount so UI never displays a misleading discount % after clamping.
- **Lines 103–108 (`validate_price_band`):** Raises `ValueError` unless `floor_price <= fair_price <= premium_price`.

### Section 6: Step-by-Step Concrete Dry-Run Trace Table
| Step | Line(s) | Expression | Value | Why |
|---|---|---|---|---|
| 1 | 58–64 | `800 + 500 + 100 + 100` | `total_prod = 1500.0` | Total production cost |
| 2 | 65 | `1500.0 + 0.0` | `min_sustainable = 1500.0` | Break-even floor |
| 3 | 66–67 | `1500.0 / (1 - 0.25)` | `recommended = 2000.0` | Exact 25% gross margin |
| 4 | 68–69 | `2000 - 1500`, `500/2000*100` | `profit = 500.0`, `margin = 25.0%` | Realized profit check |
| 5 (Bulk) | 93–95 | `2000 * 0.82` = `1640.0` | `1640.0 >= 1500.0` (`18%`) | Above floor |
| 6 (Edge) | 93–95 | If `margin=10%` (`rec=1666.67`) & `disc=18%` (`1366.67`) | Clamped to `1500.0` (`effective_disc=10.0%`) | Prevents selling at a loss |

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1` (Pydantic).
- **Who Uses This Brick Next:** `system5/catalogue_builder.py` (`L6.0b`), `api/schemas.py` (`L6.1`), `api/server.py` (`L6.6b`), `eval/test_phase1_phase2_phase3.py` (`L6.14b`).

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why deterministic rules vs ML pricing?** No historical sales transactions exist yet; deterministic cost-plus guarantees transparent, explainable floors.
- **Brutally Honest Code Audit:**
  1. Uses binary `float` rather than `Decimal` — fine for rounded INR estimates, but exact tax/GST/settlement ledgers must migrate to `Decimal` or integer paise.
  2. Does not yet include marketplace commission, shipping, or GST breakdown fields separately.
- **2 MNC Interview Questions & Strong Answers:**
  - *Q1: Why recompute `effective_disc` after clamping `safe_price`?* **A:** If a 18% bulk discount is clamped at the cost floor to avoid a loss, showing "18% off" would lie to both buyer and seller.
  - *Q2: Why reject `desired_margin_pct >= 95`?* **A:** Gross margin approaches 100% asymptotically (`1/(1-m) -> infinity`); capping at `< 95` avoids numeric blow-up and absurd prices.

### Section 9: Hands-On Break-It & Rebuild-It Lab
- **Break-It Experiment:** Pass `CostBreakdownInput(material_cost_inr=1000, desired_margin_pct=99)` and observe Pydantic's `ValidationError`.
- **Rebuild-From-Scratch Target:** `calculate_bulk_tiers` (`lines 82–100`).

### Section 10: Mastery Check
1. If cost is ₹1,500 and desired gross margin is 25%, why is ₹1,875 wrong?
   <details><summary>Reveal Answer</summary>₹1,875 is a 25% markup (`375/1500`), which yields only a 20% gross margin (`375/1875`). Exact 25% gross margin is `1500 / 0.75 = ₹2,000`.</details>
2. What happens when `recommended == 0` (all costs `0`)?
   <details><summary>Reveal Answer</summary>Line 69 checks `if recommended > 0 else 0.0`, returning `gross_margin_pct = 0.0` cleanly without `ZeroDivisionError`.</details>
3. What prevents `floor_price=500, fair_price=400, premium_price=600` from saving?
   <details><summary>Reveal Answer</summary>`validate_price_band` raises `ValueError`, surfaced by `ArtisanListingPayload` as HTTP `422 Unprocessable Content`.</details>

