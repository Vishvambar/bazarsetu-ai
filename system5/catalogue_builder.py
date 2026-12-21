"""
BazarSetu V3.0 - System 5 Minimal Catalogue Draft Builder & Local Listing Gate.

Constructs an editable, provenance-preserving CatalogueDraft directly from
verified System 4 multimodal data (plus optional System 1 studio image URL),
applies seller corrections without leaving stale data, and gates local listing
save behind:
  1. All required fields present and valid
  2. Zero unresolved high-severity contradictions
  3. Explicit seller approval matching the current draft_version

Note: Saving locally produces status="LOCAL_LISTING_SAVED" (NOT external ONDC
confirmation). External Beckn submission is a separate future adapter.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from config import CONFIG
from core.product_master import resolve_within_base
from system4.schemas import ContradictionRecord, MultimodalProductRecord, ProvenanceSource
from system6.pricing import CostBreakdownInput, PricingSummary, calculate_pricing


REQUIRED_DRAFT_FIELDS = (
    "product_name",
    "category",
    "domain_code",
    "description_en",
    "final_price_inr",
)


class PublishGateError(ValueError):
    """Raised when a draft cannot be saved as an approved local listing."""

    def __init__(self, blockers: List[str]):
        self.blockers = list(blockers)
        super().__init__("; ".join(blockers))


class CatalogueDraft(BaseModel):
    product_id: str
    seller_id: str = "default_seller"
    draft_version: int = 1
    status: str = "DRAFT"  # "DRAFT" | "APPROVED_LOCAL" | "LOCAL_LISTING_SAVED"
    product_name: Optional[str] = None
    description_en: Optional[str] = None
    category: Optional[str] = None
    domain_code: Optional[str] = None
    primary_color: Optional[str] = None
    materials: List[str] = Field(default_factory=list)
    dimensions: Optional[str] = None
    weight_or_quantity: Optional[Any] = None
    certification_seals: List[str] = Field(default_factory=list)
    studio_image_url: Optional[str] = None
    final_price_inr: Optional[float] = Field(default=None, gt=0)
    pricing: Optional[PricingSummary] = None
    field_provenance: Dict[str, str] = Field(default_factory=dict)
    unresolved_conflicts: List[ContradictionRecord] = Field(default_factory=list)
    missing_required_fields: List[str] = Field(default_factory=list)
    seller_approved_version: Optional[int] = None
    seller_approved_at_iso: Optional[str] = None
    updated_at_iso: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    content_hash: str = ""


class LocalListingRecord(BaseModel):
    catalog_id: str
    seller_id: str
    draft_version: int
    status: str = "LOCAL_LISTING_SAVED"
    external_marketplace_status: str = "NOT_SUBMITTED"
    product_name: str
    description_en: str
    category: str
    domain_code: str
    primary_color: Optional[str] = None
    materials: List[str] = Field(default_factory=list)
    dimensions: Optional[str] = None
    weight_or_quantity: Optional[Any] = None
    certification_seals: List[str] = Field(default_factory=list)
    studio_image_url: Optional[str] = None
    final_price_inr: float = Field(..., gt=0)
    pricing: Optional[PricingSummary] = None
    field_provenance: Dict[str, str] = Field(default_factory=dict)
    approved_at_iso: str
    saved_at_iso: str


def _compute_missing_required(draft: CatalogueDraft) -> List[str]:
    missing: List[str] = []
    for fname in REQUIRED_DRAFT_FIELDS:
        val = getattr(draft, fname, None)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(fname)
    return missing


def _compute_draft_hash(draft: CatalogueDraft) -> str:
    payload = draft.model_dump(
        exclude={"content_hash", "updated_at_iso", "seller_approved_version", "seller_approved_at_iso", "status"}
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _refresh_draft(draft: CatalogueDraft) -> CatalogueDraft:
    missing = _compute_missing_required(draft)
    updated = draft.model_copy(update={"missing_required_fields": missing})
    updated = updated.model_copy(update={"content_hash": _compute_draft_hash(updated)})
    return updated


class CatalogueDraftBuilder:
    """Pure, deterministic builder + update + approval + local-save gate."""

    @staticmethod
    def build_from_multimodal(
        record: MultimodalProductRecord,
        seller_id: str = "default_seller",
        studio_image_url: Optional[str] = None,
        cost_input: Optional[CostBreakdownInput] = None,
        final_price_inr: Optional[float] = None,
        existing_draft: Optional[CatalogueDraft] = None,
    ) -> CatalogueDraft:
        fields = record.fields
        provenance = {k: v.provenance.value for k, v in fields.items()}

        def _val(key: str, default: Any = None) -> Any:
            return fields[key].value if key in fields else default

        materials_raw = _val("materials", [])
        if isinstance(materials_raw, str):
            materials = [materials_raw]
        elif isinstance(materials_raw, list):
            materials = [str(x) for x in materials_raw if x]
        else:
            materials = []

        seals_raw = _val("certification_seals", [])
        seals = [str(x) for x in seals_raw if x] if isinstance(seals_raw, list) else []

        pricing_summary: Optional[PricingSummary] = None
        if cost_input is not None:
            pricing_summary = calculate_pricing(cost_input)

        resolved_price = final_price_inr
        if resolved_price is None and pricing_summary is not None:
            resolved_price = pricing_summary.recommended_price
        if resolved_price is None:
            raw_cost = _val("seller_cost_inr")
            if raw_cost is not None:
                try:
                    c_val = float(raw_cost)
                    if c_val > 0:
                        resolved_price = c_val
                except (TypeError, ValueError):
                    pass

        unresolved = [c for c in record.contradictions if not c.resolved]
        next_version = (existing_draft.draft_version + 1) if existing_draft else 1

        draft = CatalogueDraft(
            product_id=record.product_id,
            seller_id=seller_id,
            draft_version=next_version,
            status="DRAFT",
            product_name=_val("product_name"),
            description_en=_val("description_en"),
            category=_val("category"),
            domain_code=_val("domain_code"),
            primary_color=_val("primary_color"),
            materials=materials,
            dimensions=_val("dimensions"),
            weight_or_quantity=_val("weight_or_quantity"),
            certification_seals=seals,
            studio_image_url=studio_image_url or (existing_draft.studio_image_url if existing_draft else None),
            final_price_inr=resolved_price,
            pricing=pricing_summary,
            field_provenance=provenance,
            unresolved_conflicts=unresolved,
            seller_approved_version=None,
            seller_approved_at_iso=None,
            updated_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        return _refresh_draft(draft)

    @staticmethod
    def apply_seller_edits(
        draft: CatalogueDraft,
        edits: Dict[str, Any],
        cost_input: Optional[CostBreakdownInput] = None,
    ) -> CatalogueDraft:
        """Apply explicit seller corrections, bump version, and invalidate prior approval."""
        allowed = {
            "product_name",
            "description_en",
            "category",
            "domain_code",
            "primary_color",
            "materials",
            "dimensions",
            "weight_or_quantity",
            "certification_seals",
            "final_price_inr",
            "studio_image_url",
        }
        data = draft.model_dump()
        provenance = dict(data["field_provenance"])
        for k, v in edits.items():
            if k not in allowed:
                raise ValueError(f"Unsupported draft edit field: {k!r}")
            if k == "materials" and isinstance(v, str):
                v = [v.strip()] if v.strip() else []
            data[k] = v
            provenance[k] = ProvenanceSource.HUMAN_CONFIRMED.value

        if cost_input is not None:
            summary = calculate_pricing(cost_input)
            data["pricing"] = summary.model_dump()
            if "final_price_inr" not in edits:
                data["final_price_inr"] = summary.recommended_price
                provenance["final_price_inr"] = ProvenanceSource.DETERMINISTIC_NORMALIZED.value

        data["field_provenance"] = provenance
        data["draft_version"] = draft.draft_version + 1
        data["status"] = "DRAFT"
        data["seller_approved_version"] = None
        data["seller_approved_at_iso"] = None
        data["updated_at_iso"] = datetime.now(timezone.utc).isoformat()
        return _refresh_draft(CatalogueDraft.model_validate(data))

    @staticmethod
    def get_save_blockers(draft: CatalogueDraft) -> List[str]:
        blockers: List[str] = []
        missing = _compute_missing_required(draft)
        if missing:
            blockers.append(f"Missing required field(s): {', '.join(missing)}")
        blocking_conflicts = [c for c in draft.unresolved_conflicts if not c.resolved and c.severity == "high"]
        if blocking_conflicts:
            ids = ", ".join(c.conflict_id for c in blocking_conflicts)
            blockers.append(f"Unresolved blocking conflict(s): {ids}")
        if draft.pricing is not None and draft.final_price_inr is not None:
            if draft.final_price_inr < draft.pricing.minimum_sustainable_price:
                blockers.append(
                    f"final_price_inr ({draft.final_price_inr:.2f}) is below minimum sustainable price "
                    f"({draft.pricing.minimum_sustainable_price:.2f})"
                )
        return blockers

    @staticmethod
    def approve_draft(draft: CatalogueDraft, expected_version: int) -> CatalogueDraft:
        if draft.draft_version != expected_version:
            raise PublishGateError(
                [f"Stale draft version: expected {expected_version}, current is {draft.draft_version}"]
            )
        blockers = CatalogueDraftBuilder.get_save_blockers(draft)
        if blockers:
            raise PublishGateError(blockers)
        now_iso = datetime.now(timezone.utc).isoformat()
        return draft.model_copy(
            update={
                "status": "APPROVED_LOCAL",
                "seller_approved_version": draft.draft_version,
                "seller_approved_at_iso": now_iso,
                "updated_at_iso": now_iso,
            }
        )

    @staticmethod
    def finalize_local_listing(draft: CatalogueDraft) -> LocalListingRecord:
        blockers = CatalogueDraftBuilder.get_save_blockers(draft)
        if draft.seller_approved_version != draft.draft_version or not draft.seller_approved_at_iso:
            blockers.append(
                f"Seller approval required for current draft_version={draft.draft_version} "
                f"(approved_version={draft.seller_approved_version})"
            )
        if blockers:
            raise PublishGateError(blockers)
        now_iso = datetime.now(timezone.utc).isoformat()
        return LocalListingRecord(
            catalog_id=draft.product_id,
            seller_id=draft.seller_id,
            draft_version=draft.draft_version,
            status="LOCAL_LISTING_SAVED",
            external_marketplace_status="NOT_SUBMITTED",
            product_name=str(draft.product_name),
            description_en=str(draft.description_en),
            category=str(draft.category),
            domain_code=str(draft.domain_code),
            primary_color=draft.primary_color,
            materials=list(draft.materials),
            dimensions=draft.dimensions,
            weight_or_quantity=draft.weight_or_quantity,
            certification_seals=list(draft.certification_seals),
            studio_image_url=draft.studio_image_url,
            final_price_inr=float(draft.final_price_inr),
            pricing=draft.pricing,
            field_provenance=dict(draft.field_provenance),
            approved_at_iso=draft.seller_approved_at_iso,
            saved_at_iso=now_iso,
        )


def persist_draft_json(draft: CatalogueDraft, storage_root: Optional[Path] = None) -> Path:
    root = Path(storage_root) if storage_root else CONFIG.storage_root
    meta_dir = resolve_within_base(root.resolve() / "products", draft.product_id, "metadata")
    meta_dir.mkdir(parents=True, exist_ok=True)
    target = resolve_within_base(meta_dir, "catalogue_draft.json")
    tmp = target.with_name(f".draft_{draft.product_id}.tmp")
    tmp.write_text(draft.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(target)
    return target

