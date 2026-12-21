"""
BazarSetu V3.0 - System 4 Deterministic Cross-Modal Contradiction Detector.
No LLM self-verification; compares System 2 vision/OCR vs System 3 voice
across color family, material family, quantity/weight, and category/identity.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from system2.schemas import ProductIntelligenceOutput, ProductMCQ, QuestionOption
from system3.schemas import VoiceIntelligenceOutput
from system3.unit_normalizer import parse_weight_or_quantity
from system4.schemas import ContradictionRecord, FusedField, FusionMode

_VOICE_COLOR_TO_FAMILY = {
    "red": "Red",
    "crimson": "Red",
    "maroon": "Red",
    "blue": "Blue",
    "green": "Green",
    "yellow": "Yellow",
    "orange": "Orange",
    "pink": "Pink",
    "purple": "Purple",
    "grey": "Grey",
    "gray": "Grey",
    "black": "Black",
    "white": "White",
    "brown": "Brown",
    "gold": "Gold",
    "golden": "Gold",
    "silver": "Silver",
    "beige": "Beige",
    "cream": "Beige",
    "multicolor": "Multicolor",
}

_MATERIAL_TO_FAMILY = {
    "terracotta": "Clay_Ceramic",
    "terracotta clay": "Clay_Ceramic",
    "clay": "Clay_Ceramic",
    "ceramic": "Clay_Ceramic",
    "pottery": "Clay_Ceramic",
    "brass": "Metal",
    "copper": "Metal",
    "bronze": "Metal",
    "silver": "Metal",
    "gold": "Metal",
    "metal": "Metal",
    "steel": "Metal",
    "iron": "Metal",
    "silk": "Textile",
    "paithani silk": "Textile",
    "cotton": "Textile",
    "zari": "Textile",
    "linen": "Textile",
    "wool": "Textile",
    "wood": "Wood",
    "sheesham wood": "Wood",
    "teak wood": "Wood",
    "bamboo": "Paper_Bamboo",
    "paper": "Paper_Bamboo",
    "leather": "Leather",
    "stone": "Stone",
    "marble": "Stone",
    "glass": "Glass",
    "jute": "Natural_Fiber",
    "cane": "Natural_Fiber",
}

_CRAFT_TYPE_GROUPS: Dict[str, Set[str]] = {
    "textile_apparel": {"saree", "sari", "kurta", "dupatta", "shawl", "fabric", "cloth", "stole", "dhoti", "footwear", "chappal"},
    "pottery_clay": {"diya", "pot", "matka", "vase", "kalash", "terracotta", "clay", "ceramic", "kulhad"},
    "metalware": {"urli", "bell", "ghanti", "lamp", "samai", "brass", "copper", "idol", "statue", "katori", "bowl"},
    "woodcraft": {"box", "tray", "toy", "wooden", "wood", "carving", "frame"},
    "food_packaged": {"pickle", "achar", "papad", "honey", "spice", "masala", "jam", "jar"},
}


def _map_material_family(name: str) -> Optional[str]:
    lowered = name.strip().lower()
    if lowered in _MATERIAL_TO_FAMILY:
        return _MATERIAL_TO_FAMILY[lowered]
    for kw, fam in _MATERIAL_TO_FAMILY.items():
        if kw in lowered:
            return fam
    return None


def _infer_identity_groups(text: str) -> Set[str]:
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    return {group for group, kws in _CRAFT_TYPE_GROUPS.items() if tokens & kws}


def _infer_identity_group(text: str) -> Optional[str]:
    groups = sorted(_infer_identity_groups(text))
    return groups[0] if groups else None


_SUB_MATERIAL_CONFLICT_GROUPS = (
    ({"copper"}, {"brass", "bronze", "silver", "steel"}),
    ({"brass"}, {"copper", "silver", "steel"}),
    ({"silk"}, {"cotton", "linen", "polyester", "viscose"}),
    ({"cotton"}, {"silk", "wool"}),
)


def detect_contradictions(
    s2: ProductIntelligenceOutput,
    s3: VoiceIntelligenceOutput,
) -> List[ContradictionRecord]:
    """Deterministically detect conflicts between System 2 vision/OCR and System 3 voice."""
    conflicts: List[ContradictionRecord] = []

    # 1. Color family conflict (case-normalized)
    vision_primary = s2.color_profile.primary_color.standard_family
    vision_all_families = {vision_primary.strip().lower()} | {
        c.standard_family.strip().lower() for c in s2.color_profile.secondary_colors
    }
    voice_color_families = [
        _VOICE_COLOR_TO_FAMILY[c.strip().lower()]
        for c in s3.colors
        if c.strip().lower() in _VOICE_COLOR_TO_FAMILY
    ]
    if voice_color_families and not ({c.lower() for c in voice_color_families} & vision_all_families):
        conflicts.append(
            ContradictionRecord(
                conflict_id="conflict_color_family",
                field_name="primary_color",
                conflict_type="color_family",
                vision_value=vision_primary,
                voice_value=voice_color_families[0],
                severity="medium",
                reason=(
                    f"Vision detected primary color family '{vision_primary}', "
                    f"but seller voice stated '{voice_color_families[0]}'."
                ),
            )
        )

    # 2. Material family & high-stakes sub-material conflict
    vision_families = {m.material_family for m in s2.materials if m.material_family}
    voice_families = {
        fam
        for m in s3.materials
        if (fam := _map_material_family(m)) is not None
    }
    vision_mat_str = ", ".join(m.material_name for m in s2.materials)
    voice_mat_str = ", ".join(s3.materials)
    if vision_families and voice_families and not (vision_families & voice_families):
        conflicts.append(
            ContradictionRecord(
                conflict_id="conflict_material_family",
                field_name="materials",
                conflict_type="material_family",
                vision_value=vision_mat_str,
                voice_value=voice_mat_str,
                severity="high",
                reason=(
                    f"Vision detected material family {sorted(vision_families)} ({vision_mat_str}), "
                    f"while seller voice stated {sorted(voice_families)} ({voice_mat_str})."
                ),
            )
        )
    elif s2.materials and s3.materials:
        v_tokens = set(re.findall(r"[a-z]+", vision_mat_str.lower()))
        s_tokens = set(re.findall(r"[a-z]+", voice_mat_str.lower()))
        for left, right in _SUB_MATERIAL_CONFLICT_GROUPS:
            if (v_tokens & left) and (s_tokens & right) and not (v_tokens & s_tokens & (left | right)):
                conflicts.append(
                    ContradictionRecord(
                        conflict_id="conflict_material_family",
                        field_name="materials",
                        conflict_type="material_family",
                        vision_value=vision_mat_str,
                        voice_value=voice_mat_str,
                        severity="high",
                        reason=(
                            f"Vision suggested '{vision_mat_str}', "
                            f"while seller voice specified '{voice_mat_str}'."
                        ),
                    )
                )
                break

    # 3. Quantity / weight conflict (voice vs OCR visible_text_snippets)
    if s3.weight_or_quantity and s3.weight_or_quantity.normalized_grams is not None:
        voice_grams = s3.weight_or_quantity.normalized_grams
        for snippet in s2.text_and_seals.visible_text_snippets:
            ocr_qty = parse_weight_or_quantity(snippet)
            if ocr_qty and ocr_qty.normalized_grams is not None:
                diff_ratio = abs(ocr_qty.normalized_grams - voice_grams) / max(ocr_qty.normalized_grams, 1.0)
                if diff_ratio > 0.15:
                    conflicts.append(
                        ContradictionRecord(
                            conflict_id="conflict_quantity_weight",
                            field_name="weight_or_quantity",
                            conflict_type="quantity_weight",
                            vision_value=ocr_qty.raw_text,
                            voice_value=s3.weight_or_quantity.raw_text,
                            severity="high",
                            reason=(
                                f"Label OCR shows '{ocr_qty.raw_text}' ({ocr_qty.normalized_grams}g), "
                                f"but seller voice stated '{s3.weight_or_quantity.raw_text}' ({voice_grams}g)."
                            ),
                        )
                    )
                    break

    # 4. Category / product identity mismatch (overlap across ALL matching groups)
    if s3.product_name:
        vision_text = f"{s2.ondc_taxonomy.category} {s2.ondc_taxonomy.subcategory} {s2.product_identity.apparent_product}"
        v_groups = _infer_identity_groups(vision_text)
        s_groups = _infer_identity_groups(s3.product_name)
        if v_groups and s_groups and not (v_groups & s_groups):
            conflicts.append(
                ContradictionRecord(
                    conflict_id="conflict_category_identity",
                    field_name="product_name",
                    conflict_type="category_identity",
                    vision_value=s2.product_identity.apparent_product,
                    voice_value=s3.product_name,
                    severity="high",
                    reason=(
                        f"Vision identified '{s2.product_identity.apparent_product}' ({sorted(v_groups)}), "
                        f"whereas seller voice named '{s3.product_name}' ({sorted(s_groups)})."
                    ),
                )
            )

    return conflicts


def generate_clarification_mcqs(
    fusion_mode: FusionMode,
    fields: Dict[str, FusedField],
    contradictions: List[ContradictionRecord],
) -> List[ProductMCQ]:
    """Generate targeted ProductMCQ items only for unresolved conflicts or missing critical fields."""
    mcqs: List[ProductMCQ] = []
    seen_targets: Set[str] = set()

    for c in contradictions:
        if c.resolved:
            continue
        seen_targets.add(c.field_name)
        mcqs.append(
            ProductMCQ(
                question_id=f"resolve_{c.conflict_id}",
                target_field=c.field_name,
                purpose="verify_prediction",
                question_text=f"{c.reason} Which value is correct?",
                options=[
                    QuestionOption(
                        option_id="use_voice",
                        label=f"Seller Voice: {c.voice_value}",
                        value=c.voice_value,
                        is_model_prediction=False,
                    ),
                    QuestionOption(
                        option_id="use_vision",
                        label=f"Photo / Label: {c.vision_value}",
                        value=c.vision_value,
                        is_model_prediction=True,
                    ),
                ],
                allow_multiple=False,
                allow_custom_input=True,
                default_option_id="use_vision" if c.conflict_type == "quantity_weight" else "use_voice",
                required=True,
            )
        )

    # Missing critical fields (only emit if missing in fused record)
    if "seller_cost_inr" not in fields and "seller_cost_inr" not in seen_targets:
        mcqs.append(
            ProductMCQ(
                question_id="complete_seller_cost_inr",
                target_field="seller_cost_inr",
                purpose="complete_catalog",
                question_text="What is your expected selling price (in INR) for this item?",
                options=[
                    QuestionOption(option_id="price_250", label="₹250", value=250),
                    QuestionOption(option_id="price_500", label="₹500", value=500),
                    QuestionOption(option_id="price_1000", label="₹1000", value=1000),
                ],
                allow_multiple=False,
                allow_custom_input=True,
                required=True,
            )
        )

    if "weight_or_quantity" not in fields and "dimensions" not in fields and "weight_or_quantity" not in seen_targets:
        mcqs.append(
            ProductMCQ(
                question_id="complete_weight_or_dimensions",
                target_field="weight_or_quantity",
                purpose="complete_catalog",
                question_text="What is the approximate weight or size of this product?",
                options=[
                    QuestionOption(option_id="w_250g", label="250 g (Pav kilo)", value="250 g"),
                    QuestionOption(option_id="w_500g", label="500 g (Half kilo)", value="500 g"),
                    QuestionOption(option_id="w_1kg", label="1 kg", value="1 kg"),
                ],
                allow_multiple=False,
                allow_custom_input=True,
                required=False,
            )
        )

    if fusion_mode == FusionMode.VOICE_ONLY and "primary_color" not in fields and "primary_color" not in seen_targets:
        mcqs.append(
            ProductMCQ(
                question_id="complete_primary_color",
                target_field="primary_color",
                purpose="complete_catalog",
                question_text="What is the primary color of this product?",
                options=[
                    QuestionOption(option_id="c_brown", label="Brown / Terracotta", value="Brown"),
                    QuestionOption(option_id="c_gold", label="Gold / Brass", value="Gold"),
                    QuestionOption(option_id="c_red", label="Red", value="Red"),
                    QuestionOption(option_id="c_multi", label="Multicolor", value="Multicolor"),
                ],
                allow_multiple=False,
                allow_custom_input=True,
                required=False,
            )
        )

    return mcqs

