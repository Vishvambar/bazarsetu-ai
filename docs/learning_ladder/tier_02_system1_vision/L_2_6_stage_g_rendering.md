# Level 2.6 — Stage G: Marketplace Grounding & Rendering (`pipeline/stage_g_rendering.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.6 — Stage G: Marketplace Grounding & Rendering`
- **Strict Prerequisites:** `L1.2` (`RenderingConfig`, `CONFIG`)
- **Exact Source Scope:** `pipeline/stage_g_rendering.py` (`Lines 1–148` — `RenderingResult`, `MarketplaceRenderingStage`)
- **What You Will Own After This Level:**
  1. Trace **tight-crop → aspect-preserving scale → pure white 1200×1200 canvas → two-layer contact shadow → alpha compositing → 300×300 thumbnail**.
  2. Understand the standard Porter-Duff **"source-over" alpha compositing formula**: $C_{\text{out}} = C_{\text{fg}} \cdot \alpha + C_{\text{bg}} \cdot (1 - \alpha)$.
  3. Spot real rendering bugs/edge cases (shadow clipped/floating when base is rounded or product is hovering, `pos_y` near bottom edge pushing shadow below canvas, unused `canvas_alpha` parameter).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
If you paste a product cutout onto a pure white square without a shadow, it looks like a **cheap floating sticker**. Stage G acts like a **mini tabletop photography sweep**:
1. Trim all invisible empty margin around the product cutout (`cv2.boundingRect`).
2. Resize proportionally so its longest side fits inside `864 × 864` (`72%` of `1200 px`).
3. Center it cleanly on a pure white `1200 × 1200` canvas.
4. Draw **two soft ellipses** underneath its feet—a narrow dark *contact core* right where the pot meets the table, plus a wider softer *ambient shadow* fading outward.
5. Composite the product *on top* of the shadow, then save a fast-loading `300 × 300` grid thumbnail.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`cv2.INTER_AREA` Interpolation:** Best resampling algorithm when **shrinking** images (or thumbnails)—averages pixel areas to avoid jagged aliasing/moiré patterns on fine woven sarees.
- **Two-Layer Contact Occlusion Shadow:** Real tabletop shadows have:
  - *Umbra / contact core* — thin, dark ellipse touching the object base (`0.50` intensity).
  - *Penumbra / diffuse shadow* — wider, lighter ellipse blurred with a large odd Gaussian kernel (`ksize=31`).
- **Alpha Compositing (Float `[0, 1]`):** Always multiply colors in `float32` (never `uint8`, which overflows or truncates!), blend with `fg * alpha + bg * (1 - alpha)`, and cast back via `np.clip(..., 0, 255).astype(np.uint8)`.
- **Shadow Blend Formula (Multiplicative darkening):** `canvas * (1 - shadow_mask)` preserves pure white (`255`) where `shadow_mask == 0` and smoothly darkens toward gray underneath the product.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Input:** `cutout_bgra: (H, W, 4) uint8` (4th channel = alpha matte `0–255`).
- **Config (`RenderingConfig`):** `1200×1200`, `canvas_bg_color=(255, 255, 255)`, `target_visual_dominance=0.72`, `shadow_opacity=0.38`, `shadow_vertical_scale=0.18`, `shadow_horizontal_scale=0.85`, `shadow_blur_ksize=31`.
- **Output (`RenderingResult`):**
  - `marketplace_image: (1200, 1200, 3) uint8` (BGR)
  - `thumbnail_image: (300, 300, 3) uint8` (BGR)
  - `visual_dominance_ratio: float` (`(nw * nh) / (1200 * 1200)`)
  - `canvas_size: (1200, 1200)`
  - `shadow_applied: bool` (`False` only on empty-mask fallback)

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `_render_contact_shadow` — Mathematical Grounding Shadow
```python
# Lines 29–75
    def _render_contact_shadow(
        self,
        canvas_alpha: np.ndarray,
        base_x: int,
        base_y: int,
        scaled_bw: int
    ):
        h, w = canvas_alpha.shape[:2]
        shadow_map = np.zeros((h, w), dtype=np.float32)

        # 1. Contact core ellipse
        core_w = int(scaled_bw * 0.78)
        core_h = int(max(6, scaled_bw * 0.06))
        cv2.ellipse(shadow_map, (base_x, base_y - 2), (core_w // 2, core_h // 2), 0, 0, 360, 0.50, -1)

        # 2. Diffuse ambient shadow ellipse
        diffuse_w = int(scaled_bw * self.cfg.shadow_horizontal_scale)
        diffuse_h = int(max(14, scaled_bw * self.cfg.shadow_vertical_scale))
        cv2.ellipse(shadow_map, (base_x, base_y + 4), (diffuse_w // 2, diffuse_h // 2), 0, 0, 360, 0.25, -1)

        # Gaussian blur for soft realistic falloff
        ksize = self.cfg.shadow_blur_ksize
        if ksize % 2 == 0:
            ksize += 1
        blurred_shadow = cv2.GaussianBlur(shadow_map, (ksize, ksize), 0)
        
        return np.clip(blurred_shadow * self.cfg.shadow_opacity, 0.0, 1.0)
```
- **Lines 44–53:** Core ellipse centered `2 px` above the bottom baseline (`base_y - 2`), thickness `-1` (filled), intensity `0.50`.
- **Lines 56–65:** Diffuse ellipse **overwrites** `shadow_map` pixels where it overlaps the core! Notice `cv2.ellipse(..., 0.25, -1)` *replaces* `0.50` with `0.25` instead of adding them! *(Great real bug catch!)*
- **Lines 68–75:** Forces `ksize` odd (OpenCV `GaussianBlur` crashes on even kernels), blurs `31×31`, scales by `shadow_opacity` (`0.38`), and clips to `[0, 1]`.

#### `render()` — Crop, Scale, Ground & Composite
```python
# Lines 77–143
    def render(self, cutout_bgra: np.ndarray) -> RenderingResult:
        cw, ch = self.cfg.canvas_width, self.cfg.canvas_height
        
        # 1. Tight bounding box of foreground
        alpha = cutout_bgra[:, :, 3]
        pts = cv2.findNonZero(alpha)
        if pts is None:
            blank = np.full((ch, cw, 3), 255, dtype=np.uint8)
            thumb = cv2.resize(blank, (300, 300))
            return RenderingResult(blank, thumb, 0.0, (cw, ch), False)

        bx, by, bw, bh = cv2.boundingRect(pts)
        tight_cutout = cutout_bgra[by : by + bh, bx : bx + bw]

        # 2. Scale to target visual dominance
        max_box = int(min(cw, ch) * self.cfg.target_visual_dominance)
        scale = min(max_box / bw, max_box / bh)
        nw, nh = int(round(bw * scale)), int(round(bh * scale))
        scaled_cutout = cv2.resize(tight_cutout, (nw, nh), interpolation=cv2.INTER_AREA)
        visual_dominance = (nw * nh) / (cw * ch)

        # 3. Center placement
        pos_x = (cw - nw) // 2
        pos_y = (ch - nh) // 2

        # 4. White canvas & 5. Contact shadow
        canvas = np.full((ch, cw, 3), self.cfg.canvas_bg_color, dtype=np.float32)
        base_x = pos_x + (nw // 2)
        base_y = pos_y + nh
        shadow_mask = self._render_contact_shadow(np.zeros((ch, cw), dtype=np.float32), base_x, base_y, nw)
        for c in range(3):
            canvas[:, :, c] = canvas[:, :, c] * (1.0 - shadow_mask)

        # 6. Composite product over shadow and canvas
        fg_bgr = scaled_cutout[:, :, :3].astype(np.float32)
        fg_alpha = (scaled_cutout[:, :, 3].astype(np.float32) / 255.0)[:, :, np.newaxis]
        roi = canvas[pos_y : pos_y + nh, pos_x : pos_x + nw]
        canvas[pos_y : pos_y + nh, pos_x : pos_x + nw] = fg_bgr * fg_alpha + roi * (1.0 - fg_alpha)

        final_image = np.clip(canvas, 0, 255).astype(np.uint8)
        thumbnail = cv2.resize(final_image, (300, 300), interpolation=cv2.INTER_AREA)
        return RenderingResult(final_image, thumbnail, visual_dominance, (cw, ch), True)
```
- **Lines 85–92:** Gracefully handles an empty alpha mask by returning pure white `1200×1200` + `300×300` with `shadow_applied=False`.
- **Lines 94–106:** Crops tightly around non-zero alpha, scales so `max(nw, nh) == 864 px` (`0.72 × 1200`), and records actual area ratio.
- **Lines 109–125:** Allocates a float32 white canvas, renders shadow anchored at `(center_x, bottom_y)`, and darkens white canvas beneath the product.
- **Lines 128–135:** Alpha-blends the product cutout *over* the shadow so only pixels outside the opaque product show the soft shadow peeking beneath its base.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Brass Kalash Cutout (`bw=400, bh=600` inside `1000×1000`)
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `94–95` | Tight crop | `tight_cutout: (600, 400, 4)` | Removes empty border |
| 2 | `98–104` | `max_box=864, scale=864/600=1.44` | `nw=576, nh=864`, `visual_dominance=0.3456` | Fits height cleanly inside 864px |
| 3 | `110–118` | Position & shadow anchor | `pos_x=312, pos_y=168, base_x=600, base_y=1032` | Centered with 168 px top/bottom margin |
| 4 | `122–132` | Shadow + alpha composite | Soft gray shadow under `y=1032`, product on top | Grounded studio look |
| 5 | `135` | `thumbnail` | `(300, 300, 3) uint8` | Fast UI grid asset |

#### Edge / Failure Path — Single Stray Speckle Pixel & Empty Mask
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `86` | `pts = findNonZero(alpha)` | `pts is None` → pure white image, `shadow_applied=False` | Empty mask safely handled |
| 2 | `86, 94` | BiRefNet leaves ONE stray `alpha=1` pixel in top-left corner | `boundingRect` spans the *entire* frame, shrinking the real product tiny! | `findNonZero(alpha)` checks `alpha > 0` instead of thresholding out faint noise (e.g., `alpha > 15`) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`RenderingConfig`, `CONFIG`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.8` (`orchestrator.py`), `L6.3` (`api/server.py` `/refine`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Procedural ellipse shadow vs neural drop shadow / relighting:* Zero GPU cost, never distorts product edges, guaranteed pure white corners for marketplace compliance.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Diffuse ellipse OVERWRITES contact core ellipse (lines 45 vs 58):** Drawing `0.25` onto the same `shadow_map` after `0.50` replaces all overlapping `0.50` pixels with `0.25`! The author meant to draw the diffuse ellipse *first* (or add two separate maps `core + diffuse`), so the inner contact core is actually darker.
  2. **Stray `alpha=1` noise ruins tight cropping (line 86):** `cv2.findNonZero(alpha)` counts faint `alpha=1` dust pixels, blowing up the bbox and shrinking the hero product. Should threshold `alpha > 16` or keep largest connected component.
  3. **Upscaling uses `INTER_AREA` (line 102):** In our dry run (`scale=1.44`), `INTER_AREA` falls back to nearest-neighbor-like behavior in OpenCV when *upscaling*! Use `INTER_CUBIC`/`INTER_LANCZOS4` when `scale > 1.0`, and `INTER_AREA` only when `scale < 1.0`.
  4. **Flat shadow looks odd on tall sarees/draped textiles** and `canvas_alpha` argument (line 31) allocates an unused `(1200, 1200)` float32 array (`~5.7 MB`) just to read `.shape[:2]`.
  5. **Minor:** `shadow_opacity=0.38 * 0.25 = 0.095` max shadow intensity (very faint—only ~24 gray levels below 255).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `cv2.INTER_AREA` great for creating the `300×300` thumbnail but suboptimal when `scale > 1.0`?"*
     **A:** `INTER_AREA` integrates pixel regions to prevent aliasing when downsampling, but for upsampling OpenCV falls back internally to a lower-quality linear/nearest scheme; `INTER_CUBIC` or `INTER_LANCZOS4` produces sharper smooth edges when enlarging.
  2. **Q:** *"How would you fix the contact-shadow overwrite bug on lines 45–65?"*
     **A:** Either draw the wider diffuse ellipse (`0.25`) *first* and the tighter core ellipse (`0.50`) *second*, or better yet accumulate two separately blurred layers (`core_blur * 0.5 + diffuse_blur * 0.25`) clamped to `[0, 1]`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Create a `(500, 500, 4)` image with a centered `(100×100)` red square (`alpha=255`) plus **one** stray pixel at `(0, 0)` with `alpha=1`. Run `MarketplaceRenderingStage().render(cutout)` and measure how tiny the red square becomes on the `1200×1200` canvas!
- **Rebuild-From-Scratch Target:** Rewrite `_render_contact_shadow()` (Lines 29–75) using separate `core_layer` and `diffuse_layer` Gaussian blurs with distinct radii so the contact umbra stays crisp while the penumbra feathers smoothly.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does Stage G composite the product cutout *after* applying the shadow mask to the white canvas?
   <details><summary>Reveal Answer</summary>If the shadow were drawn after the product, it would darken the bottom pixels of the product itself. Drawing the shadow first lets the opaque product sit naturally *on top* of its contact shadow.</details>
2. **Code-Trace:** In `_render_contact_shadow`, what value occupies the center pixel `(base_x, base_y)` of `shadow_map` right before `GaussianBlur`?
   <details><summary>Reveal Answer</summary>`0.25`, NOT `0.50` or `0.75`, because the diffuse ellipse drawn second (`line 58`) completely overwrites the overlapping pixels of the core ellipse (`line 45`)!</details>
3. **Production Failure:** A product has a `5px` halo of `alpha=1` segmentation noise around the outer border of a `1000×1000` smartphone photo. How does Stage G fail?
   <details><summary>Reveal Answer</summary>`cv2.findNonZero(alpha)` includes those `alpha=1` pixels in the tight bounding box, preventing proper zooming and leaving the real product small on the white canvas.</details>

---
### v3.1 Surgical Code Sync (`pipeline/stage_g_rendering.py`, Lines 42–108)

```python
# Lines 42-77 (FIX: separate core_map and diffuse_map blurs before summing)
        core_map = np.zeros((h, w), dtype=np.float32)
        diffuse_map = np.zeros((h, w), dtype=np.float32)
        ...
        ksize = self.cfg.shadow_blur_ksize
        if ksize % 2 == 0:
            ksize += 1
        core_ksize = max(5, (ksize // 2) | 1)
        blurred_diffuse = cv2.GaussianBlur(diffuse_map, (ksize, ksize), 0)
        blurred_core = cv2.GaussianBlur(core_map, (core_ksize, core_ksize), 0)
        combined = np.clip(blurred_diffuse + blurred_core, 0.0, 1.0)
        return np.clip(combined * self.cfg.shadow_opacity, 0.0, 1.0)

# Lines 86-107 (FIX: ignore alpha <= 16 speckle + INTER_CUBIC upscale)
        alpha_fg = np.where(alpha > 16, 255, 0).astype(np.uint8)
        pts = cv2.findNonZero(alpha_fg)
        if pts is None:
            pts = cv2.findNonZero(alpha)
        ...
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        scaled_cutout = cv2.resize(tight_cutout, (nw, nh), interpolation=interp)
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Contact shadow core ellipse (`0.50`) is no longer overwritten by the diffuse ellipse (`0.25`).
- **FIXED:** Single `alpha=1` dust pixel at `(0,0)` no longer destroys tight object cropping.
- **FIXED:** Upscaling small cutouts uses `INTER_CUBIC` instead of blurry `INTER_AREA`.

