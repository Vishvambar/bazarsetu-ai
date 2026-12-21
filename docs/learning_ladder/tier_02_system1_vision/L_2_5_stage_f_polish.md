# Level 2.5 — Stage F: Deterministic Photographic Polish (`pipeline/stage_f_polish.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.5 — Stage F: Deterministic Photographic Polish`
- **Strict Prerequisites:** `L1.2` (`PolishConfig`, `CONFIG`)
- **Exact Source Scope:** `pipeline/stage_f_polish.py` (`Lines 1–172` — `PolishResult`, `PhotographicPolishStage`)
- **What You Will Own After This Level:**
  1. Explain all 5 deterministic, **non-generative** pixel steps (Shades-of-Gray white balance, adaptive gamma LUT, bilateral denoising, unsharp mask, CIELAB fidelity governor).
  2. Understand why white balance samples **background pixels (`mask == 0`)** instead of foreground pixels when correcting yellow indoor light.
  3. Spot real math subtle bugs (e.g., `gamma` exponent direction inversion when lifting dark midtones, OpenCV LAB 8-bit scaling vs CIEDE2000).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
When an artisan photographs a Paithani silk saree under a warm tungsten bulb at night, two bad things happen: the photo looks slightly yellow/muddy, and sensor grain hides the delicate zari weave. **Stage F is a strict photo darkroom technician—never an AI painter.** Using pure pixel math (no hallucinated generative edits!), it applies 4 gentle fixes plus 1 safety leash:
1. **Auto White Balance:** Looks at the neutral wall *behind* the saree to guess how yellow the room bulb is, then cools it back slightly (capped at ±6%).
2. **Adaptive Gamma:** Gently brightens dark midtones or tames overly bright ones toward middle gray (`128`).
3. **Bilateral Denoise:** Smooths grainy flat patches while keeping crisp thread/engraving borders intact.
4. **Unsharp Mask:** Subtly boosts micro-contrast on textures.
5. **Color Fidelity Governor:** Checks if the product's foreground colors drifted too far from the raw upload; if so, mixes back original pixels so natural terracotta/dye colors stay honest.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Shades-of-Gray ($L_p$ Minkowski Norm, $p=6$):**
  $$c_k = \left(\frac{1}{N} \sum_i I_{i,k}^p\right)^{1/p}$$
  $p=1$ is Gray-World (average color = gray, fails on colorful products!). $p=\infty$ is White-Patch (brightest pixel = white, fails on glare!). $p=6$ blends both worlds smoothly.
- **Gamma Correction via Lookup Table (`cv2.LUT`):** Precomputing a 256-entry array `[((i/255)**(1/gamma))*255]` maps every pixel in C++ in microseconds instead of running `pow()` millions of times!
- **Bilateral Filter vs Gaussian Blur:** Gaussian blurs *everyone* equally (destroying sharp edges). Bilateral weights neighbors by **both spatial distance** (`sigmaSpace`) AND **color similarity** (`sigmaColor`), preserving sharp boundaries while smoothing sensor noise in flat regions.
- **Unsharp Masking:** `sharpened = original + amount * (original - blurred)` = `addWeighted(orig, 1 + amount, gauss, -amount, 0)`. Subtracts the low-frequency image to amplify fine edges.
- **CIELAB Color Space:** Separates Lightness ($L$) from chromatic axes ($a$: green↔red, $b$: blue↔yellow). Euclidean distance in LAB approximates human perceptual color difference.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Input:** `image_bgr: (H, W, 3) uint8`, `alpha_mask: (H, W) uint8` (`0–255`).
- **Config (`PolishConfig`):** `enable_auto_white_balance`, `enable_adaptive_gamma`, `target_midtones_luminance=128.0`, `enable_bilateral_denoise` (`d=5, sigmaColor=40, sigmaSpace=40`), `enable_unsharp_mask` (`radius=1.2, amount=0.6`).
- **Output (`PolishResult`):** `polished_bgr: (H, W, 3) uint8`, `polished_cutout: (H, W, 4) uint8` (BGRA), `white_balance_applied: bool`, `gamma_applied: float`, `denoise_applied: bool`, `unsharp_applied: bool`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Shades-of-Gray Auto White Balance
```python
# Lines 31–60
    def apply_auto_white_balance(self, image_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        result = image_bgr.astype(np.float32)
        
        # Estimate illuminant from ambient background where possible, to preserve foreground pigments
        if mask is not None and np.sum(mask == 0) > 500:
            sample_pixels = result[mask == 0]
        elif mask is not None and np.sum(mask > 0) > 100:
            sample_pixels = result[mask > 0]
        else:
            sample_pixels = result.reshape(-1, 3)

        # Shades-of-Gray (p=6 norm)
        p = 6.0
        norm_per_channel = np.power(np.mean(np.power(sample_pixels, p), axis=0), 1.0 / p)
        
        gray_val = np.mean(norm_per_channel)
        scale = gray_val / (norm_per_channel + 1e-6)
        
        # Gentle scale dampening (max +- 6% shift to protect delicate dyes)
        scale = np.clip(scale, 0.94, 1.06)
        
        for c in range(3):
            result[:, :, c] *= scale[c]
            
        return np.clip(result, 0, 255).astype(np.uint8)
```
- **Lines 39–44:** Brilliant domain insight! Sampling `mask == 0` (> 500 background pixels) prevents a vibrant red saree or yellow brass kalash from tricking AWB into neutralizing its true pigment to gray!
- **Lines 47–55:** Computes $L_6$ norm per B/G/R channel, divides mean illuminant by per-channel norm, **clamps correction to `[0.94, 1.06]` (±6%)**, multiplies, and clips to `[0, 255]`.
- *(Note: `float32` handles $255^6 \approx 2.75 \times 10^{14}$ cleanly since max float32 is $\approx 3.4 \times 10^{38}$.)*

#### Adaptive Gamma Correction
```python
# Lines 62–86
    def apply_adaptive_gamma(self, image_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if mask is not None and np.sum(mask > 0) > 100:
            mean_lum = float(np.mean(gray[mask > 0]))
        else:
            mean_lum = float(np.mean(gray))

        target = self.cfg.target_midtones_luminance
        if mean_lum < 10.0 or mean_lum > 240.0:
            gamma = 1.0
        else:
            gamma = np.log(target / 255.0) / np.log(mean_lum / 255.0)
            gamma = float(np.clip(gamma, 0.85, 1.25))

        if abs(gamma - 1.0) < 0.03:
            return image_bgr, 1.0

        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        corrected = cv2.LUT(image_bgr, table)
        return corrected, gamma
```
- **Lines 67–70:** Measures luminance on **foreground pixels** (`mask > 0`) so a dark/bright background doesn't skew product exposure.
- **Lines 73–79:** Avoids division-by-zero / extreme amplification on near-black (`< 10`) or near-white (`> 240`).
- **Lines 77 & 83–84 (Look closely at the math!):**
  Suppose `mean_lum = 64` (`64/255 = 0.251`), `target = 128` (`128/255 = 0.502`).
  - `gamma = log(0.502) / log(0.251) = -0.689 / -1.382 = 0.499` → clipped to `0.85`.
  - Then `inv_gamma = 1.0 / 0.85 = 1.176`!
  - Raising `0.251 ** 1.176 = 0.197` (50/255) — **IT MADE THE DARK IMAGE DARKER!**
  - Classic gamma bug! To map `m → t`, you need $m^{\gamma} = t \implies \gamma = \frac{\log t}{\log m}$, and then the LUT exponent should be **`gamma`**, NOT **`1 / gamma`**!

#### Denoise, Unsharp Mask, Fidelity Governor & `process()`
```python
# Lines 88–170
    def apply_bilateral_denoise(self, image_bgr: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(
            image_bgr,
            d=self.cfg.denoise_diameter,
            sigmaColor=self.cfg.denoise_sigma_color,
            sigmaSpace=self.cfg.denoise_sigma_space
        )

    def apply_unsharp_mask(self, image_bgr: np.ndarray) -> np.ndarray:
        gaussian = cv2.GaussianBlur(image_bgr, (0, 0), self.cfg.unsharp_radius)
        sharpened = cv2.addWeighted(
            image_bgr, 1.0 + self.cfg.unsharp_amount, gaussian, -self.cfg.unsharp_amount, 0
        )
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def enforce_color_fidelity(self, original_bgr: np.ndarray, polished_bgr: np.ndarray, mask: np.ndarray, max_delta: float = 2.5) -> np.ndarray:
        fg = mask > 128
        if not np.any(fg):
            return polished_bgr

        orig_fg = original_bgr[fg].reshape(-1, 1, 3)
        pol_fg = polished_bgr[fg].reshape(-1, 1, 3)
        lab_orig = cv2.cvtColor(orig_fg, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_pol = cv2.cvtColor(pol_fg, cv2.COLOR_BGR2LAB).astype(np.float32)
        current_delta = float(np.mean(np.linalg.norm(lab_orig - lab_pol, axis=2)))

        if current_delta <= max_delta:
            return polished_bgr

        alpha = max_delta / (current_delta + 1e-6)
        blended = cv2.addWeighted(polished_bgr, alpha, original_bgr, 1.0 - alpha, 0)
        return blended

    def process(self, image_bgr: np.ndarray, alpha_mask: np.ndarray) -> PolishResult:
        polished = image_bgr.copy()
        # ... runs WB -> Gamma -> Bilateral -> Unsharp (respecting config toggles)
        polished = self.enforce_color_fidelity(image_bgr, polished, alpha_mask, max_delta=2.2)
        b, g, r = cv2.split(polished)
        polished_cutout = cv2.merge([b, g, r, alpha_mask])
        return PolishResult(...)
```
- **Lines 98–106:** `(0, 0)` in `GaussianBlur` tells OpenCV to derive kernel size automatically from `sigma = 1.2`. `addWeighted` computes `1.6 * img - 0.6 * blur`.
- **Lines 109–131:** Proportional pullback governor: if average Euclidean distance in OpenCV's 8-bit LAB exceeds `max_delta` (`2.2` passed at line 157), linearly interpolates `alpha * polished + (1 - alpha) * original` to keep shift within budget.
- **Line 160–161:** Reattaches the original untouched `alpha_mask` to create the polished 4-channel cutout.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Warm Yellow Indoor Photo of Terracotta Pot
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `39–55` | `apply_auto_white_balance` | Bg warm `[170, 200, 220]` → `scale ≈ [1.06, 0.98, 0.94]` | Boosts blue, trims red (clamped ±6%) |
| 2 | `67–84` | `apply_adaptive_gamma` | Foreground mean `125` → `gamma ≈ 0.98` → `abs(gamma-1) < 0.03` → skipped (`1.0`) | Well-exposed midtones |
| 3 | `89–106` | Bilateral + Unsharp | Grain reduced, rim texture slightly crisper | Preserves silhouette boundaries |
| 4 | `157` | `enforce_color_fidelity(..., max_delta=2.2)` | `current_delta=3.8 > 2.2` → `alpha=0.579` blend | Pulls polish back toward original pigments |

#### Failure / Bug Path — Very Dark Photo (`mean_lum=64`)
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `77–78` | `np.log(128/255)/np.log(64/255)` | `gamma = 0.499` → clipped to `0.85` | Intended to brighten toward `128` |
| 2 | `83–84` | `inv_gamma = 1.0 / 0.85` | `inv_gamma = 1.176` → maps pixel `64` to **`50`**! | Inverted exponent darkens dark photos and brightens bright photos (saved only partially by `enforce_color_fidelity` pulling back!) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`PolishConfig`, `CONFIG`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.8` (`orchestrator.py`), `L6.3` (`api/server.py` `/refine`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Deterministic pixel math + ΔE governor vs generative enhancement (Stable Diffusion / ControlNet):* Generative enhancers subtly hallucinate engravings, change logo text, or alter saree dye colors—fatal for marketplace trust and return rates.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Real math bug in `apply_adaptive_gamma()` (lines 77 vs 83–84):** `inv_gamma = 1.0 / gamma` **inverts the intended adjustment**, darkening dark photos and brightening bright photos! Fix: raise `(i / 255.0) ** gamma` (or swap numerator/denominator in line 77).
  2. **Unused config field:** `self.cfg.white_balance_percentile` (`95.0`) is never used.
  3. **Scale mismatch between `enforce_color_fidelity` and Stage H:** OpenCV `BGR2LAB` packs $L \in [0, 255]$ (2.55× standard CIELAB $L^* \in [0, 100]$!) and shifts $a, b$ by $+128$. Using Euclidean norm on OpenCV uint8 LAB over-estimates lightness shifts by ~2.5× compared to true CIEDE2000 in Stage H—making the governor much stricter than intended (and note `max_delta` defaults to `2.5` at line 109, overridden to `2.2` at line 157).
  4. **Unsharp mask skips `cv2.addWeighted` float precision note** and runs bilateral + unsharp on the *entire image* (including background pixels that Stage G discards!). Masking or cropping to foreground bbox would speed CPU polish up significantly.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why does `apply_auto_white_balance` sample `mask == 0` (the background) instead of the product itself?"*
     **A:** Gray-World/Shades-of-Gray assumes the average sampled color should be neutral gray. If you sample a bright red Banarasi saree, AWB incorrectly thinks the room lighting is red and shifts the saree dull brown/cyan. Ambient backgrounds (walls/sheets/tables) approximate the actual room illuminant far better.
  2. **Q:** *"What's wrong with computing Euclidean distance directly on OpenCV's `cv2.cvtColor(img, cv2.COLOR_BGR2LAB)` `uint8` output?"*
     **A:** OpenCV rescales $L^*$ from `[0, 100]` to `[0, 255]` (`×2.55`) to fit inside `uint8`, while $a^*, b^*$ are offset by `+128` (`1:1` scale). So lightness differences carry 2.55× more weight than chromaticity differences unless you convert to `float32` standard CIELAB (`L ∈ [0,100], a,b ∈ [-128,127]`) or use `skimage.color.deltaE_ciede2000`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Create a uniform dark gray `(200, 200, 3)` array filled with value `64`. Call `PhotographicPolishStage().apply_adaptive_gamma(dark)` and print `out.mean()` and `gamma`. Watch it drop from `64` down to **`~50`**!
- **Rebuild-From-Scratch Target:** Fix `apply_adaptive_gamma` (lines 62–86) from scratch and verify `mean_lum=64` moves **up** toward `128`, and `mean_lum=200` moves **down** toward `128`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does Stage F combine `bilateralFilter` with an unsharp mask instead of a Gaussian blur + unsharp mask?
   <details><summary>Reveal Answer</summary>Bilateral filtering suppresses sensor grain in flat areas while preserving strong edges (jewellery outlines, weave borders); the subsequent unsharp mask then crispens genuine micro-textures rather than amplifying noise.</details>
2. **Code-Trace:** In `apply_adaptive_gamma`, when `mean_lum = 190` and `target = 128`, does the current code darken or brighten the image?
   <details><summary>Reveal Answer</summary>It **brightens** it (bug!): `gamma = log(128/255) / log(190/255) ≈ 2.34 → clipped to 1.25`. Then `inv_gamma = 1/1.25 = 0.8`. Raising `0.745 ** 0.8 = 0.790` (~201 > 190)!</details>
3. **Production Failure:** Even with the gamma bug, why doesn't `stage_h_fidelity.py` fail every dark image?
   <details><summary>Reveal Answer</summary>Because `enforce_color_fidelity(..., max_delta=2.2)` caps the total pixel shift in Stage F and blends pixels back toward `original_bgr` whenever OpenCV-LAB drift exceeds `2.2`.</details>

---
### v3.1 Surgical Code Sync (`pipeline/stage_f_polish.py`, Lines 83–86 & 117–124)

```python
# Lines 83-86 (CRITICAL FIX: gamma exponent was 1.0/gamma, darkening dark inputs!)
        # To map m -> target via (m/255)^gamma = (target/255), raise directly to gamma (NOT 1/gamma)
        table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        corrected = cv2.LUT(image_bgr, table)
        return corrected, gamma

# Lines 117-124 (FIX: rescale OpenCV 8-bit L from 0..255 to 0..100)
        lab_orig = cv2.cvtColor(orig_fg, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_pol = cv2.cvtColor(pol_fg, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = lab_orig - lab_pol
        diff[:, :, 0] *= (100.0 / 255.0)
        current_delta = float(np.mean(np.linalg.norm(diff, axis=2)))
```

#### Dual Dry-Run Verification (Fixed Behavior)
| Case | Line(s) | Input | Exact Output / State | Why |
|---|---|---|---|---|
| **Happy (Dark)** | 77–86 | Gray `64` (`mean_lum=64`), `target=130` | `gamma=0.85`, LUT `64 -> ~78` (**brightened > 64**) | Old `1/gamma=1.176` wrongly darkened `64 -> 50`! |
| **Edge (Empty FG)** | 113–115 | `mask` all zeros | Returns `polished_bgr` unchanged | Avoids empty `cv2.cvtColor` crash |

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Gamma inversion bug resolved (`eval/test_phase1_phase2_phase3.py::test_stage_f_gamma_and_stage_g_shadow_and_speckle`).
- **FIXED:** OpenCV LAB `L` channel scaling mismatch (`0..255` vs `0..100`) resolved in `enforce_color_fidelity`.

