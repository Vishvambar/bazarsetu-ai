"""BazaarSetu Milestone 1. Run python3 01_image_studio.py [photo.jpg] [--open]."""
import argparse
from pathlib import Path
import subprocess

import cv2
import numpy as np


def save(path, image, params=None):
    if not cv2.imwrite(str(path), image, params or []):
        raise OSError(f"Could not save {path}")
    print("Saved", path.resolve())


def adaptive_gamma(image, mean_lum, target=130.0):
    # Step 1.2. The exponent already has the correct direction.
    safe_mean = np.clip(mean_lum, 1.0, 254.0)
    gamma = np.log(target / 255.0) / np.log(safe_mean / 255.0)
    gamma = np.clip(gamma, 0.85, 1.25)
    table = np.rint(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return cv2.LUT(image, table), gamma


def foreground(image):
    """Step 1.3. Assumes one roughly centered product with a background margin."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if min(h, w) < 10 or np.ptp(gray) == 0:
        raise ValueError("Need a larger photo with visible product/background contrast.")
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    margin = max(1, min(h, w) // 20)
    border = np.ones((h, w), bool)
    border[margin:-margin, margin:-margin] = False
    center = blur[h//3:2*h//3, w//3:2*w//3]
    light_background = blur[border].mean() > center.mean()
    mode = cv2.THRESH_BINARY_INV if light_background else cv2.THRESH_BINARY
    _, rough = cv2.threshold(blur, 0, 255, mode | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(rough, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or max(map(cv2.contourArea, contours)) == 0:
        raise ValueError("No product contour found. Try a contrasting background.")
    x, y, rw, rh = cv2.boundingRect(max(contours, key=cv2.contourArea))

    # Leave room for missed edges and keep a strip of known background.
    pad = max(2, round(0.04 * max(rw, rh)))
    left, top = max(1, x-pad), max(1, y-pad)
    right, bottom = min(w-1, x+rw+pad), min(h-1, y+rh+pad)
    rect = (left, top, right-left, bottom-top)
    print("Background:", "light" if light_background else "dark", "GrabCut rect:", rect)
    labels = np.zeros_like(gray)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros_like(bg_model)
    cv2.grabCut(image, labels, rect, bg_model, fg_model,
                iterCount=3, mode=cv2.GC_INIT_WITH_RECT)
    keep = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    # Uniform backdrops can survive GrabCut inside handles and along JPEG edges.
    # Only remove close color matches when the border itself is nearly constant.
    background = np.median(image[border], axis=0).astype(np.float32)
    distance = np.max(np.abs(image.astype(np.float32) - background), axis=2)
    if np.percentile(distance[border], 95) <= 3 and np.median(distance[rough > 0]) > 30:
        keep &= distance > 14
    mask = keep.astype(np.uint8) * 255
    if not mask.any():
        raise ValueError("GrabCut found no foreground. Check the product framing and contrast.")
    return mask


def studio(cutout):
    """Step 1.4. Resize premultiplied colors to avoid background-colored fringes."""
    side = 1200
    x, y, w, h = cv2.boundingRect((cutout[:, :, 3] > 16).astype(np.uint8))
    if not w or not h:
        raise ValueError("No visible product in the cutout.")
    crop = cutout[y:y+h, x:x+w].astype(np.float32)
    scale = 0.72 * side / max(w, h)
    width, height = max(1, round(w*scale)), max(1, round(h*scale))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    crop[:, :, 3] /= 255.0
    crop[:, :, :3] *= crop[:, :, 3:4]  # fg * alpha, before interpolation
    resized = cv2.resize(crop, (width, height), interpolation=method)
    alpha = resized[:, :, 3:4].clip(0, 1)
    weighted_fg = np.clip(resized[:, :, :3], 0, 255 * alpha)

    left, top = (side-width)//2, (side-height)//2
    base = top + height
    canvas = np.full((side, side, 3), 255, np.float32)
    diffuse_map = np.zeros((side, side), np.float32)
    core_map = np.zeros_like(diffuse_map)
    cv2.ellipse(diffuse_map, (side//2, base+6), (max(1, int(width*.51)), 30),
                0, 0, 360, 0.18, -1)
    cv2.ellipse(core_map, (side//2, base), (max(1, int(width*.32)), 9),
                0, 0, 360, 0.30, -1)
    diffuse_map = cv2.GaussianBlur(diffuse_map, (0, 0), 24)
    core_map = cv2.GaussianBlur(core_map, (0, 0), 6)
    shadow = np.clip(diffuse_map + core_map, 0, 1)
    canvas *= 1 - shadow[:, :, None]

    # The region is a view into the canvas. weighted_fg already includes alpha.
    region = canvas[top:base, left:left+width]
    region[:] = weighted_fg + region * (1 - alpha)
    return np.rint(canvas.clip(0, 255)).astype(np.uint8)


def color_shift(original, corrected, mask):
    """Step 1.5. Mean per-pixel CIE76 distance on the original pixel grid."""
    keep = mask > 128
    if not keep.any():
        raise ValueError("Cannot measure color shift with an empty mask.")
    before = cv2.cvtColor(original, cv2.COLOR_BGR2LAB)[keep].astype(np.float32)
    after = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB)[keep].astype(np.float32)
    diff = after - before  # float subtraction preserves negative differences
    diff[:, 0] *= 100.0 / 255.0
    return float(np.linalg.norm(diff, axis=1).mean())


def cap_color_shift(original, corrected, mask, max_delta=2.2):
    """Blend back toward original only when foreground color drift exceeds max_delta."""
    delta = color_shift(original, corrected, mask)
    if delta <= max_delta:
        return corrected, delta
    weight = max_delta / (delta + 1e-6)
    blended = cv2.addWeighted(corrected, weight, original, 1.0 - weight, 0)
    return blended, color_shift(original, blended, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", nargs="?", type=Path)
    parser.add_argument("--open", action="store_true", help="Open final WebP on Linux")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    candidates = [folder / "samples/input.jpg" for folder in (Path.cwd(), here, here.parent)]
    path = args.photo or next((p for p in candidates if p.is_file()), candidates[0])
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Cannot read {path.resolve()}. Pass a photo path explicitly.")
    out = here / "out"
    out.mkdir(exist_ok=True)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    print("Shape:", image.shape, "dtype:", image.dtype, f"mean_lum: {gray.mean():.2f}")
    test = np.full((100, 100), 64, np.uint8)
    result, _ = adaptive_gamma(test, test.mean())
    print(f"Gamma test: 64 -> {result.mean():.0f}")
    if result.mean() <= 64:
        raise AssertionError("Gamma direction failed")
    corrected, gamma = adaptive_gamma(image, gray.mean())
    print(f"gamma: {gamma:.4f}")
    mask = foreground(corrected)
    corrected, delta_lab = cap_color_shift(image, corrected, mask, max_delta=2.2)
    save(out / "step2_gamma.jpg", corrected)
    cutout = np.dstack((corrected, mask))
    save(out / "step3_cutout.png", cutout)
    final = out / "step4_studio.webp"
    save(final, studio(cutout), [cv2.IMWRITE_WEBP_QUALITY, 101])  # lossless
    print(f"delta_lab: {delta_lab:.6f}")
    print("PASS" if delta_lab < 3.0 else "HIGH SHIFT")
    print("IoU: not evaluated")
    if args.open:
        try:
            subprocess.run(["xdg-open", str(final.resolve())], check=True)
        except (OSError, subprocess.CalledProcessError):
            print("Viewer unavailable. Open the saved WebP manually.")


if __name__ == "__main__":
    main()
