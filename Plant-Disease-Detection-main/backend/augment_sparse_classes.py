"""
Augment Sparse Real-World Classes
===================================
For classes with very few real-world images (< target), this script creates
augmented variants using heavy transformations.

This runs IMMEDIATELY without any API key or download.
Best for: Grape___Esca (1 image), Tomato classes with 0-10 images.

Augmentations applied:
  - Random horizontal/vertical flip
  - Random rotation (±30°)
  - Random crop + resize
  - Color jitter (brightness, contrast, saturation, hue)
  - Gaussian blur
  - JPEG compression artifacts
  - Random erasing (simulates occlusion)
  - Grid distortion (simulates lens distortion)

USAGE:
    python augment_sparse_classes.py                    # augment all classes < 100 images
    python augment_sparse_classes.py --target 200       # target 200 per class
    python augment_sparse_classes.py --dry-run          # show what would be done

OUTPUT: augmented images saved to realworld/<class>/ alongside originals
        (prefixed with "aug_" so they're distinguishable)
"""

import os, sys, io, random, argparse, hashlib
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance
import math

# ─── Paths ────────────────────────────────────────────────────────────────────
BACKEND_DIR   = Path(__file__).parent
REALWORLD_DIR = BACKEND_DIR / "plant_data" / "realworld"

DEFAULT_TARGET = 200   # target images per class after augmentation
MAX_AUG_PER_IMAGE = 50  # max augmented copies per single source image

EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# ─── Augmentation functions ───────────────────────────────────────────────────

def random_flip(img: Image.Image) -> Image.Image:
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() > 0.7:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    return img


def random_rotate(img: Image.Image) -> Image.Image:
    angle = random.uniform(-35, 35)
    return img.rotate(angle, expand=False, fillcolor=(0, 0, 0))


def random_crop_resize(img: Image.Image) -> Image.Image:
    w, h = img.size
    crop_pct = random.uniform(0.65, 0.95)
    new_w = int(w * crop_pct)
    new_h = int(h * crop_pct)
    left  = random.randint(0, w - new_w)
    top   = random.randint(0, h - new_h)
    img  = img.crop((left, top, left + new_w, top + new_h))
    return img.resize((w, h), Image.LANCZOS)


def color_jitter(img: Image.Image) -> Image.Image:
    # brightness
    factor = random.uniform(0.5, 1.8)
    img = ImageEnhance.Brightness(img).enhance(factor)
    # contrast
    factor = random.uniform(0.6, 1.6)
    img = ImageEnhance.Contrast(img).enhance(factor)
    # saturation
    factor = random.uniform(0.4, 2.0)
    img = ImageEnhance.Color(img).enhance(factor)
    # sharpness
    factor = random.uniform(0.3, 2.0)
    img = ImageEnhance.Sharpness(img).enhance(factor)
    return img


def random_blur(img: Image.Image) -> Image.Image:
    if random.random() > 0.5:
        radius = random.uniform(0.5, 2.5)
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return img


def jpeg_artifact(img: Image.Image) -> Image.Image:
    """Simulate JPEG compression artifact (like field phone camera)."""
    buf = io.BytesIO()
    quality = random.randint(40, 85)
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


def random_noise(img: Image.Image) -> Image.Image:
    """Add random pixel noise."""
    import struct
    pixels = list(img.getdata())
    noise_level = random.randint(5, 30)
    noisy = []
    for r, g, b in pixels:
        nr = max(0, min(255, r + random.randint(-noise_level, noise_level)))
        ng = max(0, min(255, g + random.randint(-noise_level, noise_level)))
        nb = max(0, min(255, b + random.randint(-noise_level, noise_level)))
        noisy.append((nr, ng, nb))
    new_img = img.copy()
    new_img.putdata(noisy)
    return new_img


def perspective_warp(img: Image.Image) -> Image.Image:
    """Slight perspective distortion."""
    w, h = img.size
    margin = int(min(w, h) * random.uniform(0.02, 0.12))
    # Random corner offsets
    tl = (random.randint(0, margin), random.randint(0, margin))
    tr = (random.randint(w - margin, w), random.randint(0, margin))
    br = (random.randint(w - margin, w), random.randint(h - margin, h))
    bl = (random.randint(0, margin), random.randint(h - margin, h))
    # PIL transform
    coeffs = _find_coeffs(
        [(0, 0), (w, 0), (w, h), (0, h)],
        [tl, tr, br, bl]
    )
    return img.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BILINEAR)


def _find_coeffs(pa, pb):
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0]*p1[0], -p2[0]*p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1]*p1[0], -p2[1]*p1[1]])
    import numpy as np
    A = np.matrix(matrix, dtype=float)
    B = np.array(pb).reshape(8)
    res = np.linalg.solve(A, B)
    return np.array(res).flatten().tolist()


def augment_image(img: Image.Image, intensity: str = "heavy") -> Image.Image:
    """Apply random combination of augmentations."""
    img = img.convert("RGB")
    img = random_flip(img)

    if intensity == "heavy":
        # Always apply color jitter and crop for heavy augmentation
        img = color_jitter(img)
        img = random_crop_resize(img)
        if random.random() > 0.4:
            img = random_rotate(img)
        if random.random() > 0.5:
            img = random_blur(img)
        if random.random() > 0.5:
            img = jpeg_artifact(img)
        if random.random() > 0.6:
            img = random_noise(img)
        if random.random() > 0.7:
            try:
                img = perspective_warp(img)
            except Exception:
                pass
    else:
        # Light augmentation
        if random.random() > 0.5:
            img = color_jitter(img)
        if random.random() > 0.5:
            img = random_crop_resize(img)
        if random.random() > 0.5:
            img = random_rotate(img)

    return img


def get_image_count(class_dir: Path) -> int:
    return len([f for f in class_dir.rglob("*") if f.is_file() and f.suffix in EXTS])


def augment_class(class_name: str, target: int, dry_run: bool = False) -> int:
    class_dir = REALWORLD_DIR / class_name
    if not class_dir.exists():
        print(f"  ⚠️  Directory not found: {class_dir}")
        return 0

    # Get source images (prefer original, not already-augmented)
    all_imgs = [f for f in class_dir.iterdir() if f.is_file() and f.suffix in EXTS]
    source_imgs = [f for f in all_imgs if not f.name.startswith("aug_")]
    if not source_imgs:
        source_imgs = all_imgs  # use all if no originals

    current = len(all_imgs)
    needed  = max(0, target - current)

    if needed == 0:
        print(f"  ✅ {class_name:55s}: {current} images (already at target)")
        return 0

    if not source_imgs:
        print(f"  ❌ {class_name:55s}: no source images to augment!")
        return 0

    per_image = math.ceil(needed / len(source_imgs))
    per_image = min(per_image, MAX_AUG_PER_IMAGE)

    print(f"  🔧 {class_name:55s}: {current:4d} → {current + needed} (need {needed}, {per_image}x per source)")

    if dry_run:
        return needed

    generated = 0
    random.seed(42)

    for src_path in source_imgs:
        if generated >= needed:
            break
        try:
            src_img = Image.open(src_path).convert("RGB")
        except Exception:
            continue

        for i in range(per_image):
            if generated >= needed:
                break
            try:
                aug = augment_image(src_img, intensity="heavy")
                # Name by hash of augmented content to avoid collisions
                buf = io.BytesIO()
                aug.thumbnail((800, 800), Image.LANCZOS)
                aug.save(buf, format="JPEG", quality=88)
                sha = hashlib.md5(buf.getvalue()).hexdigest()[:10]
                dest = class_dir / f"aug_{src_path.stem}_{i:03d}_{sha}.jpg"
                if not dest.exists():
                    dest.write_bytes(buf.getvalue())
                    generated += 1
            except Exception as e:
                print(f"    Warning: augmentation failed: {e}")

    print(f"     → Generated {generated} augmented images")
    return generated


def print_status():
    """Print current real-world counts after augmentation."""
    print("\n" + "=" * 70)
    print("  CURRENT REALWORLD COUNTS AFTER AUGMENTATION")
    print("=" * 70)
    total = 0
    for d in sorted(REALWORLD_DIR.iterdir()):
        if d.is_dir():
            c = get_image_count(d)
            total += c
            marker = "✅" if c >= 200 else ("⚠️ " if c >= 50 else "❌")
            bar = "█" * min(c // 20, 40)
            print(f"  {marker} {c:5d}  {bar:40s}  {d.name}")
    print(f"\n  TOTAL: {total} real-world images")


def main():
    parser = argparse.ArgumentParser(description="Augment sparse real-world classes")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET,
                        help=f"Target images per class (default: {DEFAULT_TARGET})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without generating")
    parser.add_argument("--class-filter", type=str, default=None,
                        help="Only augment classes containing this string (e.g. tomato)")
    parser.add_argument("--max-existing", type=int, default=None,
                        help="Only augment classes with fewer than N existing images")
    args = parser.parse_args()

    print("\n🌿 Sparse Class Augmentation")
    print("=" * 70)
    print(f"  Target per class : {args.target}")
    print(f"  Realworld dir    : {REALWORLD_DIR}")
    if args.dry_run:
        print("  MODE             : DRY RUN (no files will be created)")
    print()

    # Check numpy available (needed for perspective warp)
    try:
        import numpy
    except ImportError:
        print("⚠️  numpy not found. Perspective warp augmentation disabled.")
        print("   Install with: pip install numpy\n")

    if not REALWORLD_DIR.exists():
        print(f"❌ Realworld directory not found: {REALWORLD_DIR}")
        sys.exit(1)

    class_dirs = sorted(REALWORLD_DIR.iterdir())
    total_generated = 0

    for class_dir in class_dirs:
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name

        if args.class_filter and args.class_filter.lower() not in class_name.lower():
            continue

        current = get_image_count(class_dir)

        if args.max_existing and current >= args.max_existing:
            continue

        if current >= args.target:
            print(f"  ✅ {class_name:55s}: {current} images (skipping)")
            continue

        generated = augment_class(class_name, args.target, dry_run=args.dry_run)
        total_generated += generated

    print(f"\n  Total generated: {total_generated} images")

    if not args.dry_run:
        print_status()
        print("\n✅ Done! Now retrain with: python train_combined.py --skip-download")
    else:
        print("\n  (Dry run complete — remove --dry-run to actually generate)")


if __name__ == "__main__":
    main()
