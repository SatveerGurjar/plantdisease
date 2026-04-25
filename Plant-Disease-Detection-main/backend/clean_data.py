"""
Data Cleaning Script — Plant Disease Detection
================================================
Cleans training data BEFORE model training:
  1. Remove corrupt / unreadable images
  2. Remove tiny images (< 50x50 px)
  3. Remove near-duplicate images (perceptual hash)
  4. Report per-class statistics
  5. Cap oversized classes & warn about undersized classes

Usage:
    python clean_data.py                        # clean train_full (default)
    python clean_data.py --data plant_data/train
    python clean_data.py --dry-run               # report only, don't delete
"""

import os, sys, hashlib, argparse
from pathlib import Path
from collections import defaultdict

from PIL import Image

BACKEND_DIR = Path(__file__).parent
TARGET_CLASSES = sorted([
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
])

MIN_SIZE = 50  # minimum width/height in pixels


def phash_simple(img: Image.Image, hash_size: int = 8) -> str:
    """Simple perceptual hash: resize to small grayscale, threshold at mean."""
    img = img.convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    import numpy as np
    pixels = np.array(img, dtype=float)
    mean_val = pixels.mean()
    bits = (pixels > mean_val).flatten()
    # Pack bits into hex
    hash_int = 0
    for bit in bits:
        hash_int = (hash_int << 1) | int(bit)
    return format(hash_int, f"0{hash_size * hash_size // 4}x")


def hamming_distance(h1: str, h2: str) -> int:
    """Hamming distance between two hex hash strings."""
    i1 = int(h1, 16)
    i2 = int(h2, 16)
    return bin(i1 ^ i2).count("1")


def clean_class_dir(class_dir: Path, dry_run: bool = False):
    """Clean a single class directory. Returns stats dict."""
    stats = {"total": 0, "corrupt": 0, "tiny": 0, "duplicate": 0, "kept": 0}
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [f for f in class_dir.iterdir()
              if f.is_file() and f.suffix.lower() in exts]
    stats["total"] = len(images)

    valid_images = []
    hashes = {}  # phash -> first file path

    for img_path in sorted(images):
        # 1. Corrupt check
        try:
            img = Image.open(img_path)
            img.verify()  # verify integrity
            img = Image.open(img_path)  # re-open after verify
            img.load()  # force full decode
        except Exception:
            stats["corrupt"] += 1
            if not dry_run:
                img_path.unlink()
            continue

        # 2. Size check
        w, h = img.size
        if w < MIN_SIZE or h < MIN_SIZE:
            stats["tiny"] += 1
            if not dry_run:
                img_path.unlink()
            continue

        # 3. Duplicate check via perceptual hash
        try:
            h_val = phash_simple(img)
            # Check against existing hashes — hamming distance <= 4 means near-duplicate
            is_dup = False
            for existing_hash in hashes:
                if hamming_distance(h_val, existing_hash) <= 4:
                    is_dup = True
                    break
            if is_dup:
                stats["duplicate"] += 1
                if not dry_run:
                    img_path.unlink()
                continue
            hashes[h_val] = img_path
        except Exception:
            pass  # keep the image if hashing fails

        valid_images.append(img_path)

    stats["kept"] = len(valid_images)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Clean training data")
    parser.add_argument("--data", type=str, default=None,
                        help="Data directory (default: plant_data/train_full)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report only, don't delete files")
    args = parser.parse_args()

    if args.data:
        data_dir = Path(args.data)
    else:
        data_dir = BACKEND_DIR / "plant_data" / "train_full"
        if not data_dir.exists():
            data_dir = BACKEND_DIR / "plant_data" / "train"

    if not data_dir.exists():
        print(f"ERROR: Data directory not found: {data_dir}")
        sys.exit(1)

    mode = "DRY RUN" if args.dry_run else "CLEANING"
    print(f"{'=' * 60}")
    print(f"  DATA CLEANING — {mode}")
    print(f"  Directory: {data_dir}")
    print(f"{'=' * 60}\n")

    total_stats = {"total": 0, "corrupt": 0, "tiny": 0, "duplicate": 0, "kept": 0}
    class_sizes = {}

    available = [c for c in TARGET_CLASSES if (data_dir / c).is_dir()]
    if not available:
        # Try all subdirectories
        available = [d.name for d in sorted(data_dir.iterdir()) if d.is_dir()]

    for cls_name in available:
        cls_dir = data_dir / cls_name
        if not cls_dir.is_dir():
            continue

        stats = clean_class_dir(cls_dir, dry_run=args.dry_run)
        class_sizes[cls_name] = stats["kept"]

        for k in total_stats:
            total_stats[k] += stats[k]

        removed = stats["corrupt"] + stats["tiny"] + stats["duplicate"]
        status = ""
        if removed > 0:
            status = f"  [removed {removed}: {stats['corrupt']}c {stats['tiny']}t {stats['duplicate']}d]"
        print(f"  {cls_name}: {stats['total']} → {stats['kept']}{status}")

    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total images scanned: {total_stats['total']}")
    print(f"  Corrupt removed:      {total_stats['corrupt']}")
    print(f"  Tiny removed:         {total_stats['tiny']}")
    print(f"  Duplicates removed:   {total_stats['duplicate']}")
    print(f"  Images kept:          {total_stats['kept']}")

    # Class balance report
    if class_sizes:
        sizes = list(class_sizes.values())
        min_cls = min(class_sizes, key=class_sizes.get)
        max_cls = max(class_sizes, key=class_sizes.get)
        print(f"\n  Class balance:")
        print(f"    Smallest: {min_cls} = {class_sizes[min_cls]}")
        print(f"    Largest:  {max_cls} = {class_sizes[max_cls]}")
        if class_sizes[min_cls] > 0:
            ratio = class_sizes[max_cls] / class_sizes[min_cls]
            print(f"    Imbalance ratio: {ratio:.1f}x")
        if class_sizes[min_cls] < 200:
            print(f"\n  ⚠️  WARNING: {min_cls} has only {class_sizes[min_cls]} images.")
            print(f"     Consider collecting more data or using heavy augmentation.")

    # Also clean PlantDoc if it exists
    pd_dir = BACKEND_DIR / "plant_data" / "plantdoc"
    if pd_dir.exists():
        print(f"\n{'=' * 60}")
        print(f"  CLEANING PlantDoc — {mode}")
        print(f"{'=' * 60}")
        pd_total = {"total": 0, "corrupt": 0, "tiny": 0, "duplicate": 0, "kept": 0}
        for cls_dir in sorted(pd_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            stats = clean_class_dir(cls_dir, dry_run=args.dry_run)
            for k in pd_total:
                pd_total[k] += stats[k]
            removed = stats["corrupt"] + stats["tiny"] + stats["duplicate"]
            if removed > 0:
                print(f"  {cls_dir.name}: {stats['total']} → {stats['kept']}  [removed {removed}]")
        print(f"  PlantDoc: {pd_total['total']} → {pd_total['kept']} (removed {pd_total['total'] - pd_total['kept']})")

    print(f"\n  ✅ Done.")


if __name__ == "__main__":
    main()
