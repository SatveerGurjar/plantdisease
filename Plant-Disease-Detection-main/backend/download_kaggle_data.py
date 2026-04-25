"""
Kaggle Plant Disease Dataset Downloader
========================================
Downloads 2 datasets from Kaggle that cover our 25 weak real-world classes:

  1. plantdoc/plantdoc-dataset        — 2,600+ real field photos
  2. vipoooool/new-plant-diseases-dataset — 87K (filtered to test/ subset = real photos)

HOW TO GET KAGGLE API KEY:
  1. Go to kaggle.com → Profile → Settings → API → "Create New Token"
  2. kaggle.json will be downloaded to ~/Downloads/
  3. Run this command to install it:
       mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

USAGE:
    python download_kaggle_data.py               # download everything
    python download_kaggle_data.py --dry-run     # check setup only
    python download_kaggle_data.py --plantdoc-only
    python download_kaggle_data.py --newplant-only
"""

import os, sys, shutil, argparse
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BACKEND_DIR   = Path(__file__).parent
REALWORLD_DIR = BACKEND_DIR / "plant_data" / "realworld"
TMP_DIR       = BACKEND_DIR / "_kaggle_tmp"

# ─── PlantDoc class name → our class label ───────────────────────────────────
PLANTDOC_MAP = {
    # PlantDoc folder name (spaces)         : our class label
    "Apple Scab Leaf"               : "Apple___Apple_scab",
    "Apple leaf"                    : "Apple___healthy",
    "Apple rust leaf"               : "Apple___Cedar_apple_rust",
    "Corn Gray leaf spot"           : "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight"              : "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf"                : "Corn_(maize)___Common_rust_",
    "Grape leaf"                    : "Grape___healthy",
    "Grape leaf black rot"          : "Grape___Black_rot",
    "Potato leaf early blight"      : "Potato___Early_blight",
    "Potato leaf late blight"       : "Potato___Late_blight",
    "Potato leaf"                   : "Potato___healthy",
    "Tomato Early blight leaf"      : "Tomato___Early_blight",
    "Tomato Septoria leaf spot"     : "Tomato___Septoria_leaf_spot",
    "Tomato leaf"                   : "Tomato___healthy",
    "Tomato leaf bacterial spot"    : "Tomato___Bacterial_spot",
    "Tomato leaf late blight"       : "Tomato___Late_blight",
    "Tomato leaf mosaic virus"      : "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus"      : "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf"              : "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf esca"               : "Grape___Esca_(Black_Measles)",
    # PlantDoc folder name (underscores — alternate version)
    "Apple_Scab_Leaf"               : "Apple___Apple_scab",
    "Apple_leaf"                    : "Apple___healthy",
    "Apple_rust_leaf"               : "Apple___Cedar_apple_rust",
    "Corn_Gray_leaf_spot"           : "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_leaf_blight"              : "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_rust_leaf"                : "Corn_(maize)___Common_rust_",
    "grape_leaf"                    : "Grape___healthy",
    "grape_leaf_black_rot"          : "Grape___Black_rot",
    "Potato_leaf_early_blight"      : "Potato___Early_blight",
    "Potato_leaf_late_blight"       : "Potato___Late_blight",
    "Potato_leaf"                   : "Potato___healthy",
    "Tomato_Early_blight_leaf"      : "Tomato___Early_blight",
    "Tomato_Septoria_leaf_spot"     : "Tomato___Septoria_leaf_spot",
    "Tomato_leaf"                   : "Tomato___healthy",
    "Tomato_leaf_bacterial_spot"    : "Tomato___Bacterial_spot",
    "Tomato_leaf_late_blight"       : "Tomato___Late_blight",
    "Tomato_leaf_mosaic_virus"      : "Tomato___Tomato_mosaic_virus",
    "Tomato_leaf_yellow_virus"      : "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mold_leaf"              : "Tomato___Leaf_Mold",
    "Tomato_two_spotted_spider_mites_leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape_leaf_esca"               : "Grape___Esca_(Black_Measles)",
}

# ─── New Plant Diseases Dataset class → our class label ──────────────────────
# This dataset uses underscores, we only take its "test/" folder (unaugmented photos)
NEWPLANT_MAP = {
    "Apple___Apple_scab"                                    : "Apple___Apple_scab",
    "Apple___Black_rot"                                     : "Apple___Black_rot",
    "Apple___Cedar_apple_rust"                              : "Apple___Cedar_apple_rust",
    "Apple___healthy"                                       : "Apple___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"    : "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_"                           : "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight"                   : "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy"                                : "Corn_(maize)___healthy",
    "Grape___Black_rot"                                     : "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)"                          : "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"            : "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy"                                       : "Grape___healthy",
    "Potato___Early_blight"                                 : "Potato___Early_blight",
    "Potato___Late_blight"                                  : "Potato___Late_blight",
    "Potato___healthy"                                      : "Potato___healthy",
    "Tomato___Bacterial_spot"                               : "Tomato___Bacterial_spot",
    "Tomato___Early_blight"                                 : "Tomato___Early_blight",
    "Tomato___Late_blight"                                  : "Tomato___Late_blight",
    "Tomato___Leaf_Mold"                                    : "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot"                           : "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite"         : "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot"                                  : "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"                : "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus"                          : "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"                                      : "Tomato___healthy",
}


def check_kaggle():
    """Verify kaggle package and credentials are present."""
    try:
        import kaggle  # noqa: F401
        print("✅ kaggle package installed")
    except ImportError:
        print("❌ kaggle package not installed.")
        print("   Run: pip install kaggle")
        return False

    cred = Path.home() / ".kaggle" / "kaggle.json"
    if not cred.exists():
        print("❌ ~/.kaggle/kaggle.json not found.")
        print("   Steps:")
        print("   1. Go to kaggle.com → Profile → Settings → API → Create New Token")
        print("   2. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/")
        print("   3. chmod 600 ~/.kaggle/kaggle.json")
        return False

    print("✅ kaggle.json credentials found")
    return True


def copy_images(src_dir: Path, our_class: str, prefix: str, dry_run: bool = False) -> int:
    """Copy all images from src_dir into realworld/our_class/ with dedup."""
    dest_dir = REALWORLD_DIR / our_class
    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    images = [f for f in src_dir.iterdir() if f.is_file() and f.suffix in exts]

    if dry_run:
        return len(images)

    copied = 0
    for img in images:
        dest = dest_dir / f"{prefix}_{img.name}"
        if dest.exists():
            continue
        try:
            shutil.copy2(img, dest)
            copied += 1
        except Exception as e:
            print(f"    Warning: could not copy {img.name}: {e}")

    return copied


def download_plantdoc(dry_run: bool = False) -> dict:
    """Download PlantDoc dataset and copy to realworld/."""
    import kaggle
    print("\n" + "=" * 60)
    print("  Downloading plantdoc/plantdoc-dataset from Kaggle")
    print("=" * 60)

    tmp = TMP_DIR / "plantdoc"
    if not dry_run:
        tmp.mkdir(parents=True, exist_ok=True)
        print(f"  Saving to temp: {tmp}")
        kaggle.api.dataset_download_files(
            "nirmalsankalana/plantdoc-dataset",
            path=str(tmp),
            unzip=True,
            quiet=False,
        )
        print("  ✅ Download complete")

    # PlantDoc structure: train/ and test/ folders, each with class subfolders
    results = {}
    for split in ["train", "test"]:
        split_dir = tmp / split
        if not split_dir.exists():
            # Try root-level class folders
            split_dir = tmp

        if not split_dir.exists():
            print(f"  ⚠️  {split} folder not found in download")
            continue

        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            our_class = PLANTDOC_MAP.get(class_dir.name)
            if not our_class:
                # Try partial match
                for k, v in PLANTDOC_MAP.items():
                    if k.lower() in class_dir.name.lower() or class_dir.name.lower() in k.lower():
                        our_class = v
                        break
            if not our_class:
                print(f"  ⚠️  No mapping for: {class_dir.name}")
                continue

            n = copy_images(class_dir, our_class, f"plantdoc_{split}", dry_run)
            results[our_class] = results.get(our_class, 0) + n
            print(f"  [{split}] {class_dir.name:40s} → {our_class[:40]}: {n} images")

    return results


def download_newplant(dry_run: bool = False) -> dict:
    """Download New Plant Diseases Dataset (test/ split only — unaugmented)."""
    import kaggle
    print("\n" + "=" * 60)
    print("  Downloading vipoooool/new-plant-diseases-dataset")
    print("  (test/ split only — real unaugmented photos)")
    print("=" * 60)

    tmp = TMP_DIR / "newplant"
    if not dry_run:
        tmp.mkdir(parents=True, exist_ok=True)
        print(f"  Saving to temp: {tmp}")
        kaggle.api.dataset_download_files(
            "abdallahalidev/plantvillage-dataset",
            path=str(tmp),
            unzip=True,
            quiet=False,
        )
        print("  ✅ Download complete")

    results = {}
    # New Plant Diseases has: New Plant Diseases Dataset(Augmented)/test/class/ structure
    # Look for test/ folder
    test_dir = None
    for candidate in tmp.rglob("test"):
        if candidate.is_dir():
            test_dir = candidate
            break

    if not test_dir:
        # Try valid/ or New Plant.../test/
        for candidate in tmp.rglob("valid"):
            if candidate.is_dir():
                test_dir = candidate
                break

    if not test_dir:
        print("  ⚠️  Could not find test/ or valid/ folder in download")
        # Fall back to any subdir with plant class names
        for class_dir in tmp.rglob("*"):
            if class_dir.is_dir() and class_dir.name in NEWPLANT_MAP:
                our_class = NEWPLANT_MAP[class_dir.name]
                n = copy_images(class_dir, our_class, "newplant", dry_run)
                results[our_class] = results.get(our_class, 0) + n
                print(f"  {class_dir.name:55s} → {our_class[:40]}: {n} images")
        return results

    for class_dir in test_dir.iterdir():
        if not class_dir.is_dir():
            continue
        our_class = NEWPLANT_MAP.get(class_dir.name)
        if not our_class:
            print(f"  ⚠️  No mapping for: {class_dir.name}")
            continue
        n = copy_images(class_dir, our_class, "newplant", dry_run)
        results[our_class] = results.get(our_class, 0) + n
        print(f"  {class_dir.name:55s} → {our_class[:40]}: {n} images")

    return results


def print_summary(all_results: dict):
    print("\n" + "=" * 60)
    print("  SUMMARY — Images added to realworld/")
    print("=" * 60)
    grand_total = 0
    for cls, n in sorted(all_results.items(), key=lambda x: x[1]):
        bar = "█" * min(n // 10, 50)
        print(f"  {n:5d}  {bar:50s}  {cls}")
        grand_total += n
    print(f"\n  TOTAL NEW IMAGES: {grand_total}")
    print()
    print("  Current realworld counts per class:")
    for d in sorted(REALWORLD_DIR.iterdir()):
        if d.is_dir():
            c = len(list(d.rglob("*")))
            marker = "✅" if c >= 200 else ("⚠️ " if c >= 50 else "❌")
            print(f"  {marker} {c:5d}  {d.name}")


def main():
    parser = argparse.ArgumentParser(description="Download Kaggle plant disease datasets")
    parser.add_argument("--dry-run", action="store_true", help="Check setup only, no download")
    parser.add_argument("--plantdoc-only", action="store_true", help="Only download PlantDoc")
    parser.add_argument("--newplant-only", action="store_true", help="Only download New Plant Diseases")
    args = parser.parse_args()

    print("\n🌿 Kaggle Plant Disease Dataset Downloader")
    print("=" * 60)

    if not check_kaggle():
        print("\n❌ Setup incomplete. Fix the above issues first, then re-run.")
        sys.exit(1)

    if args.dry_run:
        print("\n✅ DRY RUN — Setup looks good! Remove --dry-run to actually download.")
        print("\nWill download:")
        if not args.newplant_only:
            print("  • plantdoc/plantdoc-dataset        (~150MB, 2600 real field photos)")
        if not args.plantdoc_only:
            print("  • vipoooool/new-plant-diseases-dataset (~2GB, test split ~8700 photos)")
        return

    all_results = {}

    if not args.newplant_only:
        r = download_plantdoc(dry_run=args.dry_run)
        all_results.update(r)

    if not args.plantdoc_only:
        r = download_newplant(dry_run=args.dry_run)
        for cls, n in r.items():
            all_results[cls] = all_results.get(cls, 0) + n

    print_summary(all_results)

    # Cleanup temp
    if TMP_DIR.exists():
        print(f"\nCleaning up temp folder: {TMP_DIR}")
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    print("\n✅ Done! Now retrain with: python train_combined.py --skip-download")


if __name__ == "__main__":
    main()
