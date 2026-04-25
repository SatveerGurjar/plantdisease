"""
Quarantine all mislabeled images identified by check_mislabeled.py.
Reads the scan output from /tmp/mislabel_scan.txt and moves each flagged image
into plant_data/quarantine_mislabeled/<original_folder>/ so the training data
is clean without permanently deleting anything.
"""

import os
import re
import shutil

SCAN_FILE = "/tmp/mislabel_scan.txt"
DATA_DIR = "plant_data/train_full"
QUARANTINE_DIR = "plant_data/quarantine_mislabeled"

def parse_scan_output(scan_file):
    """Parse flagged images from the scan summary section."""
    mislabeled = []
    in_summary = False
    current_folder = None

    with open(scan_file) as f:
        for line in f:
            line = line.rstrip()
            # Summary section starts after the ===== line
            if line.startswith("====") and not in_summary:
                # Check next occurrence (second ====)
                in_summary = True
                continue
            if not in_summary:
                continue
            # Folder header: "  FolderName/ (N mislabeled):"
            m = re.match(r"^\s{2}(.+?)/\s+\(\d+ mislabeled\):", line)
            if m:
                current_folder = m.group(1)
                continue
            # Image line: "    filename.jpg -> should be ClassName (XX%)"
            m = re.match(r"^\s{4}(\S+\.jpg)\s+->\s+should be (.+?)\s+\([\d.]+%\)", line)
            if m and current_folder:
                filename = m.group(1)
                mislabeled.append((current_folder, filename))

    return mislabeled


def quarantine_images(mislabeled):
    moved = 0
    skipped = 0
    errors = 0

    for folder, filename in mislabeled:
        src = os.path.join(DATA_DIR, folder, filename)
        dst_dir = os.path.join(QUARANTINE_DIR, folder)
        dst = os.path.join(dst_dir, filename)

        if not os.path.exists(src):
            print(f"  SKIP (not found): {src}")
            skipped += 1
            continue

        os.makedirs(dst_dir, exist_ok=True)

        try:
            shutil.move(src, dst)
            moved += 1
            print(f"  MOVED: {folder}/{filename}")
        except Exception as e:
            print(f"  ERROR: {folder}/{filename} — {e}")
            errors += 1

    return moved, skipped, errors


def main():
    print(f"Reading scan results from {SCAN_FILE} ...")
    mislabeled = parse_scan_output(SCAN_FILE)
    print(f"Found {len(mislabeled)} images to quarantine.\n")

    if not mislabeled:
        print("Nothing to do.")
        return

    print("Moving files ...")
    moved, skipped, errors = quarantine_images(mislabeled)

    print(f"\n{'='*50}")
    print(f"Done!")
    print(f"  Moved   : {moved}")
    print(f"  Skipped : {skipped}  (already gone or not found)")
    print(f"  Errors  : {errors}")

    # Show quarantine counts per folder
    print("\nQuarantine folder sizes:")
    for d in sorted(os.listdir(QUARANTINE_DIR)):
        full = os.path.join(QUARANTINE_DIR, d)
        if os.path.isdir(full):
            n = len(os.listdir(full))
            print(f"  {d}: {n} images")


if __name__ == "__main__":
    main()
