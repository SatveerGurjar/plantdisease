"""
Train Plant Disease Detection — COMBINED (PlantVillage + PlantDoc Real-World)
=============================================================================
Best possible accuracy:  PlantVillage (31K lab images, augmented backgrounds)
                       + PlantDoc    (2.5K real-world images, no bg swap needed)
                       = ~34K images, both domains covered.

PlantVillage images  → background swap augmentation (white bg → random bg)
PlantDoc images      → light augmentation only (already real-world)

Architecture: MobileNetV2 (ImageNet pretrained) + custom classification head
Training: 2-phase (frozen base → fine-tune last 50 layers)

Usage:
    python train_combined.py                          # auto-download PlantDoc + use train_full
    python train_combined.py --pv plant_data/train    # use smaller PlantVillage set
    python train_combined.py --skip-download          # if PlantDoc already downloaded
"""

import os, sys, json, shutil, argparse, zipfile, glob
import numpy as np
from pathlib import Path
from collections import defaultdict

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization,
    GaussianNoise
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from PIL import Image, ImageFilter, ImageEnhance

# ─── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE      = 224
BATCH_SIZE    = 32
EPOCHS_PHASE1 = 15    # frozen base
EPOCHS_PHASE2 = 25    # fine-tune

BACKEND_DIR   = Path(__file__).parent
MODELS_DIR    = BACKEND_DIR / "models"
PLANTDOC_DIR  = BACKEND_DIR / "plant_data" / "plantdoc"
MODELS_DIR.mkdir(exist_ok=True)

# Checkpoint/resume paths
CHECKPOINT_WEIGHTS = MODELS_DIR / "checkpoint_latest.h5"
CHECKPOINT_STATE   = MODELS_DIR / "checkpoint_state.json"

# 25 target classes (same order everywhere)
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

# ═══════════════════════════════════════════════════════════════════════════════
#  PlantDoc → our class name mapping
#  PlantDoc uses different folder names; this maps them to our TARGET_CLASSES.
#  Only classes that match our 5 supported plants are included.
# ═══════════════════════════════════════════════════════════════════════════════
PLANTDOC_CLASS_MAP = {
    # Apple
    "Apple Scab Leaf":                "Apple___Apple_scab",
    "Apple leaf":                     "Apple___healthy",
    "Apple rust leaf":                "Apple___Cedar_apple_rust",
    # Corn
    "Corn leaf blight":               "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf":                  "Corn_(maize)___Common_rust_",
    "corn leaf blight":               "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf":                  "Corn_(maize)___Common_rust_",
    # Grape
    "Grape leaf":                     "Grape___healthy",
    "Grape leaf black rot":           "Grape___Black_rot",
    "grape leaf":                     "Grape___healthy",
    "grape leaf black rot":           "Grape___Black_rot",
    # Potato
    "Potato leaf early blight":       "Potato___Early_blight",
    "Potato leaf late blight":        "Potato___Late_blight",
    "Potato leaf":                    "Potato___healthy",
    "potato leaf early blight":       "Potato___Early_blight",
    "potato leaf late blight":        "Potato___Late_blight",
    "potato leaf":                    "Potato___healthy",
    # Tomato
    "Tomato Early blight leaf":       "Tomato___Early_blight",
    "Tomato leaf bacterial spot":     "Tomato___Bacterial_spot",
    "Tomato leaf late blight":        "Tomato___Late_blight",
    "Tomato leaf mosaic virus":       "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus":       "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf":                    "Tomato___healthy",
    "Tomato mold leaf":               "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot":      "Tomato___Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "tomato leaf":                    "Tomato___healthy",
    "tomato leaf late blight":        "Tomato___Late_blight",
    "tomato leaf yellow virus":       "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  STEP 0: Download PlantDoc dataset
# ═══════════════════════════════════════════════════════════════════════════════

def download_plantdoc():
    """Download PlantDoc dataset from GitHub and organize into class folders."""
    if PLANTDOC_DIR.exists() and any(PLANTDOC_DIR.iterdir()):
        existing = [d.name for d in PLANTDOC_DIR.iterdir() if d.is_dir()]
        if len(existing) > 0:
            total = sum(len(list(d.glob("*"))) for d in PLANTDOC_DIR.iterdir() if d.is_dir())
            print(f"  PlantDoc already exists: {len(existing)} folders, {total} images")
            return True

    print("=" * 60)
    print("  DOWNLOADING PlantDoc Real-World Dataset")
    print("=" * 60)

    import urllib.request

    # PlantDoc dataset ZIP from the official GitHub repo
    zip_url = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
    zip_path = BACKEND_DIR / "plant_data" / "plantdoc_download.zip"
    extract_dir = BACKEND_DIR / "plant_data" / "plantdoc_raw"

    PLANTDOC_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  Downloading from GitHub...")
    try:
        urllib.request.urlretrieve(zip_url, str(zip_path))
        print(f"  Downloaded: {zip_path.stat().st_size / 1024 / 1024:.1f} MB")
    except Exception as e:
        print(f"  ERROR: Download failed: {e}")
        print("  Falling back to PlantVillage-only training (still good!)")
        return False

    # Extract
    print("  Extracting...")
    with zipfile.ZipFile(str(zip_path), 'r') as zf:
        zf.extractall(str(extract_dir))

    # Find the train folder inside the extracted archive
    # Structure: PlantDoc-Dataset-master/train/ClassName/images...
    train_dirs = list(extract_dir.rglob("train"))
    if not train_dirs:
        # Try looking for any directory with image folders
        train_dirs = [d for d in extract_dir.rglob("*") if d.is_dir()
                      and any(f.suffix.lower() in ('.jpg', '.jpeg', '.png') for f in d.iterdir() if f.is_file())]

    # Find root of class folders
    root = None
    for td in sorted(train_dirs, key=lambda x: len(str(x))):
        if td.name == "train" and any(d.is_dir() for d in td.iterdir()):
            root = td
            break

    if root is None:
        # Try to find class-level directories directly
        for d in extract_dir.rglob("*"):
            if d.is_dir():
                images = list(d.glob("*.jpg")) + list(d.glob("*.JPG")) + list(d.glob("*.png"))
                if images and d.parent.name in ("train", "test"):
                    root = d.parent
                    break

    if root is None:
        print("  WARNING: Could not find PlantDoc train folder structure")
        print("  Falling back to PlantVillage-only training")
        _cleanup_download(zip_path, extract_dir)
        return False

    # Organize into our class structure
    mapped_count = 0
    for src_dir in sorted(root.iterdir()):
        if not src_dir.is_dir():
            continue
        folder_name = src_dir.name
        # Try direct mapping
        our_class = PLANTDOC_CLASS_MAP.get(folder_name)
        if our_class is None:
            # Try case-insensitive
            for key, val in PLANTDOC_CLASS_MAP.items():
                if key.lower() == folder_name.lower():
                    our_class = val
                    break
        if our_class is None:
            print(f"    SKIP (no match): {folder_name}")
            continue

        dst_dir = PLANTDOC_DIR / our_class
        dst_dir.mkdir(parents=True, exist_ok=True)

        images = list(src_dir.glob("*.jpg")) + list(src_dir.glob("*.JPG")) + \
                 list(src_dir.glob("*.jpeg")) + list(src_dir.glob("*.png"))
        for img_path in images:
            # Prefix with "pd_" to avoid name collisions
            dst_path = dst_dir / f"pd_{img_path.name}"
            shutil.copy2(str(img_path), str(dst_path))
            mapped_count += 1

        print(f"    {folder_name} → {our_class}: {len(images)} images")

    print(f"\n  PlantDoc mapped: {mapped_count} real-world images")

    # Cleanup downloaded zip and raw extract
    _cleanup_download(zip_path, extract_dir)

    return mapped_count > 0


def _cleanup_download(zip_path, extract_dir):
    """Remove temporary download files."""
    try:
        if zip_path.exists():
            zip_path.unlink()
        if extract_dir.exists():
            shutil.rmtree(str(extract_dir))
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Background Augmentation (for PlantVillage images only)
# ═══════════════════════════════════════════════════════════════════════════════

def _random_background(size):
    """Generate a realistic random background.

    Choices now include grass, soil, concrete and wood textures so the model
    sees the same backgrounds it will encounter in real-world (iNaturalist-style)
    photos.  These are the backgrounds that caused the domain-gap failures in
    the April 2026 real-world evaluation.
    """
    h, w = size
    choice = np.random.randint(9)   # expanded from 5 → 9
    if choice == 0:
        # Solid random colour
        color = np.random.randint(40, 180, size=3, dtype=np.uint8)
        bg = np.full((h, w, 3), color, dtype=np.uint8)
    elif choice == 1:
        # Full random noise
        bg = np.random.randint(30, 200, size=(h, w, 3), dtype=np.uint8)
    elif choice == 2:
        # Gradient
        top = np.random.randint(50, 200, size=3)
        bot = np.random.randint(50, 200, size=3)
        alpha = np.linspace(0, 1, h).reshape(h, 1, 1)
        bg = ((1 - alpha) * top + alpha * bot).astype(np.uint8)
        bg = np.broadcast_to(bg, (h, w, 3)).copy()
    elif choice == 3:
        # Green-grass texture (the #1 real-world background)
        base_g = np.random.randint(60, 130)
        bg = np.random.normal(
            loc=[base_g * 0.45, base_g, base_g * 0.25],
            scale=[15, 20, 10], size=(h, w, 3)
        ).clip(0, 255).astype(np.uint8)
        # Add fine grass-blade streaks (vertical noise bands)
        streak_cols = np.random.choice(w, size=w // 4, replace=False)
        for c in streak_cols:
            cw = np.random.randint(1, 3)
            brightness = np.random.uniform(0.7, 1.3)
            c1, c2 = c, min(w, c + cw)
            bg[:, c1:c2] = np.clip(bg[:, c1:c2] * brightness, 0, 255).astype(np.uint8)
    elif choice == 4:
        # Soil / dark-earth texture
        base = np.random.randint(60, 130)
        bg = np.random.normal(
            loc=[base * 1.05, base * 0.75, base * 0.45],
            scale=[18, 14, 10], size=(h, w, 3)
        ).clip(0, 255).astype(np.uint8)
        # Add clumps (darker patches)
        for _ in range(np.random.randint(3, 10)):
            cy, cx = np.random.randint(0, h), np.random.randint(0, w)
            ry, rx = np.random.randint(5, 25), np.random.randint(5, 25)
            y1, y2 = max(0, cy - ry), min(h, cy + ry)
            x1, x2 = max(0, cx - rx), min(w, cx + rx)
            bg[y1:y2, x1:x2] = np.clip(bg[y1:y2, x1:x2] * 0.7, 0, 255).astype(np.uint8)
    elif choice == 5:
        # Concrete / asphalt (gray with slight variation)
        base = np.random.randint(100, 180)
        bg = np.random.normal(
            loc=[base, base * 0.97, base * 0.93],
            scale=[12, 12, 11], size=(h, w, 3)
        ).clip(0, 255).astype(np.uint8)
    elif choice == 6:
        # Wood / table surface (warm brown)
        base = np.random.randint(80, 160)
        bg = np.random.normal(
            loc=[base * 1.15, base * 0.85, base * 0.50],
            scale=[16, 14, 10], size=(h, w, 3)
        ).clip(0, 255).astype(np.uint8)
        # Add wood-grain streaks (horizontal)
        grain_rows = np.random.choice(h, size=h // 6, replace=False)
        for rl in grain_rows:
            scale = np.random.uniform(0.8, 1.2)
            rw = np.random.randint(1, 4)
            r1, r2 = rl, min(h, rl + rw)
            bg[r1:r2, :] = np.clip(bg[r1:r2, :] * scale, 0, 255).astype(np.uint8)
    elif choice == 7:
        # Mixed outdoor: half-sky half-grass
        sky_h = np.random.randint(h // 4, 3 * h // 4)
        sky_base = np.random.randint(100, 200)
        sky = np.random.normal(
            loc=[sky_base * 0.55, sky_base * 0.75, sky_base],
            scale=[12, 12, 15], size=(sky_h, w, 3)
        ).clip(0, 255).astype(np.uint8)
        grass_base = np.random.randint(50, 120)
        grass = np.random.normal(
            loc=[grass_base * 0.45, grass_base, grass_base * 0.25],
            scale=[14, 18, 10], size=(h - sky_h, w, 3)
        ).clip(0, 255).astype(np.uint8)
        bg = np.concatenate([sky, grass], axis=0)
    else:
        # Original brown-tone fallback
        base = np.random.randint(60, 140)
        bg = np.random.normal(
            loc=[base * 1.1, base * 0.8, base * 0.5],
            scale=[18, 15, 12], size=(h, w, 3)
        ).clip(0, 255).astype(np.uint8)
    return bg


def _extract_leaf_mask(img_arr):
    from scipy import ndimage
    r, g, b = img_arr[:,:,0].astype(float), img_arr[:,:,1].astype(float), img_arr[:,:,2].astype(float)
    is_white = (r > 200) & (g > 200) & (b > 200)
    is_light = (r > 180) & (g > 180) & (b > 180) & (np.abs(r-g) < 20) & (np.abs(g-b) < 20)
    leaf_mask = ~(is_white | is_light)
    leaf_mask = ndimage.binary_dilation(leaf_mask, iterations=2)
    leaf_mask = ndimage.binary_erosion(leaf_mask, iterations=2)
    leaf_mask = ndimage.binary_fill_holes(leaf_mask)
    return leaf_mask.astype(np.uint8)


def _apply_background_swap(img_arr):
    """80% chance to replace white bg with a realistic random bg (PlantVillage images).

    Increased from 50% → 80% after the April 2026 real-world evaluation showed
    the model was overconfident on images with grass/soil/concrete backgrounds —
    a classic domain gap caused by training mostly on white-background lab photos.
    """
    if np.random.random() > 0.80:   # was 0.5; now only skips 20% of the time
        return img_arr
    h, w = img_arr.shape[:2]
    mask = _extract_leaf_mask(img_arr)
    if mask.mean() > 0.85 or mask.mean() < 0.05:
        return img_arr
    bg = _random_background((h, w))
    mask_3d = np.stack([mask]*3, axis=-1)
    return np.where(mask_3d, img_arr, bg).astype(np.uint8)


def _add_gaussian_noise(img_arr):
    if np.random.random() > 0.3:
        return img_arr
    sigma = np.random.uniform(5, 25)
    noise = np.random.normal(0, sigma, img_arr.shape)
    return (img_arr.astype(float) + noise).clip(0, 255).astype(np.uint8)


def _add_blur(img_pil):
    if np.random.random() > 0.3:
        return img_pil
    return img_pil.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(0.3, 1.5)))


def _random_erasing(img_arr):
    if np.random.random() > 0.3:
        return img_arr
    h, w = img_arr.shape[:2]
    result = img_arr.copy()
    for _ in range(np.random.randint(1, 4)):
        ph = np.random.randint(int(h*0.05), int(h*0.15)+1)
        pw = np.random.randint(int(w*0.05), int(w*0.15)+1)
        y, x = np.random.randint(0, h-ph), np.random.randint(0, w-pw)
        result[y:y+ph, x:x+pw] = np.random.randint(0, 256, size=3, dtype=np.uint8)
    return result


def _random_jpeg(img_pil):
    if np.random.random() > 0.3:
        return img_pil
    import io
    buf = io.BytesIO()
    img_pil.save(buf, format='JPEG', quality=np.random.randint(50, 95))
    buf.seek(0)
    return Image.open(buf).copy()


def _random_brightness_contrast(img_pil):
    if np.random.random() > 0.4:
        return img_pil
    img_pil = ImageEnhance.Brightness(img_pil).enhance(np.random.uniform(0.6, 1.4))
    img_pil = ImageEnhance.Contrast(img_pil).enhance(np.random.uniform(0.7, 1.3))
    return img_pil


# ═══════════════════════════════════════════════════════════════════════════════
#  Custom Data Generator — handles PlantVillage + PlantDoc differently
# ═══════════════════════════════════════════════════════════════════════════════

class CombinedAugGenerator(keras.utils.Sequence):
    """
    PlantVillage images → background swap + full augmentation
    PlantDoc images     → light augmentation only (already real-world)
    """

    def __init__(self, file_paths, labels, is_realworld, num_classes,
                 batch_size=32, augment=True, shuffle=True):
        self.file_paths = np.array(file_paths)
        self.labels = np.array(labels)
        self.is_realworld = np.array(is_realworld)  # True for PlantDoc images
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.indices = np.arange(len(self.file_paths))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.file_paths) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_x, batch_y = [], []
        for i in batch_idx:
            img = self._load_and_augment(self.file_paths[i], self.is_realworld[i])
            batch_x.append(img)
            y = np.zeros(self.num_classes, dtype=np.float32)
            y[self.labels[i]] = 1.0
            batch_y.append(y)
        return np.array(batch_x, dtype=np.float32), np.array(batch_y, dtype=np.float32)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def _load_and_augment(self, path, is_real):
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)

        if self.augment:
            if not is_real:
                # ─── PlantVillage: heavy augmentation + background swap ───
                arr = np.array(img)
                arr = _apply_background_swap(arr)
                img = Image.fromarray(arr)

                # Strong geometric
                angle = np.random.uniform(-40, 40)
                img = img.rotate(angle, resample=Image.BILINEAR, expand=False,
                                 fillcolor=tuple(np.random.randint(30, 200, 3)))
                if np.random.random() > 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                if np.random.random() > 0.5:
                    img = img.transpose(Image.FLIP_TOP_BOTTOM)
                if np.random.random() > 0.4:
                    w, h = img.size
                    zoom = np.random.uniform(0.75, 1.0)
                    cw, ch = int(w*zoom), int(h*zoom)
                    l, t = np.random.randint(0, w-cw+1), np.random.randint(0, h-ch+1)
                    img = img.crop((l, t, l+cw, t+ch))

                img = _random_brightness_contrast(img)
                img = _add_blur(img)
                img = _random_jpeg(img)
                arr = np.array(img)
                arr = _add_gaussian_noise(arr)
                arr = _random_erasing(arr)
                img = Image.fromarray(arr)

            else:
                # ─── PlantDoc: light augmentation (already real-world) ───
                # Just mild geometric + color — don't destroy real features
                if np.random.random() > 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                angle = np.random.uniform(-15, 15)
                img = img.rotate(angle, resample=Image.BILINEAR, expand=False,
                                 fillcolor=(0, 0, 0))
                img = _random_brightness_contrast(img)

        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Loading — combine PlantVillage + PlantDoc
# ═══════════════════════════════════════════════════════════════════════════════

def load_combined_dataset(pv_dir, pd_dir):
    """Load both datasets, merge, split train/val."""
    print("=" * 60)
    print("  STEP 1: Loading Combined Dataset")
    print("=" * 60)

    available = [c for c in TARGET_CLASSES if (pv_dir / c).is_dir()]
    class_to_idx = {name: i for i, name in enumerate(available)}

    file_paths = []
    labels = []
    is_realworld = []   # False = PlantVillage, True = PlantDoc

    # ─── Load PlantVillage ───
    print("\n  📦 PlantVillage (lab images + bg augmentation):")
    pv_count = 0
    for cls_name in available:
        cls_dir = pv_dir / cls_name
        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.JPG")) + \
                 list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
        for img_path in images:
            file_paths.append(str(img_path))
            labels.append(class_to_idx[cls_name])
            is_realworld.append(False)
        pv_count += len(images)
        print(f"    {cls_name}: {len(images)}")
    print(f"  PlantVillage total: {pv_count}")

    # ─── Load PlantDoc ───
    pd_count = 0
    if pd_dir.exists():
        print(f"\n  🌿 PlantDoc (real-world images):")
        for cls_name in available:
            cls_dir = pd_dir / cls_name
            if not cls_dir.exists():
                continue
            images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.JPG")) + \
                     list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
            if not images:
                continue
            for img_path in images:
                file_paths.append(str(img_path))
                labels.append(class_to_idx[cls_name])
                is_realworld.append(True)
            pd_count += len(images)
            print(f"    {cls_name}: {len(images)}")
        print(f"  PlantDoc total: {pd_count}")
    else:
        print("\n  ⚠️  PlantDoc not found — training with PlantVillage only")

    # ─── Load downloaded real-world images (iNat + GBIF + Flickr) ───
    rw_dir    = BACKEND_DIR / "plant_data" / "realworld"
    rw_count  = 0
    if rw_dir.exists():
        print(f"\n  🌍 Downloaded real-world images (iNat/GBIF/Flickr):")
        for cls_name in available:
            cls_dir = rw_dir / cls_name
            if not cls_dir.exists():
                continue
            images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.JPG")) + \
                     list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
            if not images:
                continue
            for img_path in images:
                file_paths.append(str(img_path))
                labels.append(class_to_idx[cls_name])
                is_realworld.append(True)   # light augmentation — no bg swap
            rw_count += len(images)
            print(f"    {cls_name}: {len(images)}")
        print(f"  Downloaded real-world total: {rw_count}")

    total = len(file_paths)
    print(f"\n  ═══ COMBINED: {total} images ({pv_count} lab + {pd_count} PlantDoc + {rw_count} downloaded real-world) ═══")
    print(f"  Classes: {len(available)}")

    # ─── Stratified split (85/15) — preserves class proportions ───
    from sklearn.model_selection import train_test_split
    indices = list(range(total))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.15, stratify=labels, random_state=42
    )

    train_paths   = [file_paths[i] for i in train_idx]
    train_labels  = [labels[i] for i in train_idx]
    train_real    = [is_realworld[i] for i in train_idx]
    val_paths     = [file_paths[i] for i in val_idx]
    val_labels    = [labels[i] for i in val_idx]
    val_real      = [is_realworld[i] for i in val_idx]

    # ─── Balance classes: oversample minority, cap majority ───
    # Target: each class should have between MIN_PER_CLASS and MAX_PER_CLASS
    MIN_PER_CLASS = 600   # oversample tiny classes up to this
    MAX_PER_CLASS = 2000  # cap huge classes (Tomato_healthy=5357 biases model)
    from collections import defaultdict
    class_indices = defaultdict(list)
    for i, lbl in enumerate(train_labels):
        class_indices[lbl].append(i)

    balanced_indices = []
    for cls_id, idx_list in class_indices.items():
        n = len(idx_list)
        cls_name = available[cls_id] if cls_id < len(available) else str(cls_id)
        if n < MIN_PER_CLASS:
            # Oversample: repeat indices to reach MIN_PER_CLASS
            oversampled = list(idx_list) * (MIN_PER_CLASS // n + 1)
            oversampled = oversampled[:MIN_PER_CLASS]
            balanced_indices.extend(oversampled)
            print(f"    ↑ Oversampled {cls_name}: {n} → {MIN_PER_CLASS}")
        elif n > MAX_PER_CLASS:
            # Cap: randomly select MAX_PER_CLASS
            np.random.seed(42)
            capped = list(np.random.choice(idx_list, MAX_PER_CLASS, replace=False))
            balanced_indices.extend(capped)
            print(f"    ↓ Capped {cls_name}: {n} → {MAX_PER_CLASS}")
        else:
            balanced_indices.extend(idx_list)

    # Rebuild balanced training set
    train_paths   = [train_paths[i] for i in balanced_indices]
    train_labels  = [train_labels[i] for i in balanced_indices]
    train_real    = [train_real[i] for i in balanced_indices]

    real_in_train = sum(train_real)
    print(f"  Train (balanced): {len(train_paths)} ({real_in_train} real-world)")
    print(f"  Val:   {len(val_paths)}")

    # Class weights (still use balanced weights on top of resampling)
    from sklearn.utils.class_weight import compute_class_weight
    unique_labels = np.unique(train_labels)
    weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels)
    class_weights = dict(zip(unique_labels.astype(int), weights))

    return (train_paths, train_labels, train_real,
            val_paths, val_labels, val_real,
            available, class_to_idx, class_weights)


# ═══════════════════════════════════════════════════════════════════════════════
#  Model
# ═══════════════════════════════════════════════════════════════════════════════

def build_model(num_classes):
    print("\n" + "=" * 60)
    print("  STEP 2: Building MobileNetV2 Model")
    print("=" * 60)

    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                       include_top=False, weights="imagenet")
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = GaussianNoise(0.1)(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(optimizer=Adam(learning_rate=1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    trainable = sum(p.numpy().size for p in model.trainable_weights)
    total_params = sum(p.numpy().size for p in model.weights)
    print(f"  Architecture: MobileNetV2 + Custom Head")
    print(f"  Params: {total_params:,} total, {trainable:,} trainable")
    print(f"  Output classes: {num_classes}")
    return model, base


# ═══════════════════════════════════════════════════════════════════════════════
#  Checkpoint callback for resume support
# ═══════════════════════════════════════════════════════════════════════════════

class ResumeCheckpoint(keras.callbacks.Callback):
    """Save training state after every epoch so training can be resumed."""

    def __init__(self, phase, best_val_acc=0.0):
        super().__init__()
        self.phase = phase
        self.best_val_acc = best_val_acc

    def on_epoch_end(self, epoch, logs=None):
        # Save weights
        self.model.save(str(CHECKPOINT_WEIGHTS))
        # Update best
        val_acc = logs.get("val_accuracy", 0.0)
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
        # Save state
        state = {
            "phase": self.phase,
            "epoch": epoch + 1,  # next epoch to run
            "best_val_accuracy": float(self.best_val_acc),
            "completed": False
        }
        with open(CHECKPOINT_STATE, "w") as f:
            json.dump(state, f, indent=2)
        print(f"  💾 Checkpoint saved (phase {self.phase}, epoch {epoch+1}, best={self.best_val_acc:.2%})")


def _load_resume_state():
    """Load checkpoint state if exists."""
    if CHECKPOINT_STATE.exists() and CHECKPOINT_WEIGHTS.exists():
        with open(CHECKPOINT_STATE) as f:
            state = json.load(f)
        if not state.get("completed", False):
            return state
    return None


def _clear_checkpoint():
    """Remove checkpoint files after training completes."""
    for p in [CHECKPOINT_WEIGHTS, CHECKPOINT_STATE]:
        if p.exists():
            p.unlink()


# ═══════════════════════════════════════════════════════════════════════════════
#  Training (with resume support)
# ═══════════════════════════════════════════════════════════════════════════════

def train(pv_dir, pd_dir):
    (train_paths, train_labels, train_real,
     val_paths, val_labels, val_real,
     class_names, class_to_idx, class_weights) = load_combined_dataset(pv_dir, pd_dir)

    num_classes = len(class_names)
    model, base = build_model(num_classes)

    # Training: augmented (bg swap for PV, light for PD)
    train_gen = CombinedAugGenerator(
        train_paths, train_labels, train_real, num_classes,
        batch_size=BATCH_SIZE, augment=True, shuffle=True
    )
    # Validation: no augmentation
    val_gen = CombinedAugGenerator(
        val_paths, val_labels, val_real, num_classes,
        batch_size=BATCH_SIZE, augment=False, shuffle=False
    )

    save_path = str(MODELS_DIR / "best_model_combined.h5")

    # ─── Check for resume ───
    resume_state = _load_resume_state()
    start_phase = 1
    phase1_start_epoch = 0
    phase2_start_epoch = 0
    best_so_far = 0.0

    if resume_state:
        print("\n" + "=" * 60)
        print("  ♻️  RESUMING FROM CHECKPOINT")
        print(f"  Phase: {resume_state['phase']}, Epoch: {resume_state['epoch']}")
        print(f"  Best accuracy so far: {resume_state['best_val_accuracy']:.2%}")
        print("=" * 60)

        model.load_weights(str(CHECKPOINT_WEIGHTS))
        best_so_far = resume_state["best_val_accuracy"]

        if resume_state["phase"] == 1:
            start_phase = 1
            phase1_start_epoch = resume_state["epoch"]
        elif resume_state["phase"] == 2:
            start_phase = 2
            phase2_start_epoch = resume_state["epoch"]
            # Need to unfreeze layers for phase 2
            base.trainable = True
            for layer in base.layers[:-50]:
                layer.trainable = False
            model.compile(optimizer=Adam(learning_rate=1e-4),
                          loss="categorical_crossentropy", metrics=["accuracy"])

    best1 = best_so_far

    # ─── Phase 1: Frozen base ───
    if start_phase <= 1:
        checkpoint_p1 = ModelCheckpoint(save_path, monitor="val_accuracy",
                                        save_best_only=True, mode="max", verbose=1)
        early_stop = EarlyStopping(monitor="val_accuracy", patience=5,
                                   restore_best_weights=True, verbose=1)
        reduce_lr  = ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                       patience=3, min_lr=1e-6, verbose=1)
        resume_cb = ResumeCheckpoint(phase=1, best_val_acc=best_so_far)

        remaining = EPOCHS_PHASE1 - phase1_start_epoch
        if remaining > 0:
            print("\n" + "=" * 60)
            print("  PHASE 1: Training classification head (base frozen)")
            print("  PlantVillage → background swap augmentation")
            print("  PlantDoc     → light augmentation (already real-world)")
            if phase1_start_epoch > 0:
                print(f"  Resuming from epoch {phase1_start_epoch+1}/{EPOCHS_PHASE1}")
            print("=" * 60)

            h1 = model.fit(train_gen, epochs=EPOCHS_PHASE1,
                           initial_epoch=phase1_start_epoch,
                           validation_data=val_gen,
                           callbacks=[checkpoint_p1, early_stop, reduce_lr, resume_cb],
                           class_weight=class_weights, verbose=1)
            best1 = max(max(h1.history["val_accuracy"]), best_so_far)
            print(f"\n  Phase 1 best val accuracy: {best1:.2%}")
        else:
            print("\n  Phase 1 already completed, skipping...")

    # ─── Phase 2: Fine-tune last 50 layers ───
    print("\n" + "=" * 60)
    print("  PHASE 2: Fine-tuning base model (last 50 layers)")
    print("=" * 60)

    if start_phase <= 1:
        # Only unfreeze if we didn't already do it during resume
        base.trainable = True
        for layer in base.layers[:-50]:
            layer.trainable = False
        model.compile(optimizer=Adam(learning_rate=1e-4),
                      loss="categorical_crossentropy", metrics=["accuracy"])

    checkpoint_p2 = ModelCheckpoint(save_path, monitor="val_accuracy",
                                    save_best_only=True, mode="max", verbose=1)
    early_stop2 = EarlyStopping(monitor="val_accuracy", patience=6,
                                restore_best_weights=True, verbose=1)
    reduce_lr2  = ReduceLROnPlateau(monitor="val_loss", factor=0.3,
                                    patience=3, min_lr=1e-7, verbose=1)
    resume_cb2 = ResumeCheckpoint(phase=2, best_val_acc=best1)

    remaining2 = EPOCHS_PHASE2 - phase2_start_epoch
    if remaining2 > 0:
        if phase2_start_epoch > 0:
            print(f"  Resuming from epoch {phase2_start_epoch+1}/{EPOCHS_PHASE2}")

        h2 = model.fit(train_gen, epochs=EPOCHS_PHASE2,
                       initial_epoch=phase2_start_epoch,
                       validation_data=val_gen,
                       callbacks=[checkpoint_p2, early_stop2, reduce_lr2, resume_cb2],
                       class_weight=class_weights, verbose=1)
        best2 = max(max(h2.history["val_accuracy"]), best1)
    else:
        print("  Phase 2 already completed.")
        best2 = best1
    print(f"\n  Phase 2 best val accuracy: {best2:.2%}")

    # ─── Save everything ───
    best_overall = max(best1, best2)
    print(f"\n{'=' * 60}")
    print(f"  TRAINING COMPLETE — Best val accuracy: {best_overall:.2%}")
    print(f"{'=' * 60}")

    # Class names
    with open(MODELS_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    # Labels mapping
    labels_map = {str(i): name for i, name in enumerate(class_names)}
    with open(BACKEND_DIR / "labels.json", "w") as f:
        json.dump(labels_map, f, indent=2)

    # Copy as best_model.h5 for the backend
    src = MODELS_DIR / "best_model_combined.h5"
    dst = MODELS_DIR / "best_model.h5"
    if src.exists():
        # Backup old model
        old_backup = MODELS_DIR / "best_model_old_backup.h5"
        if dst.exists() and not old_backup.exists():
            shutil.copy2(str(dst), str(old_backup))
            print(f"  Old model backed up to: {old_backup}")
        shutil.copy2(str(src), str(dst))
        print(f"  New model copied to: {dst}")

    print(f"\n  Model:   {src}")
    print(f"  Classes: {num_classes}")
    print(f"  Result:  {best_overall:.2%} val accuracy")

    # Mark training as completed and clean up checkpoint
    if CHECKPOINT_STATE.exists():
        with open(CHECKPOINT_STATE, "w") as f:
            json.dump({"completed": True, "best_val_accuracy": float(best_overall)}, f)
    _clear_checkpoint()
    print("  🗑️  Checkpoint files cleaned up (training complete)")

    return best_overall


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Ensure deps
    try:
        from sklearn.utils.class_weight import compute_class_weight
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])

    try:
        from scipy import ndimage
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy"])

    parser = argparse.ArgumentParser(description="Combined PlantVillage + PlantDoc training")
    parser.add_argument("--pv", type=str, default=None,
                        help="PlantVillage data dir (default: plant_data/train_full or train)")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip PlantDoc download (use if already downloaded)")
    args = parser.parse_args()

    # PlantVillage directory
    if args.pv:
        pv_dir = Path(args.pv)
    else:
        pv_dir = BACKEND_DIR / "plant_data" / "train_full"
        if not pv_dir.exists():
            pv_dir = BACKEND_DIR / "plant_data" / "train"

    if not pv_dir.exists():
        print(f"ERROR: PlantVillage data not found: {pv_dir}")
        sys.exit(1)

    # PlantDoc download
    print("🌿 Plant Disease Detection — COMBINED Training")
    print("=" * 60)
    print(f"  PlantVillage: {pv_dir}")
    print(f"  PlantDoc:     {PLANTDOC_DIR}")
    print()

    if not args.skip_download:
        download_plantdoc()
    else:
        print("  Skipping PlantDoc download (--skip-download)")

    print()
    acc = train(pv_dir, PLANTDOC_DIR)
    print(f"\n  ✅ Final accuracy: {acc:.2%}")
    print(f"  ✅ Model ready: models/best_model.h5")
    print(f"  ✅ Restart server: uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload")
