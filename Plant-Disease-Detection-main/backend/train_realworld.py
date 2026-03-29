"""
Train Plant Disease Detection Model - Real-World Robust Version
================================================================
Solves the core problem: PlantVillage training data = single leaf on white/lab
background. This model also works on real-world photos (full plants, field
photos, leaves on soil/concrete/table, etc.).

Key improvements over train_v2.py:
1. Background randomization: replaces white/plain backgrounds with random
   colors, textures, gradients, and noise during training. Forces the model
   to learn LEAF features, not background features.
2. Random crop/paste: places the extracted leaf on a random patch of a
   generated background at random scale/position.
3. Stronger color & geometric augmentation for domain robustness.
4. Gaussian noise + blur to simulate real camera quality.
5. Cutout / random erasing to handle partial occlusion.

Usage:
    python train_realworld.py                    # train on plant_data/train_full
    python train_realworld.py --data plant_data/train  # use smaller dataset
"""

import os, json, argparse, shutil
import numpy as np
from pathlib import Path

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
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15   # frozen base - classification head only
EPOCHS_PHASE2 = 25   # fine-tune last layers with lower LR

BACKEND_DIR = Path(__file__).parent
MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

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


# ─── Background Augmentation Utilities ───────────────────────────────────────

def _random_background(size):
    """Generate a random non-white background (numpy HWC uint8)."""
    h, w = size
    choice = np.random.randint(5)

    if choice == 0:
        # Solid random color (earthy tones: soil, concrete, table)
        color = np.random.randint(40, 180, size=3, dtype=np.uint8)
        bg = np.full((h, w, 3), color, dtype=np.uint8)
    elif choice == 1:
        # Gaussian noise (simulates outdoor texture)
        bg = np.random.randint(30, 200, size=(h, w, 3), dtype=np.uint8)
    elif choice == 2:
        # Smooth gradient (sky / soil gradient)
        top = np.random.randint(50, 200, size=3)
        bot = np.random.randint(50, 200, size=3)
        alpha = np.linspace(0, 1, h).reshape(h, 1, 1)
        bg = ((1 - alpha) * top + alpha * bot).astype(np.uint8)
        bg = np.broadcast_to(bg, (h, w, 3)).copy()
    elif choice == 3:
        # Green-ish outdoor (grass/foliage)
        base_g = np.random.randint(60, 160)
        bg = np.random.normal(
            loc=[base_g * 0.6, base_g, base_g * 0.3],
            scale=[20, 25, 15],
            size=(h, w, 3)
        ).clip(0, 255).astype(np.uint8)
    else:
        # Brown-ish (soil / wood)
        base = np.random.randint(60, 140)
        bg = np.random.normal(
            loc=[base * 1.1, base * 0.8, base * 0.5],
            scale=[18, 15, 12],
            size=(h, w, 3)
        ).clip(0, 255).astype(np.uint8)

    return bg


def _extract_leaf_mask(img_arr):
    """Create a binary mask of leaf pixels (vs white/plain background).

    Works on PlantVillage images where background is white or very light.
    """
    r, g, b = img_arr[:, :, 0].astype(float), img_arr[:, :, 1].astype(float), img_arr[:, :, 2].astype(float)

    # White/near-white pixels = background
    is_white = (r > 200) & (g > 200) & (b > 200)
    # Very light gray
    is_light = (r > 180) & (g > 180) & (b > 180) & (np.abs(r - g) < 20) & (np.abs(g - b) < 20)

    background = is_white | is_light

    # Leaf = everything that is NOT background
    leaf_mask = ~background

    # Clean up with morphological ops
    from scipy import ndimage
    leaf_mask = ndimage.binary_dilation(leaf_mask, iterations=2)
    leaf_mask = ndimage.binary_erosion(leaf_mask, iterations=2)
    # Fill small holes inside the leaf
    leaf_mask = ndimage.binary_fill_holes(leaf_mask)

    return leaf_mask.astype(np.uint8)


def _apply_background_swap(img_arr):
    """Replace white background with a random background.

    50% chance to swap background, 50% chance to keep original.
    This way the model sees both lab and real-world-style images.
    """
    if np.random.random() > 0.5:
        return img_arr  # keep original for 50% of samples

    h, w = img_arr.shape[:2]
    mask = _extract_leaf_mask(img_arr)

    # If leaf fills >85% of image, background swap won't help much
    if mask.mean() > 0.85:
        return img_arr

    # If we can't find a reasonable leaf region, skip
    if mask.mean() < 0.05:
        return img_arr

    bg = _random_background((h, w))

    # Composite: leaf pixels from original, background pixels from generated
    mask_3d = np.stack([mask] * 3, axis=-1)
    result = np.where(mask_3d, img_arr, bg)

    return result.astype(np.uint8)


def _add_gaussian_noise(img_arr, sigma_range=(5, 25)):
    """Add Gaussian noise to simulate real camera noise."""
    if np.random.random() > 0.3:
        return img_arr
    sigma = np.random.uniform(*sigma_range)
    noise = np.random.normal(0, sigma, img_arr.shape)
    noisy = (img_arr.astype(float) + noise).clip(0, 255).astype(np.uint8)
    return noisy


def _add_blur(img_pil, max_radius=1.5):
    """Add slight Gaussian blur to simulate out-of-focus real photos."""
    if np.random.random() > 0.3:
        return img_pil
    radius = np.random.uniform(0.3, max_radius)
    return img_pil.filter(ImageFilter.GaussianBlur(radius=radius))


def _random_erasing(img_arr, max_patches=3, max_fraction=0.15):
    """Random erasing / cutout — simulates occlusion (other leaves, fingers, etc.)."""
    if np.random.random() > 0.3:
        return img_arr

    h, w = img_arr.shape[:2]
    result = img_arr.copy()
    n_patches = np.random.randint(1, max_patches + 1)

    for _ in range(n_patches):
        ph = np.random.randint(int(h * 0.05), int(h * max_fraction) + 1)
        pw = np.random.randint(int(w * 0.05), int(w * max_fraction) + 1)
        y = np.random.randint(0, h - ph)
        x = np.random.randint(0, w - pw)
        # Fill with random color (more realistic than black)
        fill = np.random.randint(0, 256, size=3, dtype=np.uint8)
        result[y:y+ph, x:x+pw] = fill

    return result


def _random_jpeg_quality(img_pil, min_quality=50):
    """Simulate JPEG compression artifacts from phone cameras."""
    if np.random.random() > 0.3:
        return img_pil
    import io
    quality = np.random.randint(min_quality, 95)
    buffer = io.BytesIO()
    img_pil.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    return Image.open(buffer).copy()


def _random_brightness_contrast(img_pil):
    """Random brightness and contrast adjustment."""
    if np.random.random() > 0.4:
        return img_pil
    brightness = np.random.uniform(0.6, 1.4)
    contrast = np.random.uniform(0.7, 1.3)
    img_pil = ImageEnhance.Brightness(img_pil).enhance(brightness)
    img_pil = ImageEnhance.Contrast(img_pil).enhance(contrast)
    return img_pil


# ─── Custom Data Generator ──────────────────────────────────────────────────

class RealWorldAugGenerator(keras.utils.Sequence):
    """Custom generator that applies background swap + standard augmentation.

    For each batch:
    1. Load images from disk
    2. Apply background swap (50% chance: replace white bg with random bg)
    3. Apply Gaussian noise, blur, random erasing, JPEG artifacts
    4. Apply standard geometric augmentation (rotation, flip, zoom, shift)
    5. Normalize to [0, 1]
    """

    def __init__(self, file_paths, labels, num_classes, batch_size=32,
                 augment=True, shuffle=True):
        self.file_paths = np.array(file_paths)
        self.labels = np.array(labels)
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
        batch_x = []
        batch_y = []

        for i in batch_idx:
            img = self._load_and_augment(self.file_paths[i])
            batch_x.append(img)
            # One-hot encode
            y = np.zeros(self.num_classes, dtype=np.float32)
            y[self.labels[i]] = 1.0
            batch_y.append(y)

        return np.array(batch_x, dtype=np.float32), np.array(batch_y, dtype=np.float32)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def _load_and_augment(self, path):
        """Load one image, apply all augmentations, return normalized array."""
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # Return a black image on error
            return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)

        if self.augment:
            # --- Step 1: Background swap (the key innovation) ---
            arr = np.array(img)
            arr = _apply_background_swap(arr)
            img = Image.fromarray(arr)

            # --- Step 2: Geometric augmentation ---
            # Random rotation
            angle = np.random.uniform(-40, 40)
            img = img.rotate(angle, resample=Image.BILINEAR, expand=False,
                             fillcolor=tuple(np.random.randint(30, 200, 3)))

            # Random horizontal flip
            if np.random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            # Random vertical flip
            if np.random.random() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)

            # Random zoom/crop (zoom range 0.75 - 1.0 of original)
            if np.random.random() > 0.4:
                w, h = img.size
                zoom = np.random.uniform(0.75, 1.0)
                crop_w, crop_h = int(w * zoom), int(h * zoom)
                left = np.random.randint(0, w - crop_w + 1)
                top = np.random.randint(0, h - crop_h + 1)
                img = img.crop((left, top, left + crop_w, top + crop_h))

            # --- Step 3: Color & quality augmentation ---
            img = _random_brightness_contrast(img)
            img = _add_blur(img)
            img = _random_jpeg_quality(img)

            # --- Step 4: Pixel-level augmentation ---
            arr = np.array(img)
            arr = _add_gaussian_noise(arr)
            arr = _random_erasing(arr)
            img = Image.fromarray(arr)

        # Resize to model input size
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0  # normalize to [0, 1]

        return arr


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_dataset(data_dir):
    """Load file paths and labels from directory structure."""
    print("=" * 60)
    print("  STEP 1: Loading Dataset")
    print("=" * 60)

    available = [c for c in TARGET_CLASSES if (data_dir / c).is_dir()]
    print(f"  Found {len(available)}/{len(TARGET_CLASSES)} classes")

    file_paths = []
    labels = []
    class_to_idx = {name: i for i, name in enumerate(available)}

    for cls_name in available:
        cls_dir = data_dir / cls_name
        # Support common image formats
        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.JPG")) + \
                 list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
        count = len(images)
        print(f"    {cls_name}: {count} images")

        for img_path in images:
            file_paths.append(str(img_path))
            labels.append(class_to_idx[cls_name])

    print(f"\n  Total: {len(file_paths)} images across {len(available)} classes")

    # Shuffle and split into train/val (85/15)
    indices = np.arange(len(file_paths))
    np.random.seed(42)
    np.random.shuffle(indices)

    split = int(len(indices) * 0.85)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_paths = [file_paths[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_paths = [file_paths[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]

    print(f"  Train: {len(train_paths)}, Validation: {len(val_paths)}")

    # Compute class weights for imbalance
    from sklearn.utils.class_weight import compute_class_weight
    unique_labels = np.unique(train_labels)
    weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels)
    class_weights = dict(zip(unique_labels.astype(int), weights))

    return (train_paths, train_labels, val_paths, val_labels,
            available, class_to_idx, class_weights)


# ─── Model ───────────────────────────────────────────────────────────────────

def build_model(num_classes):
    """MobileNetV2 with GaussianNoise layer for extra robustness."""
    print("\n" + "=" * 60)
    print("  STEP 2: Building Model")
    print("=" * 60)

    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                       include_top=False, weights="imagenet")
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = GaussianNoise(0.1)(x)       # noise at feature level for robustness
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.5)(x)              # heavier dropout for generalization
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    trainable = sum(p.numpy().size for p in model.trainable_weights)
    total_params = sum(p.numpy().size for p in model.weights)
    print(f"  Architecture: MobileNetV2 + Custom Head")
    print(f"  Params: {total_params:,} total, {trainable:,} trainable")
    print(f"  Output classes: {num_classes}")
    return model, base


# ─── Training ────────────────────────────────────────────────────────────────

def train(data_dir):
    (train_paths, train_labels, val_paths, val_labels,
     class_names, class_to_idx, class_weights) = load_dataset(data_dir)

    num_classes = len(class_names)
    model, base = build_model(num_classes)

    # Training generator WITH augmentation (background swap + all transforms)
    train_gen = RealWorldAugGenerator(
        train_paths, train_labels, num_classes,
        batch_size=BATCH_SIZE, augment=True, shuffle=True
    )
    # Validation generator WITHOUT augmentation (clean evaluation)
    val_gen = RealWorldAugGenerator(
        val_paths, val_labels, num_classes,
        batch_size=BATCH_SIZE, augment=False, shuffle=False
    )

    checkpoint = ModelCheckpoint(
        str(MODELS_DIR / "best_model_realworld.h5"),
        monitor="val_accuracy", save_best_only=True, mode="max", verbose=1,
    )
    early_stop = EarlyStopping(
        monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    )

    # ─── Phase 1: Train classification head (base frozen) ───
    print("\n" + "=" * 60)
    print("  PHASE 1: Training classification head (base frozen)")
    print("  Background augmentation ACTIVE — model learns leaf features,")
    print("  not background features.")
    print("=" * 60)

    h1 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE1,
        validation_data=val_gen,
        callbacks=[checkpoint, early_stop, reduce_lr],
        class_weight=class_weights,
        verbose=1,
    )
    best_phase1 = max(h1.history["val_accuracy"])
    print(f"\n  Phase 1 best val accuracy: {best_phase1:.2%}")

    # ─── Phase 2: Fine-tune last 50 layers of base ───
    print("\n" + "=" * 60)
    print("  PHASE 2: Fine-tuning base model (last 50 layers)")
    print("=" * 60)

    base.trainable = True
    for layer in base.layers[:-50]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop2 = EarlyStopping(
        monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1
    )
    reduce_lr2 = ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7, verbose=1
    )

    h2 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE2,
        validation_data=val_gen,
        callbacks=[checkpoint, early_stop2, reduce_lr2],
        class_weight=class_weights,
        verbose=1,
    )
    best_phase2 = max(h2.history["val_accuracy"])
    print(f"\n  Phase 2 best val accuracy: {best_phase2:.2%}")

    # ─── Save artifacts ───
    best_overall = max(best_phase1, best_phase2)
    print(f"\n{'=' * 60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Best val accuracy: {best_overall:.2%}")
    print(f"{'=' * 60}")

    # Save class names
    with open(MODELS_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    # Update labels.json
    labels_map = {str(i): name for i, name in enumerate(class_names)}
    with open(BACKEND_DIR / "labels.json", "w") as f:
        json.dump(labels_map, f, indent=2)

    # Copy as best_model.h5 for the backend to pick up
    src = MODELS_DIR / "best_model_realworld.h5"
    dst = MODELS_DIR / "best_model.h5"
    if src.exists():
        shutil.copy2(str(src), str(dst))
        print(f"  Copied to {dst}")

    print(f"\n  Model: {MODELS_DIR / 'best_model_realworld.h5'}")
    print(f"  Classes: {num_classes}")
    print(f"  Images: {len(train_paths) + len(val_paths)}")

    return best_overall


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Ensure sklearn is available
    try:
        from sklearn.utils.class_weight import compute_class_weight
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])

    parser = argparse.ArgumentParser(description="Train real-world robust plant disease model")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to training data directory (default: plant_data/train_full or train)")
    args = parser.parse_args()

    if args.data:
        data_dir = Path(args.data)
    else:
        # Try train_full first (31K+ images), fall back to train
        data_dir = BACKEND_DIR / "plant_data" / "train_full"
        if not data_dir.exists():
            data_dir = BACKEND_DIR / "plant_data" / "train"

    if not data_dir.exists():
        print(f"ERROR: Data directory not found: {data_dir}")
        print("Download PlantVillage dataset or specify --data path")
        exit(1)

    print("🌿 Plant Disease Detection - Real-World Robust Training")
    print("=" * 60)
    print(f"  Data: {data_dir}")
    print(f"  Key feature: Background randomization for real-world robustness")
    print(f"  Model input: {IMG_SIZE}x{IMG_SIZE} RGB")
    print(f"  Phases: {EPOCHS_PHASE1} (frozen) + {EPOCHS_PHASE2} (fine-tune)")
    print()
    acc = train(data_dir)
    print(f"\n  Final accuracy: {acc:.2%}")
