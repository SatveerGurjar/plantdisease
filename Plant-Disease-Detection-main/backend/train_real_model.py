"""
Train Plant Disease Detection Model with REAL PlantVillage Data
Uses MobileNetV2 transfer learning for fast & accurate predictions.
Target classes: Apple(4), Corn(4), Grape(4), Potato(3), Tomato(10) = 25 classes
"""

import os
import json
import shutil
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from pathlib import Path

# ─── Configuration ───────────────────────────────────────────────────────────

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 10

# The 25 classes the user wants (PlantVillage folder names)
TARGET_CLASSES = [
    # Apple (4)
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    # Corn (4)
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    # Grape (4)
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    # Potato (3)
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    # Tomato (10)
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

BACKEND_DIR = Path(__file__).parent
DATA_DIR = BACKEND_DIR / "plant_data" / "train"
MODELS_DIR = BACKEND_DIR / "models"


# ─── Step 1: Download dataset ───────────────────────────────────────────────

def download_dataset():
    """Download PlantVillage dataset via Parquet files from HuggingFace CDN."""
    print("=" * 70)
    print("  STEP 1: Downloading PlantVillage Dataset (Parquet files)")
    print("=" * 70)

    # Check which classes we already have locally
    existing = set()
    if DATA_DIR.exists():
        for d in DATA_DIR.iterdir():
            if d.is_dir():
                count = len(list(d.glob("*")))
                if count >= 20:
                    existing.add(d.name)
                    print(f"  [SKIP] {d.name} ({count} images already present)")

    needed = [c for c in TARGET_CLASSES if c not in existing]
    if not needed:
        print("\n  ✅  All 25 classes already present locally!")
        return True

    print(f"\n  Need to download {len(needed)} class(es)…")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    import subprocess, io
    from PIL import Image as PILImage

    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("  Installing pyarrow…")
        subprocess.check_call(
            [str(Path(BACKEND_DIR).parent.parent.parent / ".venv" / "bin" / "pip"),
             "install", "pyarrow"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        import pyarrow.parquet as pq

    # Parquet file URLs from HuggingFace CDN
    BASE_URL = "https://huggingface.co/api/datasets/dpdl-benchmark/plant_village/parquet/default/train"
    NUM_PARQUET_FILES = 13

    # First, download one file to discover label names
    import urllib.request

    # Build a class-name-to-index mapping later; first discover labels
    counts = {cls: 0 for cls in needed}
    needed_set = set(needed)

    # Normalization helper for fuzzy matching
    def normalize(s):
        return s.strip().lower().replace(" ", "_").replace("__", "_")

    label_map = {}  # dataset_label_index -> our_class_name

    for file_idx in range(NUM_PARQUET_FILES):
        # Check if we already have all needed classes
        still_needed = [c for c in needed if counts[c] < 20]
        if not still_needed:
            print("  ✅  All needed classes downloaded!")
            break

        url = f"{BASE_URL}/{file_idx}.parquet"
        local_path = str(BACKEND_DIR / f"_tmp_{file_idx}.parquet")

        print(f"\n  Downloading parquet file {file_idx + 1}/{NUM_PARQUET_FILES}…")
        try:
            urllib.request.urlretrieve(url, local_path)
        except Exception as e:
            print(f"    ⚠️  Failed to download file {file_idx}: {e}")
            continue

        try:
            table = pq.read_table(local_path)
            df = table.to_pandas()
            print(f"    Rows: {len(df)}, Columns: {list(df.columns)}")

            # Discover label names from the first file if needed
            if not label_map and "label" in df.columns:
                unique_labels = sorted(df["label"].unique())
                print(f"    Unique labels in this file: {unique_labels[:5]}…")

                # If labels are integers, we need the ClassLabel mapping
                # Try to find text label column
                label_col = None
                for col in df.columns:
                    if col != "image" and col != "label":
                        # Might be a text label column
                        if df[col].dtype == object:
                            label_col = col
                            break

                if label_col:
                    print(f"    Found text label column: {label_col}")
                    # Map text labels to our class names
                    all_text_labels = df[label_col].unique()
                    for tl in all_text_labels:
                        norm_tl = normalize(str(tl))
                        for cls in needed:
                            if normalize(cls) == norm_tl or norm_tl in normalize(cls) or normalize(cls) in norm_tl:
                                label_map[str(tl)] = cls
                else:
                    # Labels are probably integers; map via known PlantVillage order
                    PV_LABELS = [
                        "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
                        "Blueberry___healthy",
                        "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
                        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
                        "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
                        "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
                        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
                        "Orange___Haunglongbing_(Citrus_greening)",
                        "Peach___Bacterial_spot", "Peach___healthy",
                        "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
                        "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
                        "Raspberry___healthy", "Soybean___healthy",
                        "Squash___Powdery_mildew",
                        "Strawberry___Leaf_scorch", "Strawberry___healthy",
                        "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
                        "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
                        "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
                        "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
                        "Tomato___healthy",
                    ]
                    for idx, pvl in enumerate(PV_LABELS):
                        if pvl in needed_set:
                            label_map[idx] = pvl

            # Extract images
            for _, row in df.iterrows():
                # Determine class name
                cls_name = None
                if "label" in df.columns:
                    lbl = row["label"]
                    cls_name = label_map.get(lbl) or label_map.get(str(lbl))

                if cls_name is None or cls_name not in needed_set:
                    continue
                if counts[cls_name] >= 500:  # Cap per class
                    continue

                # Extract image
                img_data = row.get("image")
                if img_data is None:
                    continue

                cls_dir = DATA_DIR / cls_name
                cls_dir.mkdir(exist_ok=True)

                try:
                    if isinstance(img_data, dict) and "bytes" in img_data:
                        img_bytes = img_data["bytes"]
                        img = PILImage.open(io.BytesIO(img_bytes))
                    elif isinstance(img_data, bytes):
                        img = PILImage.open(io.BytesIO(img_data))
                    elif isinstance(img_data, PILImage.Image):
                        img = img_data
                    else:
                        continue

                    img_path = cls_dir / f"{cls_name}_{counts[cls_name]:04d}.jpg"
                    img.convert("RGB").save(str(img_path), "JPEG")
                    counts[cls_name] += 1
                except Exception:
                    continue

        except Exception as e:
            print(f"    ⚠️  Error processing file {file_idx}: {e}")
        finally:
            try:
                os.remove(local_path)
            except Exception:
                pass

        # Progress report
        downloaded = {k: v for k, v in counts.items() if v > 0}
        if downloaded:
            print(f"    Progress: {sum(downloaded.values())} images across {len(downloaded)} classes")

    # Final report
    print("\n  Download summary:")
    total = 0
    for cls in TARGET_CLASSES:
        cnt = counts.get(cls, 0)
        existing_cnt = len(list((DATA_DIR / cls).glob("*"))) if (DATA_DIR / cls).exists() else 0
        actual = max(cnt, existing_cnt)
        status = "✅" if actual >= 20 else "⚠️" if actual > 0 else "❌"
        print(f"    {status} {cls}: {actual} images")
        total += actual

    print(f"\n  Total images: {total}")
    return total >= 100


# ─── Step 2: Create data generators ─────────────────────────────────────────

def create_data_generators():
    """Create training and validation data generators from local images."""
    print("\n" + "=" * 70)
    print("  STEP 2: Preparing Data Generators")
    print("=" * 70)

    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    # Verify we have image data
    class_dirs = sorted([
        d.name for d in DATA_DIR.iterdir()
        if d.is_dir() and d.name in TARGET_CLASSES
    ])

    print(f"  Found {len(class_dirs)} classes in {DATA_DIR}")
    total_images = 0
    for d in class_dirs:
        cnt = len(list((DATA_DIR / d).glob("*")))
        total_images += cnt
        print(f"    {d}: {cnt} images")

    if len(class_dirs) < 25:
        print(f"\n  ⚠️  Only {len(class_dirs)}/25 classes available.")
        print("  Training will proceed with available classes.")

    if total_images < 100:
        print(f"\n  ❌  Not enough images ({total_images}). Need at least 100.")
        return None, None, None

    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        shear_range=0.15,
        fill_mode="nearest",
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        str(DATA_DIR),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        classes=class_dirs,
    )

    val_gen = train_datagen.flow_from_directory(
        str(DATA_DIR),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        classes=class_dirs,
    )

    # Map indices back to class names
    class_names = [None] * len(train_gen.class_indices)
    for name, idx in train_gen.class_indices.items():
        class_names[idx] = name

    print(f"\n  ✅  Training samples  : {train_gen.samples}")
    print(f"  ✅  Validation samples: {val_gen.samples}")
    print(f"  ✅  Classes           : {len(class_names)}")

    return train_gen, val_gen, class_names


# ─── Step 3: Build model ────────────────────────────────────────────────────

def build_model(num_classes):
    """Build MobileNetV2 transfer learning model."""
    print("\n" + "=" * 70)
    print("  STEP 3: Building MobileNetV2 Model")
    print("=" * 70)

    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze for phase 1

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = BatchNormalization()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"  ✅  Model parameters: {model.count_params():,}")
    print(f"  ✅  Output classes  : {num_classes}")
    return model, base_model


# ─── Step 4: Train ──────────────────────────────────────────────────────────

def train_model(model, base_model, train_gen, val_gen):
    """Two-phase training: frozen base → fine-tune."""
    print("\n" + "=" * 70)
    print("  STEP 4: Training Model")
    print("=" * 70)

    MODELS_DIR.mkdir(exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            str(MODELS_DIR / "best_model.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_accuracy",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # Phase 1: Train head only
    print("\n  ── Phase 1: Training classification head (base frozen) ──")
    h1 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE1,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # Phase 2: Unfreeze last 30 layers of base model and fine-tune
    print("\n  ── Phase 2: Fine-tuning last 30 base layers ──")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    h2 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE2,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    p1_acc = max(h1.history.get("val_accuracy", [0]))
    p2_acc = max(h2.history.get("val_accuracy", [0]))
    print(f"\n  Phase 1 best val accuracy: {p1_acc:.2%}")
    print(f"  Phase 2 best val accuracy: {p2_acc:.2%}")

    return model


# ─── Step 5: Save artifacts ─────────────────────────────────────────────────

def save_artifacts(model, class_names):
    """Save model, labels, and class mapping."""
    print("\n" + "=" * 70)
    print("  STEP 5: Saving Model & Labels")
    print("=" * 70)

    MODELS_DIR.mkdir(exist_ok=True)

    model_path = MODELS_DIR / "best_model.h5"
    model.save(str(model_path))
    print(f"  ✅  Model saved        : {model_path}")

    # Save class names in models/
    cn_path = MODELS_DIR / "class_names.json"
    with open(cn_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"  ✅  Class names saved   : {cn_path}")

    # Also update backend/labels.json
    labels_path = BACKEND_DIR / "labels.json"
    with open(labels_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"  ✅  labels.json updated : {labels_path}")

    print(f"\n  Total classes: {len(class_names)}")
    for i, name in enumerate(class_names):
        print(f"    {i:2d}. {name}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 70)
    print("  🌱  PLANT DISEASE DETECTION – REAL DATA MODEL TRAINING  🌱")
    print("=" * 70)
    print(f"  Target: {len(TARGET_CLASSES)} classes (Apple, Corn, Grape, Potato, Tomato)")
    print(f"  Architecture: MobileNetV2 + Custom Head")
    print(f"  Image size: {IMG_SIZE}×{IMG_SIZE}")
    print()

    # Step 1 – download data
    download_dataset()

    # Step 2 – data generators
    train_gen, val_gen, class_names = create_data_generators()
    if train_gen is None:
        print("\n  ❌  Cannot train without data. Aborting.")
        return

    # Step 3 – build model
    num_classes = len(class_names)
    model, base_model = build_model(num_classes)

    # Step 4 – train
    model = train_model(model, base_model, train_gen, val_gen)

    # Step 5 – save
    save_artifacts(model, class_names)

    print("\n" + "=" * 70)
    print("  ✅  TRAINING COMPLETE!")
    print("  Restart the backend to load the new model.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
