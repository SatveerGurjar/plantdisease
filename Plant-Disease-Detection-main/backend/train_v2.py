"""
Train Plant Disease Detection Model V2 - Full Dataset (31K+ images)
MobileNetV2 transfer learning with aggressive augmentation.
25 classes: Apple(4), Corn(4), Grape(4), Potato(3), Tomato(10)
"""

import os, json, numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path

# ─── Config ──────────────────────────────────────────────────────────────────
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_PHASE1 = 15  # frozen base
EPOCHS_PHASE2 = 20  # fine-tune

BACKEND_DIR = Path(__file__).parent
DATA_DIR = BACKEND_DIR / "plant_data" / "train_full"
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


def create_generators():
    """Create train/val generators with strong augmentation and class weights."""
    print("=" * 60)
    print("  STEP 1: Preparing Data")
    print("=" * 60)

    available = [c for c in TARGET_CLASSES if (DATA_DIR / c).is_dir()]
    total = sum(len(list((DATA_DIR / c).glob("*.jpg"))) for c in available)
    print(f"  Classes: {len(available)}/25, Images: {total}")

    for c in available:
        cnt = len(list((DATA_DIR / c).glob("*.jpg")))
        print(f"    {c}: {cnt}")

    # Strong augmentation
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=40,
        width_shift_range=0.25,
        height_shift_range=0.25,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.3,
        brightness_range=[0.7, 1.3],
        shear_range=0.2,
        channel_shift_range=30,
        fill_mode="nearest",
        validation_split=0.15,
    )

    train = train_gen.flow_from_directory(
        str(DATA_DIR),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        classes=available,
    )

    val = train_gen.flow_from_directory(
        str(DATA_DIR),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        classes=available,
    )

    class_names = [None] * len(train.class_indices)
    for name, idx in train.class_indices.items():
        class_names[idx] = name

    # Compute class weights to handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    labels = train.classes
    weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    class_weights = dict(enumerate(weights))
    print(f"\n  Train: {train.samples}, Val: {val.samples}")

    return train, val, class_names, class_weights


def build_model(num_classes):
    """Build MobileNetV2 with stronger classification head."""
    print("\n" + "=" * 60)
    print("  STEP 2: Building Model")
    print("=" * 60)

    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(512, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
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
    print(f"  Params: {total_params:,} total, {trainable:,} trainable")
    return model, base


def train():
    train_gen, val_gen, class_names, class_weights = create_generators()
    num_classes = len(class_names)
    model, base = build_model(num_classes)

    checkpoint = ModelCheckpoint(
        str(MODELS_DIR / "best_model_v2.h5"),
        monitor="val_accuracy", save_best_only=True, mode="max", verbose=1,
    )
    early_stop = EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)

    # ─── Phase 1: Train classification head ───
    print("\n" + "=" * 60)
    print("  PHASE 1: Training classification head")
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

    # ─── Phase 2: Fine-tune top layers of base ───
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

    early_stop2 = EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1)
    reduce_lr2 = ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7, verbose=1)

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

    # ─── Save ───
    best_overall = max(best_phase1, best_phase2)
    print(f"\n  Best overall: {best_overall:.2%}")

    # Save class names
    with open(MODELS_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    # Update labels.json
    labels = {str(i): name for i, name in enumerate(class_names)}
    with open(BACKEND_DIR / "labels.json", "w") as f:
        json.dump(labels, f, indent=2)

    print(f"\n  Model saved to {MODELS_DIR / 'best_model_v2.h5'}")
    print(f"  {num_classes} classes, {train_gen.samples + val_gen.samples} images")
    print(f"  Val accuracy: {best_overall:.2%}")

    # Copy as best_model.h5 for the backend
    import shutil
    src = MODELS_DIR / "best_model_v2.h5"
    dst = MODELS_DIR / "best_model.h5"
    if src.exists():
        shutil.copy2(str(src), str(dst))
        print(f"  Copied to {dst}")

    return best_overall


if __name__ == "__main__":
    # Install sklearn if needed
    try:
        from sklearn.utils.class_weight import compute_class_weight
    except ImportError:
        import subprocess
        subprocess.check_call([
            str(Path(__file__).parent.parent.parent.parent / ".venv" / "bin" / "pip"),
            "install", "scikit-learn"
        ])

    print("🌿 Plant Disease Detection - Training V2 (31K+ images)")
    print("=" * 60)
    acc = train()
    print(f"\n🎯 Training complete! Accuracy: {acc:.2%}")
