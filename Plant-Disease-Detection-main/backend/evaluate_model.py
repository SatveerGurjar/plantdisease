"""
Model Evaluation Script — Plant Disease Detection
===================================================
Evaluates the trained model on validation data and prints:
  1. Overall accuracy
  2. Per-class precision, recall, F1
  3. Confusion matrix (top confusions)
  4. OOD detection test (if out-of-domain images provided)

Usage:
    python evaluate_model.py                          # Evaluate on train_full validation split
    python evaluate_model.py --data plant_data/train  # Different data dir
    python evaluate_model.py --model models/best_model_combined.h5
"""

import os, sys, json, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

BACKEND_DIR = Path(__file__).parent
MODELS_DIR = BACKEND_DIR / "models"
IMG_SIZE = 224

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

# Temperature scaling (must match model_service.py)
TEMPERATURE = 2.0


def apply_temperature_scaling(predictions):
    """Apply temperature scaling to soften overconfident predictions."""
    eps = 1e-10
    logits = np.log(predictions + eps)
    scaled_logits = logits / TEMPERATURE
    exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=-1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)


def compute_entropy(probs):
    """Shannon entropy of a probability vector."""
    eps = 1e-10
    return float(-np.sum(probs * np.log(probs + eps)))


def load_and_preprocess(img_path):
    """Load and preprocess a single image (matches inference pipeline)."""
    from PIL import Image
    img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Evaluate plant disease model")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-per-class", type=int, default=200,
                        help="Max images per class for evaluation (faster)")
    args = parser.parse_args()

    import tensorflow as tf
    from tensorflow import keras

    # Load model
    model_path = args.model or str(MODELS_DIR / "best_model.h5")
    print(f"Loading model: {model_path}")
    model = keras.models.load_model(model_path)
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    num_model_classes = model.output_shape[-1]

    # Load class names
    class_names_path = MODELS_DIR / "class_names.json"
    if class_names_path.exists():
        with open(class_names_path) as f:
            class_names = json.load(f)
    else:
        class_names = TARGET_CLASSES[:num_model_classes]
    print(f"  Classes: {len(class_names)}")

    # Load data
    if args.data:
        data_dir = Path(args.data)
    else:
        data_dir = BACKEND_DIR / "plant_data" / "train_full"
        if not data_dir.exists():
            data_dir = BACKEND_DIR / "plant_data" / "train"

    if not data_dir.exists():
        print(f"ERROR: Data directory not found: {data_dir}")
        sys.exit(1)

    print(f"Data dir: {data_dir}\n")

    # Build validation set (15% of data, stratified)
    from sklearn.model_selection import train_test_split

    all_paths = []
    all_labels = []
    available = [c for c in class_names if (data_dir / c).is_dir()]
    class_to_idx = {name: i for i, name in enumerate(available)}

    for cls_name in available:
        cls_dir = data_dir / cls_name
        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.JPG")) + \
                 list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
        for img_path in images:
            all_paths.append(str(img_path))
            all_labels.append(class_to_idx[cls_name])

    _, val_paths, _, val_labels = train_test_split(
        all_paths, all_labels, test_size=0.15, stratify=all_labels, random_state=42
    )

    # Cap per class for speed
    class_counts = defaultdict(int)
    filtered_paths, filtered_labels = [], []
    for p, l in zip(val_paths, val_labels):
        if class_counts[l] < args.max_per_class:
            filtered_paths.append(p)
            filtered_labels.append(l)
            class_counts[l] += 1

    val_paths, val_labels = filtered_paths, filtered_labels
    print(f"Evaluating on {len(val_paths)} validation images ({len(available)} classes)")
    print("=" * 60)

    # Evaluate
    y_true = []
    y_pred = []
    confidences = []
    entropies = []
    errors_per_class = defaultdict(list)
    correct = 0

    for i, (img_path, true_label) in enumerate(zip(val_paths, val_labels)):
        try:
            img_arr = load_and_preprocess(img_path)
            raw_pred = model.predict(img_arr, verbose=0)
            cal_pred = apply_temperature_scaling(raw_pred)
            pred_probs = cal_pred[0]

            pred_label = int(np.argmax(pred_probs))
            confidence = float(pred_probs[pred_label])
            entropy = compute_entropy(pred_probs)

            y_true.append(true_label)
            y_pred.append(pred_label)
            confidences.append(confidence)
            entropies.append(entropy)

            if pred_label == true_label:
                correct += 1
            else:
                errors_per_class[true_label].append({
                    "path": img_path,
                    "predicted": available[pred_label] if pred_label < len(available) else str(pred_label),
                    "confidence": confidence,
                })

            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(val_paths)} ... acc so far: {correct/(i+1):.2%}")

        except Exception as e:
            print(f"  Error on {img_path}: {e}")
            continue

    # Results
    print(f"\n{'=' * 60}")
    print(f"  EVALUATION RESULTS")
    print(f"{'=' * 60}")
    overall_acc = correct / len(y_true) if y_true else 0
    print(f"  Overall Accuracy: {overall_acc:.2%} ({correct}/{len(y_true)})")
    print(f"  Mean Confidence:  {np.mean(confidences):.2%}")
    print(f"  Mean Entropy:     {np.mean(entropies):.3f}")

    # Per-class report
    from sklearn.metrics import classification_report, confusion_matrix

    target_names = [available[i] for i in sorted(set(y_true))]
    print(f"\n{'=' * 60}")
    print("  PER-CLASS METRICS")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=target_names, digits=3, zero_division=0))

    # Top confusions
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n{'=' * 60}")
    print("  TOP CONFUSIONS (most common misclassifications)")
    print("=" * 60)
    confusions = []
    for true_idx in range(len(available)):
        for pred_idx in range(len(available)):
            if true_idx != pred_idx and cm[true_idx][pred_idx] > 0:
                confusions.append((cm[true_idx][pred_idx], available[true_idx], available[pred_idx]))
    confusions.sort(reverse=True)
    for count, true_cls, pred_cls in confusions[:15]:
        print(f"  {true_cls} → {pred_cls}: {count} times")

    # OOD detection statistics
    print(f"\n{'=' * 60}")
    print("  OOD DETECTION THRESHOLDS")
    print("=" * 60)
    ood_entropy_thresh = 1.8
    ood_conf_thresh = 0.55
    in_domain_flagged = sum(1 for e, c in zip(entropies, confidences) if e > ood_entropy_thresh or c < ood_conf_thresh)
    print(f"  In-domain images flagged as OOD: {in_domain_flagged}/{len(entropies)} ({in_domain_flagged/len(entropies)*100:.1f}%)")
    print(f"  (Lower is better — these are false positives for OOD detection)")

    # Entropy distribution
    ent_arr = np.array(entropies)
    print(f"\n  Entropy distribution (in-domain):")
    print(f"    Min:    {ent_arr.min():.3f}")
    print(f"    25th:   {np.percentile(ent_arr, 25):.3f}")
    print(f"    Median: {np.median(ent_arr):.3f}")
    print(f"    75th:   {np.percentile(ent_arr, 75):.3f}")
    print(f"    Max:    {ent_arr.max():.3f}")

    print(f"\n  ✅ Evaluation complete.")


if __name__ == "__main__":
    main()
