"""Scan the entire dataset for mislabeled images using batch prediction.

Loads the trained model and predicts on every image in batches of 64.
If model prediction != folder label, the image is flagged as potentially mislabeled.
Uses a high-confidence threshold to avoid false positives — only flags images
where the model is VERY sure they're in the wrong folder.
"""

import os
import sys
import json
import numpy as np
from PIL import Image
import tensorflow as tf

# Suppress TF warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

MODEL_PATH = "models/best_model.h5"
CLASS_NAMES_PATH = "models/class_names.json"
DATA_DIR = "plant_data/train_full"

BATCH_SIZE = 64
MISLABEL_CONFIDENCE_THRESHOLD = 0.60

def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_NAMES_PATH) as f:
        class_names = json.load(f)
    return model, class_names

def load_batch(file_paths):
    """Load a batch of images into a numpy array."""
    batch = []
    valid_paths = []
    for p in file_paths:
        try:
            img = Image.open(p).convert("RGB").resize((224, 224))
            arr = np.array(img, dtype=np.float32) / 255.0
            batch.append(arr)
            valid_paths.append(p)
        except Exception:
            pass
    if not batch:
        return None, []
    return np.array(batch), valid_paths

def main():
    print("Loading model...", flush=True)
    model, class_names = load_model_and_classes()
    
    # Build folder->class_index lookup
    class_to_idx = {cn: i for i, cn in enumerate(class_names)}
    
    print(f"Model loaded. {len(class_names)} classes.", flush=True)
    print(f"Scanning {DATA_DIR}...\n", flush=True)

    mislabeled = {}
    total_checked = 0
    total_mislabeled = 0

    folders = sorted(os.listdir(DATA_DIR))
    for folder_idx, folder in enumerate(folders):
        folder_path = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(folder_path):
            continue

        files = sorted([
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        
        folder_label_idx = class_to_idx.get(folder)
        folder_mislabeled = []
        
        # Process in batches
        for batch_start in range(0, len(files), BATCH_SIZE):
            batch_files = files[batch_start:batch_start + BATCH_SIZE]
            batch_paths = [os.path.join(folder_path, f) for f in batch_files]
            
            batch_arr, valid_paths = load_batch(batch_paths)
            if batch_arr is None:
                continue
            
            # Batch predict (much faster than one-at-a-time)
            preds = model.predict(batch_arr, verbose=0, batch_size=BATCH_SIZE)
            
            for i, path in enumerate(valid_paths):
                fname = os.path.basename(path)
                pred_vector = preds[i]
                top_idx = np.argmax(pred_vector)
                top_conf = float(pred_vector[top_idx])
                top_label = class_names[top_idx]
                
                total_checked += 1
                
                # Mislabeled if model confidently predicts a DIFFERENT class
                if top_label != folder and top_conf >= MISLABEL_CONFIDENCE_THRESHOLD:
                    folder_score = float(pred_vector[folder_label_idx]) if folder_label_idx is not None else 0.0
                    if folder_score < 0.30:
                        folder_mislabeled.append((fname, top_label, top_conf, folder_score))
                        total_mislabeled += 1

        # Progress
        status = f"[{folder_idx+1}/{len(folders)}] {folder}: {len(files)} images"
        if folder_mislabeled:
            status += f" — {len(folder_mislabeled)} MISLABELED"
            mislabeled[folder] = folder_mislabeled
        else:
            status += " — OK"
        print(status, flush=True)

        for fname, pred_label, pred_conf, folder_score in folder_mislabeled:
            print(f"    {fname}", flush=True)
            print(f"      folder={folder}", flush=True)
            print(f"      model_says={pred_label} ({pred_conf*100:.1f}%)", flush=True)
            print(f"      folder_class_score={folder_score*100:.1f}%", flush=True)

    print(f"\n{'='*60}", flush=True)
    print(f"SCAN COMPLETE", flush=True)
    print(f"Total images checked: {total_checked}", flush=True)
    print(f"Total mislabeled found: {total_mislabeled}", flush=True)
    print(f"{'='*60}", flush=True)

    if mislabeled:
        print(f"\nSUMMARY OF MISLABELED IMAGES:", flush=True)
        for folder, items in mislabeled.items():
            print(f"\n  {folder}/ ({len(items)} mislabeled):", flush=True)
            for fname, pred_label, pred_conf, folder_score in items:
                print(f"    {fname} -> should be {pred_label} ({pred_conf*100:.1f}%)", flush=True)
    else:
        print("\nNo mislabeled images found! Dataset is clean.", flush=True)

if __name__ == "__main__":
    main()
