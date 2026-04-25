#!/usr/bin/env python3
"""
Comprehensive Model Testing Suite
Tests every edge case: in-domain, OOD, corrupted, small, dark, bright,
noise, rotated, blurry, multi-class, confidence calibration, latency, etc.
"""

import sys
import os
import json
import time
import random
import io
import math
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import traceback

# ── Paths ──────────────────────────────────────────────────────────────────────
BACKEND = Path(__file__).parent
MODEL_PATH = BACKEND / "models" / "best_model_combined.h5"
CLASS_NAMES_PATH = BACKEND / "models" / "class_names.json"
TRAIN_DIR = BACKEND / "plant_data" / "train"
REALWORLD_DIR = BACKEND / "plant_data" / "realworld"

# ── Results tracker ────────────────────────────────────────────────────────────
PASS = "✅ PASS"
FAIL = "❌ FAIL"
WARN = "⚠️  WARN"
INFO = "ℹ️  INFO"

results = []

def log(status, category, test_name, detail=""):
    results.append({"status": status, "category": category, "test": test_name, "detail": detail})
    icon = status.split()[0]
    print(f"  {icon} [{category}] {test_name}", end="")
    if detail:
        print(f"  →  {detail}")
    else:
        print()

# ── Load model ─────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  PLANT DISEASE MODEL — COMPREHENSIVE TEST SUITE")
print("="*70)

print("\n📦 Loading model...")
try:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    model = tf.keras.models.load_model(str(MODEL_PATH))
    with open(CLASS_NAMES_PATH) as f:
        CLASS_NAMES = json.load(f)
    NUM_CLASSES = len(CLASS_NAMES)
    print(f"   Model loaded: {MODEL_PATH.name}")
    print(f"   Classes: {NUM_CLASSES}")
    MODEL_OK = True
except Exception as e:
    print(f"   ❌ Model load failed: {e}")
    MODEL_OK = False
    sys.exit(1)

INPUT_SHAPE = (224, 224)

# ── Helper: preprocess image ───────────────────────────────────────────────────
def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(INPUT_SHAPE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)

def predict(img: Image.Image):
    """Run model and return (class_name, confidence, pred_vector)."""
    arr = preprocess(img)
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    return CLASS_NAMES[idx], float(preds[idx]), preds

def entropy(pred_vector):
    pv = np.clip(pred_vector, 1e-9, 1.0)
    return float(-np.sum(pv * np.log(pv)))

def top1_correct(pred_class, true_class):
    return pred_class == true_class

def load_sample(class_name, n=1):
    """Load n random images from train dir for a class."""
    d = TRAIN_DIR / class_name
    if not d.exists():
        return []
    imgs = list(d.glob("*.jpg")) + list(d.glob("*.png")) + list(d.glob("*.JPG"))
    if not imgs:
        return []
    chosen = random.sample(imgs, min(n, len(imgs)))
    out = []
    for p in chosen:
        try:
            out.append((Image.open(p).copy(), str(p)))
        except Exception:
            pass
    return out

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: In-Domain Accuracy (lab images from each class)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 1: In-Domain Accuracy (lab images — should be high)")
print("─"*70)

section1_correct = 0
section1_total = 0

for cls in CLASS_NAMES:
    samples = load_sample(cls, n=3)
    for img, path in samples:
        pred_cls, conf, pv = predict(img)
        ent = entropy(pv)
        correct = top1_correct(pred_cls, cls)
        section1_total += 1
        if correct:
            section1_correct += 1
        status = PASS if correct else FAIL
        short = os.path.basename(path)
        log(status, "IN-DOMAIN", cls[:40],
            f"pred={pred_cls[:30]} conf={conf:.1%} ent={ent:.2f}")

acc1 = section1_correct / section1_total if section1_total > 0 else 0
print(f"\n  📊 In-Domain Accuracy: {section1_correct}/{section1_total} = {acc1:.1%}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Image Corruption Robustness
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 2: Corruption Robustness (model should still predict)")
print("─"*70)

test_cls = "Tomato___Early_blight"
samples = load_sample(test_cls, n=2)
base_imgs = samples if samples else []

def _add_noise(img, frac):
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    n = int(arr.size * frac)
    flat = arr.flatten()
    idxs = np.random.choice(len(flat), n, replace=False)
    flat[idxs] = np.random.randint(0, 256, n)
    return Image.fromarray(flat.reshape(arr.shape).astype(np.uint8))

def _jpeg_compress_low(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=5)
    buf.seek(0)
    return Image.open(buf).copy()

def _center_crop_50(img):
    w, h = img.size
    left, top = w//4, h//4
    return img.crop((left, top, left + w//2, top + h//2))

def _random_erase(img, frac):
    img = img.copy()
    w, h = img.size
    area = int(w * h * frac)
    rw = int(math.sqrt(area * random.uniform(0.3, 3)))
    rh = area // max(rw, 1)
    rw = min(rw, w); rh = min(rh, h)
    x1 = random.randint(0, w - rw)
    y1 = random.randint(0, h - rh)
    draw = ImageDraw.Draw(img)
    draw.rectangle([x1, y1, x1+rw, y1+rh], fill=(128,128,128))
    return img

corruptions = [
    ("Gaussian Blur (radius=3)", lambda img: img.filter(ImageFilter.GaussianBlur(3))),
    ("Gaussian Blur (radius=8)", lambda img: img.filter(ImageFilter.GaussianBlur(8))),
    ("Salt & Pepper Noise",      lambda img: _add_noise(img, 0.05)),
    ("Heavy Noise (20%)",        lambda img: _add_noise(img, 0.20)),
    ("Low Brightness (0.2x)",    lambda img: ImageEnhance.Brightness(img).enhance(0.2)),
    ("High Brightness (3x)",     lambda img: ImageEnhance.Brightness(img).enhance(3.0)),
    ("Low Contrast (0.2x)",      lambda img: ImageEnhance.Contrast(img).enhance(0.2)),
    ("High Saturation (5x)",     lambda img: ImageEnhance.Color(img).enhance(5.0)),
    ("Grayscale",                lambda img: img.convert("L").convert("RGB")),
    ("90° Rotation",             lambda img: img.rotate(90)),
    ("180° Rotation",            lambda img: img.rotate(180)),
    ("Horizontal Flip",          lambda img: img.transpose(Image.FLIP_LEFT_RIGHT)),
    ("Vertical Flip",            lambda img: img.transpose(Image.FLIP_TOP_BOTTOM)),
    ("JPEG Compression (q=5)",   _jpeg_compress_low),
    ("Tiny Size (32×32→224)",    lambda img: img.resize((32,32)).resize((224,224))),
    ("Center Crop (50%)",        _center_crop_50),
    ("Random Erasing (30%)",     lambda img: _random_erase(img, 0.30)),
]

for name, fn in corruptions:
    if not base_imgs:
        log(INFO, "CORRUPT", name, "No base images found — skipped")
        continue
    img0, _ = base_imgs[0]
    try:
        corrupted = fn(img0.copy())
        pred_cls, conf, pv = predict(corrupted)
        ent = entropy(pv)
        correct = (pred_cls == test_cls)
        # For corruption test: WARN if wrong (it's expected to sometimes fail)
        # but still note the confidence decrease
        status = PASS if correct else WARN
        log(status, "CORRUPT", name,
            f"pred={pred_cls[:30]} conf={conf:.1%} ent={ent:.2f}")
    except Exception as e:
        log(FAIL, "CORRUPT", name, f"Error: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Out-of-Distribution (OOD) Detection
# Should NOT produce high-confidence plant disease predictions
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 3: OOD Images (non-plant — should give low conf or high entropy)")
print("─"*70)

OOD_ENTROPY_THRESHOLD = 1.8
OOD_CONF_THRESHOLD = 0.55

def _checkerboard(size=224, sq=16):
    arr = np.zeros((size,size,3), dtype=np.uint8)
    for i in range(0,size,sq):
        for j in range(0,size,sq):
            c = 255 if ((i//sq + j//sq) % 2 == 0) else 0
            arr[i:i+sq, j:j+sq] = [c,c,c]
    return arr

def _stripes(direction, size=224, w=16):
    arr = np.zeros((size,size,3), dtype=np.uint8)
    for i in range(0,size,w*2):
        if direction == "h":
            arr[i:i+w] = [200,200,200]
        else:
            arr[:,i:i+w] = [200,200,200]
    return arr

def _sky_gradient(size=224):
    arr = np.zeros((size,size,3), dtype=np.uint8)
    for i in range(size):
        ratio = i / size
        arr[i] = [int(135+ratio*50), int(206-ratio*50), 235]
    return arr

def _grass_texture(size=224):
    arr = np.random.normal(0,15,(size,size,3))
    base = np.array([34, 139, 34], dtype=np.float32)
    return np.clip(arr + base, 0, 255).astype(np.uint8)

def synthetic_ood(name, arr_fn):
    arr = arr_fn()
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    pred_cls, conf, pv = predict(img)
    ent = entropy(pv)
    # OOD = high entropy OR low confidence
    is_ood_detected = (ent > OOD_ENTROPY_THRESHOLD) or (conf < OOD_CONF_THRESHOLD)
    status = PASS if is_ood_detected else FAIL
    log(status, "OOD", name,
        f"pred={pred_cls[:25]} conf={conf:.1%} ent={ent:.2f} {'OOD✓' if is_ood_detected else 'MISSED'}")

# Pure colors
synthetic_ood("Solid Red image",    lambda: np.full((224,224,3), [200,20,20], dtype=np.uint8))
synthetic_ood("Solid Green image",  lambda: np.full((224,224,3), [20,180,20], dtype=np.uint8))
synthetic_ood("Solid Blue image",   lambda: np.full((224,224,3), [20,20,200], dtype=np.uint8))
synthetic_ood("Solid White image",  lambda: np.full((224,224,3), [255,255,255], dtype=np.uint8))
synthetic_ood("Solid Black image",  lambda: np.full((224,224,3), [0,0,0], dtype=np.uint8))
# Random noise
synthetic_ood("Pure random noise",  lambda: np.random.randint(0,256,(224,224,3)))
synthetic_ood("Gaussian noise",     lambda: np.clip(np.random.normal(128,40,(224,224,3)),0,255).astype(np.uint8))
# Patterns
synthetic_ood("Checkerboard grid",  lambda: _checkerboard())
synthetic_ood("Horizontal stripes", lambda: _stripes("h"))
synthetic_ood("Vertical stripes",   lambda: _stripes("v"))
# Sky-like (blue gradient)
synthetic_ood("Blue sky gradient",  lambda: _sky_gradient())
# Grass-like (green texture)
synthetic_ood("Green grass texture",lambda: _grass_texture())

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Border / Edge Cases — Image Size & Aspect Ratio
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 4: Image Size & Aspect Ratio Edge Cases")
print("─"*70)

if base_imgs:
    img0, _ = base_imgs[0]
    sizes = [
        (1, 1),       # Tiny 1×1
        (10, 10),     # Very small
        (32, 32),     # Small
        (64, 64),     # Small-medium
        (224, 224),   # Standard
        (256, 256),   # Slightly larger
        (512, 512),   # Large
        (1024, 1024), # Very large
        (100, 400),   # Wide landscape
        (400, 100),   # Tall portrait
        (1, 224),     # Extreme portrait
        (224, 1),     # Extreme landscape
    ]
    for (w, h) in sizes:
        try:
            resized = img0.resize((w, h))
            pred_cls, conf, pv = predict(resized)
            ent = entropy(pv)
            log(INFO, "SIZE", f"{w}×{h}",
                f"pred={pred_cls[:30]} conf={conf:.1%} ent={ent:.2f}")
        except Exception as e:
            log(FAIL, "SIZE", f"{w}×{h}", f"Error: {e}")
else:
    log(INFO, "SIZE", "All sizes", "No base images — skipped")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Confidence Calibration — are confidences realistic?
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 5: Confidence Calibration")
print("─"*70)

all_confs = []
all_correct = []
for cls in random.sample(CLASS_NAMES, min(10, NUM_CLASSES)):
    samples = load_sample(cls, n=3)
    for img, _ in samples:
        pred_cls, conf, pv = predict(img)
        all_confs.append(conf)
        all_correct.append(int(pred_cls == cls))

if all_confs:
    avg_conf = np.mean(all_confs)
    avg_acc  = np.mean(all_correct)
    overconf = avg_conf - avg_acc
    log(INFO, "CALIB", "Average confidence", f"{avg_conf:.1%}")
    log(INFO, "CALIB", "Average accuracy",   f"{avg_acc:.1%}")
    if abs(overconf) < 0.10:
        log(PASS, "CALIB", "Calibration gap", f"{overconf:+.1%} (well calibrated, <10%)")
    elif overconf > 0.10:
        log(WARN, "CALIB", "Calibration gap", f"{overconf:+.1%} (overconfident > 10%)")
    else:
        log(WARN, "CALIB", "Calibration gap", f"{overconf:+.1%} (underconfident)")

    # Confidence histogram
    bins = [0, 0.3, 0.5, 0.7, 0.85, 0.95, 1.01]
    print("\n  Confidence distribution:")
    for i in range(len(bins)-1):
        count = sum(1 for c in all_confs if bins[i] <= c < bins[i+1])
        bar = "█" * count
        print(f"    {bins[i]:.0%}–{bins[i+1]:.0%}: {bar} ({count})")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Top-5 Coverage — is true class in top-5?
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 6: Top-5 Accuracy (true class anywhere in top 5 preds)")
print("─"*70)

top5_correct = 0
top5_total   = 0
for cls in CLASS_NAMES:
    samples = load_sample(cls, n=2)
    for img, _ in samples:
        pred_cls, conf, pv = predict(img)
        top5_idx = np.argsort(pv)[::-1][:5]
        top5_cls = [CLASS_NAMES[i] for i in top5_idx]
        in_top5  = cls in top5_cls
        top5_total += 1
        if in_top5:
            top5_correct += 1
        status = PASS if in_top5 else FAIL
        log(status, "TOP-5", cls[:40], f"top5={[c[:15] for c in top5_cls[:3]]}...")

top5_acc = top5_correct / top5_total if top5_total > 0 else 0
print(f"\n  📊 Top-5 Accuracy: {top5_correct}/{top5_total} = {top5_acc:.1%}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Inference Speed / Latency
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 7: Inference Latency")
print("─"*70)

if base_imgs:
    img0, _ = base_imgs[0]
    latencies = []
    for _ in range(5):
        t0 = time.time()
        predict(img0)
        latencies.append((time.time() - t0) * 1000)
    avg_ms  = np.mean(latencies)
    min_ms  = np.min(latencies)
    max_ms  = np.max(latencies)
    log(INFO, "SPEED", "Avg latency (5 runs)", f"{avg_ms:.0f}ms")
    log(INFO, "SPEED", "Min latency",           f"{min_ms:.0f}ms")
    log(INFO, "SPEED", "Max latency",            f"{max_ms:.0f}ms")
    if avg_ms < 500:
        log(PASS, "SPEED", "Latency < 500ms",   f"{avg_ms:.0f}ms ✓")
    elif avg_ms < 2000:
        log(WARN, "SPEED", "Latency 500ms–2s",  f"{avg_ms:.0f}ms (acceptable on CPU)")
    else:
        log(FAIL, "SPEED", "Latency > 2s",      f"{avg_ms:.0f}ms (too slow)")
else:
    log(INFO, "SPEED", "Latency", "No base images — skipped")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8: Per-Class Accuracy Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 8: Per-Class Accuracy (5 images each)")
print("─"*70)

per_class = {}
for cls in CLASS_NAMES:
    samples = load_sample(cls, n=5)
    if not samples:
        per_class[cls] = None
        continue
    correct = sum(1 for img, _ in samples if predict(img)[0] == cls)
    acc = correct / len(samples)
    per_class[cls] = acc

print(f"\n  {'Class':<45} {'Acc':>6} {'Bar'}")
print(f"  {'─'*45} {'─'*6} {'─'*10}")
weak_classes = []
for cls, acc in sorted(per_class.items(), key=lambda x: (x[1] or 0)):
    if acc is None:
        print(f"  {cls:<45} {'N/A':>6}")
        continue
    bar = "█" * int(acc * 10)
    flag = " ← WEAK" if acc < 0.6 else ""
    if acc < 0.6:
        weak_classes.append(cls)
    print(f"  {cls[:45]:<45} {acc:>5.0%}  {bar}{flag}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9: Real-World Images (if available)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 9: Real-World Downloaded Images")
print("─"*70)

rw_correct = 0
rw_total = 0
if REALWORLD_DIR.exists():
    rw_classes = [d for d in REALWORLD_DIR.iterdir() if d.is_dir()]
    for cls_dir in rw_classes:
        cls_name = cls_dir.name
        if cls_name not in CLASS_NAMES:
            continue
        imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.png"))
        if not imgs:
            continue
        sample = random.sample(imgs, min(3, len(imgs)))
        for p in sample:
            try:
                img = Image.open(p).copy()
                pred_cls, conf, pv = predict(img)
                ent = entropy(pv)
                correct = (pred_cls == cls_name)
                rw_total += 1
                if correct:
                    rw_correct += 1
                status = PASS if correct else FAIL
                log(status, "REALWORLD", cls_name[:40],
                    f"pred={pred_cls[:25]} conf={conf:.1%} ent={ent:.2f}")
            except Exception as e:
                log(FAIL, "REALWORLD", cls_name[:40], f"Error: {e}")
    rw_acc = rw_correct / rw_total if rw_total > 0 else 0
    print(f"\n  📊 Real-World Accuracy: {rw_correct}/{rw_total} = {rw_acc:.1%}")
else:
    log(INFO, "REALWORLD", "realworld/ directory", "Not found — skipped")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10: Data Augmentation Consistency (TTA simulation)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("  SECTION 10: Prediction Consistency Across Augmentations")
print("─"*70)

if base_imgs:
    img0, _ = base_imgs[0]
    views = [
        ("original",      img0),
        ("h-flip",        img0.transpose(Image.FLIP_LEFT_RIGHT)),
        ("v-flip",        img0.transpose(Image.FLIP_TOP_BOTTOM)),
        ("90° rotate",    img0.rotate(90)),
        ("slight bright", ImageEnhance.Brightness(img0).enhance(1.2)),
        ("slight dark",   ImageEnhance.Brightness(img0).enhance(0.8)),
        ("slight contrast",ImageEnhance.Contrast(img0).enhance(1.3)),
    ]
    preds_cls = []
    print(f"\n  Base class: {test_cls}")
    for vname, vimg in views:
        pred_cls, conf, pv = predict(vimg)
        ent = entropy(pv)
        match = (pred_cls == test_cls)
        preds_cls.append(pred_cls)
        status = PASS if match else WARN
        log(status, "CONSIST", vname, f"pred={pred_cls[:30]} conf={conf:.1%}")

    # Majority vote
    from collections import Counter
    vote = Counter(preds_cls).most_common(1)[0]
    log(INFO, "CONSIST", "Majority vote", f"{vote[0]} ({vote[1]}/{len(views)} views)")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("  FINAL SUMMARY")
print("="*70)

total     = len(results)
passed    = sum(1 for r in results if r["status"] == PASS)
failed    = sum(1 for r in results if r["status"] == FAIL)
warned    = sum(1 for r in results if r["status"] == WARN)
info_cnt  = sum(1 for r in results if r["status"] == INFO)

print(f"\n  Total tests : {total}")
print(f"  ✅ PASS     : {passed}")
print(f"  ❌ FAIL     : {failed}")
print(f"  ⚠️  WARN     : {warned}")
print(f"  ℹ️  INFO     : {info_cnt}")
print(f"\n  Overall pass rate: {passed}/{passed+failed} = {passed/(passed+failed):.1%}" if (passed+failed) > 0 else "")

print(f"\n  In-Domain Accuracy :  {acc1:.1%}  ({section1_correct}/{section1_total})")
print(f"  Top-5  Accuracy    :  {top5_acc:.1%}  ({top5_correct}/{top5_total})")
if rw_total > 0:
    print(f"  Real-World Acc     :  {rw_acc:.1%}  ({rw_correct}/{rw_total})")

if weak_classes:
    print(f"\n  ⚠️  Weak classes (<60%):")
    for c in weak_classes:
        print(f"     • {c}  ({per_class[c]:.0%})")

if failed > 0:
    print(f"\n  ❌ Failed tests:")
    for r in results:
        if r["status"] == FAIL:
            print(f"     [{r['category']}] {r['test']}  →  {r['detail']}")

print("\n" + "="*70)
print("  TEST COMPLETE")
print("="*70 + "\n")
