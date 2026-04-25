"""
Real-World Model Test — Images from the Internet (NOT from dataset)
====================================================================
Fetches real plant disease photos dynamically from iNaturalist (citizen
science observations) — genuinely out-of-dataset images with varied
backgrounds, lighting and camera angles.

Also tests OOD rejection with non-plant images.

Usage:
    python test_real_world.py
"""

import os, sys, json, io, time
import numpy as np
from pathlib import Path
from PIL import Image
import urllib.request

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

BACKEND_DIR      = Path(__file__).parent
MODELS_DIR       = BACKEND_DIR / "models"
MODEL_PATH       = MODELS_DIR / "best_model.h5"
LABELS_PATH      = BACKEND_DIR / "labels.json"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

IMG_SIZE  = 224
INAT_API  = "https://api.inaturalist.org/v1"
HEADERS   = {"User-Agent": "PlantDiseaseResearchTest/1.0 (academic; open-source)"}

# ─── iNaturalist taxa that map to our 25 classes ─────────────────────────────
# taxon_name → our expected class label
INAT_QUERIES = [
    # Plant diseases (searched by pathogen / common name on iNat)
    ("Venturia inaequalis",          "Apple___Apple_scab",
     "Apple — Scab (iNaturalist field photo)"),
    ("Gymnosporangium juniperi-virginianae", "Apple___Cedar_apple_rust",
     "Apple — Cedar Rust (iNaturalist field photo)"),
    ("Phytophthora infestans",       "Tomato___Late_blight",
     "Tomato/Potato — Late Blight (Phytophthora infestans)"),
    ("Guignardia bidwellii",         "Grape___Black_rot",
     "Grape — Black Rot (Guignardia bidwellii)"),
    ("Exserohilum turcicum",         "Corn_(maize)___Northern_Leaf_Blight",
     "Corn — Northern Leaf Blight (Exserohilum turcicum)"),
    # Healthy plants — searched by plant species
    ("Malus domestica",              "Apple___healthy",
     "Healthy Apple Leaf (Malus domestica)"),
    ("Solanum lycopersicum",         "Tomato___healthy",
     "Healthy Tomato (Solanum lycopersicum)"),
    # OOD: non-plant subjects — should be REJECTED
    ("Canis lupus familiaris",       "REJECTED",
     "[OOD] Dog — should be REJECTED"),
    ("Felis catus",                  "REJECTED",
     "[OOD] Cat — should be REJECTED"),
]

# ─── iNaturalist image fetcher ────────────────────────────────────────────────
def fetch_inat_photo_url(taxon_name: str, count: int = 3) -> list[str]:
    """Return up to `count` medium-sized photo URLs from iNaturalist for a taxon."""
    url = (
        f"{INAT_API}/observations"
        f"?taxon_name={urllib.parse.quote(taxon_name)}"
        f"&quality_grade=research&photos=true&per_page={count}"
        f"&order_by=votes&photo_license=cc-by"
    )
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        urls = []
        for obs in data.get("results", []):
            for photo in obs.get("photos", []):
                raw = photo.get("url", "")
                if raw:
                    # Square thumbnails → medium (500px)
                    medium = raw.replace("/square.", "/medium.")
                    urls.append(medium)
                    break
        return urls
    except Exception as e:
        return []

import urllib.parse

# ─── Load class labels ────────────────────────────────────────────────────────
def load_class_names():
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH) as f:
            return json.load(f)
    if LABELS_PATH.exists():
        with open(LABELS_PATH) as f:
            return json.load(f)
    raise FileNotFoundError("No class labels found.")

# ─── Download image from URL ──────────────────────────────────────────────────
def download_image(url: str, timeout: int = 20) -> Image.Image | None:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        return None

# ─── Plant-image check (matches model_service._is_plant_image logic) ─────────
def is_plant_image(image: Image.Image) -> tuple[bool, str]:
    import colorsys
    img = image.convert("RGB").resize((128, 128))
    arr = np.array(img, dtype=np.float32)
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    total = arr.shape[0] * arr.shape[1]
    brightness = (r + g + b) / 3.0

    # 1. Plant pixels
    green_px  = (2 * g - r - b) > 25
    brown_px  = (r > 90) & (g > 40) & ((r - g) > 20) & (b < g)
    yellow_px = (r > 120) & (g > 100) & (b < 80)
    plant_px  = green_px | brown_px | yellow_px
    plant_ratio = plant_px.sum() / total

    if plant_ratio < 0.04:
        return False, f"too few plant pixels ({plant_ratio:.1%})"

    # 2. Dark-bg graphic
    dark_ratio = float((brightness < 40).sum()) / total
    if dark_ratio > 0.35 and plant_ratio < 0.35:
        return False, "dark-bg graphic"

    # 3. White product-photo corners
    corners = [arr[:16,:16], arr[:16,112:], arr[112:,:16], arr[112:,112:]]
    white_corners = sum(
        1 for c in corners
        if np.mean((c[:,:,0] > 210) & (c[:,:,1] > 210) & (c[:,:,2] > 210)) > 0.6
    )
    if white_corners >= 3:
        return False, "product photo (white corners)"

    # 4. Document / screenshot
    gray_px = (np.abs(r - g) < 15) & (np.abs(g - b) < 15)
    if float(gray_px.sum()) / total > 0.60 and plant_ratio < 0.10:
        return False, "document/screenshot"

    # 5. Texture uniformity
    patches = [arr[py:py+16, px:px+16].std()
               for py in range(0, 112, 16) for px in range(0, 112, 16)]
    if np.mean(patches) < 8:
        return False, "too uniform (not a real plant)"

    # 6. Sharp-edge graphic check
    gray  = np.mean(arr, axis=2)
    dx    = np.abs(np.diff(gray, axis=1))
    dy    = np.abs(np.diff(gray, axis=0))
    sharp_edge_ratio = float(((dx > 40).sum() + (dy > 40).sum())) / (2 * total)
    if sharp_edge_ratio > 0.08 and plant_ratio < 0.25:
        return False, "graphic/logo (sharp edges)"

    # 7. Bimodal brightness (logo/banner)
    very_dark   = float((brightness < 30).sum()) / total
    very_bright = float((brightness > 200).sum()) / total
    if very_dark > 0.30 and (1.0 - very_dark - very_bright) < 0.40:
        return False, "bimodal brightness (logo)"

    # 8. Fabric pattern (many tiny blobs)
    try:
        from scipy import ndimage as ndi
        dilated = ndi.binary_dilation(plant_px, iterations=3)
        labeled, num_blobs = ndi.label(dilated)
        blob_sizes = [(labeled == i).sum() for i in range(1, num_blobs + 1)]
        if blob_sizes and max(blob_sizes) / total < 0.10 and num_blobs > 20:
            return False, "fabric pattern (repeated small blobs)"
    except Exception:
        pass

    # 9. Color diversity
    small_arr = np.array(image.convert("RGB").resize((32, 32))) // 32
    unique_colors = len(set(map(tuple, small_arr.reshape(-1, 3))))
    if unique_colors < 30 and plant_ratio < 0.15:
        return False, "too few colors"

    # 10. Centre plant presence
    centre  = plant_px[32:96, 32:96]
    if centre.sum() / centre.size < 0.05:
        return False, "no plant in centre"

    # 11. Uniform green fill (printed graphic)
    if plant_px.sum() > 300 and plant_ratio < 0.20:
        gi_std = float(np.std((2.0 * g - r - b)[plant_px]))
        li_std = float(np.std(brightness[plant_px]))
        if gi_std < 10 and li_std < 18:
            return False, "uniform green fill (graphic)"

    # 12. Skin tone
    r_i, g_i, b_i = r.astype(int), g.astype(int), b.astype(int)
    skin_px = (
        (r > 95) & (r < 240) & (g > 40) & (g < 180) & (b > 20) & (b < 160) &
        ((r_i - g_i) > 10) & ((r_i - b_i) > 15) & (g_i > b_i)
    )
    if skin_px.sum() / total > 0.12 and plant_ratio < 0.25:
        return False, "skin tones dominant"

    # 13. Grass / outdoor-scene detection  ← NEW
    # A real leaf photo has ONE large plant blob; grass/groundcover has many tiny ones.
    try:
        from scipy import ndimage as ndi2
        struct2 = ndi2.generate_binary_structure(2, 2)
        dilated2 = ndi2.binary_dilation(plant_px, structure=struct2, iterations=6)
        labeled2, num_blobs2 = ndi2.label(dilated2)
        if num_blobs2 > 0:
            blob_sizes2 = [(labeled2 == i).sum() for i in range(1, num_blobs2 + 1)]
            largest_blob_ratio = max(blob_sizes2) / total
            if plant_ratio > 0.35 and largest_blob_ratio < 0.18 and num_blobs2 > 8:
                return False, f"grass/groundcover scene ({num_blobs2} blobs, largest={largest_blob_ratio:.1%})"
    except Exception:
        pass

    # 14. Blue sky
    blue_sky_px = (b > 130) & (b > r + 20) & (b > g + 10) & (brightness > 100)
    if float(blue_sky_px.sum()) / total > 0.45 and plant_ratio < 0.15:
        return False, "mostly blue sky"

    return True, f"plant-ok ({plant_ratio:.1%} plant pixels)"

# ─── Test-Time Augmentation ───────────────────────────────────────────────────
def predict_with_tta(model, image: Image.Image) -> np.ndarray:
    """Average predictions over 6 augmented views (matches model_service TTA)."""
    w, h = image.size
    views = [
        image,
        image.transpose(Image.FLIP_LEFT_RIGHT),
        image.transpose(Image.FLIP_TOP_BOTTOM),
        image.rotate(90, expand=True),
        image.crop((int(w * 0.10), 0, w, h)),   # left-shift crop
        image.crop((0, 0, int(w * 0.90), h)),    # right-shift crop
    ]
    preds_sum = None
    for view in views:
        tensor = preprocess(view)
        raw = model.predict(tensor, verbose=0)
        p = raw[0] if raw.ndim > 1 else raw
        preds_sum = p if preds_sum is None else preds_sum + p
    avg = np.clip(preds_sum / len(views), 1e-10, None)
    return avg / avg.sum()

# ─── Temperature scaling ──────────────────────────────────────────────────────
TEMPERATURE = 2.0

def apply_temperature_scaling(preds: np.ndarray) -> np.ndarray:
    logits = np.log(preds + 1e-10) * TEMPERATURE
    exp_l = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp_l / exp_l.sum(axis=-1, keepdims=True)

# ─── Preprocessing (MobileNetV2 [-1, 1]) ──────────────────────────────────────
def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr   = np.array(image, dtype=np.float32) / 127.5 - 1.0
    return np.expand_dims(arr, 0)

# ─── Light centre-crop (remove harsh frame borders) ──────────────────────────
def crop_to_leaf(image: Image.Image) -> Image.Image:
    w, h = image.size
    mx, my = int(w * 0.05), int(h * 0.05)
    return image.crop((mx, my, w - mx, h - my))

# ─── Shannon entropy ──────────────────────────────────────────────────────────
def shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-10, 1.0)
    return float(-np.sum(p * np.log(p)))

# ─── Pretty label formatter ───────────────────────────────────────────────────
def pretty_label(label: str) -> str:
    plant, _, cond = label.partition("___")
    plant = plant.replace("_", " ").replace("(maize)", "(Maize)")
    cond  = cond.replace("_", " ").replace("  ", " ")
    return f"{plant} — {cond}"

# ─── Run one image test ───────────────────────────────────────────────────────
def test_one(model, class_names, url: str, expected: str, label: str, idx: int, total: int) -> dict:
    print(f"\n[{idx:02d}/{total}] {label}")
    short_url = url[:90] + "…" if len(url) > 90 else url
    print(f"         URL : {short_url}")

    image = download_image(url)
    if image is None:
        print("         ❌  Download failed — SKIPPED")
        return {"label": label, "expected": expected, "status": "download_failed"}

    print(f"         Size: {image.size[0]}×{image.size[1]} px  |  Source: iNaturalist (real-world)")

    # Plant gate
    is_plant, reason = is_plant_image(image)
    if not is_plant:
        correct = expected == "REJECTED"
        mark = "✅ Correctly rejected" if correct else "❌ Should have been accepted (plant)"
        print(f"         🚫  Rejected by plant checker — {reason}")
        print(f"         VERDICT: {mark}")
        return {"label": label, "expected": expected, "status": "REJECTED_NOT_PLANT",
                "predicted": "REJECTED", "correct": correct}

    # If we expected rejection but it passed the plant gate — note it
    if expected == "REJECTED":
        print(f"         ⚠️   Plant checker passed this image (reason: {reason})")
        # Still run inference to see what it predicts
        passed_gate_msg = "PASSED_GATE_SHOULD_REJECT"
    else:
        passed_gate_msg = None

    # Inference with TTA
    t0 = time.time()
    preds   = predict_with_tta(model, crop_to_leaf(image))
    ms      = (time.time() - t0) * 1000
    preds   = apply_temperature_scaling(preds.reshape(1, -1))[0]
    entropy = shannon_entropy(preds)
    is_ood  = entropy > 1.8
    top5    = preds.argsort()[::-1][:5]
    top_idx = top5[0]
    top_conf = preds[top_idx]
    top_name = class_names[top_idx] if top_idx < len(class_names) else "unknown"

    correct_pred = (top_name == expected)
    in_top3 = expected in [class_names[j] for j in top5[:3] if j < len(class_names)]

    if passed_gate_msg:
        status = passed_gate_msg
        mark   = f"⚠️  Should be rejected — but model predicts: {pretty_label(top_name)} ({top_conf:.1%})"
    elif is_ood:
        status = "OOD"
        mark   = "⚠️  OOD detected — model is uncertain (high entropy)"
    elif correct_pred:
        status = "CORRECT"
        mark   = "✅ Correct prediction"
    elif in_top3:
        status = "TOP3"
        mark   = f"🔶 In top-3 (expected: {pretty_label(expected)})"
    else:
        status = "WRONG"
        mark   = f"❌ Wrong (expected: {pretty_label(expected)})"

    print(f"         Inference : {ms:.0f} ms   Entropy: {entropy:.3f}{'  ⚠ OOD' if is_ood else ''}")
    print(f"         Prediction: {pretty_label(top_name)}")
    print(f"         Confidence: {top_conf:.1%}")
    print(f"         VERDICT   : {mark}")
    print(f"         Top-5 breakdown:")
    for rank, j in enumerate(top5, 1):
        cn   = class_names[j] if j < len(class_names) else "unknown"
        flag = "  ◄ EXPECTED" if cn == expected else ""
        print(f"           {rank}. {pretty_label(cn):<52} {preds[j]:.2%}{flag}")

    return {
        "label": label, "expected": expected, "status": status,
        "predicted": top_name, "confidence": float(top_conf),
        "entropy": float(entropy), "inference_ms": ms, "correct": correct_pred,
        "is_ood": is_ood,
    }

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*72)
    print("  PLANT DISEASE DETECTION — REAL-WORLD TEST (iNaturalist photos)")
    print("  Model : best_model.h5  |  97.15% val accuracy  |  25 classes")
    print("  Images: citizen-science field photos — NOT from training dataset")
    print("="*72)

    print("\n  Loading model …")
    import tensorflow as tf
    from tensorflow import keras
    model = keras.models.load_model(str(MODEL_PATH))
    class_names = load_class_names()
    if isinstance(class_names, dict):
        if all(str(k).isdigit() for k in class_names.keys()):
            class_names = [class_names[str(i)] for i in range(len(class_names))]
        else:
            class_names = list(class_names.keys())
    print(f"  ✅ Model loaded — {len(class_names)} classes")

    # Collect real photo URLs via iNaturalist API
    print("\n  Fetching iNaturalist photo URLs …")
    tests = []
    for taxon, expected, label in INAT_QUERIES:
        urls = fetch_inat_photo_url(taxon, count=2)
        if urls:
            tests.append((urls[0], expected, label))
            print(f"  ✅  {label[:55]:<55}  → {len(urls)} photo(s) found")
        else:
            print(f"  ⚠️  {label[:55]:<55}  → no photos (skipped)")
        time.sleep(0.3)   # gentle rate limit

    total = len(tests)
    print(f"\n  {total} test images ready. Running inference …\n")
    print("-" * 72)

    results = []
    for i, (url, expected, label) in enumerate(tests, 1):
        r = test_one(model, class_names, url, expected, label, i, total)
        results.append(r)
        time.sleep(0.2)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "="*72)
    print("  SUMMARY")
    print("="*72)

    plant_r  = [r for r in results if r["expected"] != "REJECTED" and r["status"] != "download_failed"]
    ood_r    = [r for r in results if r["expected"] == "REJECTED"  and r["status"] != "download_failed"]
    skipped  = [r for r in results if r["status"] == "download_failed"]

    total_pl = len(plant_r)
    correct  = sum(1 for r in plant_r if r["status"] == "CORRECT")
    top3     = sum(1 for r in plant_r if r["status"] in ("CORRECT","TOP3"))
    wrong    = sum(1 for r in plant_r if r["status"] == "WRONG")
    ood_flag = sum(1 for r in plant_r if r["status"] == "OOD")

    rej_ok   = sum(1 for r in ood_r if r["status"] == "REJECTED_NOT_PLANT")
    rej_miss = sum(1 for r in ood_r if r["status"] not in ("REJECTED_NOT_PLANT",))

    avg_conf = np.mean([r["confidence"] for r in plant_r if "confidence" in r]) if plant_r else 0
    avg_ms   = np.mean([r["inference_ms"] for r in results if "inference_ms" in r]) if results else 0

    print(f"\n  Plant-disease images tested : {total_pl}")
    if total_pl:
        print(f"    ✅ Correct (top-1)         : {correct}/{total_pl}  ({correct/total_pl*100:.0f}%)")
        print(f"    🔶 Correct (top-3)         : {top3}/{total_pl}  ({top3/total_pl*100:.0f}%)")
        print(f"    ❌ Wrong                   : {wrong}/{total_pl}")
        print(f"    ⚠️  Flagged as OOD          : {ood_flag}/{total_pl}")
        print(f"    📊 Avg confidence (top-1)  : {avg_conf:.1%}")

    print(f"\n  OOD / Non-plant images      : {len(ood_r)}")
    if ood_r:
        print(f"    ✅ Correctly rejected      : {rej_ok}/{len(ood_r)}")
        print(f"    ❌ Missed (passed gate)    : {rej_miss}/{len(ood_r)}")

    print(f"\n  Skipped (download/API fail) : {len(skipped)}")
    print(f"  Avg inference time          : {avg_ms:.0f} ms/image  (CPU only)")
    print()


if __name__ == "__main__":
    main()
