"""
Supplementary Real-World Image Downloader — Extra Sources
==========================================================
Fills gaps left by the primary downloader (download_realworld_data.py)
using 2 additional free & public API sources:

  4. Wikimedia Commons  — educational/scientific photos
  5. Bing Image Search  — public web images (no API key, uses requests)

Runs AFTER the primary downloader. Only downloads for classes that
still have fewer images than the target.

Usage:
    python download_extra_sources.py               # fill remaining gaps
    python download_extra_sources.py --target 800   # custom target
"""

import os, sys, json, io, time, hashlib, argparse, urllib.request, urllib.parse, re
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:
    print("Install Pillow: pip install Pillow")
    sys.exit(1)

BACKEND_DIR  = Path(__file__).parent
REALWORLD_DIR = BACKEND_DIR / "plant_data" / "realworld"
DEFAULT_TARGET = 800

HEADERS = {
    "User-Agent": (
        "PlantDiseaseResearch/2.0 "
        "(academic; open-source; github.com/plant-disease-detection)"
    )
}

# ─── Image validation (same rules as main downloader) ────────────────────────
MIN_SIZE_PX  = 100
MAX_SIZE_MB  = 10
MIN_FILE_KB  = 5

def validate_image(data: bytes) -> bool:
    if len(data) < MIN_FILE_KB * 1024 or len(data) > MAX_SIZE_MB * 1024 * 1024:
        return False
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = img.size
        return w >= MIN_SIZE_PX and h >= MIN_SIZE_PX
    except Exception:
        return False

def save_image(data: bytes, dest_dir: Path, prefix: str) -> Path | None:
    sha = hashlib.md5(data).hexdigest()[:12]
    dest = dest_dir / f"{prefix}_{sha}.jpg"
    if dest.exists():
        return None
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img.thumbnail((800, 800), Image.LANCZOS)
        img.save(str(dest), "JPEG", quality=88)
        return dest
    except Exception:
        return None

def http_get(url: str, timeout: int = 20) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None

def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    return sum(1 for f in directory.iterdir() if f.suffix in exts)

# ═══════════════════════════════════════════════════════════════════════════════
#  Source 4: Wikimedia Commons
#  Uses the MediaWiki API — rate-limited but free + high quality
# ═══════════════════════════════════════════════════════════════════════════════
WIKI_API = "https://commons.wikimedia.org/w/api.php"

def fetch_wikimedia(search_query: str, max_photos: int) -> list[str]:
    """Search Wikimedia Commons for images matching query."""
    params = {
        "action":      "query",
        "generator":   "search",
        "gsrsearch":   f"filetype:bitmap {search_query}",
        "gsrnamespace": "6",        # File namespace
        "gsrlimit":    str(min(max_photos, 50)),
        "prop":        "imageinfo",
        "iiprop":      "url|size|mime",
        "iiurlwidth":  "800",
        "format":      "json",
    }
    url = f"{WIKI_API}?{urllib.parse.urlencode(params)}"
    data = http_get(url, timeout=30)
    if not data:
        return []
    try:
        result = json.loads(data)
        pages = result.get("query", {}).get("pages", {})
    except Exception:
        return []
    urls = []
    for page_id, page in pages.items():
        for ii in page.get("imageinfo", []):
            mime = ii.get("mime", "")
            if "image" not in mime:
                continue
            # Prefer thumburl (resized) for efficiency, fall back to full url
            u = ii.get("thumburl") or ii.get("url", "")
            if u and u.startswith("http"):
                urls.append(u)
                break
    return urls

def download_from_wikimedia(queries: list[str], dest_dir: Path,
                             max_count: int, verbose: bool = True) -> int:
    saved = 0
    for q in queries:
        if saved >= max_count:
            break
        urls = fetch_wikimedia(q, min(50, max_count - saved))
        for url in urls:
            if saved >= max_count:
                break
            data = http_get(url)
            if data and validate_image(data):
                path = save_image(data, dest_dir, "wiki")
                if path:
                    saved += 1
                    if verbose:
                        print(f"    [Wiki] {saved:3d}  {path.name}")
            time.sleep(1.0)  # Wikimedia is rate-limited — be polite
        time.sleep(2.0)
    return saved

# ═══════════════════════════════════════════════════════════════════════════════
#  Source 5: DuckDuckGo lite image search (no API key)
#  Uses DDG instant answer API for image URLs
# ═══════════════════════════════════════════════════════════════════════════════
DDG_API = "https://api.duckduckgo.com/"

def fetch_ddg_images(query: str, max_photos: int) -> list[str]:
    """Use DDG instant answer API to find related image URLs."""
    params = {
        "q":      query,
        "format": "json",
        "no_redirect": "1",
        "t":      "PlantDiseaseResearch",
    }
    url = f"{DDG_API}?{urllib.parse.urlencode(params)}"
    data = http_get(url, timeout=15)
    if not data:
        return []
    try:
        result = json.loads(data)
    except Exception:
        return []
    urls = []
    # Extract images from "Image" field and related topics
    img = result.get("Image", "")
    if img and img.startswith("http"):
        urls.append(img)
    for topic in result.get("RelatedTopics", []):
        icon = topic.get("Icon", {})
        u = icon.get("URL", "")
        if u and u.startswith("http"):
            urls.append(u)
        # Nested topics
        for sub in topic.get("Topics", []):
            icon2 = sub.get("Icon", {})
            u2 = icon2.get("URL", "")
            if u2 and u2.startswith("http"):
                urls.append(u2)
    return urls[:max_photos]

def download_from_ddg(queries: list[str], dest_dir: Path,
                       max_count: int, verbose: bool = True) -> int:
    saved = 0
    for q in queries:
        if saved >= max_count:
            break
        urls = fetch_ddg_images(q, min(30, max_count - saved))
        for url in urls:
            if saved >= max_count:
                break
            data = http_get(url)
            if data and validate_image(data):
                path = save_image(data, dest_dir, "ddg")
                if path:
                    saved += 1
                    if verbose:
                        print(f"    [DDG]  {saved:3d}  {path.name}")
            time.sleep(0.5)
        time.sleep(1.0)
    return saved

# ═══════════════════════════════════════════════════════════════════════════════
#  Per-class search queries for extra sources
# ═══════════════════════════════════════════════════════════════════════════════
CLASS_EXTRA_QUERIES = {
    "Apple___Apple_scab": {
        "wiki": ["apple scab disease leaf", "Venturia inaequalis apple", "apple scab symptoms"],
        "ddg":  ["apple scab leaf disease photo", "Venturia inaequalis leaf symptoms"],
    },
    "Apple___Cedar_apple_rust": {
        "wiki": ["cedar apple rust", "Gymnosporangium juniperi-virginianae leaf", "apple rust gall"],
        "ddg":  ["cedar apple rust leaf disease", "apple rust orange spots photo"],
    },
    "Apple___Black_rot": {
        "wiki": ["apple black rot disease", "Botryosphaeria apple leaf", "apple frogeye leaf spot"],
        "ddg":  ["apple black rot leaf disease photo", "apple frogeye spot"],
    },
    "Apple___healthy": {
        "wiki": ["healthy apple leaf", "Malus domestica green leaf", "apple tree foliage"],
        "ddg":  ["healthy apple tree leaf photo", "green apple leaf close up"],
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "wiki": ["corn gray leaf spot", "Cercospora zeae-maydis maize", "maize leaf spot disease"],
        "ddg":  ["corn gray leaf spot disease photo", "cercospora maize leaf"],
    },
    "Corn_(maize)___Common_rust_": {
        "wiki": ["corn rust disease leaf", "Puccinia sorghi maize", "common rust corn"],
        "ddg":  ["corn common rust pustules photo", "maize rust disease leaf"],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "wiki": ["northern corn leaf blight", "Exserohilum turcicum leaf", "maize leaf blight"],
        "ddg":  ["northern corn leaf blight disease photo", "corn NLB lesion"],
    },
    "Corn_(maize)___healthy": {
        "wiki": ["healthy corn leaf", "Zea mays green leaf", "maize plant healthy"],
        "ddg":  ["healthy corn plant leaf photo", "green maize leaf field"],
    },
    "Grape___Black_rot": {
        "wiki": ["grape black rot disease", "Guignardia bidwellii leaf", "grape leaf black rot"],
        "ddg":  ["grape black rot leaf spots photo", "grapevine black rot disease"],
    },
    "Grape___Esca_(Black_Measles)": {
        "wiki": ["grapevine esca disease", "grape black measles leaf", "grapevine trunk disease"],
        "ddg":  ["grape esca disease leaf photo", "grapevine black measles tiger stripe"],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "wiki": ["grape leaf blight", "Isariopsis clavispora vine", "grape leaf spot disease"],
        "ddg":  ["grape isariopsis leaf spot photo", "grapevine leaf blight disease"],
    },
    "Grape___healthy": {
        "wiki": ["healthy grape leaf", "Vitis vinifera green leaf", "grapevine healthy foliage"],
        "ddg":  ["healthy grape leaf photo", "green grapevine leaf close up"],
    },
    "Potato___Early_blight": {
        "wiki": ["potato early blight", "Alternaria solani potato", "potato leaf blight disease"],
        "ddg":  ["potato early blight leaf disease photo", "alternaria potato spots"],
    },
    "Potato___Late_blight": {
        "wiki": ["potato late blight disease", "Phytophthora infestans potato leaf", "potato blight field"],
        "ddg":  ["potato late blight leaf photo", "phytophthora potato disease"],
    },
    "Potato___healthy": {
        "wiki": ["healthy potato leaf", "Solanum tuberosum green leaf", "potato plant foliage healthy"],
        "ddg":  ["healthy potato plant leaf photo", "green potato leaf field"],
    },
    "Tomato___Bacterial_spot": {
        "wiki": ["tomato bacterial spot", "Xanthomonas tomato leaf", "tomato bacterial leaf spot"],
        "ddg":  ["tomato bacterial spot leaf disease photo", "xanthomonas tomato"],
    },
    "Tomato___Early_blight": {
        "wiki": ["tomato early blight", "Alternaria tomato leaf disease", "tomato leaf blight"],
        "ddg":  ["tomato early blight leaf disease photo", "alternaria tomato blight"],
    },
    "Tomato___Late_blight": {
        "wiki": ["tomato late blight disease", "Phytophthora infestans tomato", "tomato blight leaf"],
        "ddg":  ["tomato late blight leaf photo", "tomato phytophthora disease field"],
    },
    "Tomato___Leaf_Mold": {
        "wiki": ["tomato leaf mold disease", "Passalora fulva tomato", "Fulvia fulva leaf"],
        "ddg":  ["tomato leaf mold disease photo", "passalora fulva tomato"],
    },
    "Tomato___Septoria_leaf_spot": {
        "wiki": ["tomato septoria leaf spot", "Septoria lycopersici disease", "septoria tomato"],
        "ddg":  ["tomato septoria leaf spot disease photo", "septoria small spots tomato"],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "wiki": ["spider mite tomato damage", "Tetranychus urticae plant", "two spotted spider mite leaf"],
        "ddg":  ["tomato spider mite damage leaf photo", "tetranychus urticae tomato"],
    },
    "Tomato___Target_Spot": {
        "wiki": ["tomato target spot disease", "Corynespora cassiicola tomato", "target spot leaf"],
        "ddg":  ["tomato target spot leaf disease photo", "corynespora tomato"],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "wiki": ["tomato yellow leaf curl virus", "TYLCV tomato disease", "tomato curled leaf virus"],
        "ddg":  ["TYLCV tomato leaf curl disease photo", "tomato yellow curl virus"],
    },
    "Tomato___Tomato_mosaic_virus": {
        "wiki": ["tomato mosaic virus leaf", "ToMV tomato disease", "tomato virus mosaic"],
        "ddg":  ["tomato mosaic virus leaf disease photo", "tomato ToMV mosaic"],
    },
    "Tomato___healthy": {
        "wiki": ["healthy tomato leaf", "Solanum lycopersicum green leaf", "tomato plant healthy"],
        "ddg":  ["healthy tomato plant leaf photo", "green tomato leaf close up"],
    },
}

def main():
    parser = argparse.ArgumentParser(description="Extra sources: Wikimedia + DDG")
    parser.add_argument("--target",       type=int,  default=DEFAULT_TARGET)
    parser.add_argument("--class-filter", type=str,  default="")
    parser.add_argument("--dry-run",      action="store_true")
    parser.add_argument("--verbose",      action="store_true", default=True)
    args = parser.parse_args()

    print("\n" + "="*70)
    print("  EXTRA SOURCES DOWNLOADER — Wikimedia Commons + DDG")
    print(f"  Target : {args.target} real-world images per class")
    print(f"  Fills only  classes below target after primary download")
    print("="*70)

    total_downloaded = 0

    for cls, queries in CLASS_EXTRA_QUERIES.items():
        if args.class_filter and args.class_filter.lower() not in cls.lower():
            continue

        cls_dir = REALWORLD_DIR / cls
        cls_dir.mkdir(parents=True, exist_ok=True)

        existing = count_images(cls_dir)
        need = max(0, args.target - existing)

        print(f"\n{'─'*60}")
        print(f"  {cls}")
        print(f"  Real-world images : {existing:>5}")
        print(f"  Need to fetch     : {need:>5}")

        if need == 0:
            print("  → Already at target.")
            continue

        if args.dry_run:
            print(f"  → [DRY RUN] Would download up to {need}")
            continue

        downloaded = 0

        # Wikimedia Commons
        if queries.get("wiki") and downloaded < need:
            remaining = need - downloaded
            print(f"\n  [Wikimedia] fetching up to {remaining} images …")
            n = download_from_wikimedia(queries["wiki"], cls_dir, remaining, args.verbose)
            downloaded += n
            print(f"  [Wikimedia] got {n} images")

        # DuckDuckGo
        if queries.get("ddg") and downloaded < need:
            remaining = need - downloaded
            print(f"\n  [DDG] fetching up to {remaining} images …")
            n = download_from_ddg(queries["ddg"], cls_dir, remaining, args.verbose)
            downloaded += n
            print(f"  [DDG] got {n} images")

        print(f"\n  ✅  Extra sources: {downloaded} for {cls}")
        total_downloaded += downloaded
        time.sleep(1.0)

    print(f"\n{'='*70}")
    print(f"  DONE — {total_downloaded} extra images downloaded")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()
