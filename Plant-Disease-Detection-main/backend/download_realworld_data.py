"""
Multi-Source Real-World Plant Disease Image Downloader
=======================================================
Downloads real-world field photos from 3 complementary sources:

  1. iNaturalist  — citizen-science field photos, CC-BY, expert-verified
  2. GBIF          — Global Biodiversity Information Facility, aggregates
                    iNat + herbarium specimens + field surveys worldwide
  3. Flickr (CC)  — community plant/agriculture photos with CC licence
                    searched via public API (no key needed for basic use)

Target: supplement weak classes to ≥800 real-world images each.
Priority classes (fewest images):
  - Potato___Late_blight          152  → target +648
  - Apple___Cedar_apple_rust      275  → target +525
  - Tomato___Tomato_mosaic_virus  373  → target +427
  - Grape___Leaf_blight_...       423  → target +377
  - Corn___Cercospora/Gray_leaf   504  → target +296

Usage:
    python download_realworld_data.py                  # all classes
    python download_realworld_data.py --class-filter potato  # only potato
    python download_realworld_data.py --dry-run        # count only, no download
    python download_realworld_data.py --target 600     # custom target per class
"""

import os, sys, json, io, time, hashlib, argparse, urllib.request, urllib.parse
from pathlib import Path
from PIL import Image, UnidentifiedImageError

# ─── Paths ───────────────────────────────────────────────────────────────────
BACKEND_DIR  = Path(__file__).parent
DATASET_DIR  = BACKEND_DIR / "plant_data" / "train_full"
INAT_REALWORLD_DIR = BACKEND_DIR / "plant_data" / "realworld"  # separate folder

HEADERS = {
    "User-Agent": (
        "PlantDiseaseResearch/2.0 "
        "(academic; open-source; github.com/plant-disease-detection)"
    )
}

# ─── How many real-world images to aim for per class (total including existing) ─
DEFAULT_TARGET = 800

# ─── Class → search queries per source ───────────────────────────────────────
# Each entry: (our_class_label, inat_taxon_list, gbif_taxon_keys, flickr_tags)
#
# inat_taxon_list  : list of taxon names to query on iNaturalist
# gbif_taxon_keys  : GBIF species keys (found via GBIF species search API)
#                    — empty list means skip GBIF for this class
# flickr_tags      : list of tag strings for Flickr CC search
CLASS_SOURCES = [
    {
        "class": "Apple___Apple_scab",
        "inat":  ["Venturia inaequalis"],
        "gbif":  ["2563173"],   # Venturia inaequalis GBIF key
        "flickr": ["apple scab", "apple scab disease", "venturia inaequalis"],
    },
    {
        "class": "Apple___Cedar_apple_rust",
        "inat":  ["Gymnosporangium juniperi-virginianae", "Gymnosporangium"],
        "gbif":  ["2551400"],
        "flickr": ["cedar apple rust", "gymnosporangium", "apple rust disease"],
    },
    {
        "class": "Apple___Black_rot",
        "inat":  ["Botryosphaeria obtusa"],
        "gbif":  ["3359982"],
        "flickr": ["apple black rot", "apple fruit rot", "botryosphaeria"],
    },
    {
        "class": "Apple___healthy",
        "inat":  ["Malus domestica"],
        "gbif":  ["3002443"],
        "flickr": ["apple leaf healthy", "apple tree leaf", "malus domestica leaf"],
    },
    {
        "class": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "inat":  ["Cercospora zeae-maydis", "Cercospora zeina"],
        "gbif":  [],
        "flickr": ["corn gray leaf spot", "cercospora corn", "maize leaf spot"],
    },
    {
        "class": "Corn_(maize)___Common_rust_",
        "inat":  ["Puccinia sorghi"],
        "gbif":  ["5372843"],
        "flickr": ["corn rust", "puccinia sorghi", "maize rust disease"],
    },
    {
        "class": "Corn_(maize)___Northern_Leaf_Blight",
        "inat":  ["Exserohilum turcicum"],
        "gbif":  [],
        "flickr": ["northern corn leaf blight", "exserohilum turcicum", "corn blight"],
    },
    {
        "class": "Corn_(maize)___healthy",
        "inat":  ["Zea mays"],
        "gbif":  ["5290052"],
        "flickr": ["corn leaf healthy", "maize leaf green", "zea mays leaf"],
    },
    {
        "class": "Grape___Black_rot",
        "inat":  ["Guignardia bidwellii"],
        "gbif":  ["7264063"],
        "flickr": ["grape black rot", "guignardia bidwellii", "vine black rot"],
    },
    {
        "class": "Grape___Esca_(Black_Measles)",
        "inat":  ["Phaeomoniella chlamydospora", "Phaeoacremonium minimum"],
        "gbif":  [],
        "flickr": ["grape esca disease", "grapevine measles", "esca vine disease"],
    },
    {
        "class": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "inat":  ["Pseudocercospora vitis", "Isariopsis clavispora"],
        "gbif":  [],
        "flickr": ["grape leaf blight", "isariopsis leaf spot", "grapevine leaf spot"],
    },
    {
        "class": "Grape___healthy",
        "inat":  ["Vitis vinifera"],
        "gbif":  ["3032138"],
        "flickr": ["grape leaf healthy", "vitis vinifera leaf", "grapevine leaf green"],
    },
    {
        "class": "Potato___Early_blight",
        "inat":  ["Alternaria solani"],
        "gbif":  ["3398685"],
        "flickr": ["potato early blight", "alternaria solani", "potato leaf blight"],
    },
    {
        "class": "Potato___Late_blight",
        "inat":  ["Phytophthora infestans"],
        "gbif":  ["2558871"],
        "flickr": ["potato late blight", "phytophthora infestans", "potato blight disease"],
    },
    {
        "class": "Potato___healthy",
        "inat":  ["Solanum tuberosum"],
        "gbif":  ["2901705"],
        "flickr": ["potato plant leaf healthy", "solanum tuberosum leaf"],
    },
    {
        "class": "Tomato___Bacterial_spot",
        "inat":  ["Xanthomonas vesicatoria", "Xanthomonas perforans"],
        "gbif":  [],
        "flickr": ["tomato bacterial spot", "xanthomonas tomato", "tomato leaf spot"],
    },
    {
        "class": "Tomato___Early_blight",
        "inat":  ["Alternaria tomatophila"],
        "gbif":  [],
        "flickr": ["tomato early blight", "alternaria tomato", "tomato blight leaf"],
    },
    {
        "class": "Tomato___Late_blight",
        "inat":  ["Phytophthora infestans"],
        "gbif":  ["2558871"],
        "flickr": ["tomato late blight", "tomato phytophthora", "tomato blight disease"],
    },
    {
        "class": "Tomato___Leaf_Mold",
        "inat":  ["Passalora fulva", "Fulvia fulva"],
        "gbif":  [],
        "flickr": ["tomato leaf mold", "passalora fulva", "tomato cladosporium"],
    },
    {
        "class": "Tomato___Septoria_leaf_spot",
        "inat":  ["Septoria lycopersici"],
        "gbif":  ["7267083"],
        "flickr": ["tomato septoria leaf spot", "septoria lycopersici", "tomato leaf spot disease"],
    },
    {
        "class": "Tomato___Spider_mites Two-spotted_spider_mite",
        "inat":  ["Tetranychus urticae"],
        "gbif":  ["1280896"],
        "flickr": ["tomato spider mites", "tetranychus urticae tomato", "two spotted spider mite plant"],
    },
    {
        "class": "Tomato___Target_Spot",
        "inat":  ["Corynespora cassiicola"],
        "gbif":  ["3518780"],
        "flickr": ["tomato target spot", "corynespora tomato", "tomato ring spot disease"],
    },
    {
        "class": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "inat":  ["Tomato yellow leaf curl virus"],
        "gbif":  [],
        "flickr": ["tomato yellow leaf curl", "TYLCV tomato", "tomato virus disease"],
    },
    {
        "class": "Tomato___Tomato_mosaic_virus",
        "inat":  ["Tomato mosaic virus"],
        "gbif":  [],
        "flickr": ["tomato mosaic virus", "TMV tomato", "tomato virus leaf"],
    },
    {
        "class": "Tomato___healthy",
        "inat":  ["Solanum lycopersicum"],
        "gbif":  ["7717728"],
        "flickr": ["tomato leaf healthy", "solanum lycopersicum leaf", "tomato plant leaf green"],
    },
]

# ─── Image validation ─────────────────────────────────────────────────────────
MIN_SIZE_PX  = 100   # minimum side length
MAX_SIZE_MB  = 10    # skip suspiciously large files
MIN_FILE_KB  = 5     # skip tiny broken images

def validate_image(data: bytes) -> bool:
    """Return True if data is a valid, usable RGB image."""
    if len(data) < MIN_FILE_KB * 1024:
        return False
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        return False
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = img.size
        return w >= MIN_SIZE_PX and h >= MIN_SIZE_PX
    except (UnidentifiedImageError, Exception):
        return False

def save_image(data: bytes, dest_dir: Path, prefix: str) -> Path | None:
    """Save image bytes to dest_dir, named by content hash."""
    sha = hashlib.md5(data).hexdigest()[:12]
    dest = dest_dir / f"{prefix}_{sha}.jpg"
    if dest.exists():
        return None   # already downloaded
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        # Resize to max 800px (saves disk, model only needs 224px anyway)
        img.thumbnail((800, 800), Image.LANCZOS)
        img.save(str(dest), "JPEG", quality=88)
        return dest
    except Exception:
        return None

def http_get(url: str, timeout: int = 20) -> bytes | None:
    """Download url, return bytes or None on failure."""
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None

# ═══════════════════════════════════════════════════════════════════════════════
#  Source 1: iNaturalist
# ═══════════════════════════════════════════════════════════════════════════════
INAT_API = "https://api.inaturalist.org/v1"

def fetch_inat(taxon_name: str, max_photos: int, page: int = 1) -> list[str]:
    """Return photo URLs from iNaturalist for a taxon."""
    url = (
        f"{INAT_API}/observations"
        f"?taxon_name={urllib.parse.quote(taxon_name)}"
        f"&quality_grade=research&photos=true&per_page={min(max_photos, 200)}"
        f"&page={page}&order_by=votes"
        f"&photo_license=cc-by,cc-by-sa,cc-by-nd,cc-by-nc,cc0"
    )
    data = http_get(url)
    if not data:
        return []
    try:
        obs = json.loads(data).get("results", [])
    except Exception:
        return []
    urls = []
    for o in obs:
        for photo in o.get("photos", []):
            raw = photo.get("url", "")
            if raw:
                medium = raw.replace("/square.", "/medium.")
                urls.append(medium)
                break
    return urls

def download_from_inat(taxon_names: list[str], dest_dir: Path,
                        max_count: int, verbose: bool = True) -> int:
    saved = 0
    for taxon in taxon_names:
        if saved >= max_count:
            break
        page = 1
        while saved < max_count:
            urls = fetch_inat(taxon, min(200, max_count - saved), page)
            if not urls:
                break
            for url in urls:
                if saved >= max_count:
                    break
                data = http_get(url)
                if data and validate_image(data):
                    path = save_image(data, dest_dir, "inat")
                    if path:
                        saved += 1
                        if verbose:
                            print(f"    [iNat] {saved:3d}  {path.name}")
                time.sleep(0.15)
            page += 1
            if len(urls) < 50:
                break
            time.sleep(0.5)
    return saved

# ═══════════════════════════════════════════════════════════════════════════════
#  Source 2: GBIF (Global Biodiversity Information Facility)
#  — aggregates iNat, herbarium, field surveys from 1000+ institutions
#  — media endpoint: https://api.gbif.org/v1/occurrence/search
# ═══════════════════════════════════════════════════════════════════════════════
GBIF_API = "https://api.gbif.org/v1"

def fetch_gbif(taxon_key: str, max_photos: int, offset: int = 0) -> list[str]:
    """Return image URLs from GBIF occurrence records for a taxon key."""
    url = (
        f"{GBIF_API}/occurrence/search"
        f"?taxonKey={taxon_key}"
        f"&mediaType=StillImage&limit={min(max_photos, 300)}&offset={offset}"
        f"&hasCoordinate=true&occurrenceStatus=PRESENT"
    )
    data = http_get(url)
    if not data:
        return []
    try:
        results = json.loads(data).get("results", [])
    except Exception:
        return []
    urls = []
    for rec in results:
        for media in rec.get("media", []):
            if media.get("type") == "StillImage":
                identifier = media.get("identifier", "")
                if identifier and identifier.startswith("http"):
                    urls.append(identifier)
                    break
    return urls

def download_from_gbif(taxon_keys: list[str], dest_dir: Path,
                        max_count: int, verbose: bool = True) -> int:
    saved = 0
    for key in taxon_keys:
        if saved >= max_count:
            break
        offset = 0
        while saved < max_count:
            urls = fetch_gbif(key, min(300, max_count - saved), offset)
            if not urls:
                break
            for url in urls:
                if saved >= max_count:
                    break
                data = http_get(url)
                if data and validate_image(data):
                    path = save_image(data, dest_dir, "gbif")
                    if path:
                        saved += 1
                        if verbose:
                            print(f"    [GBIF] {saved:3d}  {path.name}")
                time.sleep(0.2)
            offset += len(urls)
            if len(urls) < 50:
                break
            time.sleep(0.5)
    return saved

# ═══════════════════════════════════════════════════════════════════════════════
#  Source 3: Flickr (Creative Commons licensed images)
#  Public search endpoint — no API key needed for CC photos
# ═══════════════════════════════════════════════════════════════════════════════
FLICKR_API = "https://api.flickr.com/services/rest"
# CC licences: 1=BY-NC-SA  2=BY-NC  4=BY  5=BY-SA  6=BY-ND  9=CC0  10=PDM
CC_LICENCES = "1,2,4,5,6,9,10"

def fetch_flickr(tags: str, max_photos: int, page: int = 1) -> list[str]:
    """Return Flickr image URLs for CC-licensed photos matching tags."""
    params = urllib.parse.urlencode({
        "method":        "flickr.photos.search",
        "format":        "json",
        "nojsoncallback": "1",
        "tags":          tags,
        "tag_mode":      "all",
        "license":       CC_LICENCES,
        "content_type":  "1",   # photos only
        "media":         "photos",
        "sort":          "relevance",
        "per_page":      min(max_photos, 100),
        "page":          page,
        "extras":        "url_m,url_l",   # medium + large URL fields
    })
    # Flickr public search works without API key for this subset
    url = f"{FLICKR_API}?{params}"
    data = http_get(url)
    if not data:
        return []
    try:
        payload = json.loads(data)
        photos = payload.get("photos", {}).get("photo", [])
    except Exception:
        return []
    urls = []
    for p in photos:
        # Prefer large, fall back to medium
        u = p.get("url_l") or p.get("url_m")
        if u:
            urls.append(u)
    return urls

def download_from_flickr(tag_lists: list[list[str]], dest_dir: Path,
                          max_count: int, verbose: bool = True) -> int:
    saved = 0
    for tags in tag_lists:
        if saved >= max_count:
            break
        tag_str = ",".join(tags[:3])    # Flickr tag_mode=all → AND of all tags
        page = 1
        consecutive_empty = 0
        while saved < max_count and consecutive_empty < 2:
            urls = fetch_flickr(tag_str, min(100, max_count - saved), page)
            if not urls:
                consecutive_empty += 1
                break
            consecutive_empty = 0
            for url in urls:
                if saved >= max_count:
                    break
                data = http_get(url)
                if data and validate_image(data):
                    path = save_image(data, dest_dir, "flickr")
                    if path:
                        saved += 1
                        if verbose:
                            print(f"    [Flickr] {saved:3d}  {path.name}")
                time.sleep(0.15)
            page += 1
            time.sleep(0.5)
    return saved

# ═══════════════════════════════════════════════════════════════════════════════
#  Count existing images in a class directory
# ═══════════════════════════════════════════════════════════════════════════════
def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    return sum(1 for f in directory.iterdir() if f.suffix in exts)

# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Multi-source real-world image downloader")
    parser.add_argument("--target",       type=int,  default=DEFAULT_TARGET,
                        help="Target number of real-world images per class (default: 800)")
    parser.add_argument("--class-filter", type=str,  default="",
                        help="Only download for classes containing this string (case-insensitive)")
    parser.add_argument("--dry-run",      action="store_true",
                        help="Show what would be downloaded without actually downloading")
    parser.add_argument("--skip-inat",    action="store_true", help="Skip iNaturalist")
    parser.add_argument("--skip-gbif",    action="store_true", help="Skip GBIF")
    parser.add_argument("--skip-flickr",  action="store_true", help="Skip Flickr")
    parser.add_argument("--verbose",      action="store_true", default=True)
    args = parser.parse_args()

    print("\n" + "="*70)
    print("  MULTI-SOURCE REAL-WORLD DATASET DOWNLOADER")
    print("  Sources: iNaturalist + GBIF + Flickr (CC-licensed)")
    print(f"  Target : {args.target} real-world images per class")
    print(f"  Output : {INAT_REALWORLD_DIR}")
    print("="*70)

    INAT_REALWORLD_DIR.mkdir(parents=True, exist_ok=True)

    total_downloaded = 0
    total_skipped    = 0

    for entry in CLASS_SOURCES:
        cls = entry["class"]

        # Apply class filter
        if args.class_filter and args.class_filter.lower() not in cls.lower():
            continue

        # Destination = realworld/<class_name>/
        cls_dir = INAT_REALWORLD_DIR / cls
        cls_dir.mkdir(exist_ok=True)

        existing_lab       = count_images(DATASET_DIR / cls)
        existing_realworld = count_images(cls_dir)
        existing_total     = existing_lab + existing_realworld

        # How many more real-world images do we need?
        need = max(0, args.target - existing_realworld)

        print(f"\n{'─'*70}")
        print(f"  {cls}")
        print(f"  Lab images    : {existing_lab:>5}")
        print(f"  Real-world    : {existing_realworld:>5}  (in {cls_dir.name}/)")
        print(f"  Need to fetch : {need:>5}")

        if need == 0:
            print("  → Already at target. Skipping.")
            total_skipped += 1
            continue

        if args.dry_run:
            print("  → [DRY RUN] Would download", need, "images")
            continue

        downloaded = 0

        # ── iNaturalist ──────────────────────────────────────────────────────
        if not args.skip_inat and downloaded < need and entry["inat"]:
            remaining = need - downloaded
            print(f"\n  [iNaturalist] fetching up to {remaining} images …")
            n = download_from_inat(
                taxon_names=entry["inat"],
                dest_dir=cls_dir,
                max_count=remaining,
                verbose=args.verbose,
            )
            downloaded += n
            print(f"  [iNaturalist] got {n} images")

        # ── GBIF ─────────────────────────────────────────────────────────────
        if not args.skip_gbif and downloaded < need and entry["gbif"]:
            remaining = need - downloaded
            print(f"\n  [GBIF] fetching up to {remaining} images …")
            n = download_from_gbif(
                taxon_keys=entry["gbif"],
                dest_dir=cls_dir,
                max_count=remaining,
                verbose=args.verbose,
            )
            downloaded += n
            print(f"  [GBIF] got {n} images")

        # ── Flickr ───────────────────────────────────────────────────────────
        if not args.skip_flickr and downloaded < need and entry["flickr"]:
            remaining = need - downloaded
            print(f"\n  [Flickr] fetching up to {remaining} images …")
            # Try each tag set independently (more = better recall)
            tag_lists = [[t] for t in entry["flickr"]]
            n = download_from_flickr(
                tag_lists=tag_lists,
                dest_dir=cls_dir,
                max_count=remaining,
                verbose=args.verbose,
            )
            downloaded += n
            print(f"  [Flickr] got {n} images")

        print(f"\n  ✅  Total downloaded for {cls}: {downloaded}")
        total_downloaded += downloaded
        time.sleep(1.0)   # polite pause between classes

    print("\n" + "="*70)
    print(f"  DONE — {total_downloaded} images downloaded across all classes")
    print(f"  Real-world data saved to: {INAT_REALWORLD_DIR}")
    print(f"  Next step: retrain with --realworld-dir plant_data/realworld")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
