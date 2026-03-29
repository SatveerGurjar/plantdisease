import time
import numpy as np
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any
from PIL import Image
import io

from .adapters import TensorFlowAdapter, PyTorchAdapter, ONNXAdapter
from .config import settings
from .config_manager import config_manager
from .models import PredictionResult, PredictionResponse, TreatmentInfo


class ModelService:
    """Service for managing model loading and inference."""
    
    def __init__(self):
        self.adapter = None
        self.model_loaded = False
        self.model_info = {}
        self.config = config_manager
        
    def load_model(self) -> None:
        """Load the appropriate model based on configuration."""
        try:
            model_type = settings.model_type.lower()
            
            if model_type == "tensorflow":
                self.adapter = TensorFlowAdapter(
                    model_path=settings.model_path,
                    labels_path=getattr(settings, 'model_labels_path', None),
                    model_json_path=getattr(settings, 'model_json_path', None)
                )
            elif model_type == "pytorch":
                self.adapter = PyTorchAdapter(
                    model_path=settings.model_path,
                    labels_path=getattr(settings, 'model_labels_path', None)
                )
            elif model_type == "onnx":
                self.adapter = ONNXAdapter(
                    model_path=settings.model_path,
                    labels_path=getattr(settings, 'model_labels_path', None)
                )
            else:
                raise ValueError(f"Unsupported model type: {model_type}")
            
            self.adapter.load_model()
            self.model_loaded = True
            self.model_info = self.adapter.get_model_info()
            
            print(f"Model loaded successfully: {model_type}")
            print(f"Classes loaded: {len(self.config.get_class_names())}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model_loaded = False
            raise
    
    def predict(self, image_bytes: bytes) -> Dict[str, Any]:
        """Make prediction on image bytes using dynamic configuration with uncertainty detection."""
        if not self.model_loaded or not self.adapter:
            raise ValueError("Model not loaded")
        
        start_time = time.time()
        
        try:
            # Load image from bytes
            image = Image.open(io.BytesIO(image_bytes))

            # Check if image looks like a plant leaf
            if not self._is_plant_image(image):
                raise ValueError("NOT_A_PLANT")

            # Detect real-world / outdoor scene photos for info purposes.
            is_outdoor_scene = self._is_outdoor_scene(image)

            # Detect wide scene / garden photos BEFORE any cropping.
            is_scene = self._is_scene_photo(image)

            # Enhance real-world photos: auto-contrast and white-balance help
            # bridge the gap between phone-camera images and lab training data.
            if is_outdoor_scene:
                image = self._enhance_real_world_image(image)

            # Crop to the leaf region before passing to the model.
            # Real-world photos (leaf on concrete, soil, table, etc.) have
            # non-plant background that confuses the model. Cropping to the leaf
            # area makes the image much closer to training-set format.
            image = self._crop_to_leaf(image)
            
            # Preprocess image
            processed_image = self.adapter.preprocess_image(image)
            
            # Make prediction
            predictions = self.adapter.predict(processed_image)
            
            # Check prediction confidence and diversity
            max_confidence = np.max(predictions[0]) if len(predictions.shape) > 1 else np.max(predictions)
            uncertainty_threshold = 0.15  # If max confidence < 15%, consider uncertain (lowered from 30%)
            
            # Post-prediction plant validation: if model is not very confident,
            # the image might not be a real plant (e.g. shirt with leaf print).
            # Lowered threshold to 0.80 so borderline predictions are re-checked.
            if max_confidence < 0.80:
                if not self._validate_plant_prediction(image):
                    raise ValueError("NOT_A_PLANT")
            
            # Detect unsupported plants: model trained on Apple, Corn, Grape,
            # Potato, Tomato only. Supported plants score 70%+; unknown plants < 60%.
            # Outdoor photos are NO LONGER auto-rejected — after cropping and
            # enhancement they can still produce valid predictions.
            is_unsupported = max_confidence < 0.40
            
            # Postprocess results
            results = self.adapter.postprocess_predictions(predictions, top_k=5)
            print(f"[DEBUG] Raw predictions from adapter: {results}")
            
            # Calculate inference time
            inference_ms = int((time.time() - start_time) * 1000)
            
            # Build detailed predictions with dynamic configuration
            detailed_predictions = []
            for idx, (label, confidence) in enumerate(results):
                print(f"[DEBUG] Processing label: {label}, confidence: {confidence}, index: {idx}")
                disease_class = self.config.get_class_by_id(label)
                print(f"[DEBUG] Disease class for label {label}: {disease_class}")
                if disease_class is None:
                    print(f"[DEBUG] Disease class not found for {label}, available classes: {list(self.config._disease_classes.keys())[:3]}")
                    # Create a default prediction result for unknown classes
                    prediction_result = PredictionResult(
                        label=label,
                        confidence=confidence,
                        class_name=label.replace("_", " "),
                        plant="Unknown",
                        disease=label.replace("_", " "),
                        severity="unknown",
                        severity_level=0,
                        severity_color="#6B7280",
                        treatment=TreatmentInfo(
                            chemical="Consult agricultural expert",
                            cultural="Ensure proper plant care",
                            preventive="Monitor plant health"
                        ),
                        symptoms=["Unknown disease"],
                        causes="Model detected unusual pattern",
                        urgency="Recommend professional consultation",
                        economic_impact="Variable"
                    )
                    detailed_predictions.append(prediction_result)
                else:
                    severity_info = self.config.get_severity_for_class(label)
                    
                    prediction_result = PredictionResult(
                        label=label,
                        confidence=confidence,
                        class_name=disease_class.name,
                        plant=disease_class.plant,
                        disease=disease_class.disease,
                        severity=disease_class.severity,
                        severity_level=severity_info.level if severity_info else 0,
                        severity_color=severity_info.color if severity_info else "#10B981",
                        treatment=TreatmentInfo(
                            chemical=disease_class.treatment.chemical,
                            cultural=disease_class.treatment.cultural,
                            preventive=disease_class.treatment.preventive
                        ),
                        symptoms=disease_class.symptoms or [],
                        causes=disease_class.causes or "",
                        urgency=disease_class.urgency or "",
                        economic_impact=disease_class.economic_impact or ""
                    )
                    detailed_predictions.append(prediction_result)
            
            # Handle uncertain predictions
            if max_confidence < uncertainty_threshold:
                print(f"[DEBUG] Uncertain prediction detected (max confidence: {max_confidence:.2%})")
                # Add uncertain prediction result
                uncertain_result = PredictionResult(
                    label="uncertain",
                    confidence=max_confidence,
                    class_name="Uncertain Diagnosis",
                    plant="Unknown",
                    disease="Uncertain",
                    severity="unknown",
                    severity_level=0,
                    severity_color="#6B7280",
                    treatment=TreatmentInfo(
                        chemical="Consult agricultural expert for proper diagnosis",
                        cultural="Ensure proper plant care and monitor for changes",
                        preventive="Consider professional plant pathology services"
                    ),
                    symptoms=[
                        "Image quality or plant condition not clear enough for confident diagnosis",
                        "Disease symptoms may be early stage or atypical",
                        "Multiple diseases may be present"
                    ],
                    causes="Insufficient visual information for accurate classification",
                    urgency="Recommend professional consultation within 1-2 weeks",
                    economic_impact="Variable - depends on actual condition"
                )
                detailed_predictions.insert(0, uncertain_result)
            
            # Get top prediction and confidence level
            top_prediction = detailed_predictions[0] if detailed_predictions else None
            confidence_level = self.config.get_confidence_level(
                top_prediction.confidence if top_prediction else 0.0
            )
            
            response = {
                "predictions": [pred.dict() for pred in detailed_predictions],
                "top_prediction": top_prediction.dict() if top_prediction else None,
                "confidence_level": confidence_level,
                "model_info": {
                    "name": self.model_info.get("name", "Unknown"),
                    "version": self.model_info.get("version", "1.0.0"),
                    "framework": self.model_info.get("framework", "unknown")
                },
                "inference_ms": inference_ms,
                "timestamp": datetime.utcnow().isoformat(),
                "uncertainty_detected": max_confidence < uncertainty_threshold,
                "max_confidence": float(max_confidence),
                "unsupported_plant": is_unsupported,
            }
            if is_unsupported and top_prediction:
                response["unsupported_message"] = (
                    "This plant may not be in our training dataset. "
                    "We currently support: Apple, Corn (Maize), Grape, Potato, and Tomato. "
                    "For best results, upload a clear close-up photo of a single leaf."
                )
                response["best_guess"] = top_prediction.plant
                response["best_guess_score"] = round(float(max_confidence) * 100, 1)
            if is_scene:
                response["scene_warning"] = True
                response["scene_message"] = (
                    "This looks like a wide/garden photo showing an entire plant or field. "
                    "Our AI model is trained on close-up photos of individual leaves, so "
                    "results from wide shots may be inaccurate. For reliable diagnosis, "
                    "please upload a close-up photo of a single leaf showing symptoms."
                )
            elif is_outdoor_scene and not is_unsupported:
                response["outdoor_note"] = (
                    "Outdoor/real-world photo detected. We cropped to the best leaf "
                    "region for analysis. For higher accuracy, try a close-up of a single leaf."
                )
            return response
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if not self.model_loaded:
            return {"error": "Model not loaded"}
        
        model_config = self.config.model_config
        return {
            "name": model_config.name,
            "version": model_config.version,
            "description": model_config.description,
            "framework": model_config.framework,
            "input_shape": model_config.input_shape,
            "classes": self.config.get_class_names(),
            "total_classes": len(self.config.get_class_names()),
            "supported_formats": model_config.supported_formats,
            "severity_levels": len(self.config.severity_levels),
            "treatment_types": list(self.config.treatment_types.keys())
        }
    
    def is_healthy(self) -> bool:
        """Check if the model service is healthy."""
        try:
            # Check model and configuration
            return (self.model_loaded and 
                   self.adapter is not None and 
                   self.config is not None and
                   len(self.config.get_class_names()) > 0)
        except Exception:
            return False

    def _is_plant_image(self, image: Image.Image) -> bool:
        """Strong multi-layer check: is this a real plant/leaf photo?

        Rejects:
          - Non-plant objects (phones, food, people, cars, insects, etc.)
          - Fabric/clothing with leaf prints (shirts, curtains)
          - Posters, paintings, screens showing plants
          - Blank/solid-color images

        Passes:
          - Real leaves (lab white-bg or outdoor field photo)
          - Full plant in-field photos (potato plant, corn crop, etc.)
        """
        try:
            img = image.copy().convert("RGB").resize((128, 128))
            arr = np.array(img, dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            total = arr.shape[0] * arr.shape[1]

            # ── 1. Dominant background color check ──────────────────────────
            # White-background product photos (shirts, mugs, posters) have
            # large white/near-white areas. Compute border white ratio.
            border = np.concatenate([
                arr[:16, :].reshape(-1, 3),   # top
                arr[-16:, :].reshape(-1, 3),  # bottom
                arr[:, :16].reshape(-1, 3),   # left
                arr[:, -16:].reshape(-1, 3),  # right
            ])
            br, bg, bb = border[:, 0], border[:, 1], border[:, 2]
            border_white = np.sum(
                (br > 210) & (bg > 210) & (bb > 210) &
                (np.abs(br.astype(int) - bg.astype(int)) < 20) &
                (np.abs(bg.astype(int) - bb.astype(int)) < 20)
            ) / len(br)

            # All 4 corners white → product photo
            corners = [
                arr[:16, :16], arr[:16, 112:],
                arr[112:, :16], arr[112:, 112:],
            ]
            white_corners = sum(
                1 for c in corners
                if np.mean(
                    (c[:,:,0] > 210) & (c[:,:,1] > 210) & (c[:,:,2] > 210)
                ) > 0.6
            )
            if white_corners >= 3:
                return False  # product photo on white bg

            # ── 2. Fabric/texture detection ──────────────────────────────────
            # Fabric (shirts, curtains) has very uniform, fine texture.
            # Real leaves have irregular edges and color gradients.
            # Proxy: measure local color variance. Fabric = low variance patches.
            patches = []
            for py in range(0, 112, 16):
                for px in range(0, 112, 16):
                    patch = arr[py:py+16, px:px+16]
                    patches.append(patch.std())
            mean_patch_variance = np.mean(patches)
            # Very uniform image (std < 12) → likely solid object or fabric
            if mean_patch_variance < 8:
                return False  # too uniform → not a real plant

            # ── 3. Plant color analysis ──────────────────────────────────────
            # Compute how many pixels have genuine plant colors.
            # Plant colors: green, brown (necrotic), yellow (chlorotic)
            green_px = (2 * g - r - b) > 25
            brown_px = (r > 90) & (g > 40) & ((r - g) > 20) & (b < g)
            yellow_px = (r > 120) & (g > 100) & (b < 80)
            plant_px = green_px | brown_px | yellow_px
            plant_ratio = plant_px.sum() / total

            if plant_ratio < 0.04:
                return False  # almost no plant colors → reject

            # ── 4. Fabric with printed leaf: strongest check ─────────────────
            # Fabric with printed leaves has plant colors but they appear in
            # a REPEATING PATTERN with uniform (non-plant) gaps between them.
            # Real leaves: plant area is contiguous (connected blob).
            # Fabric leaf print: many small disconnected colored islands.
            try:
                from scipy import ndimage as ndi
                dilated = ndi.binary_dilation(plant_px, iterations=3)
                labeled, num_blobs = ndi.label(dilated)
                blob_sizes = [int((labeled == i).sum()) for i in range(1, num_blobs + 1)]
                if blob_sizes:
                    largest = max(blob_sizes)
                    largest_ratio = largest / total
                    # Real leaf: largest blob covers ≥15% of image
                    # Fabric print: many small blobs, none covers > 8%
                    if num_blobs > 20 and largest_ratio < 0.10:
                        return False  # repeated small pattern → fabric print
            except Exception:
                pass

            # ── 5. Color diversity: real leaf vs. printed graphic ────────────
            # Real leaves have smooth color gradients (high color diversity).
            # Solid-colored fabric or printed graphics have few distinct colors.
            # Downsample and count unique colors.
            small = image.copy().convert("RGB").resize((32, 32))
            small_arr = np.array(small) // 32  # quantize to 8 levels per channel
            unique_colors = len(set(map(tuple, small_arr.reshape(-1, 3))))
            if unique_colors < 30 and plant_ratio < 0.15:
                return False  # very few colors + little plant area → not plant

            # ── 6. Center region must have plant presence ────────────────────
            h, w = 128, 128
            qh, qw = h // 4, w // 4
            center = plant_px[qh:3*qh, qw:3*qw]
            center_plant_ratio = center.sum() / center.size
            if center_plant_ratio < 0.05:
                return False  # center has almost no plant colors

            # ── 7. Natural color variation within plant pixels ───────────────
            # Real leaves have natural gradients (veins, disease spots, shadows).
            # Printed graphics (shirt prints, mugs, posters) have flat uniform color.
            # Measure variance of "greenness" and lightness within plant pixels.
            if plant_px.sum() > 300:
                green_intensity = (2.0 * g - r - b)
                plant_g_std = float(np.std(green_intensity[plant_px]))
                lightness = (r + g + b) / 3.0
                plant_l_std = float(np.std(lightness[plant_px]))
                # Both channels very flat → artificial/printed graphic
                if plant_g_std < 10 and plant_l_std < 18:
                    return False  # uniformly colored → printed graphic, not real leaf

            # ── 8. Human skin tone detection (reject shirt photos) ───────────
            # If the image contains significant human skin (person wearing a
            # leaf-print shirt), the plant area is clothing, not a real leaf.
            r_i = r.astype(int); g_i = g.astype(int); b_i = b.astype(int)
            skin_px = (
                (r > 95) & (r < 240) &
                (g > 40) & (g < 180) &
                (b > 20) & (b < 160) &
                ((r_i - g_i) > 10) &
                ((r_i - b_i) > 15) &
                (g_i > b_i)
            )
            skin_ratio = skin_px.sum() / total
            if skin_ratio > 0.12:
                return False  # likely a person wearing a leaf-print garment

            return True

        except Exception:
            return True

    def _validate_plant_prediction(self, image: Image.Image) -> bool:
        """Secondary validation when model confidence < 92%.
        Uses stricter thresholds than _is_plant_image to catch
        borderline non-plant images (printed shirts, artificial decor).
        """
        try:
            img = image.copy().convert("RGB").resize((128, 128))
            arr = np.array(img, dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            total = arr.shape[0] * arr.shape[1]

            # Plant pixel ratio (stricter threshold)
            green_px  = (2 * g - r - b) > 25
            brown_px  = (r > 90) & (g > 40) & ((r - g) > 20) & (b < g)
            yellow_px = (r > 120) & (g > 100) & (b < 80)
            plant_ratio = (green_px | brown_px | yellow_px).sum() / total

            # White/near-white background ratio
            white_ratio = np.sum(
                (r > 200) & (g > 200) & (b > 200) &
                (np.abs(r - g) < 20) & (np.abs(g - b) < 20)
            ) / total

            # If large white areas AND low plant coverage → product photo
            if white_ratio > 0.20 and plant_ratio < 0.30:
                return False

            # Fabric / printed pattern: very uniform local texture
            patches = []
            for py in range(0, 112, 16):
                for px in range(0, 112, 16):
                    patches.append(arr[py:py+16, px:px+16].std())
            if np.mean(patches) < 10 and plant_ratio < 0.20:
                return False

            return True
        except Exception:
            return True


    def _enhance_real_world_image(self, image: Image.Image) -> Image.Image:
        """Enhance a real-world / outdoor photo to look closer to lab conditions.

        Applied only when _is_outdoor_scene() returns True:
        - Auto-contrast to normalize brightness range
        - Slight sharpening to compensate for phone-camera blur
        - Mild saturation boost so disease colors pop (matches lab lighting)
        """
        try:
            from PIL import ImageEnhance, ImageOps
            img = image.copy()
            # Auto-contrast: stretches the histogram so the darkest pixel becomes
            # 0 and the brightest becomes 255 — matches lab lighting normalization
            img = ImageOps.autocontrast(img, cutoff=1)
            # Mild sharpening
            img = ImageEnhance.Sharpness(img).enhance(1.3)
            # Slight color boost
            img = ImageEnhance.Color(img).enhance(1.15)
            return img
        except Exception:
            return image

    def _crop_to_leaf(self, image: Image.Image) -> Image.Image:
        """Isolate the single best leaf from the image before model inference.

        Handles three real-world cases:
          1. Single leaf filling the frame (PlantVillage-style) → no change.
          2. Single leaf with background (concrete, table, soil) → crop to leaf.
          3. Multiple leaves in one photo → isolate the largest/most-central
             single leaf and crop to it, so the model gets a clean single-leaf
             input that matches its training distribution.

        Algorithm:
          - Build a plant-pixel mask (green / yellow / brown tones).
          - Dilate to merge nearby pixels belonging to the same leaf into blobs.
          - Use scipy connected-component labelling to list individual blobs.
          - Score each blob by size (larger = better) and proximity to image
            centre (more central = slightly preferred).
          - Crop to the winning blob's bounding box with padding.
        """
        try:
            from scipy import ndimage as ndi

            img = image.copy().convert("RGB")
            orig_w, orig_h = img.size
            arr = np.array(img, dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

            # Plant pixel detection:
            # green  — healthy leaf tissue
            # brown  — disease spots / necrotic areas (r-g > 15 avoids neutral grays)
            # yellow — chlorotic / yellowing tissue
            green  = (2 * g - r - b) > 10
            brown  = (r > 80) & (g > 30) & ((r - g) > 15) & (b < g * 0.9)
            yellow = (r > 110) & (g > 90) & (b < g * 0.85)
            plant_mask = (green | brown | yellow)

            if not np.any(plant_mask):
                return image

            # If plant pixels already fill ≥85% of the frame (PlantVillage-style),
            # the image is already well-cropped — don't touch it.
            if plant_mask.mean() >= 0.75:
                return image

            # Dilate the mask to merge nearby leaf pixels into contiguous blobs.
            # 15 iterations helps merge leaf clusters in full-plant photos.
            struct = ndi.generate_binary_structure(2, 2)
            dilated = ndi.binary_dilation(plant_mask, structure=struct, iterations=15)

            # Connected-component labelling — each blob = one candidate leaf region.
            labeled, num_blobs = ndi.label(dilated)

            if num_blobs == 0:
                return image

            # Score every blob and pick the best one.
            cy, cx = orig_h / 2.0, orig_w / 2.0
            max_dist = ((orig_h / 2) ** 2 + (orig_w / 2) ** 2) ** 0.5

            best_score = -1.0
            best_box   = None

            for lbl in range(1, num_blobs + 1):
                blob = labeled == lbl
                area = int(blob.sum())
                if area < 150:          # lower threshold for outdoor photos
                    continue

                # Bounding box of this blob
                r_idx = np.where(blob.any(axis=1))[0]
                c_idx = np.where(blob.any(axis=0))[0]
                by1, by2 = int(r_idx[0]), int(r_idx[-1])
                bx1, bx2 = int(c_idx[0]), int(c_idx[-1])

                # Centre of this blob
                blob_cy = (by1 + by2) / 2.0
                blob_cx = (bx1 + bx2) / 2.0
                dist = ((blob_cy - cy) ** 2 + (blob_cx - cx) ** 2) ** 0.5

                # Score: reward large blobs, mildly reward central position.
                score = (area / (orig_h * orig_w)) - 0.25 * (dist / max_dist)
                if score > best_score:
                    best_score = score
                    best_box   = (bx1, by1, bx2, by2)

            if best_box is None:
                return image

            x1, y1, x2, y2 = best_box

            # No-op if this single blob already fills ≥85% of the frame.
            if (x2 - x1) * (y2 - y1) / (orig_h * orig_w) >= 0.80:
                return image

            # Add 10% padding around the selected leaf (more padding for context).
            pad_y = max(10, int((y2 - y1) * 0.10))
            pad_x = max(10, int((x2 - x1) * 0.10))
            y1 = max(0, y1 - pad_y)
            y2 = min(orig_h, y2 + pad_y)
            x1 = max(0, x1 - pad_x)
            x2 = min(orig_w, x2 + pad_x)

            cropped = img.crop((x1, y1, x2, y2))
            if cropped.size[0] < 50 or cropped.size[1] < 50:
                return image  # sanity guard

            return cropped

        except Exception:
            return image

    def _is_scene_photo(self, image: Image.Image) -> bool:
        """Detect wide/garden/field scene photos (not close-up leaf).

        Returns True when the image appears to be a wide shot showing an
        entire plant, garden bed, or field — rather than a close-up of a
        single leaf.  The model was trained on single-leaf close-ups, so
        scene photos produce unreliable predictions even after cropping.

        Heuristics:
          1. Many distinct plant-colored blobs (multiple leaves/plants).
          2. The largest single blob covers less than 35% of the frame.
          3. Overall plant coverage is moderate (20-75%): a close-up is
             75%+, a non-plant is <20%, a scene sits in between.
          4. High color diversity suggests background elements (sky, soil,
             pots, stakes, fruits, etc.).
        """
        try:
            from scipy import ndimage as ndi

            img = image.copy().convert("RGB").resize((128, 128))
            arr = np.array(img, dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
            total = arr.shape[0] * arr.shape[1]

            # Plant pixel mask
            green  = (2 * g - r - b) > 15
            brown  = (r > 80) & (g > 30) & ((r - g) > 15) & (b < g * 0.9)
            yellow = (r > 110) & (g > 90) & (b < g * 0.85)
            plant_mask = green | brown | yellow
            plant_ratio = float(plant_mask.sum()) / total

            # Close-up leaf already fills the frame — not a scene
            if plant_ratio >= 0.70:
                return False
            # Very little plant content — not a scene (other checks handle it)
            if plant_ratio < 0.15:
                return False

            # Connected-component analysis
            struct = ndi.generate_binary_structure(2, 2)
            dilated = ndi.binary_dilation(plant_mask, structure=struct, iterations=8)
            labeled, num_blobs = ndi.label(dilated)

            if num_blobs == 0:
                return False

            blob_sizes = [int((labeled == i).sum()) for i in range(1, num_blobs + 1)]
            largest = max(blob_sizes) if blob_sizes else 0
            largest_ratio = largest / total

            # Count significant blobs (> 1% of frame)
            sig_blobs = sum(1 for s in blob_sizes if s > total * 0.01)

            # Non-plant color diversity: sky-blue, red (fruits), soil, etc.
            sky_px = (b > 150) & (b > r) & (b > g) & ((b.astype(int) - g.astype(int)) > 20)
            red_px = (r > 140) & ((r.astype(int) - g.astype(int)) > 40) & (b < 120)
            nonplant_interest = float(sky_px.sum() + red_px.sum()) / total

            # Scene indicators:
            # - Multiple significant blobs spread across the image
            # - Largest blob is small relative to total frame
            # - Moderate plant coverage (garden/field, not a single leaf)
            # - Presence of non-plant colored objects (fruits, sky, etc.)
            scene_score = 0
            if sig_blobs >= 3:
                scene_score += 1
            if sig_blobs >= 6:
                scene_score += 1
            if largest_ratio < 0.35:
                scene_score += 1
            if 0.15 <= plant_ratio <= 0.60:
                scene_score += 1
            if nonplant_interest > 0.05:
                scene_score += 1

            return scene_score >= 3

        except Exception:
            return False

    def _is_outdoor_scene(self, image: Image.Image) -> bool:
        """Detect outdoor / real-world plant photos.

        PlantVillage training images are single isolated leaves on plain/lab
        backgrounds.  Real-world outdoor photos have extreme green saturation
        (sunlit foliage makes G >> B) and high overall colour saturation that
        no training image reaches simultaneously.

        This is now used for INFO only (to trigger image enhancement and notes),
        NOT for rejecting the photo.
        """
        try:
            img = image.copy().convert("RGB").resize((64, 64))
            arr = np.array(img, dtype=np.float32)
            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

            gb_diff = float(np.mean(g - b))
            max_c = np.maximum(r, np.maximum(g, b))
            min_c = np.minimum(r, np.minimum(g, b))
            sat = float(np.mean((max_c - min_c) / (max_c + 1)))

            # Both thresholds must be exceeded — indicates sunlit outdoor foliage.
            return gb_diff > 85.0 and sat > 0.65
        except Exception:
            return False


# Global model service instance
model_service = ModelService()