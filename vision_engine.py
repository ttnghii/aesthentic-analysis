from __future__ import annotations

import cv2
import numpy as np

from log_config import get_logger

DEEPFACE_IMPORT_ERROR: Exception | None = None

try:
    from deepface import DeepFace
except Exception as exc:  # pragma: no cover - handled at runtime for clearer UI errors
    DeepFace = None
    DEEPFACE_IMPORT_ERROR = exc


logger = get_logger(__name__)


def _clamp_region(x: int, y: int, w: int, h: int, max_w: int, max_h: int) -> tuple[int, int, int, int]:
    x = max(0, x)
    y = max(0, y)
    w = max(1, w)
    h = max(1, h)
    if x + w > max_w:
        w = max_w - x
    if y + h > max_h:
        h = max_h - y
    return x, y, max(1, w), max(1, h)


class AestheticAnalyzer:
    def __init__(self, detector_backend: str = "retinaface", model_name: str = "Facenet512"):
        self.detector_backend = detector_backend
        self.model_name = model_name
        logger.info(
            "Initialized AestheticAnalyzer: detector_backend=%s model_name=%s",
            detector_backend,
            model_name,
        )

    def _ensure_deepface(self) -> None:
        if DeepFace is None:
            logger.error("DeepFace import failed", exc_info=DEEPFACE_IMPORT_ERROR)
            detail = str(DEEPFACE_IMPORT_ERROR) if DEEPFACE_IMPORT_ERROR else "unknown import error"
            raise ImportError(
                "DeepFace không khả dụng trong môi trường chạy. "
                "Nguyên nhân import: "
                f"{detail}. "
                "Hãy kiểm tra lại dependency `deepface` và backend của nó như `tensorflow`."
            )

    def _extract_primary_face(self, bgr_image: np.ndarray) -> dict | None:
        self._ensure_deepface()
        logger.info("Extracting primary face from image with shape=%s", getattr(bgr_image, "shape", None))
        faces = DeepFace.extract_faces(
            img_path=bgr_image,
            detector_backend=self.detector_backend,
            enforce_detection=False,
            align=True,
        )
        logger.info("DeepFace returned %s candidate face(s)", len(faces))
        valid_faces = [face for face in faces if face.get("confidence", 0) > 0]
        if not valid_faces:
            logger.warning("No valid faces found after filtering by confidence")
            return None
        primary_face = max(
            valid_faces,
            key=lambda face: face["facial_area"]["w"] * face["facial_area"]["h"],
        )
        logger.info(
            "Selected primary face: confidence=%.4f facial_area=%s",
            primary_face.get("confidence", 0.0),
            primary_face.get("facial_area"),
        )
        return primary_face

    def _extract_embedding(self, face_crop: np.ndarray) -> list[float]:
        self._ensure_deepface()
        logger.info("Extracting face embedding for crop shape=%s", getattr(face_crop, "shape", None))
        representations = DeepFace.represent(
            img_path=face_crop,
            model_name=self.model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
        )
        if not representations:
            logger.warning("DeepFace returned no embeddings")
            return []
        embedding = representations[0].get("embedding", [])
        logger.info("Extracted embedding successfully: vector_length=%s", len(embedding))
        return embedding

    def calculate_structural_features(self, face_area: dict, image_w: int, image_h: int) -> dict:
        x = float(face_area["x"])
        y = float(face_area["y"])
        w = float(face_area["w"])
        h = float(face_area["h"])
        image_area = max(float(image_w * image_h), 1.0)

        features = {
            "face_aspect_ratio": w / max(h, 1.0),
            "face_area_ratio": (w * h) / image_area,
            "face_center_x": (x + w / 2.0) / max(float(image_w), 1.0),
            "face_center_y": (y + h / 2.0) / max(float(image_h), 1.0),
            "upper_face_ratio": 0.35,
            "mid_face_ratio": 0.30,
            "lower_face_ratio": 0.35,
        }
        return features

    def analyze_face(self, bgr_image: np.ndarray) -> tuple[np.ndarray | None, dict]:
        try:
            logger.info("Starting face analysis")
            if bgr_image is None:
                logger.error("analyze_face received an empty image")
                return None, {"error": "Invalid image input"}

            face = self._extract_primary_face(bgr_image)
            if face is None:
                logger.warning("Face analysis aborted because no face was detected")
                return None, {"error": "No face detected"}

            h, w = bgr_image.shape[:2]
            face_area = face["facial_area"]
            x, y, fw, fh = _clamp_region(face_area["x"], face_area["y"], face_area["w"], face_area["h"], w, h)
            face_crop = bgr_image[y:y + fh, x:x + fw]
            logger.info("Prepared face crop: origin=(%s,%s) size=(%s,%s)", x, y, fw, fh)

            forehead_region = _clamp_region(
                x + int(fw * 0.15),
                y,
                int(fw * 0.70),
                max(int(fh * 0.22), 1),
                w,
                h,
            )
            cheek_region = _clamp_region(
                x + int(fw * 0.12),
                y + int(fh * 0.50),
                max(int(fw * 0.22), 1),
                max(int(fh * 0.20), 1),
                w,
                h,
            )
            crow_feet_region = _clamp_region(
                x + int(fw * 0.75),
                y + int(fh * 0.26),
                max(int(fw * 0.14), 1),
                max(int(fh * 0.16), 1),
                w,
                h,
            )

            wrinkle_score = 0.0
            texture_samples = []
            for region in (forehead_region, crow_feet_region):
                rx, ry, rw, rh = region
                roi = bgr_image[ry:ry + rh, rx:rx + rw]
                if roi.size == 0:
                    logger.warning("Skipped empty ROI for wrinkle analysis: region=%s", region)
                    continue
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray_roi, 50, 150)
                wrinkle_score += float(np.mean(edges > 0))

            cx, cy, cw, ch = cheek_region
            cheek_patch = bgr_image[cy:cy + ch, cx:cx + cw]
            skin_texture_score = 0.0
            tone_variance = 0.0
            if cheek_patch.size > 0:
                gray_patch = cv2.cvtColor(cheek_patch, cv2.COLOR_BGR2GRAY)
                skin_texture_score = float(cv2.Laplacian(gray_patch, cv2.CV_64F).var())
                tone_variance = float(np.std(gray_patch))
                texture_samples.append(gray_patch)
            else:
                logger.warning("Cheek patch is empty, skin texture metrics will default to zero")

            brightness_score = 0.0
            if texture_samples:
                brightness_score = float(np.mean([np.mean(sample) for sample in texture_samples]) / 255.0)

            annotated_img = bgr_image.copy()
            cv2.rectangle(annotated_img, (x, y), (x + fw, y + fh), (0, 255, 255), 2)
            cv2.putText(annotated_img, "Face", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            for label, region, color in (
                ("Forehead ROI", forehead_region, (0, 255, 0)),
                ("Cheek ROI", cheek_region, (255, 0, 0)),
                ("Crow's Feet ROI", crow_feet_region, (0, 165, 255)),
            ):
                rx, ry, rw, rh = region
                cv2.rectangle(annotated_img, (rx, ry), (rx + rw, ry + rh), color, 2)
                cv2.putText(
                    annotated_img,
                    label,
                    (rx, max(18, ry - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )

            metrics = {
                "wrinkle_density": float(wrinkle_score / 2.0),
                "skin_texture_variance": float(skin_texture_score),
                "skin_tone_variance": float(tone_variance),
                "brightness_score": float(brightness_score),
                "structural_features": self.calculate_structural_features(face_area, w, h),
                "face_embedding": self._extract_embedding(face_crop),
            }
            logger.info(
                "Face analysis completed successfully: wrinkle_density=%.6f texture=%.6f tone=%.6f brightness=%.6f",
                metrics["wrinkle_density"],
                metrics["skin_texture_variance"],
                metrics["skin_tone_variance"],
                metrics["brightness_score"],
            )
            return annotated_img, metrics
        except Exception as exc:
            logger.exception("Face analysis failed: %s", exc)
            return None, {"error": str(exc)}


def check_age_order(past_metrics, curr_metrics):
    """
    Checks if the past image is likely younger (or equal) to the current image using
    wrinkle density and skin texture as a biological age proxy.
    """
    past_score = (
        past_metrics["wrinkle_density"] * 1000
        + past_metrics["skin_texture_variance"] * 0.1
        + past_metrics.get("skin_tone_variance", 0) * 0.2
    )
    curr_score = (
        curr_metrics["wrinkle_density"] * 1000
        + curr_metrics["skin_texture_variance"] * 0.1
        + curr_metrics.get("skin_tone_variance", 0) * 0.2
    )

    logger.info("Checking age order: past_score=%.6f curr_score=%.6f", past_score, curr_score)
    if past_score > curr_score * 1.2:
        logger.warning("Past image appears biologically older than current image")
        return False
    return True


def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    if not vec1 or not vec2:
        return 0.0
    a = np.asarray(vec1, dtype=np.float32)
    b = np.asarray(vec2, dtype=np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    score = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, score))


def calculate_similarity(past_metrics, current_metrics):
    """
    Calculates identity similarity using DeepFace embeddings and also returns
    structural feature differences for UI display.
    """
    past_features = past_metrics["structural_features"]
    current_features = current_metrics["structural_features"]

    total_diff = 0.0
    num_features = len(past_features)
    feature_diffs = {}

    for key in past_features.keys():
        past_val = past_features[key]
        curr_val = current_features[key]
        diff_ratio = abs(curr_val - past_val) / past_val if past_val else 0.0
        total_diff += diff_ratio
        feature_diffs[key] = {
            "past": past_val,
            "current": curr_val,
            "diff_percent": diff_ratio * 100,
        }

    embedding_similarity = _cosine_similarity(
        past_metrics.get("face_embedding", []),
        current_metrics.get("face_embedding", []),
    )
    embedding_score = max(0.0, min(100.0, ((embedding_similarity + 1.0) / 2.0) * 100.0))

    avg_diff = total_diff / num_features if num_features > 0 else 0.0
    structural_score = max(0.0, 100.0 - (avg_diff * 100.0))

    sim_score = embedding_score * 0.8 + structural_score * 0.2
    logger.info(
        "Calculated similarity: embedding_score=%.4f structural_score=%.4f final_score=%.4f",
        embedding_score,
        structural_score,
        sim_score,
    )
    return sim_score, feature_diffs


def compare_metrics(past_metrics, current_metrics):
    """
    Compares metrics between past and current to find percentage change
    """
    changes = {}
    for key in past_metrics.keys():
        if key in {"structural_features", "face_embedding"}:
            continue
        if key in current_metrics:
            past_val = past_metrics[key]
            curr_val = current_metrics[key]
            if past_val == 0:
                perc_change = 0 if curr_val == 0 else 100.0
            else:
                perc_change = ((curr_val - past_val) / past_val) * 100.0
            changes[key] = {"past": past_val, "current": curr_val, "change_percent": perc_change}
    logger.info("Compared metrics successfully: features=%s", list(changes.keys()))
    return changes


def get_aesthetic_prescription(changes):
    """
    Heuristic rules based engine
    """
    prescriptions = []

    if "wrinkle_density" in changes:
        w_change = changes["wrinkle_density"]["change_percent"]
        if w_change > 15.0:
            prescriptions.append({
                "issue": "Gia tăng nếp nhăn vùng trán và đuôi mắt",
                "recommendation": "Sử dụng các sản phẩm chứa Retinol, Peptide hỗ trợ tăng sinh Collagen. Massage nâng cơ vùng trán và vùng mắt đều đặn.",
                "severity": "High",
                "source": "Journal of Cosmetic Dermatology, 'Efficacy of topical retinol on photoaged skin', 2016."
            })
        elif w_change > 5.0:
            prescriptions.append({
                "issue": "Xuất hiện rãnh nhăn nông",
                "recommendation": "Bổ sung độ ẩm với Hyaluronic Acid và sử dụng kem chống nắng phổ rộng.",
                "severity": "Medium",
                "source": "American Academy of Dermatology (AAD) - Sun protection and hydration guidelines."
            })

    if "skin_texture_variance" in changes:
        t_change = changes["skin_texture_variance"]["change_percent"]
        if t_change > 20.0:
            prescriptions.append({
                "issue": "Kết cấu da không đồng đều (Lỗ chân lông to, sần sùi)",
                "recommendation": "Tẩy da chết hóa học AHA/BHA định kỳ 2 lần/tuần, sử dụng Niacinamide để kiểm soát dầu và cải thiện lỗ chân lông.",
                "severity": "High",
                "source": "Dermatology Research and Practice, 'Topical Niacinamide and AHA in skin texture improvement', 2011."
            })

    if "skin_tone_variance" in changes:
        tone_change = changes["skin_tone_variance"]["change_percent"]
        if tone_change > 12.0:
            prescriptions.append({
                "issue": "Màu da thiếu đồng đều",
                "recommendation": "Ưu tiên Vitamin C buổi sáng, kết hợp Azelaic Acid hoặc Tranexamic Acid theo tần suất phù hợp để cải thiện sắc tố.",
                "severity": "Medium",
                "source": "Journal of Clinical and Aesthetic Dermatology, topical brightening reviews."
            })

    if not prescriptions:
        prescriptions.append({
            "issue": "Da duy trì trạng thái tốt",
            "recommendation": "Tiếp tục chu trình dưỡng da hiện tại. Nhớ dặm lại kem chống nắng mỗi 2-3 tiếng.",
            "severity": "Low",
            "source": "WHO Guidelines on Sun Protection."
        })

    logger.info("Generated %s prescription(s)", len(prescriptions))
    return prescriptions
