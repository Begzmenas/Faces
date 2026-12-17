from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np


def configure_model_output():
    """Keep Unicode model diagnostics printable in redirected Windows logs."""
    stream = sys.stdout
    if (
        getattr(stream, "errors", None) in ("strict", "surrogateescape")
        and hasattr(stream, "reconfigure")
        and stream.encoding.lower() != "utf-8"
    ):
        stream.reconfigure(errors="backslashreplace")


def deepface_weight_directory():
    return Path(os.environ.get("DEEPFACE_HOME", str(Path.home()))) / ".deepface" / "weights"


def require_deepface_weights(file_names):
    directory = deepface_weight_directory()
    missing = [name for name in file_names if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing local DeepFace weights: "
            + ", ".join(missing)
            + ". Run: python setup_models.py"
        )


class FaceDetector:
    """
    OpenCV YuNet face detector.

    YuNet is substantially more stable than the Haar cascade previously
    used by this project. Detection is performed on a resized image and
    coordinates are mapped back to the source frame.
    """

    def __init__(
        self,
        model_path: str | None = None,
        score_threshold: float = 0.74,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
        detection_max_dimension: int = 800,
        minimum_size: int = 55,
    ) -> None:
        base_directory = Path(__file__).resolve().parent

        self.model_path = Path(
            model_path or base_directory / "models" / "face_detection_yunet_2023mar.onnx"
        )

        if not self.model_path.exists():
            raise FileNotFoundError(
                "YuNet face detector was not found at:\n"
                f"{self.model_path}\n\n"
                "Run: python setup_models.py --only yunet"
            )

        creator = getattr(cv2.FaceDetectorYN, "create", None)

        if not str(self.model_path).isascii():
            # Native Windows file readers can misinterpret Unicode paths.
            self.detector = cv2.FaceDetectorYN.create(
                "onnx",
                np.frombuffer(self.model_path.read_bytes(), dtype=np.uint8),
                b"",
                (320, 320),
                score_threshold,
                nms_threshold,
                top_k,
            )
        elif creator is not None:
            self.detector = creator(
                str(self.model_path), "", (320, 320), score_threshold, nms_threshold, top_k
            )
        else:
            self.detector = cv2.FaceDetectorYN_create(
                str(self.model_path), "", (320, 320), score_threshold, nms_threshold, top_k
            )

        self.detection_max_dimension = detection_max_dimension
        self.minimum_size = minimum_size

    def detect(self, frame):
        if frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        source_height, source_width = frame.shape[:2]
        scale = min(1.0, self.detection_max_dimension / max(source_width, source_height))
        detection_frame = (
            cv2.resize(
                frame,
                (max(1, round(source_width * scale)), max(1, round(source_height * scale))),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1
            else frame
        )
        height, width = detection_frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(detection_frame)
        boxes = []
        if faces is None:
            return boxes
        sx, sy = source_width / width, source_height / height
        for face in faces:
            if not np.isfinite(face[:4]).all():
                continue
            raw_x, raw_y, raw_w, raw_h = face[:4]
            x = max(0, min(round(float(raw_x) * sx), source_width))
            y = max(0, min(round(float(raw_y) * sy), source_height))
            right = max(0, min(round(float(raw_x + raw_w) * sx), source_width))
            bottom = max(0, min(round(float(raw_y + raw_h) * sy), source_height))
            w, h = right - x, bottom - y
            if min(w, h) < self.minimum_size or not 0.6 <= w / max(h, 1) <= 1.5:
                continue
            boxes.append((x, y, w, h))
        return boxes


class AttributeClassifier:
    """DeepFace wrapper for already detected and aligned face crops."""

    def __init__(self):
        require_deepface_weights(
            (
                "age_model_weights.h5",
                "gender_model_weights.h5",
                "facial_expression_model_weights.h5",
            )
        )
        from deepface import DeepFace

        self._deepface = DeepFace
        # Fail once at model preparation, rather than once per sampled frame.
        for name in ("Age", "Gender", "Emotion"):
            DeepFace.build_model(model_name=name, task="facial_attribute")

    def _analyze(self, face, actions):
        if face is None or face.size == 0:
            raise ValueError("No valid face crop was supplied.")
        result = self._deepface.analyze(
            face,
            actions=list(actions),
            detector_backend="skip",
            align=False,
            enforce_detection=False,
            silent=True,
        )
        if isinstance(result, list):
            result = result[0] if result else None
        if not isinstance(result, dict):
            raise ValueError("DeepFace returned no attribute prediction.")
        return result

    @staticmethod
    def _normalise_distribution(distribution):
        values = {
            str(label): max(0.0, float(value)) for label, value in (distribution or {}).items()
        }
        total = sum(values.values())

        if total <= 0.0:
            return {}

        return {label: value / total for label, value in values.items()}

    def analyze_demographics(self, face, fallback_face=None):
        """
        Combine demographic predictions from the aligned crop and the
        original YuNet face crop.
        """
        crops = []

        if face is not None and face.size > 0:
            crops.append(face)

        if fallback_face is not None and fallback_face.size > 0 and fallback_face is not face:
            crops.append(fallback_face)

        if not crops:
            raise ValueError("No valid face crop was available for demographics.")

        results = []
        errors = []

        for crop in crops:
            try:
                results.append(self._analyze(crop, ("age", "gender")))
            except Exception as error:
                errors.append(error)
        if not results:
            raise RuntimeError(f"Demographic inference failed: {errors[-1]}") from errors[-1]
        if errors:
            logging.getLogger(__name__).warning("A demographic crop failed: %s", errors[0])

        if len(results) == 1:
            return results[0]

        combined_gender = {}
        ages = []

        for result in results:
            age = result.get("age")

            if isinstance(age, (int, float)):
                ages.append(float(age))

            distribution = self._normalise_distribution(result.get("gender", {}))

            for label, probability in distribution.items():
                combined_gender[label] = combined_gender.get(label, 0.0) + probability

        if combined_gender:
            percentage_scale = 100.0 / len(results)
            combined_gender = {
                label: probability * percentage_scale
                for label, probability in combined_gender.items()
            }
            dominant_gender = max(combined_gender, key=combined_gender.get)
        else:
            dominant_gender = results[0].get("dominant_gender", "Unknown")
            combined_gender = results[0].get("gender", {})

        combined_age = int(round(sum(ages) / len(ages))) if ages else results[0].get("age")

        return {"age": combined_age, "dominant_gender": dominant_gender, "gender": combined_gender}

    def analyze_emotion(self, face):
        return self._analyze(face, ("emotion",))

    def analyze(self, face):
        return self._analyze(face, ("age", "gender", "emotion"))


class ExtendedAttributeClassifier:
    """
    Lightweight, download-free visual attribute estimator.

    IMPORTANT:
    These are heuristic estimates, not trained biometric classifiers.
    Accuracy depends strongly on lighting, resolution, camera angle,
    background, and how much of the head is visible.
    """

    def __init__(self):
        # The main pipeline already supplies a YuNet face box.
        pass

    @staticmethod
    def _result(label: str, score: float) -> dict:
        return {"label": label, "score": float(max(0.0, min(1.0, score)))}

    @staticmethod
    def _clip_box(x1, y1, x2, y2, width, height):
        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(x1 + 1, min(int(x2), width))
        y2 = max(y1 + 1, min(int(y2), height))
        return x1, y1, x2, y2

    @staticmethod
    def _find_face(image):
        # Fallback used only when no face box is supplied.
        height, width = image.shape[:2]
        x = int(width * 0.20)
        y = int(height * 0.18)
        w = int(width * 0.60)
        h = int(height * 0.72)
        return x, y, w, h

    @staticmethod
    def _safe_region(image, x1, y1, x2, y2):
        height, width = image.shape[:2]
        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(x1 + 1, min(int(x2), width))
        y2 = max(y1 + 1, min(int(y2), height))
        return image[y1:y2, x1:x2]

    def _hair_color(self, hair_region):
        if hair_region is None or hair_region.size == 0:
            return self._result("Unknown", 0.0)

        hsv = cv2.cvtColor(hair_region, cv2.COLOR_BGR2HSV)
        pixels = hsv.reshape(-1, 3)

        saturation = pixels[:, 1]
        value = pixels[:, 2]

        useful = (value < 235) & ((saturation > 22) | (value < 95))
        useful_pixels = pixels[useful]

        if useful_pixels.shape[0] < max(30, int(pixels.shape[0] * 0.04)):
            return self._result("Unknown", 0.25)

        h = float(np.median(useful_pixels[:, 0]))
        s = float(np.median(useful_pixels[:, 1]))
        v = float(np.median(useful_pixels[:, 2]))

        coverage = useful_pixels.shape[0] / pixels.shape[0]
        confidence = 0.35 + min(0.40, coverage * 0.75)

        if v < 58:
            return self._result("Black", confidence)

        if s < 38:
            if v > 145:
                return self._result("Gray", confidence)
            return self._result("Black", confidence * 0.85)

        if h <= 9 or h >= 172:
            return self._result("Red", confidence * 0.85)

        if 9 < h <= 18:
            if v >= 135:
                return self._result("Blonde", confidence * 0.85)
            return self._result("Brown", confidence)

        if 18 < h <= 35:
            if v >= 145:
                return self._result("Blonde", confidence)
            return self._result("Brown", confidence * 0.9)

        return self._result("Brown", confidence * 0.65)

    def _hair_length(self, image, face_box):
        x, y, w, h = face_box
        top = self._safe_region(image, x - 0.15 * w, y - 0.50 * h, x + 1.15 * w, y + 0.12 * h)

        left_side = self._safe_region(image, x - 0.35 * w, y, x + 0.12 * w, y + 1.15 * h)

        right_side = self._safe_region(image, x + 0.88 * w, y, x + 1.35 * w, y + 1.15 * h)

        def hair_like_ratio(region):
            if region is None or region.size == 0:
                return 0.0
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            saturation = hsv[:, :, 1]
            value = hsv[:, :, 2]
            mask = (value < 105) | ((saturation > 45) & (value < 210))
            return float(np.count_nonzero(mask)) / float(mask.size)

        top_ratio = hair_like_ratio(top)
        side_ratio = (hair_like_ratio(left_side) + hair_like_ratio(right_side)) / 2.0

        if top_ratio < 0.07:
            return self._result("Bald or not visible", 0.45)

        if side_ratio < 0.10:
            return self._result("Short", 0.55)

        if side_ratio < 0.24:
            return self._result("Medium", 0.50)

        return self._result("Long", 0.55)

    def _facial_hair(self, face_crop):
        height, width = face_crop.shape[:2]

        lower_face = face_crop[
            int(height * 0.53) : int(height * 0.96), int(width * 0.18) : int(width * 0.82)
        ]

        upper_lip = face_crop[
            int(height * 0.52) : int(height * 0.70), int(width * 0.25) : int(width * 0.75)
        ]

        if lower_face.size == 0 or upper_lip.size == 0:
            return self._result("Unknown", 0.0)

        lower_gray = cv2.cvtColor(lower_face, cv2.COLOR_BGR2GRAY)
        lip_gray = cv2.cvtColor(upper_lip, cv2.COLOR_BGR2GRAY)

        lower_threshold = max(35, float(np.median(lower_gray)) * 0.58)
        lip_threshold = max(35, float(np.median(lip_gray)) * 0.58)

        lower_dark = float(np.mean(lower_gray < lower_threshold))
        lip_dark = float(np.mean(lip_gray < lip_threshold))

        texture = float(cv2.Laplacian(lower_gray, cv2.CV_64F).var())
        texture_score = min(1.0, texture / 650.0)

        if lower_dark > 0.29 and texture_score > 0.22:
            return self._result("Full beard", 0.58)

        if lower_dark > 0.18 and texture_score > 0.16:
            return self._result("Short beard", 0.54)

        if lip_dark > 0.18 and lower_dark < 0.20:
            return self._result("Mustache", 0.50)

        return self._result("Clean shaven", 0.53)

    @staticmethod
    def _skin_mask(face_crop):
        ycrcb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2YCrCb)
        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return mask

    def _face_shape(self, face_crop):
        height, width = face_crop.shape[:2]
        if height < 20 or width < 20:
            return self._result("Unknown", 0.0)

        aspect = width / float(height)
        mask = self._skin_mask(face_crop)

        def row_width(start_ratio, end_ratio):
            y1 = max(0, int(height * start_ratio))
            y2 = min(height, int(height * end_ratio))
            section = mask[y1:y2, :]
            if section.size == 0:
                return 0.0
            widths = np.count_nonzero(section, axis=1)
            valid = widths[widths > width * 0.15]
            if valid.size == 0:
                return 0.0
            return float(np.median(valid))

        forehead = row_width(0.16, 0.34)
        cheeks = row_width(0.38, 0.62)
        jaw = row_width(0.68, 0.88)

        if aspect < 0.72:
            return self._result("Oblong", 0.58)

        if cheeks <= 0 or jaw <= 0 or forehead <= 0:
            if aspect > 0.90:
                return self._result("Round or square", 0.36)
            return self._result("Oval", 0.36)

        jaw_to_cheek = jaw / cheeks
        forehead_to_jaw = forehead / jaw
        cheek_to_forehead = cheeks / forehead

        if jaw_to_cheek >= 0.91 and aspect >= 0.82:
            return self._result("Square", 0.52)

        if forehead_to_jaw >= 1.18 and jaw_to_cheek < 0.82:
            return self._result("Heart", 0.50)

        if cheek_to_forehead >= 1.13 and jaw_to_cheek < 0.80:
            return self._result("Diamond", 0.48)

        if aspect >= 0.84 and jaw_to_cheek >= 0.82:
            return self._result("Round", 0.51)

        return self._result("Oval", 0.50)

    def analyze(self, image, face_box=None):
        if image is None or image.size == 0:
            raise ValueError("Cannot classify an empty image.")

        x, y, w, h = face_box or self._find_face(image)
        image_h, image_w = image.shape[:2]
        x1, y1, x2, y2 = self._clip_box(x, y, x + w, y + h, image_w, image_h)

        face_crop = image[y1:y2, x1:x2]

        hair_region = self._safe_region(
            image, x - 0.18 * w, y - 0.55 * h, x + 1.18 * w, y + 0.15 * h
        )

        return {
            "hair_color": self._hair_color(hair_region),
            "hair_length": self._hair_length(image, (x, y, w, h)),
            "facial_hair": self._facial_hair(face_crop),
            "face_shape": self._face_shape(face_crop),
        }


class FacialGeometryAnalyzer:
    """
    Landmark-based estimator for visible eye and nose proportions.

    Input:
        OpenCV BGR image containing one face.

    Output:
        Dictionary compatible with the existing main.py/report generator.
    """

    def __init__(self, model_path: str | None = None):
        base_directory = Path(__file__).resolve().parent

        self.model_path = Path(model_path or base_directory / "models" / "face_landmarker.task")

        if not self.model_path.exists():
            raise FileNotFoundError(
                "MediaPipe face landmark model was not found at:\n"
                f"{self.model_path}\n\n"
                "Run: python setup_models.py --only landmarks"
            )

        import mediapipe as mp

        self._mp = mp
        if str(self.model_path).isascii():
            base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        else:
            base_options = mp.tasks.BaseOptions(model_asset_buffer=self.model_path.read_bytes())

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.20,
            min_face_presence_confidence=0.20,
            min_tracking_confidence=0.20,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )

        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
            self.landmarker = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _result(label: str, score: float) -> dict[str, Any]:
        return {"label": label, "score": float(max(0.0, min(1.0, score)))}

    def _empty_result(self, quality: str = "Landmarks not found") -> dict[str, Any]:
        return {
            "eye_shape": self._result("Unknown", 0.0),
            "eye_tilt": self._result("Unknown", 0.0),
            "eye_color": self._result("Not visible", 0.0),
            "nose_shape": self._result("Unknown", 0.0),
            "nose_width": self._result("Unknown", 0.0),
            "nose_length": self._result("Unknown", 0.0),
            "landmark_quality": self._result(quality, 0.0),
            "head_orientation": self._head_orientation(None),
        }

    @staticmethod
    def _prepare_variants(bgr_image: np.ndarray) -> list[tuple[np.ndarray, float, int]]:
        """
        Returns RGB variants together with their resize scale and padding.

        MediaPipe expects SRGB, while OpenCV supplies BGR. The explicit
        conversion here is important.
        """
        if bgr_image is None or bgr_image.size == 0:
            return []

        if bgr_image.dtype != np.uint8:
            bgr_image = np.clip(bgr_image, 0, 255).astype(np.uint8)

        height, width = bgr_image.shape[:2]

        if height < 2 or width < 2:
            return []

        target_minimum = 512
        scale = max(1.0, target_minimum / float(min(height, width)))

        resized = cv2.resize(bgr_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        resized_height, resized_width = resized.shape[:2]
        padding = max(24, int(max(resized_height, resized_width) * 0.12))

        padded = cv2.copyMakeBorder(
            resized, padding, padding, padding, padding, cv2.BORDER_REPLICATE
        )

        rgb_normal = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

        # A second variant helps with dark or unevenly lit crops.
        lab = cv2.cvtColor(padded, cv2.COLOR_BGR2LAB)
        lightness, channel_a, channel_b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        enhanced_lightness = clahe.apply(lightness)

        enhanced_bgr = cv2.cvtColor(
            cv2.merge((enhanced_lightness, channel_a, channel_b)), cv2.COLOR_LAB2BGR
        )

        rgb_enhanced = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

        return [
            (np.ascontiguousarray(rgb_normal), scale, padding),
            (np.ascontiguousarray(rgb_enhanced), scale, padding),
        ]

    @staticmethod
    def _head_orientation(matrix) -> dict:
        """Estimate head rotation from a MediaPipe transformation matrix."""

        unknown = {"label": "Unknown", "yaw": None, "pitch": None, "roll": None}

        if matrix is None:
            return unknown

        try:
            matrix = np.asarray(matrix, dtype=np.float64)

            if matrix.shape != (4, 4):
                return unknown

            if not np.isfinite(matrix).all():
                return unknown

            transform = matrix[:3, :3]

            # Remove scaling and numerical distortion.
            u, singular_values, vt = np.linalg.svd(transform)

            if singular_values.min() < 1e-8:
                return unknown

            rotation = u @ vt

            if np.linalg.det(rotation) <= 0:
                return unknown

            # Euler angle convention: Rz(roll) Ry(yaw) Rx(pitch).
            horizontal = np.hypot(rotation[0, 0], rotation[1, 0])

            # Avoid ambiguous Euler angles near gimbal lock.
            if horizontal < 1e-6:
                return unknown

            pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))

            yaw = np.degrees(np.arctan2(-rotation[2, 0], horizontal))

            roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))

            yaw = float(yaw)
            pitch = float(pitch)
            roll = float(roll)

            if abs(yaw) <= 20 and abs(pitch) <= 15 and abs(roll) <= 15:
                label = "Frontal"

            elif abs(yaw) <= 40 and abs(pitch) <= 30 and abs(roll) <= 30:
                label = "Moderate rotation"

            else:
                label = "Large rotation"

            return {
                "label": label,
                "yaw": round(yaw, 2),
                "pitch": round(pitch, 2),
                "roll": round(roll, 2),
            }

        except (TypeError, ValueError, np.linalg.LinAlgError):
            return unknown

    def _detect_landmarks(
        self, bgr_image: np.ndarray
    ) -> tuple[list[Any] | None, np.ndarray | None, float, int, dict]:
        for rgb_image, scale, padding in self._prepare_variants(bgr_image):
            media_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_image)

            detection = self.landmarker.detect(media_image)

            if detection.face_landmarks:
                matrices = getattr(detection, "facial_transformation_matrixes", None)

                matrix = matrices[0] if matrices is not None and len(matrices) > 0 else None

                orientation = self._head_orientation(matrix)

                return (detection.face_landmarks[0], rgb_image, scale, padding, orientation)

        return (None, None, 1.0, 0, self._head_orientation(None))

    @staticmethod
    def _point(landmarks: list[Any], index: int, image_width: int, image_height: int) -> np.ndarray:
        landmark = landmarks[index]

        return np.array([landmark.x * image_width, landmark.y * image_height], dtype=np.float32)

    @staticmethod
    def _distance(first: np.ndarray, second: np.ndarray) -> float:
        return float(np.linalg.norm(first - second))

    @staticmethod
    def _image_quality(bgr_image: np.ndarray) -> tuple[str, float]:
        height, width = bgr_image.shape[:2]

        grayscale = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

        blur_score = float(cv2.Laplacian(grayscale, cv2.CV_64F).var())

        smallest_side = min(height, width)

        if smallest_side >= 180 and blur_score >= 70:
            return "Good", 0.90

        if smallest_side >= 110 and blur_score >= 30:
            return "Acceptable", 0.65

        return "Low", 0.35

    def _eye_geometry(
        self, landmarks: list[Any], image_width: int, image_height: int, quality_score: float
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # Right eye: outer=33, inner=133, upper=159, lower=145
        # Left eye: inner=362, outer=263, upper=386, lower=374
        right_outer = self._point(landmarks, 33, image_width, image_height)
        right_inner = self._point(landmarks, 133, image_width, image_height)
        right_upper = self._point(landmarks, 159, image_width, image_height)
        right_lower = self._point(landmarks, 145, image_width, image_height)

        left_inner = self._point(landmarks, 362, image_width, image_height)
        left_outer = self._point(landmarks, 263, image_width, image_height)
        left_upper = self._point(landmarks, 386, image_width, image_height)
        left_lower = self._point(landmarks, 374, image_width, image_height)

        right_width = max(self._distance(right_outer, right_inner), 1.0)
        left_width = max(self._distance(left_outer, left_inner), 1.0)

        right_height = self._distance(right_upper, right_lower)
        left_height = self._distance(left_upper, left_lower)

        eye_ratio = (right_height / right_width + left_height / left_width) / 2.0

        if eye_ratio >= 0.32:
            eye_shape_label = "Round"
        elif eye_ratio <= 0.19:
            eye_shape_label = "Narrow"
        else:
            eye_shape_label = "Almond"

        shape_distance = min(abs(eye_ratio - 0.19), abs(eye_ratio - 0.32))

        eye_shape_score = min(0.92, 0.55 + shape_distance * 2.0) * quality_score

        right_tilt = (right_outer[1] - right_inner[1]) / right_width

        left_tilt = (left_outer[1] - left_inner[1]) / left_width

        average_tilt = (right_tilt + left_tilt) / 2.0

        # Image Y increases downwards.
        if average_tilt <= -0.045:
            eye_tilt_label = "Upturned"
        elif average_tilt >= 0.045:
            eye_tilt_label = "Downturned"
        else:
            eye_tilt_label = "Neutral"

        tilt_score = min(0.90, 0.55 + abs(average_tilt) * 3.0) * quality_score

        return (
            self._result(eye_shape_label, eye_shape_score),
            self._result(eye_tilt_label, tilt_score),
        )

    def _nose_geometry(
        self, landmarks: list[Any], image_width: int, image_height: int, quality_score: float
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        face_left = self._point(landmarks, 234, image_width, image_height)
        face_right = self._point(landmarks, 454, image_width, image_height)
        face_top = self._point(landmarks, 10, image_width, image_height)
        face_bottom = self._point(landmarks, 152, image_width, image_height)

        nose_left = self._point(landmarks, 98, image_width, image_height)
        nose_right = self._point(landmarks, 327, image_width, image_height)
        nose_bridge = self._point(landmarks, 168, image_width, image_height)
        nose_tip = self._point(landmarks, 1, image_width, image_height)

        face_width = max(self._distance(face_left, face_right), 1.0)
        face_height = max(self._distance(face_top, face_bottom), 1.0)

        nose_width_ratio = self._distance(nose_left, nose_right) / face_width

        nose_length_ratio = self._distance(nose_bridge, nose_tip) / face_height

        if nose_width_ratio < 0.265:
            width_label = "Narrow"
        elif nose_width_ratio > 0.335:
            width_label = "Wide"
        else:
            width_label = "Average"

        if nose_length_ratio < 0.235:
            length_label = "Short"
        elif nose_length_ratio > 0.315:
            length_label = "Long"
        else:
            length_label = "Average"

        width_boundary_distance = min(abs(nose_width_ratio - 0.265), abs(nose_width_ratio - 0.335))

        length_boundary_distance = min(
            abs(nose_length_ratio - 0.235), abs(nose_length_ratio - 0.315)
        )

        width_score = min(0.90, 0.55 + width_boundary_distance * 3.0) * quality_score

        length_score = min(0.90, 0.55 + length_boundary_distance * 3.0) * quality_score

        combined_score = (width_score + length_score) / 2.0

        combined_label = f"{width_label}, {length_label.lower()}"

        return (
            self._result(combined_label, combined_score),
            self._result(width_label, width_score),
            self._result(length_label, length_score),
        )

    @staticmethod
    def _classify_iris_colour(hue: float, saturation: float, value: float) -> str:
        # HSV values here use OpenCV ranges:
        # H: 0-179, S: 0-255, V: 0-255.
        if value < 45:
            return "Dark brown"

        if saturation < 35:
            if value > 150:
                return "Gray"
            return "Dark brown"

        if hue < 12 or hue >= 170:
            return "Brown"

        if hue < 28:
            return "Brown"

        if hue < 48:
            return "Hazel"

        if hue < 82:
            return "Green"

        if hue < 125:
            return "Blue"

        return "Gray"

    def _single_iris_colour(
        self, landmarks: list[Any], iris_indices: list[int], rgb_image: np.ndarray
    ) -> tuple[str | None, float]:
        image_height, image_width = rgb_image.shape[:2]

        points = np.array(
            [self._point(landmarks, index, image_width, image_height) for index in iris_indices],
            dtype=np.float32,
        )

        center = points.mean(axis=0)

        radii = [self._distance(center, point) for point in points]

        radius = max(float(np.median(radii)), 1.0)

        if radius < 4.0:
            return None, 0.0

        hsv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

        coordinate_y, coordinate_x = np.ogrid[:image_height, :image_width]

        distance_from_center = np.sqrt(
            (coordinate_x - center[0]) ** 2 + (coordinate_y - center[1]) ** 2
        )

        # Use an annulus to avoid much of the black pupil
        # and the bright sclera.
        iris_mask = (distance_from_center >= radius * 0.42) & (
            distance_from_center <= radius * 0.92
        )

        pixels = hsv_image[iris_mask]

        if len(pixels) < 12:
            return None, 0.0

        # Remove extreme highlights and shadows.
        valid_pixels = pixels[(pixels[:, 2] >= 30) & (pixels[:, 2] <= 235)]

        if len(valid_pixels) < 10:
            return None, 0.0

        median_hsv = np.median(valid_pixels, axis=0)

        label = self._classify_iris_colour(
            float(median_hsv[0]), float(median_hsv[1]), float(median_hsv[2])
        )

        confidence = min(0.80, 0.40 + radius / 30.0)

        return label, confidence

    def _eye_colour(
        self,
        landmarks: list[Any],
        rgb_image: np.ndarray,
        original_bgr: np.ndarray,
        quality_score: float,
    ) -> dict[str, Any]:
        if len(landmarks) < 478:
            return self._result("Not visible", 0.0)
        original_height, original_width = original_bgr.shape[:2]

        grayscale = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)

        blur_score = float(cv2.Laplacian(grayscale, cv2.CV_64F).var())

        # Eye colour needs genuine source detail. Upscaling alone
        # does not create reliable iris pixels.
        if min(original_height, original_width) < 150 or blur_score < 45:
            return self._result("Not visible", 0.0)

        right_label, right_score = self._single_iris_colour(
            landmarks, [468, 469, 470, 471, 472], rgb_image
        )

        left_label, left_score = self._single_iris_colour(
            landmarks, [473, 474, 475, 476, 477], rgb_image
        )

        labels = [label for label in (right_label, left_label) if label is not None]

        if not labels:
            return self._result("Not visible", 0.0)

        if len(labels) == 2 and labels[0] == labels[1]:
            final_label = labels[0]
        elif len(labels) == 2:
            return self._result("Not visible", 0.0)
        else:
            final_label = labels[0]

        scores = [score for score in (right_score, left_score) if score > 0]

        final_score = sum(scores) / len(scores) if scores else 0.0

        return self._result(final_label, final_score * quality_score)

    def _aligned_face_from_landmarks(
        self, landmarks, rgb_image: np.ndarray, fallback_bgr: np.ndarray
    ) -> np.ndarray:
        """Rotate the face once so the eyes are horizontal, then crop it."""
        try:
            image_height, image_width = rgb_image.shape[:2]

            left_eye_indices = (362, 263, 386, 374)
            right_eye_indices = (33, 133, 159, 145)

            left_eye = np.mean(
                [
                    self._point(landmarks, index, image_width, image_height)
                    for index in left_eye_indices
                ],
                axis=0,
            )
            right_eye = np.mean(
                [
                    self._point(landmarks, index, image_width, image_height)
                    for index in right_eye_indices
                ],
                axis=0,
            )

            image_left, image_right = sorted((left_eye, right_eye), key=lambda point: point[0])
            delta = image_right - image_left
            angle = float(np.degrees(np.arctan2(delta[1], delta[0])))
            center = tuple(((left_eye + right_eye) / 2.0).tolist())

            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            source_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            rotated = cv2.warpAffine(
                source_bgr,
                matrix,
                (image_width, image_height),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

            points = np.asarray(
                [[landmark.x * image_width, landmark.y * image_height] for landmark in landmarks],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            rotated_points = cv2.transform(points, matrix).reshape(-1, 2)

            minimum = rotated_points.min(axis=0)
            maximum = rotated_points.max(axis=0)
            face_width = max(1.0, maximum[0] - minimum[0])
            face_height = max(1.0, maximum[1] - minimum[1])

            left = int(max(0, minimum[0] - face_width * 0.16))
            right = int(min(image_width, maximum[0] + face_width * 0.16))
            top = int(max(0, minimum[1] - face_height * 0.24))
            bottom = int(min(image_height, maximum[1] + face_height * 0.16))

            crop = rotated[top:bottom, left:right]
            if crop.size == 0 or min(crop.shape[:2]) < 48:
                return fallback_bgr

            height, width = crop.shape[:2]
            square_size = max(height, width)
            top_pad = (square_size - height) // 2
            bottom_pad = square_size - height - top_pad
            left_pad = (square_size - width) // 2
            right_pad = square_size - width - left_pad
            square = cv2.copyMakeBorder(
                crop, top_pad, bottom_pad, left_pad, right_pad, cv2.BORDER_REPLICATE
            )
            return cv2.resize(square, (256, 256), interpolation=cv2.INTER_AREA)
        except (ValueError, IndexError, cv2.error):
            logging.getLogger(__name__).warning(
                "Face alignment failed; using source crop", exc_info=True
            )
            return fallback_bgr

    def analyze_with_alignment(self, face_bgr: np.ndarray):
        if face_bgr is None or face_bgr.size == 0:
            return self._empty_result("Empty image"), face_bgr
        (landmarks, rgb_image, scale, padding, orientation) = self._detect_landmarks(face_bgr)
        if landmarks is None or rgb_image is None:
            return self._empty_result("Landmarks not found"), face_bgr
        quality_label, quality_score = self._image_quality(face_bgr)
        image_height, image_width = rgb_image.shape[:2]
        eye_shape, eye_tilt = self._eye_geometry(
            landmarks, image_width, image_height, quality_score
        )
        nose_shape, nose_width, nose_length = self._nose_geometry(
            landmarks, image_width, image_height, quality_score
        )
        # Measure iris detail/colour on ORIGINAL pixels, never the upscaled or CLAHE variant.
        source_h, source_w = face_bgr.shape[:2]
        source_landmarks = [
            SimpleNamespace(
                x=(point.x * image_width - padding) / scale / source_w,
                y=(point.y * image_height - padding) / scale / source_h,
            )
            for point in landmarks
        ]
        eye_colour = self._eye_colour(
            source_landmarks, cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB), face_bgr, quality_score
        )
        data = {
            "eye_shape": eye_shape,
            "eye_tilt": eye_tilt,
            "eye_color": eye_colour,
            "nose_shape": nose_shape,
            "nose_width": nose_width,
            "nose_length": nose_length,
            "landmark_quality": self._result(quality_label, quality_score),
            "head_orientation": orientation,
        }
        return data, self._aligned_face_from_landmarks(landmarks, rgb_image, face_bgr)

    def analyze(self, face_bgr: np.ndarray) -> dict[str, Any]:
        data, _ = self.analyze_with_alignment(face_bgr)
        return data


class NeuralGlassesClassifier:
    """Classifies glasses from face crops and supports batched inference."""

    def __init__(self, model_path: str | None = None) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self._torch = torch
        self._ImageProcessor = AutoImageProcessor
        self._ImageModel = AutoModelForImageClassification
        base_directory = Path(__file__).resolve().parent
        self.model_path = Path(
            model_path or base_directory / "models" / "face_obstruction_image_detection"
        )

        required = (
            self.model_path / "config.json",
            self.model_path / "preprocessor_config.json",
            self.model_path / "model.safetensors",
        )
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "The trained glasses model is missing. Run:\n"
                "python setup_models.py --only glasses\n\nMissing:\n" + "\n".join(missing)
            )

        self.device = self._torch.device("cuda" if self._torch.cuda.is_available() else "cpu")
        self.processor = self._ImageProcessor.from_pretrained(
            self.model_path, local_files_only=True
        )
        self.model = self._ImageModel.from_pretrained(
            self.model_path, local_files_only=True, use_safetensors=True
        ).to(self.device)
        self.model.eval()

        self.labels = {
            int(index): str(label).lower() for index, label in self.model.config.id2label.items()
        }

    @staticmethod
    def _result(label: str, score: float, raw_label: str = "") -> dict[str, Any]:
        return {"label": label, "score": float(max(0.0, min(1.0, score))), "raw_label": raw_label}

    def _decode(self, probabilities) -> dict[str, Any]:
        probability_by_label = {
            self.labels[index]: float(probabilities[index]) for index in range(len(probabilities))
        }
        glasses_probability = probability_by_label.get("glasses", 0.0) + probability_by_label.get(
            "sunglasses", 0.0
        )
        no_glasses_probability = probability_by_label.get("none", 0.0)
        sunglasses_probability = probability_by_label.get("sunglasses", 0.0)

        if glasses_probability >= 0.45:
            label = "Sunglasses" if sunglasses_probability >= 0.50 else "Glasses"
            return self._result(label, glasses_probability, label.lower())

        if no_glasses_probability >= 0.55:
            return self._result("No glasses", no_glasses_probability, "none")

        best_index = int(self._torch.argmax(probabilities))
        best_raw_label = self.labels.get(best_index, "unknown")
        best_score = float(probabilities[best_index])
        return self._result("Uncertain", best_score, best_raw_label)

    def analyze_batch(self, bgr_images, batch_size: int = 8):
        from PIL import Image

        results = [self._result("Uncertain", 0.0) for _ in bgr_images]
        valid = [
            (index, image)
            for index, image in enumerate(bgr_images)
            if image is not None and image.size > 0
        ]

        for offset in range(0, len(valid), max(1, batch_size)):
            chunk = valid[offset : offset + max(1, batch_size)]
            pil_images = [
                Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) for _, image in chunk
            ]
            inputs = self.processor(images=pil_images, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            with self._torch.inference_mode():
                logits = self.model(**inputs).logits
                probabilities = self._torch.softmax(logits, dim=-1).detach().cpu()

            for (original_index, _), row in zip(chunk, probabilities):
                results[original_index] = self._decode(row)

        return results

    def analyze(self, bgr_image) -> dict[str, Any]:
        return self.analyze_batch([bgr_image], batch_size=1)[0]


class ModelBundle:
    """Lazily loads models once and reuses them for subsequent videos."""

    def __init__(self):
        self._lock = threading.RLock()
        self._detector = None
        self._geometry = None
        self._attributes = None
        self._extended = None
        self._glasses = None

    def _get(self, field_name, factory):
        with self._lock:
            value = getattr(self, field_name)
            if value is None:
                value = factory()
                setattr(self, field_name, value)
            return value

    def get_detector(self):
        return self._get("_detector", FaceDetector)

    def get_geometry(self):
        return self._get("_geometry", FacialGeometryAnalyzer)

    def get_attributes(self):
        return self._get("_attributes", AttributeClassifier)

    def get_extended(self):
        return self._get("_extended", ExtendedAttributeClassifier)

    def get_glasses(self):
        return self._get("_glasses", NeuralGlassesClassifier)


_GLOBAL_MODEL_BUNDLE = ModelBundle()


def get_model_bundle() -> ModelBundle:
    return _GLOBAL_MODEL_BUNDLE
