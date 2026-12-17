from __future__ import annotations

import argparse
import hashlib
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import re
import time
from pathlib import Path

import requests

BASE_DIRECTORY = Path(__file__).resolve().parent
MODEL_DIRECTORY = BASE_DIRECTORY / "models"
ASSETS = json.loads((BASE_DIRECTORY / "models.json").read_bytes())

YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
LANDMARK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
GLASSES_FILES = {
    "config.json": (
        "https://huggingface.co/dima806/face_obstruction_image_detection/"
        "resolve/main/config.json?download=true"
    ),
    "preprocessor_config.json": (
        "https://huggingface.co/dima806/face_obstruction_image_detection/"
        "resolve/main/preprocessor_config.json?download=true"
    ),
    "model.safetensors": (
        "https://huggingface.co/dima806/face_obstruction_image_detection/"
        "resolve/main/model.safetensors?download=true"
    ),
}


def human_size(value: int) -> str:
    number = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if number < 1024.0 or unit == "GB":
            return f"{number:.1f} {unit}"
        number /= 1024.0
    return f"{value} B"


def matches(path, expected):
    if path.stat().st_size != expected[0]:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == expected[1]


def download_with_resume(url, destination, *, minimum_size, attempts=6):
    destination = Path(destination)
    expected = ASSETS.get(destination.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if (
        destination.is_file()
        and destination.stat().st_size >= minimum_size
        and (not expected or matches(destination, expected))
    ):
        print(f"Already available: {destination.name}")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    if partial.is_symlink() or destination.is_symlink():
        raise RuntimeError("Unexpected model link")

    def publish():
        if expected and not matches(partial, expected):
            partial.unlink()
            raise RuntimeError("Model SHA-256 or size mismatch")
        if destination.exists():
            destination.rename(
                destination.with_name(destination.name + f".invalid-{time.time_ns()}")
            )
        partial.replace(destination)

    for attempt in range(1, attempts + 1):
        existing = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "FaceAttributeStudio/1.0", "Accept-Encoding": "identity"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        try:
            print(f"Downloading {destination.name} (attempt {attempt}/{attempts})", flush=True)
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status_code == 416:
                    match = re.fullmatch(r"bytes \*/(\d+)", content_range)
                    if match and existing == int(match[1]) and existing >= minimum_size:
                        publish()
                        return
                    partial.unlink(missing_ok=True)
                    raise RuntimeError("Invalid resume offset; retrying from the beginning.")
                response.raise_for_status()
                if response.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if (
                        not match
                        or int(match[1]) != existing
                        or not existing <= int(match[2]) < int(match[3])
                    ):
                        partial.unlink(missing_ok=True)
                        raise RuntimeError("Server returned an inconsistent Content-Range.")
                    expected_end = int(match[2]) + 1
                    expected_total = int(match[3])
                else:
                    existing = 0  # Server ignored Range: replace, never append.
                    expected_total = int(response.headers.get("Content-Length", 0))
                with partial.open("ab" if existing else "wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            if expected and output.tell() + len(chunk) > expected[0]:
                                output.truncate(0)
                                raise RuntimeError("Model exceeds the pinned size.")
                            output.write(chunk)
                actual_size = partial.stat().st_size
                if response.status_code == 206 and actual_size > expected_end:
                    partial.unlink(missing_ok=True)
                    raise RuntimeError("Downloaded bytes exceed the declared Content-Range.")
                if expected_total and actual_size != expected_total:
                    raise RuntimeError(f"Incomplete download: {actual_size}/{expected_total} bytes")
                if actual_size < minimum_size:
                    partial.unlink(missing_ok=True)
                    raise RuntimeError("Downloaded file is unexpectedly small.")
            publish()
            print(f"Finished: {destination.name} ({human_size(actual_size)})", flush=True)
            return
        except (requests.RequestException, OSError, ValueError, RuntimeError) as error:
            print(f"Attempt failed: {error}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(attempt * 3)


def download_asset(url, destination, *, minimum_size):
    if destination.name not in ASSETS:
        raise ValueError("Missing model integrity pin")
    download_with_resume(url, destination, minimum_size=minimum_size)


def setup_yunet():
    download_asset(
        YUNET_URL, MODEL_DIRECTORY / "face_detection_yunet_2023mar.onnx", minimum_size=100_000
    )
    from vision_models import FaceDetector

    FaceDetector(str(MODEL_DIRECTORY / "face_detection_yunet_2023mar.onnx"))
    print("YuNet model validated.")


def setup_landmarks():
    download_asset(LANDMARK_URL, MODEL_DIRECTORY / "face_landmarker.task", minimum_size=1_000_000)
    from vision_models import FacialGeometryAnalyzer

    model = FacialGeometryAnalyzer(str(MODEL_DIRECTORY / "face_landmarker.task"))
    model.close()
    print("MediaPipe model validated.")


def setup_glasses():
    destination = MODEL_DIRECTORY / "face_obstruction_image_detection"
    for name, url in GLASSES_FILES.items():
        minimum_size = 1_000_000 if name.endswith(".safetensors") else 100
        download_asset(url, destination / name, minimum_size=minimum_size)
    from vision_models import NeuralGlassesClassifier

    NeuralGlassesClassifier(str(destination))
    print("Glasses model validated.")


def _prepare_deepface(model_names):
    from vision_models import configure_model_output, deepface_weight_directory

    configure_model_output()
    weights = {
        "Facenet512": "facenet512_weights.h5",
        "Age": "age_model_weights.h5",
        "Gender": "gender_model_weights.h5",
        "Emotion": "facial_expression_model_weights.h5",
    }
    for name in model_names:
        file_name = weights[name]
        download_asset(
            "https://github.com/serengil/deepface_models/releases/download/v1.0/" + file_name,
            deepface_weight_directory() / file_name,
            minimum_size=1_000_000,
        )
    from deepface import DeepFace

    for name in model_names:
        task = "facial_recognition" if name == "Facenet512" else "facial_attribute"
        DeepFace.build_model(model_name=name, task=task)
        print(f"{name} is ready.", flush=True)


def setup_identity():
    _prepare_deepface(("Facenet512",))


def setup_attributes():
    _prepare_deepface(("Age", "Gender", "Emotion"))


def main():
    parser = argparse.ArgumentParser(
        description="Download all models used by Face Attribute Studio."
    )
    parser.add_argument(
        "--only",
        choices=("all", "yunet", "landmarks", "glasses", "identity", "attributes"),
        default="all",
    )
    arguments = parser.parse_args()

    if os.name == "nt":
        # As in the GUI, register Qt's bundled MSVC runtime before MediaPipe
        # imports TensorFlow. This affects only this setup process.
        import PyQt6  # noqa: F401

    actions = {
        "yunet": setup_yunet,
        "landmarks": setup_landmarks,
        "glasses": setup_glasses,
        "identity": setup_identity,
        "attributes": setup_attributes,
    }

    if arguments.only == "all":
        for name, action in actions.items():
            print("\n" + "=" * 64)
            print(f"SETTING UP: {name.upper()}")
            print("=" * 64)
            action()
    else:
        actions[arguments.only]()

    print("\nModel setup completed.")


if __name__ == "__main__":
    main()
