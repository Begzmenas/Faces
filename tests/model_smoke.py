"""Explicit, offline model + synthetic-video integration test (not a benchmark).

python tests/model_smoke.py --image PATH_TO_LOCAL_FACE_IMAGE --output .audit/model-smoke
Run setup_models.py first. This test never downloads models or sends images out.
"""

import argparse
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import cv2
import numpy as np

import analysis as face_analysis
from analysis import get_identity_merger
from reporting import ReportGenerator
from results_viewer import load_report_data
from security import decrypt_report_payload, is_encrypted_report
from vision_models import configure_model_output, get_model_bundle


def run(image_path, output):
    image = cv2.imread(str(image_path))
    assert image is not None and image.size, "A readable local face image is required"
    # VideoWriter truncates existing files. Never reuse a previous run's directory.
    output.mkdir(parents=True, exist_ok=False)
    image = cv2.resize(image, (512, 512))
    bundle = get_model_bundle()
    detector, geometry = bundle.get_detector(), bundle.get_geometry()
    boxes = detector.detect(image)
    assert boxes, "The fixture must contain a detectable face"
    x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
    crop = image[y : y + h, x : x + w]
    geometry_data, aligned = geometry.analyze_with_alignment(crop)
    assert geometry_data["landmark_quality"]["score"] > 0
    assert aligned is not None and aligned.size
    print("DETECTOR_OK: faces=" + str(len(boxes)), flush=True)
    print(
        "GEOMETRY_OK:",
        geometry_data["landmark_quality"],
        "eye_color=",
        geometry_data["eye_color"],
        flush=True,
    )
    attributes = bundle.get_attributes()
    demographic = attributes.analyze_demographics(aligned, crop)
    emotion = attributes.analyze_emotion(aligned)
    assert isinstance(demographic.get("age"), (int, float))
    assert demographic.get("gender") and emotion.get("emotion")
    print("DEEPFACE_OK: age/gender/emotion inference", flush=True)
    glasses = bundle.get_glasses()
    predictions = glasses.analyze_batch([crop, None, crop], batch_size=2)
    assert len(predictions) == 3 and predictions[1]["label"] == "Uncertain"
    assert predictions[0]["label"] in {"Glasses", "Sunglasses", "No glasses", "Uncertain"}
    print("GLASSES_OK:", predictions, flush=True)
    merger = get_identity_merger(5, 10)
    candidate = dict(face_crop=crop, attribute_crop=aligned, quality=0.9, frame=1)
    embedding = merger._represent(candidate)
    assert embedding is not None and embedding.shape == (512,)
    assert merger._represent(candidate) is embedding
    print("FACENET_OK: 512-dimensional embedding; per-candidate cache reused", flush=True)

    generator = ReportGenerator(output / "reports")
    blank = np.zeros_like(image)
    left, right = np.concatenate([image, blank], axis=1), np.concatenate([blank, image], axis=1)
    for label, frames, single, expected in (
        ("single", [image] * 32, True, 1),
        # Deliberately identical images: coexistence must still prohibit merging.
        ("coexisting", [np.concatenate([image, image], axis=1)] * 32, False, 2),
        ("fragmented", [left] * 32 + [np.zeros_like(left)] * 81 + [right] * 32, False, 1),
        ("blank", [blank] * 32, False, 0),
    ):
        path = output / (label + ".avi")
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (frames[0].shape[1], frames[0].shape[0])
        )
        assert writer.isOpened(), "MJPG writer not available"
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        progress, messages = [], []
        started = time.monotonic()
        with patch.object(face_analysis, "ReportGenerator", return_value=generator):
            count, report = face_analysis.analyze_video(
                path,
                single_person_mode=single,
                progress_callback=progress.append,
                status_callback=messages.append,
            )
        assert count == expected, (label, count, expected)
        assert progress == sorted(set(progress)) and progress[-1] == 100
        assert not any("failed" in message.lower() for message in messages), messages
        assert is_encrypted_report(report)
        data, text = decrypt_report_payload(report)
        assert len(data["people"]) == expected and "FACE ATTRIBUTE RESULTS" in text
        for person in data["people"]:
            quality = person["quality_statistics"]
            temporal = person["temporal_analysis"]
            assert quality["evaluated"] == quality["accepted"] + quality["rejected"] > 0
            assert 0 <= quality["average_quality"] <= 1
            assert temporal["appearance_count"] >= 1
            assert temporal["visible_duration_seconds"] > 0
            assert 0 < temporal["video_coverage"] <= 1
            for key in ("gender", "glasses", "emotion", "hair_color"):
                assert person[key] and 0 <= person[key + "_confidence"] <= 1
        if label == "fragmented":
            assert len(data["people"][0]["source_track_ids"]) >= 2, (
                "Fixture did not exercise fragmented track merging"
            )
        assert load_report_data(report)[1] == data
        print(
            f"PIPELINE_OK: {label} persons={count} elapsed={time.monotonic() - started:.2f}s encrypted_txt=True",
            flush=True,
        )
    before = set(generator.report_directory.iterdir())
    cancelled = [False]
    with patch.object(face_analysis, "ReportGenerator", return_value=generator):
        try:
            face_analysis.analyze_video(
                output / "single.avi",
                progress_callback=lambda value: cancelled.__setitem__(0, value >= 2),
                cancel_callback=lambda: cancelled[0],
            )
        except face_analysis.AnalysisCancelled:
            pass
        else:
            raise AssertionError("Cancellation did not interrupt analysis")
    assert before == set(generator.report_directory.iterdir())
    assert bundle.get_detector() is detector and bundle.get_geometry() is geometry
    assert bundle.get_attributes() is attributes and bundle.get_glasses() is glasses
    print("CANCELLATION_OK: no report; MODEL_REUSE_OK", flush=True)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Smoke checks require assertions. Run without -O.")
    configure_model_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New directory for retaining test artifacts")
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() if args.output is None else nullcontext() as temporary,
        patch(
            "socket.socket.connect",
            side_effect=AssertionError("Unexpected network access during local analysis"),
        ),
    ):
        run(args.image, args.output or Path(temporary) / "smoke")
    print("MODEL_SMOKE_OK", flush=True)
