from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import logging
import threading
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import ceil, hypot, isfinite
from numbers import Real
from pathlib import Path
from statistics import median
from typing import Callable, Iterable, Optional, Sequence

import cv2
import numpy as np

from reporting import ReportGenerator
from vision_models import get_model_bundle

BASE_DIRECTORY = Path(__file__).resolve().parent
MINIMUM_FACE_SIZE = 58
MINIMUM_TRACK_HITS_TO_REPORT = 5

ProgressCallback = Optional[Callable[[int], None]]
StatusCallback = Optional[Callable[[str], None]]
CancelCallback = Optional[Callable[[], bool]]


@dataclass(frozen=True)
class AnalysisSettings:
    """Single quality-focused configuration used for every analysis."""

    detection_interval_seconds: float = 0.08
    candidate_gap_seconds: float = 0.35
    track_memory_seconds: float = 7.0
    max_candidates_per_track: int = 40
    max_candidates_per_identity: int = 72
    demographics_samples: int = 18
    emotion_samples: int = 18
    extended_samples: int = 16
    glasses_samples: int = 20
    geometry_samples: int = 24
    identity_initial_embeddings: int = 5
    identity_maximum_embeddings: int = 10
    glasses_batch_size: int = 8
    stability_minimum_samples: int = 6
    demographics_stability_samples: int = 8


QUALITY_SETTINGS = AnalysisSettings()


class AnalysisCancelled(Exception):
    pass


def send_status(callback, message):
    logging.getLogger(__name__).info("%s", message)
    if callback is not None:
        callback(message)


def send_progress(callback, value):
    if callback is not None:
        callback(max(0, min(100, int(value))))


def check_cancel(callback):
    if callback is not None and callback():
        raise AnalysisCancelled("Analysis cancelled by user.")


def clip_box(left, top, right, bottom, frame_width, frame_height):
    left = max(0, min(int(left), frame_width - 1))
    top = max(0, min(int(top), frame_height - 1))
    right = max(left + 1, min(int(right), frame_width))
    bottom = max(top + 1, min(int(bottom), frame_height))
    return left, top, right, bottom


def expand_box(
    left,
    top,
    right,
    bottom,
    frame_width,
    frame_height,
    *,
    side_fraction,
    top_fraction,
    bottom_fraction,
):
    width = right - left
    height = bottom - top
    return clip_box(
        left - int(width * side_fraction),
        top - int(height * top_fraction),
        right + int(width * side_fraction),
        bottom + int(height * bottom_fraction),
        frame_width,
        frame_height,
    )


def unknown_deepface_result():
    return {
        "age": None,
        "dominant_gender": "Unknown",
        "gender": {},
        "dominant_emotion": "Unknown",
        "emotion": {},
    }


def unknown_extended_result():
    return {
        key: {"label": "Unknown", "score": 0.0}
        for key in ("hair_color", "hair_length", "facial_hair", "face_shape")
    }


def unknown_glasses_result():
    return {"label": "Uncertain", "score": 0.0, "raw_label": "not_analyzed"}


def _image_score(image):
    if image is None or image.size == 0:
        return 0.0, 0.0, 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharpness = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 180.0)
    brightness = max(0.0, 1.0 - abs(float(gray.mean()) - 128.0) / 105.0)
    size = min(1.0, min(image.shape[:2]) / 220.0)
    return sharpness, brightness, size


def assess_facial_visibility(geometry_data) -> dict:
    """Describe available facial landmark and feature evidence."""

    geometry = geometry_data or {}

    landmark = geometry.get("landmark_quality") or {}
    eye_colour = geometry.get("eye_color") or {}

    landmark_label = landmark.get("label", "Unknown")
    eye_colour_label = eye_colour.get("label", "Unknown")

    if landmark_label in {"Landmarks not found", "Empty image"}:
        landmark_status = "Unavailable"

    elif landmark_label in {None, "", "Unknown"}:
        landmark_status = "Unknown"

    else:
        landmark_status = "Available"

    if eye_colour_label == "Not visible":
        eye_colour_status = "Not determinable"

    elif eye_colour_label in {None, "", "Unknown", "Uncertain"}:
        eye_colour_status = "Unknown"

    else:
        eye_colour_status = "Available"

    return {
        "landmarks": landmark_status,
        "landmark_quality": landmark_label,
        "eye_colour": eye_colour_status,
    }


def _candidate_scores(face_crop, head_crop, geometry_data):
    """Calculate general and attribute-specific candidate quality."""

    # Calculate detailed face quality once.
    assessment = assess_candidate_quality(face_crop, geometry_data)

    orientation = (geometry_data or {}).get(
        "head_orientation", {"label": "Unknown", "yaw": None, "pitch": None, "roll": None}
    )

    assessment["head_orientation"] = orientation
    assessment["facial_visibility"] = assess_facial_visibility(geometry_data)

    if orientation["label"] == "Large rotation":
        assessment["issues"].append("Excessive head rotation")

    # Reuse existing normalized face measurements.
    general = assessment["overall_score"]
    face_sharp = assessment["sharpness"]
    face_brightness = assessment["brightness"]
    face_size = assessment["resolution"]
    landmark = assessment["landmark_quality"]

    # The head crop covers a different image region,
    # so it still requires separate measurements.
    head_sharp, head_brightness, _ = _image_score(head_crop)

    return {
        "quality": general,
        "face_quality": (0.35 * general + 0.30 * face_sharp + 0.20 * face_size + 0.15 * landmark),
        "eye_quality": (0.45 * landmark + 0.30 * face_size + 0.25 * face_sharp),
        "hair_quality": (
            0.35 * general + 0.30 * head_sharp + 0.20 * head_brightness + 0.15 * face_size
        ),
        "emotion_quality": (0.55 * general + 0.25 * face_sharp + 0.20 * face_brightness),
        "geometry_quality": (0.65 * landmark + 0.20 * face_sharp + 0.15 * face_size),
        "quality_assessment": assessment,
    }


QUALITY_COMPONENTS = ("sharpness", "brightness", "contrast", "resolution", "landmark_quality")


def new_quality_statistics() -> dict:
    """Create an independent quality statistics accumulator."""

    return {
        "evaluated": 0,
        "accepted": 0,
        "rejected": 0,
        "score_sum": 0.0,
        "component_sums": Counter(),
        "categories": Counter(),
        "issues": Counter(),
        "orientations": Counter(),
        "landmark_availability": Counter(),
        "eye_colour_availability": Counter(),
    }


def record_quality_observation(statistics: dict, assessment: dict, accepted: bool) -> None:
    """Record a quality assessment before candidate filtering."""

    statistics["evaluated"] += 1

    if accepted:
        statistics["accepted"] += 1
    else:
        statistics["rejected"] += 1

    statistics["score_sum"] += confidence_value(assessment.get("overall_score", 0.0))

    for key in QUALITY_COMPONENTS:
        statistics["component_sums"][key] += confidence_value(assessment.get(key, 0.0))

    statistics["categories"][assessment.get("category", "Unknown")] += 1

    statistics["issues"].update(set(assessment.get("issues", [])))

    orientation = assessment.get("head_orientation") or {}

    statistics["orientations"][orientation.get("label", "Unknown")] += 1

    visibility = assessment.get("facial_visibility") or {}

    statistics["landmark_availability"][visibility.get("landmarks", "Unknown")] += 1

    statistics["eye_colour_availability"][visibility.get("eye_colour", "Unknown")] += 1


def summarize_quality_statistics(statistics_list) -> dict:
    """Combine quality statistics from one or more tracks."""

    combined = new_quality_statistics()

    for statistics in statistics_list:
        for key in ("evaluated", "accepted", "rejected", "score_sum"):
            combined[key] += statistics[key]

        for key in (
            "component_sums",
            "categories",
            "issues",
            "orientations",
            "landmark_availability",
            "eye_colour_availability",
        ):
            combined[key].update(statistics[key])

    total = combined["evaluated"]

    mean_quality = combined["score_sum"] / total if total else None

    return {
        "evaluated": total,
        "accepted": combined["accepted"],
        "rejected": combined["rejected"],
        "acceptance_rate": (combined["accepted"] / total if total else None),
        "average_quality": mean_quality,
        "category": (classify_quality(mean_quality) if mean_quality is not None else "Unknown"),
        "component_averages": {
            key: (combined["component_sums"][key] / total if total else None)
            for key in QUALITY_COMPONENTS
        },
        "category_distribution": dict(combined["categories"]),
        "quality_issues": dict(combined["issues"]),
        "head_orientation_distribution": dict(combined["orientations"]),
        "landmark_availability": dict(combined["landmark_availability"]),
        "eye_colour_availability": dict(combined["eye_colour_availability"]),
    }


def record_face_presence(intervals: list, frame_number: int, detection_step: int) -> None:
    """Record a detected face using compact frame intervals."""

    if frame_number < 1:
        return

    if detection_step < 1:
        raise ValueError("Detection step must be positive")

    if not intervals:
        intervals.append((frame_number, frame_number))
        return

    start, end = intervals[-1]

    # Ignore duplicate or earlier observations.
    if frame_number <= end:
        return

    # Consecutive detection observations form
    # a single appearance interval.
    if frame_number - end <= detection_step:
        intervals[-1] = (start, frame_number)

    else:
        intervals.append((frame_number, frame_number))


def summarize_temporal_presence(
    intervals_by_track, fps: float, detection_step: int, processed_frames: int
) -> dict:
    """Combine tracked appearance intervals into a timeline."""

    if not isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video FPS")

    if detection_step < 1:
        raise ValueError("Invalid detection step")

    processed_frames = max(0, processed_frames)
    video_duration = processed_frames / fps

    intervals = sorted(
        (max(1, start), min(end, processed_frames))
        for track_intervals in intervals_by_track
        for start, end in track_intervals
        if start <= end and end >= 1 and start <= processed_frames
    )

    merged = []

    for start, end in intervals:
        if not merged:
            merged.append((start, end))
            continue

        previous_start, previous_end = merged[-1]

        if start <= previous_end + detection_step:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))

    appearances = []
    total_visible_frames = 0

    for start, end in merged:
        # Estimate visibility until the next
        # scheduled detection, clipped to video end.
        end_frame = min(end + detection_step - 1, processed_frames)

        visible_frames = end_frame - start + 1
        total_visible_frames += visible_frames

        appearances.append(
            {
                "first_detected_frame": start,
                "last_detected_frame": end,
                "start_seconds": (start - 1) / fps,
                "end_seconds": end_frame / fps,
                "last_seen_seconds": (end - 1) / fps,
                "duration_seconds": visible_frames / fps,
            }
        )

    visible_duration = total_visible_frames / fps

    return {
        "first_seen_seconds": ((merged[0][0] - 1) / fps if merged else None),
        "last_seen_seconds": ((merged[-1][1] - 1) / fps if merged else None),
        "visible_duration_seconds": visible_duration,
        "video_duration_seconds": video_duration,
        "appearance_count": len(appearances),
        "video_coverage": (total_visible_frames / processed_frames if processed_frames else None),
        "detection_interval_seconds": (detection_step / fps),
        "appearances": appearances,
    }


def _select_candidates(candidates, score_key, maximum, minimum_gap):
    if maximum <= 0:
        return []
    ordered = sorted(
        (item for item in candidates if confidence_value(item.get("quality")) >= 0.20),
        key=lambda item: item.get(score_key, item["quality"]),
        reverse=True,
    )
    selected = []
    for candidate in ordered:
        if all(abs(candidate["frame"] - chosen["frame"]) >= minimum_gap for chosen in selected):
            selected.append(candidate)
        if len(selected) >= maximum:
            return selected
    for candidate in ordered:
        if all(candidate is not item for item in selected):
            selected.append(candidate)
        if len(selected) >= maximum:
            break
    return selected


def _update_demographics(sample, data):
    age = data.get("age")
    sample["age"] = (
        int(age) if isinstance(age, Real) and isfinite(age) and 0 <= age <= 120 else None
    )
    sample["gender"] = data.get("dominant_gender", "Unknown")
    sample["gender_confidence"] = probability_from_deepface(data, "gender", "dominant_gender")


def _update_emotion(sample, data):
    sample["emotion"] = data.get("dominant_emotion", "Unknown")
    sample["emotion_confidence"] = probability_from_deepface(data, "emotion", "dominant_emotion")


def _update_extended(sample, data):
    for key in ("hair_color", "hair_length", "facial_hair", "face_shape"):
        value = data.get(key, {"label": "Unknown", "score": 0.0})
        sample[key] = value["label"]
        sample[f"{key}_confidence"] = value["score"]


def _update_glasses(sample, data):
    sample["glasses"] = data.get("label", "Uncertain")
    sample["glasses_confidence"] = float(data.get("score", 0.0))


def _stable_label(samples, key, minimum_count, confidence_floor=0.45, share=0.75):
    values = [
        (sample.get(key), float(sample.get(f"{key}_confidence", 0.0)))
        for sample in samples
        if sample.get(key) not in {None, "", "Unknown", "Uncertain", "Not visible"}
        and float(sample.get(f"{key}_confidence", 0.0)) >= confidence_floor
    ]
    if len(values) < minimum_count:
        return False
    counts = Counter(label for label, _ in values)
    winner, count = counts.most_common(1)[0]
    winner_confidences = [confidence for label, confidence in values if label == winner]
    return (
        count / len(values) >= share
        and sum(winner_confidences) / len(winner_confidences) >= confidence_floor
    )


def _demographics_stable(samples, minimum_count):
    if not _stable_label(samples, "gender", minimum_count, 0.65, 0.80):
        return False
    ages = [sample["age"] for sample in samples if isinstance(sample.get("age"), (int, float))]
    if len(ages) < minimum_count:
        return False
    center = median(ages)
    deviations = [abs(age - center) for age in ages]
    return median(deviations) <= 4.0


def _extended_stable(samples, minimum_count):
    return all(
        _stable_label(samples, key, minimum_count, 0.45, 0.72)
        for key in ("hair_color", "hair_length", "facial_hair", "face_shape")
    )


def _glasses_stable(samples, minimum_count):
    values = [
        (sample.get("glasses"), float(sample.get("glasses_confidence", 0.0)))
        for sample in samples
        if sample.get("glasses") in {"Glasses", "Sunglasses", "No glasses"}
        and float(sample.get("glasses_confidence", 0.0)) >= 0.60
    ]
    if len(values) < minimum_count:
        return False
    counts = Counter(label for label, _ in values)
    _, count = counts.most_common(1)[0]
    return count / len(values) >= 0.78


def _sample_for_frame(records: dict, candidate: dict) -> dict:
    """Initialize a frame once across a track's attribute-specific sample selections."""
    frame = candidate["frame"]
    if frame not in records:
        records[frame] = make_sample(
            candidate,
            unknown_deepface_result(),
            unknown_extended_result(),
            unknown_glasses_result(),
        )
    return records[frame]


def _estimate_tracks(
    candidates_by_track,
    models,
    settings,
    candidate_gap,
    progress_callback,
    status_callback,
    cancel_callback,
):
    """Estimate attributes after capture and merging, preserving model and sample order."""
    send_status(status_callback, "Reusing age, gender and emotion models...")
    classifier = models.get_attributes() if candidates_by_track else None
    check_cancel(cancel_callback)
    send_status(status_callback, "Reusing extended attribute estimator...")
    extended_classifier = models.get_extended() if candidates_by_track else None
    check_cancel(cancel_callback)
    send_status(status_callback, "Reusing trained glasses model...")
    glasses_classifier = models.get_glasses() if candidates_by_track else None
    check_cancel(cancel_callback)

    units_per_track = (
        settings.demographics_samples
        + settings.emotion_samples
        + settings.extended_samples
        + settings.glasses_samples
    )
    planned_units = len(candidates_by_track) * units_per_track or 1
    completed_units = 0

    def advance(units=1):
        nonlocal completed_units
        completed_units += units
        send_progress(progress_callback, 60.0 + completed_units / planned_units * 39.0)

    samples_by_person = {}

    for person_id, candidates in candidates_by_track.items():
        records = {}

        for candidate in _select_candidates(
            candidates, "geometry_quality", settings.geometry_samples, candidate_gap
        ):
            _sample_for_frame(records, candidate)

        send_status(status_callback, f"Person {person_id}: demographics...")
        demographic_records = []
        for candidate in _select_candidates(
            candidates, "face_quality", settings.demographics_samples, candidate_gap
        ):
            check_cancel(cancel_callback)
            sample = _sample_for_frame(records, candidate)
            try:
                demographic_data = classifier.analyze_demographics(
                    candidate["attribute_crop"], fallback_face=candidate["face_crop"]
                )
                _update_demographics(sample, demographic_data)
            except Exception as error:
                send_status(
                    status_callback, f"Demographics sample failed for person {person_id}: {error}"
                )
            demographic_records.append(sample)
            advance()
            minimum = settings.demographics_stability_samples
            if len(demographic_records) >= minimum and _demographics_stable(
                demographic_records, minimum
            ):
                send_status(status_callback, f"Person {person_id}: demographics stabilized early.")
                break

        send_status(status_callback, f"Person {person_id}: emotion timeline...")
        for candidate in _select_candidates(
            candidates, "emotion_quality", settings.emotion_samples, candidate_gap
        ):
            check_cancel(cancel_callback)
            sample = _sample_for_frame(records, candidate)
            try:
                _update_emotion(sample, classifier.analyze_emotion(candidate["attribute_crop"]))
            except Exception as error:
                send_status(
                    status_callback, f"Emotion sample failed for person {person_id}: {error}"
                )
            advance()

        send_status(status_callback, f"Person {person_id}: hair, facial hair and face shape...")
        extended_records = []
        for candidate in _select_candidates(
            candidates, "hair_quality", settings.extended_samples, candidate_gap
        ):
            check_cancel(cancel_callback)
            sample = _sample_for_frame(records, candidate)
            try:
                result = extended_classifier.analyze(
                    candidate["head_crop"], face_box=candidate["face_box_in_head"]
                )
                _update_extended(sample, result)
            except Exception as error:
                send_status(
                    status_callback,
                    f"Extended attribute sample failed for person {person_id}: {error}",
                )
            extended_records.append(sample)
            advance()
            if len(extended_records) >= settings.stability_minimum_samples and _extended_stable(
                extended_records, settings.stability_minimum_samples
            ):
                send_status(
                    status_callback, f"Person {person_id}: extended attributes stabilized early."
                )
                break

        send_status(status_callback, f"Person {person_id}: glasses in batches...")
        glasses_candidates = _select_candidates(
            candidates, "eye_quality", settings.glasses_samples, candidate_gap
        )
        glasses_records = []
        for offset in range(0, len(glasses_candidates), settings.glasses_batch_size):
            check_cancel(cancel_callback)
            batch = glasses_candidates[offset : offset + settings.glasses_batch_size]
            try:
                batch_results = glasses_classifier.analyze_batch(
                    [candidate["face_crop"] for candidate in batch],
                    batch_size=settings.glasses_batch_size,
                )
            except Exception as error:
                send_status(
                    status_callback, f"Glasses batch failed for person {person_id}: {error}"
                )
                batch_results = [unknown_glasses_result() for _ in batch]

            for candidate, result in zip(batch, batch_results):
                sample = _sample_for_frame(records, candidate)
                _update_glasses(sample, result)
                glasses_records.append(sample)
            advance(len(batch))
            if len(glasses_records) >= settings.stability_minimum_samples and _glasses_stable(
                glasses_records, settings.stability_minimum_samples
            ):
                send_status(
                    status_callback, f"Person {person_id}: glasses verdict stabilized early."
                )
                break

        samples_by_person[person_id] = list(records.values())

    return samples_by_person


def _is_reportable_person(samples, hits, single_person_mode):
    if not samples:
        return False

    if single_person_mode:
        return True

    if hits < MINIMUM_TRACK_HITS_TO_REPORT or len(samples) < 3:
        return False

    landmark_evidence = sum(
        float(sample.get("landmark_quality_confidence", 0.0)) >= 0.35 for sample in samples
    )
    demographic_evidence = sum(
        float(sample.get("gender_confidence", 0.0)) >= 0.55 for sample in samples
    )
    best_quality = max(float(sample.get("candidate_quality", 0.0)) for sample in samples)

    return (
        landmark_evidence >= 1 or demographic_evidence >= 3 or (hits >= 9 and best_quality >= 0.50)
    )


def _analyze_video(
    video_path,
    progress_callback: ProgressCallback = None,
    status_callback: StatusCallback = None,
    single_person_mode: bool = False,
    cancel_callback: CancelCallback = None,
):
    video_path = str(video_path)
    settings = QUALITY_SETTINGS
    analysis_mode = (
        "Single-person video"
        if single_person_mode
        else "Automatic multi-person tracking with identity merging"
    )

    check_cancel(cancel_callback)
    send_progress(progress_callback, 0)
    send_status(status_callback, "Opening video with automatic quality-focused analysis...")

    capture = cv2.VideoCapture(video_path)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total_frames = int(frame_count) if isfinite(frame_count) and frame_count > 0 else 0
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not isfinite(fps) or fps <= 1.0:
            fps = 30.0
        detection_step = max(1, round(fps * settings.detection_interval_seconds))
        candidate_gap = max(1, round(fps * settings.candidate_gap_seconds))

        models = get_model_bundle()
        send_status(status_callback, "Preparing persistent YuNet detector...")
        detector = models.get_detector()
        send_status(status_callback, "Preparing persistent facial landmark model...")
        check_cancel(cancel_callback)
        geometry_classifier = models.get_geometry()
        check_cancel(cancel_callback)

        tracker = None
        if not single_person_mode:
            tracker = FaceTracker(
                max_missed_updates=max(
                    20, round(settings.track_memory_seconds * fps / detection_step)
                ),
                minimum_hits=3,
            )

        candidates_by_track: dict[int, list[dict]] = {}
        last_candidate_frame: dict[int, int] = {}
        track_hits: dict[int, int] = {}
        quality_statistics_by_track: dict[int, dict] = {}
        presence_by_track: dict[int, list] = {}
        skipped_small_faces = 0
        skipped_empty_crops = 0
        missing_landmarks = {"Landmarks not found", "Empty image"}
        coexisting_track_pairs = set()
        decoded = False
        frame_number = 0
        single_person_hits = 0

        while True:
            check_cancel(cancel_callback)
            if not capture.grab():
                break
            frame_number += 1
            send_progress(
                progress_callback,
                min(55.0, frame_number / total_frames * 55.0) if total_frames else 0,
            )
            if (frame_number - 1) % detection_step != 0:
                continue
            success, frame = capture.retrieve()
            if not success or frame is None or not frame.size:
                continue
            decoded = True
            detections = detector.detect(frame)
            frame_height, frame_width = frame.shape[:2]
            active_people = []
            visible_track_ids = []

            if single_person_mode:
                if detections:
                    x, y, width, height = max(detections, key=lambda box: box[2] * box[3])
                    single_person_hits += 1
                    track_hits[1] = single_person_hits
                    active_people.append((1, (x, y, x + width, y + height)))
                    visible_track_ids.append(1)
            else:
                tracker_detections = [
                    ([x, y, width, height], 1.0, "face") for x, y, width, height in detections
                ]
                for track in tracker.update(tracker_detections, frame):
                    track_hits[track.track_id] = max(
                        track_hits.get(track.track_id, 0), track.total_visible_updates
                    )
                    if track.time_since_update == 0:
                        visible_track_ids.append(track.track_id)
                    if track.is_confirmed() and track.time_since_update == 0:
                        active_people.append((track.track_id, track.to_ltrb()))

            for track_id in set(visible_track_ids):
                record_face_presence(
                    presence_by_track.setdefault(track_id, []), frame_number, detection_step
                )

            if not single_person_mode and len(visible_track_ids) > 1:
                active_ids = sorted({int(track_id) for track_id in visible_track_ids})

                coexisting_track_pairs.update(combinations(active_ids, 2))

            for track_id, raw_box in active_people:
                check_cancel(cancel_callback)
                previous = last_candidate_frame.get(track_id, -candidate_gap)
                if frame_number - previous < candidate_gap:
                    continue

                left, top, right, bottom = clip_box(*raw_box, frame_width, frame_height)
                if right - left < MINIMUM_FACE_SIZE or bottom - top < MINIMUM_FACE_SIZE:
                    skipped_small_faces += 1
                    continue

                face_crop = frame[top:bottom, left:right]
                head_box = expand_box(
                    left,
                    top,
                    right,
                    bottom,
                    frame_width,
                    frame_height,
                    side_fraction=0.30,
                    top_fraction=0.60,
                    bottom_fraction=0.20,
                )
                geometry_box = expand_box(
                    left,
                    top,
                    right,
                    bottom,
                    frame_width,
                    frame_height,
                    side_fraction=0.18,
                    top_fraction=0.30,
                    bottom_fraction=0.18,
                )
                hl, ht, hr, hb = head_box
                gl, gt, gr, gb = geometry_box
                head_crop = frame[ht:hb, hl:hr]
                geometry_crop = frame[gt:gb, gl:gr]
                if face_crop.size == 0 or head_crop.size == 0 or geometry_crop.size == 0:
                    skipped_empty_crops += 1
                    continue

                geometry_data, aligned_crop = geometry_classifier.analyze_with_alignment(
                    geometry_crop
                )
                if geometry_data["landmark_quality"]["label"] in missing_landmarks:
                    retry_data, retry_aligned = geometry_classifier.analyze_with_alignment(
                        face_crop
                    )
                    retry_quality = retry_data["landmark_quality"]
                    if (
                        retry_quality["score"] > geometry_data["landmark_quality"]["score"]
                        or retry_quality["label"] not in missing_landmarks
                    ):
                        geometry_data, aligned_crop = retry_data, retry_aligned

                scores = _candidate_scores(face_crop, head_crop, geometry_data)

                accepted = scores["quality"] >= 0.20

                if track_id not in quality_statistics_by_track:
                    quality_statistics_by_track[track_id] = new_quality_statistics()

                record_quality_observation(
                    quality_statistics_by_track[track_id], scores["quality_assessment"], accepted
                )

                if not accepted:
                    last_candidate_frame[track_id] = frame_number
                    continue

                candidate = {
                    "frame": frame_number,
                    "face_crop": face_crop.copy(),
                    "head_crop": head_crop.copy(),
                    "attribute_crop": (
                        aligned_crop
                        if aligned_crop is not None and aligned_crop.size
                        else geometry_crop
                    ).copy(),
                    "face_box_in_head": (left - hl, top - ht, right - left, bottom - top),
                    "geometry_data": geometry_data,
                    **scores,
                }
                add_candidate(
                    candidates_by_track.setdefault(track_id, []),
                    candidate,
                    settings.max_candidates_per_track,
                )
                last_candidate_frame[track_id] = frame_number
    finally:
        capture.release()

    check_cancel(cancel_callback)
    if not decoded:
        raise ValueError("The video contains no decodable frames.")
    source_track_ids = {track_id: [track_id] for track_id in candidates_by_track}

    if not single_person_mode and len(candidates_by_track) > 1:
        send_status(
            status_callback, "Merging fragmented identities with adaptive FaceNet embeddings..."
        )
        try:
            merger = get_identity_merger(
                settings.identity_initial_embeddings, settings.identity_maximum_embeddings
            )
            merged = merger.merge(
                candidates_by_track,
                track_hits,
                settings.max_candidates_per_identity,
                cancel_callback=cancel_callback,
                coexisting_track_pairs=coexisting_track_pairs,
            )
            candidates_by_track = merged.candidates
            track_hits = merged.track_hits
            source_track_ids = merged.source_track_ids
            send_status(
                status_callback,
                f"Identity merging produced {len(candidates_by_track)} candidate people.",
            )
        except InterruptedError as error:
            raise AnalysisCancelled(str(error)) from error
        except Exception as error:
            logging.getLogger(__name__).exception("Identity merging failed")
            send_status(
                status_callback, f"Identity merging failed; tracker IDs will be used: {error}"
            )

    check_cancel(cancel_callback)
    send_progress(progress_callback, 60)
    samples_by_person = _estimate_tracks(
        candidates_by_track,
        models,
        settings,
        candidate_gap,
        progress_callback,
        status_callback,
        cancel_callback,
    )
    check_cancel(cancel_callback)
    results = []
    for person_id, samples in samples_by_person.items():
        hits = track_hits.get(person_id, 0)
        if not _is_reportable_person(samples, hits, single_person_mode):
            continue

        original_track_ids = source_track_ids.get(person_id, [person_id])

        person_summary = summarize_person(person_id, samples, hits, original_track_ids)

        track_ids = set(original_track_ids)
        person_summary["quality_statistics"] = summarize_quality_statistics(
            quality_statistics_by_track[track_id]
            for track_id in track_ids
            if track_id in quality_statistics_by_track
        )

        person_summary["temporal_analysis"] = summarize_temporal_presence(
            (
                presence_by_track[track_id]
                for track_id in track_ids
                if track_id in presence_by_track
            ),
            fps=fps,
            detection_step=detection_step,
            processed_frames=frame_number,
        )

        results.append(person_summary)

    results.sort(key=lambda result: result["frame"])
    for report_id, result in enumerate(results, start=1):
        result["id"] = report_id
    check_cancel(cancel_callback)
    send_status(status_callback, "Generating readable table-based report...")

    analysis_quality = summarize_quality_statistics(quality_statistics_by_track.values())

    reported_track_ids = {
        track_id for person in results for track_id in person.get("source_track_ids", [])
    }

    unreported_quality = summarize_quality_statistics(
        statistics
        for track_id, statistics in quality_statistics_by_track.items()
        if track_id not in reported_track_ids
    )

    analysis_quality.update(
        {
            "skipped_small_faces": skipped_small_faces,
            "skipped_empty_crops": skipped_empty_crops,
            "unreported_evaluated": unreported_quality["evaluated"],
            "unreported_tracks": sum(
                track_id not in reported_track_ids for track_id in quality_statistics_by_track
            ),
        }
    )

    report_path = ReportGenerator().save(
        results,
        video_path,
        analysis_mode=analysis_mode,
        video_metadata={
            "fps": fps,
            "total_frames": total_frames,
            "quality_statistics": analysis_quality,
        },
    )

    send_progress(progress_callback, 100)
    send_status(status_callback, "Video analysis finished.")
    return len(results), report_path


_ANALYSIS_LOCK = threading.Lock()


def analyze_video(
    video_path,
    progress_callback=None,
    status_callback=None,
    single_person_mode=False,
    cancel_callback=None,
):
    check_cancel(cancel_callback)
    path = Path(video_path).expanduser()
    if not path.is_file():
        raise ValueError(f"Select an existing local video file: {video_path}")
    if not _ANALYSIS_LOCK.acquire(blocking=False):
        raise RuntimeError("Another video analysis is already running.")
    last_progress = -1

    def update_progress(value):
        nonlocal last_progress
        value = max(0, min(100, int(value)))
        if value > last_progress:
            last_progress = value
            if progress_callback is not None:
                progress_callback(value)

    try:
        return _analyze_video(
            str(path.resolve()),
            update_progress,
            status_callback,
            single_person_mode,
            cancel_callback,
        )
    finally:
        _ANALYSIS_LOCK.release()


CANDIDATE_FRAME_GAP = 24
TOP_EVIDENCE_FRACTION = 0.35


@dataclass(frozen=True)
class AttributeRule:
    minimum_confidence: float
    fallback_floor: float
    minimum_support: int = 2
    winner_share: float = 0.62
    minimum_margin: float = 0.12
    top_fraction: float = TOP_EVIDENCE_FRACTION


ATTRIBUTE_RULES = {
    "hair_color": AttributeRule(0.58, 0.50),
    "hair_length": AttributeRule(0.50, 0.45),
    "facial_hair": AttributeRule(0.52, 0.48),
    "face_shape": AttributeRule(0.50, 0.45),
    "eye_shape": AttributeRule(0.50, 0.45),
    "eye_tilt": AttributeRule(0.50, 0.45),
    "eye_color": AttributeRule(0.55, 0.48),
    "nose_shape": AttributeRule(0.50, 0.45),
    "nose_width": AttributeRule(0.50, 0.45),
    "nose_length": AttributeRule(0.50, 0.45),
}

GENDER_RULE = AttributeRule(
    minimum_confidence=0.68,
    fallback_floor=0.55,
    minimum_support=3,
    winner_share=0.60,
    minimum_margin=0.08,
    top_fraction=0.65,
)

INVALID_LABELS = {
    None,
    "",
    "Unknown",
    "Uncertain",
    "Not visible",
    "Landmarks not found",
    "Empty image",
}


def classify_quality(score: float) -> str:
    """Convert a normalized quality score into a readable category."""

    score = confidence_value(score)

    if score >= 0.85:
        return "Excellent"

    if score >= 0.70:
        return "Good"

    if score >= 0.50:
        return "Acceptable"

    if score >= 0.20:
        return "Poor"

    return "Unusable"


def assess_candidate_quality(face_crop, geometry_data) -> dict:
    """Calculate overall quality and detailed face quality diagnostics."""

    if face_crop is None or face_crop.size == 0:
        return {
            "overall_score": 0.0,
            "category": "Unusable",
            "sharpness": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
            "resolution": 0.0,
            "landmark_quality": 0.0,
            "raw_measurements": {},
            "issues": ["Empty face crop"],
        }

    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

    height, width = face_crop.shape[:2]

    # Raw measurements
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    smallest_side = min(height, width)

    # Normalized measurements
    sharpness_score = min(1.0, sharpness / 180.0)

    brightness_score = max(0.0, 1.0 - abs(brightness - 128.0) / 105.0)

    contrast_score = min(1.0, contrast / 55.0)
    resolution_score = min(1.0, smallest_side / 220.0)

    landmark_score = confidence_value(
        (geometry_data or {}).get("landmark_quality", {}).get("score", 0.0)
    )

    # Preserve the existing quality scoring formula
    overall_score = (
        landmark_score * 0.40
        + sharpness_score * 0.25
        + brightness_score * 0.15
        + contrast_score * 0.10
        + resolution_score * 0.10
    )

    overall_score = confidence_value(overall_score)

    issues = []

    if sharpness_score < 0.40:
        issues.append("Insufficient sharpness")

    if brightness_score < 0.40:
        if brightness < 128.0:
            issues.append("Insufficient illumination")
        else:
            issues.append("Excessive illumination")

    if contrast_score < 0.40:
        issues.append("Low contrast")

    if resolution_score < 0.50:
        issues.append("Insufficient face resolution")

    if landmark_score < 0.50:
        issues.append("Low landmark image quality")

    return {
        "overall_score": overall_score,
        "category": classify_quality(overall_score),
        "sharpness": sharpness_score,
        "brightness": brightness_score,
        "contrast": contrast_score,
        "resolution": resolution_score,
        "landmark_quality": landmark_score,
        "raw_measurements": {
            "laplacian_variance": sharpness,
            "mean_brightness": brightness,
            "standard_deviation": contrast,
            "face_width": width,
            "face_height": height,
        },
        "issues": issues,
    }


def calculate_candidate_quality(face_crop, geometry_data) -> float:
    """Maintain compatibility with existing analysis functionality."""

    return assess_candidate_quality(face_crop, geometry_data)["overall_score"]


def add_candidate(candidate_list, candidate, maximum) -> None:
    candidate_list.append(candidate)
    candidate_list.sort(key=lambda item: item["quality"], reverse=True)
    del candidate_list[maximum:]


def select_diverse_candidates(candidates, maximum):
    """Keep high-quality frames while preventing one short scene dominating."""
    if maximum <= 0:
        return []
    ordered = sorted(candidates, key=lambda item: item["quality"], reverse=True)
    selected = []

    for candidate in ordered:
        if all(
            abs(candidate["frame"] - chosen["frame"]) >= CANDIDATE_FRAME_GAP for chosen in selected
        ):
            selected.append(candidate)
        if len(selected) >= maximum:
            return selected

    for candidate in ordered:
        if all(candidate is not item for item in selected):
            selected.append(candidate)
        if len(selected) >= maximum:
            break

    return selected


def probability_from_deepface(data, distribution_key, dominant_key) -> float:
    distribution = data.get(distribution_key) or {}
    if not isinstance(distribution, dict):
        return 0.0
    values = {}
    for label, value in distribution.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if isfinite(number) and number >= 0:
            values[label] = number
    total = sum(values.values())
    return confidence_value(values.get(data.get(dominant_key), 0) / total) if total > 0 else 0.0


def confidence_value(value):
    """Clamp a finite confidence/quality value; malformed evidence has no weight."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, value)) if isfinite(value) else 0.0


def robust_attribute_decision(samples, key, rule: AttributeRule, *, default="Uncertain"):
    observations = []
    for sample in samples:
        label = sample.get(key)
        confidence = confidence_value(sample.get(f"{key}_confidence", 0))
        quality = confidence_value(sample.get("candidate_quality", 0))
        if not isinstance(label, str) or label in INVALID_LABELS or quality < 0.20:
            continue
        if confidence >= min(rule.fallback_floor, rule.minimum_confidence):
            observations.append((label, confidence, confidence**2 * quality))
    distribution = dict(Counter(label for label, _, _ in observations))
    result = dict(
        label=default,
        confidence=0.0,
        evidence_used=0,
        evidence_total=len(observations),
        winner_share=0.0,
        distribution=distribution,
        strict=False,
    )
    if not observations:
        return result
    # Retain the strongest fraction within EACH label. A quality-order tie must
    # not erase an entire competing label and turn a 50/50 split into certainty.
    grouped = {}
    for observation in observations:
        grouped.setdefault(observation[0], []).append(observation)
    retained = {
        label: sorted(items, key=lambda x: x[2], reverse=True)[
            : max(rule.minimum_support, ceil(len(items) * rule.top_fraction))
        ]
        for label, items in grouped.items()
    }
    weights = {label: sum(x[2] for x in items) for label, items in retained.items()}
    ranked = sorted(weights, key=weights.get, reverse=True)
    winner = ranked[0]
    total = sum(weights.values())
    if total <= 0:
        return result
    share = weights[winner] / total
    runner = weights[ranked[1]] / total if len(ranked) > 1 else 0.0
    used = retained[winner]
    result["winner_share"] = share
    if (
        len(used) < rule.minimum_support
        or share < rule.winner_share
        or share - runner < rule.minimum_margin
    ):
        return result
    strict = sum(x[1] >= rule.minimum_confidence for x in used) >= rule.minimum_support
    confidence = sum(x[1] * x[2] for x in used) / weights[winner]
    if not strict:
        confidence = min(confidence * 0.85, rule.minimum_confidence * 0.95)
    result.update(label=winner, confidence=confidence, evidence_used=len(used), strict=strict)
    return result


def aggregate_glasses(samples):
    distribution = Counter()
    grouped = {label: [] for label in ("Glasses", "Sunglasses", "No glasses")}
    for sample in samples:
        label = sample.get("glasses", "Uncertain")
        if isinstance(label, str):
            distribution[label] += 1
        confidence = confidence_value(sample.get("glasses_confidence", 0))
        quality = confidence_value(sample.get("candidate_quality", 0))
        floor = 0.68 if label == "No glasses" else 0.55
        if isinstance(label, str) and label in grouped and confidence >= floor and quality >= 0.2:
            grouped[label].append((confidence, confidence**2 * quality))
    for label, items in grouped.items():
        grouped[label] = sorted(items, key=lambda x: x[1], reverse=True)[
            : max(3, ceil(len(items) * 0.5))
        ]
    weights = {label: sum(weight for _, weight in items) for label, items in grouped.items()}
    positive = 1.5 * (weights["Glasses"] + weights["Sunglasses"])
    negative = weights["No glasses"]
    share = positive / (positive + negative) if positive + negative else 0.0
    result = dict(
        label="Uncertain",
        confidence=0.0,
        evidence_used=0,
        evidence_total=sum(distribution.values()),
        positive_share=share,
        distribution=dict(distribution),
    )
    label = max(("Glasses", "Sunglasses"), key=weights.get)
    positive_total = weights["Glasses"] + weights["Sunglasses"]
    if len(grouped[label]) >= 2 and share >= 0.55 and weights[label] >= 0.60 * positive_total:
        pass
    elif len(grouped["No glasses"]) >= 3 and share <= 0.35:
        label = "No glasses"
    else:
        return result
    items = grouped[label]
    result.update(
        label=label,
        confidence=sum(c * w for c, w in items) / weights[label],
        evidence_used=len(items),
    )
    return result


def aggregate_emotion(samples):
    weights = {}
    confidences = {}
    distribution = Counter()

    for sample in samples:
        label = sample.get("emotion")
        confidence = confidence_value(sample.get("emotion_confidence", 0.0))
        quality = confidence_value(sample.get("candidate_quality", 0.0))

        if (
            not isinstance(label, str)
            or label in INVALID_LABELS
            or confidence < 0.40
            or quality < 0.20
        ):
            continue

        weight = (confidence**2) * (0.35 + 0.65 * quality)
        weights[label] = weights.get(label, 0.0) + weight
        confidences.setdefault(label, []).append((confidence, weight))
        distribution[label] += 1

    if not weights:
        return {
            "label": "Variable/mixed",
            "confidence": 0.0,
            "distribution": {},
            "winner_share": 0.0,
        }

    winner = max(weights, key=weights.get)
    total = sum(weights.values())
    share = weights[winner] / total if total > 0 else 0.0

    if share < 0.60 or distribution[winner] < 2:
        return {
            "label": "Variable/mixed",
            "confidence": 0.0,
            "distribution": dict(distribution),
            "winner_share": share,
        }

    confidence = sum(value * weight for value, weight in confidences[winner]) / max(
        weights[winner], 1e-12
    )

    return {
        "label": winner,
        "confidence": confidence,
        "distribution": dict(distribution),
        "winner_share": share,
    }


def make_sample(candidate, deepface_data, extended_data, glasses_data):
    geometry_data = candidate["geometry_data"]
    age_value = deepface_data.get("age")
    age = (
        int(age_value)
        if isinstance(age_value, Real) and isfinite(age_value) and 0 <= age_value <= 120
        else None
    )

    sample = {
        "frame": candidate["frame"],
        "candidate_quality": candidate["quality"],
        "age": age,
        "gender": deepface_data.get("dominant_gender", "Unknown"),
        "gender_confidence": probability_from_deepface(deepface_data, "gender", "dominant_gender"),
        "emotion": deepface_data.get("dominant_emotion", "Unknown"),
        "emotion_confidence": probability_from_deepface(
            deepface_data, "emotion", "dominant_emotion"
        ),
        "glasses": glasses_data["label"],
        "glasses_confidence": glasses_data["score"],
    }

    for key in ("hair_color", "hair_length", "facial_hair", "face_shape"):
        sample[key] = extended_data[key]["label"]
        sample[f"{key}_confidence"] = extended_data[key]["score"]

    for key in (
        "eye_shape",
        "eye_tilt",
        "eye_color",
        "nose_shape",
        "nose_width",
        "nose_length",
        "landmark_quality",
    ):
        sample[key] = geometry_data[key]["label"]
        sample[f"{key}_confidence"] = geometry_data[key]["score"]

    return sample


def summarize_person(person_id, samples, track_hits, source_track_ids):
    age_candidates = sorted(
        (
            sample
            for sample in samples
            if isinstance(sample.get("age"), Real)
            and isfinite(sample["age"])
            and 0 <= sample["age"] <= 120
            and confidence_value(sample.get("candidate_quality", 0)) >= 0.2
        ),
        key=lambda sample: sample.get("candidate_quality", 0.0),
        reverse=True,
    )
    age_keep = min(len(age_candidates), max(3, ceil(len(age_candidates) * 0.40)))
    ages = [int(sample["age"]) for sample in age_candidates[:age_keep]]

    gender_result = robust_attribute_decision(samples, "gender", GENDER_RULE)
    emotion_result = aggregate_emotion(samples)
    glasses_result = aggregate_glasses(samples)

    summary = {
        "id": person_id,
        "source_track_ids": source_track_ids,
        "age": int(round(median(ages))) if len(ages) >= 3 else "Unknown",
        "age_evidence_used": len(ages),
        "gender": gender_result["label"],
        "gender_confidence": gender_result["confidence"],
        "gender_evidence_used": gender_result["evidence_used"],
        "gender_evidence_total": gender_result["evidence_total"],
        "gender_winner_share": gender_result["winner_share"],
        "emotion": emotion_result["label"],
        "emotion_confidence": emotion_result["confidence"],
        "emotion_distribution": emotion_result["distribution"],
        "emotion_winner_share": emotion_result["winner_share"],
        "glasses": glasses_result["label"],
        "glasses_confidence": glasses_result["confidence"],
        "glasses_evidence_used": glasses_result["evidence_used"],
        "glasses_evidence_total": glasses_result["evidence_total"],
        "glasses_positive_share": glasses_result["positive_share"],
        "glasses_distribution": glasses_result["distribution"],
        "frame": min(sample["frame"] for sample in samples),
        "last_frame": max(sample["frame"] for sample in samples),
        "samples_analyzed": len(samples),
        "track_hits": track_hits,
        "best_candidate_quality": max(sample.get("candidate_quality", 0.0) for sample in samples),
    }

    for key, rule in ATTRIBUTE_RULES.items():
        default = "Not visible" if key == "eye_color" else "Uncertain"
        result = robust_attribute_decision(samples, key, rule, default=default)
        summary[key] = result["label"]
        summary[f"{key}_confidence"] = result["confidence"]
        summary[f"{key}_evidence_used"] = result["evidence_used"]
        summary[f"{key}_evidence_total"] = result["evidence_total"]
        summary[f"{key}_winner_share"] = result["winner_share"]
        summary[f"{key}_distribution"] = result["distribution"]

    quality_sample = max(samples, key=lambda sample: sample.get("landmark_quality_confidence", 0.0))
    summary["landmark_quality"] = quality_sample.get("landmark_quality", "Unknown")
    summary["landmark_quality_confidence"] = quality_sample.get("landmark_quality_confidence", 0.0)
    return summary


BoxLTRB = tuple[float, float, float, float]


@dataclass
class FaceTrack:
    track_id: int
    bbox: BoxLTRB
    minimum_hits: int
    hits: int = 1
    missed: int = 0
    time_since_update: int = 0
    total_visible_updates: int = 1
    detected_bbox: BoxLTRB | None = None

    def is_confirmed(self) -> bool:
        return self.hits >= self.minimum_hits

    def to_ltrb(self) -> BoxLTRB:
        return self.detected_bbox or self.bbox

    def update(self, new_bbox: BoxLTRB) -> None:
        old_left, old_top, old_right, old_bottom = self.bbox
        new_left, new_top, new_right, new_bottom = new_bbox

        old_weight = 0.35
        new_weight = 1.0 - old_weight

        self.bbox = (
            old_left * old_weight + new_left * new_weight,
            old_top * old_weight + new_top * new_weight,
            old_right * old_weight + new_right * new_weight,
            old_bottom * old_weight + new_bottom * new_weight,
        )
        self.detected_bbox = new_bbox
        self.hits += 1
        self.missed = 0
        self.time_since_update = 0
        self.total_visible_updates += 1

    def mark_missed(self) -> None:
        self.missed += 1
        self.time_since_update += 1


class FaceTracker:
    """Lightweight geometry tracker compatible with the analysis pipeline."""

    def __init__(
        self,
        max_missed_updates: int = 120,
        minimum_hits: int = 3,
        maximum_center_distance: float = 1.75,
        minimum_iou: float = 0.02,
    ) -> None:
        self.max_missed_updates = max_missed_updates
        self.minimum_hits = minimum_hits
        self.maximum_center_distance = maximum_center_distance
        self.minimum_iou = minimum_iou
        self._next_track_id = 1
        self._tracks: list[FaceTrack] = []

    @staticmethod
    def _xywh_to_ltrb(box: Sequence[float]) -> BoxLTRB:
        left, top, width, height = map(float, box)
        return left, top, left + width, top + height

    @staticmethod
    def _area(box: BoxLTRB) -> float:
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

    @classmethod
    def _iou(cls, first: BoxLTRB, second: BoxLTRB) -> float:
        left = max(first[0], second[0])
        top = max(first[1], second[1])
        right = min(first[2], second[2])
        bottom = min(first[3], second[3])

        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        union = cls._area(first) + cls._area(second) - intersection
        return intersection / union if union > 0 else 0.0

    @staticmethod
    def _center_distance(first: BoxLTRB, second: BoxLTRB) -> float:
        first_width = max(1.0, first[2] - first[0])
        first_height = max(1.0, first[3] - first[1])
        second_width = max(1.0, second[2] - second[0])
        second_height = max(1.0, second[3] - second[1])

        first_center = ((first[0] + first[2]) / 2.0, (first[1] + first[3]) / 2.0)
        second_center = ((second[0] + second[2]) / 2.0, (second[1] + second[3]) / 2.0)

        distance = hypot(first_center[0] - second_center[0], first_center[1] - second_center[1])
        reference = max(hypot(first_width, first_height), hypot(second_width, second_height), 1.0)
        return distance / reference

    @classmethod
    def _size_similarity(cls, first: BoxLTRB, second: BoxLTRB) -> float:
        first_area = max(cls._area(first), 1.0)
        second_area = max(cls._area(second), 1.0)
        return min(first_area, second_area) / max(first_area, second_area)

    def _match_score(self, track_box: BoxLTRB, detection_box: BoxLTRB):
        iou = self._iou(track_box, detection_box)
        center_distance = self._center_distance(track_box, detection_box)
        size_similarity = self._size_similarity(track_box, detection_box)

        valid = iou >= self.minimum_iou or (
            center_distance <= self.maximum_center_distance and size_similarity >= 0.30
        )
        if not valid:
            return None

        center_score = max(0.0, 1.0 - center_distance / self.maximum_center_distance)
        return iou * 0.55 + center_score * 0.30 + size_similarity * 0.15

    def update(self, detections, frame=None):
        del frame
        detection_boxes = [
            self._xywh_to_ltrb(detection[0])
            for detection in detections
            if len(detection[0]) == 4
            and np.isfinite(detection[0]).all()
            and detection[0][2] > 0
            and detection[0][3] > 0
        ]

        candidates = []
        for track_index, track in enumerate(self._tracks):
            for detection_index, detection_box in enumerate(detection_boxes):
                score = self._match_score(track.bbox, detection_box)
                if score is not None:
                    # Fresh tracks take precedence over stale nearby tracks.
                    score *= 0.98 ** min(track.missed, 40)
                    candidates.append((score, track_index, detection_index))

        candidates.sort(reverse=True)
        matched_tracks = set()
        matched_detections = set()

        for _, track_index, detection_index in candidates:
            if track_index in matched_tracks or detection_index in matched_detections:
                continue
            self._tracks[track_index].update(detection_boxes[detection_index])
            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

        for track_index, track in enumerate(self._tracks):
            if track_index not in matched_tracks:
                track.mark_missed()

        for detection_index, detection_box in enumerate(detection_boxes):
            if detection_index in matched_detections:
                continue
            self._tracks.append(
                FaceTrack(
                    track_id=self._next_track_id, bbox=detection_box, minimum_hits=self.minimum_hits
                )
            )
            self._next_track_id += 1

        self._tracks = [track for track in self._tracks if track.missed <= self.max_missed_updates]
        return list(self._tracks)


@dataclass
class MergeResult:
    candidates: dict[int, list[dict]]
    track_hits: dict[int, int]
    source_track_ids: dict[int, list[int]]


class IdentityMerger:
    """Adaptive FaceNet identity merger with cached embeddings."""

    def __init__(
        self,
        model_name: str = "Facenet512",
        distance_metric: str = "cosine",
        initial_embeddings: int = 3,
        maximum_embeddings: int = 7,
    ) -> None:
        from vision_models import require_deepface_weights

        require_deepface_weights(("facenet512_weights.h5",))
        from deepface import DeepFace
        from deepface.modules import verification

        self._deepface = DeepFace
        DeepFace.build_model(model_name=model_name, task="facial_recognition")
        self.model_name = model_name
        self.distance_metric = distance_metric
        self.initial_embeddings = max(1, initial_embeddings)
        self.maximum_embeddings = max(self.initial_embeddings, maximum_embeddings)
        self.threshold = float(verification.find_threshold(model_name, distance_metric))

    @staticmethod
    def _normalize(vector: Iterable[float]) -> np.ndarray:
        array = np.asarray(list(vector), dtype=np.float32)
        norm = float(np.linalg.norm(array))
        return array / max(norm, 1e-12)

    @staticmethod
    def _cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
        return float(1.0 - np.clip(np.dot(first, second), -1.0, 1.0))

    @staticmethod
    def _appeared_together(first: list[dict], second: list[dict]) -> bool:
        # Near-in-time samples can be consecutive fragments of ONE person.
        return bool(
            {int(item["frame"]) for item in first} & {int(item["frame"]) for item in second}
        )

    def _represent(self, candidate) -> np.ndarray | None:
        cached = candidate.get("_identity_embedding")
        if cached is not None:
            return cached
        image = candidate.get("attribute_crop")
        if image is None or image.size == 0:
            image = candidate.get("face_crop")
        if image is None or image.size == 0 or candidate.get("quality", 0) < 0.20:
            return None
        # These are already detected crops. Model/download/API errors should be
        # reported once by the pipeline, not retried using a second huge detector.
        result = self._deepface.represent(
            img_path=image,
            model_name=self.model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            normalization="Facenet2018",
        )
        if not result:
            return None
        vector = np.asarray(result[0]["embedding"], dtype=np.float32)
        if vector.ndim != 1 or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-12:
            return None
        embedding = self._normalize(vector)
        candidate["_identity_embedding"] = embedding
        return embedding

    def _embeddings(self, candidates, desired, cancel_callback=None):
        embeddings = []
        for candidate in sorted(candidates, key=lambda item: item["quality"], reverse=True):
            if cancel_callback is not None and cancel_callback():
                raise InterruptedError("Analysis cancelled by user.")
            embedding = self._represent(candidate)
            if embedding is not None:
                embeddings.append(embedding)
            if len(embeddings) >= desired:
                break
        return embeddings

    def _decision(self, first, second, *, final=False):
        if len(first) < 2 or len(second) < 2:
            return False if final else None
        distances = np.asarray([[self._cosine_distance(a, b) for b in second] for a in first])
        if not np.isfinite(distances).all():
            return False
        nearest_first, nearest_second = distances.min(axis=1), distances.min(axis=0)
        centroid = self._cosine_distance(
            self._normalize(np.mean(first, axis=0)), self._normalize(np.mean(second, axis=0))
        )
        threshold = self.threshold * (1.0 if final else 0.95)
        # Require agreement across both sets, never one exceptional matching pair.
        if (
            centroid <= threshold
            and np.mean(nearest_first <= threshold) >= 0.60
            and np.mean(nearest_second <= threshold) >= 0.60
        ):
            return True
        if centroid > self.threshold * 1.35 and distances.min() > self.threshold * 1.15:
            return False
        return False if final else None

    def merge(
        self,
        candidates_by_track: dict[int, list[dict]],
        track_hits: dict[int, int],
        maximum_candidates_per_identity: int,
        cancel_callback=None,
        coexisting_track_pairs=None,
    ) -> MergeResult:
        track_ids = sorted(track_id for track_id, items in candidates_by_track.items() if items)
        parent = {track_id: track_id for track_id in track_ids}
        coexisting_track_pairs = {tuple(sorted(pair)) for pair in (coexisting_track_pairs or set())}

        def find(value):
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(first, second):
            first_root = find(first)
            second_root = find(second)
            if first_root != second_root:
                parent[second_root] = first_root

        embeddings = {}
        incompatible = set(coexisting_track_pairs)
        for index, first_id in enumerate(track_ids):
            for second_id in track_ids[index + 1 :]:
                if self._appeared_together(
                    candidates_by_track[first_id], candidates_by_track[second_id]
                ):
                    incompatible.add((first_id, second_id))

        for index, first_id in enumerate(track_ids):
            for second_id in track_ids[index + 1 :]:
                if cancel_callback is not None and cancel_callback():
                    raise InterruptedError("Analysis cancelled by user.")
                pair = tuple(sorted((first_id, second_id)))

                if pair in coexisting_track_pairs:
                    continue

                if self._appeared_together(
                    candidates_by_track[first_id], candidates_by_track[second_id]
                ):
                    continue

                if find(first_id) == find(second_id):
                    continue
                first_group = [
                    track_id for track_id in track_ids if find(track_id) == find(first_id)
                ]
                second_group = [
                    track_id for track_id in track_ids if find(track_id) == find(second_id)
                ]
                if any(
                    tuple(sorted((a, b))) in incompatible for a in first_group for b in second_group
                ):
                    continue
                for track_id in (first_id, second_id):
                    if track_id not in embeddings:
                        embeddings[track_id] = self._embeddings(
                            candidates_by_track[track_id], self.initial_embeddings, cancel_callback
                        )
                decision = self._decision(embeddings[first_id], embeddings[second_id])
                if decision is None and self.maximum_embeddings > self.initial_embeddings:
                    embeddings[first_id] = self._embeddings(
                        candidates_by_track[first_id], self.maximum_embeddings, cancel_callback
                    )
                    embeddings[second_id] = self._embeddings(
                        candidates_by_track[second_id], self.maximum_embeddings, cancel_callback
                    )
                    decision = self._decision(
                        embeddings[first_id], embeddings[second_id], final=True
                    )
                if decision:
                    union(first_id, second_id)

        groups: dict[int, list[int]] = {}
        for track_id in track_ids:
            groups.setdefault(find(track_id), []).append(track_id)

        ordered_groups = sorted(
            groups.values(),
            key=lambda group: min(
                candidate["frame"]
                for track_id in group
                for candidate in candidates_by_track[track_id]
            ),
        )
        merged_candidates = {}
        merged_hits = {}
        source_ids = {}

        for new_id, group in enumerate(ordered_groups, start=1):
            combined = [
                candidate for track_id in group for candidate in candidates_by_track[track_id]
            ]
            combined.sort(key=lambda item: item["quality"], reverse=True)
            merged_candidates[new_id] = combined[:maximum_candidates_per_identity]
            merged_hits[new_id] = sum(track_hits.get(track_id, 0) for track_id in group)
            source_ids[new_id] = sorted(group)

        return MergeResult(merged_candidates, merged_hits, source_ids)


_IDENTITY_MERGER_CACHE = {}
_IDENTITY_MERGER_LOCK = threading.Lock()


def get_identity_merger(initial_embeddings=3, maximum_embeddings=7):
    key = (initial_embeddings, maximum_embeddings)
    with _IDENTITY_MERGER_LOCK:
        if key not in _IDENTITY_MERGER_CACHE:
            _IDENTITY_MERGER_CACHE[key] = IdentityMerger(
                initial_embeddings=initial_embeddings, maximum_embeddings=maximum_embeddings
            )
        return _IDENTITY_MERGER_CACHE[key]


if __name__ == "__main__":
    test_video = BASE_DIRECTORY / "videos" / "test.mp4"
    count, report = analyze_video(test_video, single_person_mode=False)
    print(f"Finished. Identified people: {count}")
    print(f"Report: {report}")
