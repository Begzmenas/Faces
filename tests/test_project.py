"""Local regression tests. No model downloads; all writable data is temporary.

Run: python -m unittest discover -s tests -v
FAS_TEST_ROOT optionally points to an original source snapshot for comparison.
"""

import ast
import importlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID

ROOT = Path(os.environ.get("FAS_TEST_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import cv2
import numpy as np
import pyotp
from PyQt6.QtCore import QCoreApplication, QEvent, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit, QMessageBox

import analysis as agg
import analysis as pipeline
import analysis as tracking
import database as db
import gui
import reporting
import results_viewer as viewer
import security
import security as crypto
import security as protection
import setup_models
import vision_models as vision

APP = QApplication.instance() or QApplication([])
APP.setQuitOnLastWindowClosed(False)


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.enterContext(patch.object(gui, "REPORT_DIRECTORY", self.directory / "reports"))

    def test_syntax_and_imports(self):
        for path in ROOT.glob("*.py"):
            with self.subTest(module=path.stem):
                ast.parse(path.read_text(encoding="utf-8-sig"))
                module = importlib.import_module(path.stem)
                self.assertEqual(Path(module.__file__).resolve(), path.resolve())

    def test_schema_consistency(self):
        schemas = []
        for sql in (db.SCHEMA_SQL, (ROOT / "database_schema.sql").read_text(encoding="utf-8")):
            connection = sqlite3.connect(":memory:")
            connection.executescript(sql)
            schemas.append(
                connection.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
            )
            connection.close()
        self.assertEqual(schemas[0], schemas[1])

    def test_database_lifecycle(self):
        manager = db.DatabaseManager(self.directory / "nested" / "test.db")

        self.assertFalse(manager.has_users())

        credentials = dict(
            first_name="Test",
            last_name="Student",
            username="student",
            email="student@example.test",
            password="Primary-123",
        )

        user = manager.create_user(**credentials)

        self.assertTrue(manager.has_users())
        self.assertEqual(user["is_approved"], 1)
        self.assertNotIn("password_hash", user)

        stored = manager.get_user_by_username("STUDENT", include_credentials=True)

        self.assertEqual(len(stored["password_salt"]), 16)

        self.assertEqual(len(stored["password_hash"]), 32)

        self.assertNotIn("secondary_password_hash", stored)

        self.assertNotIn("secondary_password_salt", stored)

        with self.assertRaises(db.DuplicateUserError):
            manager.create_user(**credentials)

        with self.assertRaises(db.DuplicateUserError):
            manager.create_user(**dict(credentials, username="another"))

        self.assertIsNone(manager.authenticate("student", "incorrect"))

        self.assertIsNone(manager.authenticate("missing", "Primary-123"))

        self.assertEqual(manager.authenticate("STUDENT", "Primary-123")["id"], user["id"])

        manager.record_activity(user["id"], "TEST", "test only")

        manager.record_incident(user["id"], "TEST", "test only")

        manager.record_report(
            user_id=user["id"], file_name="report.txt", video_source="local.mp4", person_count=2
        )

        with manager._connect() as connection:
            self.assertGreaterEqual(
                connection.execute("SELECT COUNT(*) FROM activity_logs").fetchone()[0], 3
            )

            self.assertEqual(connection.execute("SELECT COUNT(*) FROM incidents").fetchone()[0], 2)

            self.assertEqual(
                connection.execute("SELECT person_count FROM reports").fetchone()[0], 2
            )

        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

        self.assertNotIn(b"Primary-123", manager.database_path.read_bytes())

    def test_database_errors_are_typed(self):
        with self.assertRaises(db.DatabaseError):
            db.DatabaseManager(self.directory)

    def test_report_upsert_keeps_row_id(self):
        manager = db.DatabaseManager(self.directory / "db.sqlite")
        args = dict(user_id=None, file_name="report.txt", video_source="local.mp4", person_count=1)
        manager.record_report(**args)
        with manager._connect() as connection:
            original = connection.execute("SELECT id FROM reports").fetchone()[0]
        manager.record_report(**dict(args, person_count=2))
        with manager._connect() as connection:
            self.assertEqual(connection.execute("SELECT id FROM reports").fetchone()[0], original)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_crypto_roundtrip_and_tampering(self):
        path = self.directory / "report.txt"
        data = {"people": [], "summary": {"title": "Žmogus"}}
        text = "Local report: Žmogus\nNo plaintext temporary files."
        crypto.encrypt_report_payload(text, data, path)
        self.assertTrue(crypto.is_encrypted_report(path))
        self.assertEqual(crypto.decrypt_report_payload(path), (data, text))
        self.assertNotIn(text.encode("utf-8"), path.read_bytes())
        self.assertEqual(list(self.directory.iterdir()), [path])
        lines = path.read_text().splitlines()
        envelope = json.loads(lines[1])
        token = envelope["payload"]
        envelope["payload"] = token[:20] + ("A" if token[20] != "A" else "B") + token[21:]
        path.write_text(crypto.MAGIC + "\n" + json.dumps(envelope))
        with self.assertRaises(crypto.ReportCryptoError):
            crypto.decrypt_report_payload(path)

    def test_crypto_malformed_envelopes(self):
        bad = [
            [],
            None,
            {"version": 2, "payload": "xx", "protected_key": "eA=="},
            {"version": 1, "payload": [], "protected_key": "eA=="},
            {"version": 1, "payload": "", "protected_key": ""},
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(crypto.ReportCryptoError):
                crypto._parse_encrypted_file(crypto.MAGIC + "\n" + json.dumps(value))

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_report_generation_and_loading(self):
        generator = reporting.ReportGenerator(self.directory)
        people = [
            dict(
                id=1,
                age=30,
                gender="Man",
                gender_confidence=0.9,
                glasses="Glasses",
                glasses_confidence=0.85,
                landmark_quality="Good",
                landmark_quality_confidence=0.9,
            )
        ]
        first = Path(
            generator.save(people, "video.mp4", video_metadata={"fps": 25, "total_frames": 100})
        )
        second = Path(generator.save(people, "video.mp4"))
        self.assertNotEqual(first, second)
        self.assertEqual(first.suffix, ".txt")
        path, data, text = viewer.load_report_data(first)
        self.assertEqual(data["people"], people)
        self.assertEqual(data["summary"]["average_estimated_age"], 30)
        self.assertIn("Landmark image quality", text)
        self.assertIn("90.0%", text)
        legacy = self.directory / "legacy.txt"
        legacy.write_text(text, encoding="utf-8")
        _, older, _ = viewer.load_report_data(legacy)
        self.assertEqual(older["people"][0]["age"], 30)
        self.assertEqual(older["people"][0]["landmark_quality"], "Good")

    def test_viewer_rejects_malformed_data(self):
        path = self.directory / "bad.json"
        for data in (
            [],
            {"people": "invalid"},
            {"people": [None]},
            {"people": [{"id": 1, "age": []}]},
            {"people": [{"id": 1}, {"id": 1}]},
            {"people": [], "video": []},
        ):
            with self.subTest(data=data):
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    viewer.load_report_data(path)

    def make_viewer(self):
        path = self.directory / "valid.json"
        path.write_text(
            json.dumps(
                {
                    "people": [
                        {"id": 10, "age": 100, "gender": "Unknown"},
                        {"id": 2, "age": 20, "gender": "Man", "gender_confidence": 0.8},
                        {"id": 1, "age": "Unknown", "gender": "Woman", "gender_confidence": 0.9},
                    ]
                }
            )
        )
        window = viewer.ResultsViewer(path)
        self.addCleanup(window.close)
        return window

    def test_viewer_numeric_sort_filter_and_confidence(self):
        window = self.make_viewer()
        window.faces_table.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.assertEqual([window.faces_table.item(i, 0).text() for i in range(3)], ["1", "2", "10"])
        window._filter_all_faces("Woman")
        self.assertEqual(sum(not window.faces_table.isRowHidden(i) for i in range(3)), 1)
        window._filter_all_faces("")
        self.assertTrue(all(not window.faces_table.isRowHidden(i) for i in range(3)))
        ordered = window._ordered_people("age", None, descending=False, sort_by_confidence=True)
        self.assertEqual([x["id"] for x in ordered], [2, 10, 1])
        ordered = window._ordered_people(
            "gender", "gender_confidence", descending=True, sort_by_confidence=True
        )
        self.assertEqual([x["id"] for x in ordered], [1, 2, 10])
        window.people[0]["age"] = "adult"
        window._ordered_people("age", None, descending=False, sort_by_confidence=False)

    def test_aggregation_rejects_weak_single_and_conflicting_samples(self):
        rule = agg.AttributeRule(0.6, 0.5, minimum_support=2)
        sample = dict(hair_color="Brown", hair_color_confidence=0.95, candidate_quality=0.9)
        self.assertEqual(
            agg.robust_attribute_decision([sample], "hair_color", rule)["label"], "Uncertain"
        )
        low = dict(sample, hair_color_confidence=0.1)
        self.assertEqual(
            agg.robust_attribute_decision([low] * 5, "hair_color", rule)["label"], "Uncertain"
        )
        conflict = [sample] * 4 + [dict(sample, hair_color="Black")] * 4
        self.assertEqual(
            agg.robust_attribute_decision(conflict, "hair_color", rule)["label"], "Uncertain"
        )
        result = agg.robust_attribute_decision([sample] * 5, "hair_color", rule)
        self.assertEqual(result["label"], "Brown")
        self.assertGreater(result["confidence"], 0.9)

    def test_aggregation_invalid_confidence(self):
        sample = dict(hair_color="Brown", hair_color_confidence=float("nan"), candidate_quality=0.9)
        self.assertEqual(
            agg.robust_attribute_decision(
                [sample] * 4, "hair_color", agg.ATTRIBUTE_RULES["hair_color"]
            )["label"],
            "Uncertain",
        )
        self.assertEqual(
            agg.aggregate_emotion(
                [dict(emotion="Unknown", emotion_confidence=1, candidate_quality=1)] * 4
            )["confidence"],
            0,
        )

    def test_glasses_consensus(self):
        yes = dict(glasses="Glasses", glasses_confidence=0.95, candidate_quality=0.9)
        no = dict(glasses="No glasses", glasses_confidence=0.7, candidate_quality=0.5)
        self.assertEqual(agg.aggregate_glasses([yes])["label"], "Uncertain")
        self.assertEqual(agg.aggregate_glasses([yes] * 6 + [no] * 4)["label"], "Glasses")
        self.assertEqual(agg.aggregate_glasses([no] * 6)["label"], "No glasses")

    def test_candidate_selection_numpy_and_zero_limit(self):
        candidates = [
            dict(frame=1, quality=0.9, face_crop=np.ones((3, 3, 3)) * i) for i in range(3)
        ]
        self.assertEqual(len(agg.select_diverse_candidates(candidates, 3)), 3)
        self.assertEqual(len(pipeline._select_candidates(candidates, "quality", 3, 24)), 3)
        self.assertEqual(agg.select_diverse_candidates(candidates, 0), [])
        self.assertEqual(pipeline._select_candidates(candidates, "quality", 0, 24), [])
        self.assertEqual(agg.calculate_candidate_quality(None, {}), 0)

    def test_tracker_gap_stable_ids_and_invalid_boxes(self):
        tracker = tracking.FaceTracker(max_missed_updates=4, minimum_hits=2)
        first = tracker.update([([10, 10, 80, 80], 1, "face"), ([300, 10, 80, 80], 1, "face")])
        ids = [t.track_id for t in first]
        tracker.update([])
        visible = tracker.update([([15, 10, 80, 80], 1, "face"), ([305, 10, 80, 80], 1, "face")])
        self.assertEqual([t.track_id for t in visible], ids)
        self.assertTrue(all(t.is_confirmed() for t in visible))
        tracker.update([([float("nan"), 0, 1, 1], 1, "face"), ([0, 0, -5, 4], 1, "face")])
        self.assertEqual(len(tracker._tracks), 2)

    def merger(self):
        merger = tracking.IdentityMerger.__new__(tracking.IdentityMerger)
        merger.initial_embeddings = 2
        merger.maximum_embeddings = 4
        merger.threshold = 0.3
        merger._embeddings = Mock(return_value=[np.array([1.0, 0.0]), np.array([1.0, 0.0])])
        return merger

    def test_identity_transitive_coexistence_guard(self):
        merger = self.merger()
        candidates = {i: [dict(frame=i * 100 + j, quality=1) for j in range(3)] for i in (1, 2, 3)}
        result = merger.merge(candidates, {1: 5, 2: 5, 3: 5}, 20, coexisting_track_pairs={(1, 3)})
        self.assertEqual(len(result.candidates), 2)
        self.assertTrue(all(not ({1, 3} <= set(ids)) for ids in result.source_track_ids.values()))

    def test_identity_merge_and_one_pair_rejection(self):
        merger = self.merger()
        candidates = {i: [dict(frame=i * 100 + j, quality=1) for j in range(3)] for i in (1, 2)}
        result = merger.merge(candidates, {1: 5, 2: 6}, 20)
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.track_hits[1], 11)
        self.assertFalse(
            merger._decision([np.array([1.0, 0.0])], [np.array([1.0, 0.0])], final=True)
        )
        self.assertTrue(merger._appeared_together([{"frame": 1}], [{"frame": 1}]))
        self.assertFalse(merger._appeared_together([{"frame": 1}], [{"frame": 2}]))

    def test_identity_represent_api_and_embedding_cache(self):
        merger = self.merger()
        merger.model_name = "Facenet512"

        def represent(
            img_path, model_name, detector_backend, enforce_detection, align, normalization
        ):
            return [{"embedding": [1.0, 0.0]}]

        merger._deepface = SimpleNamespace(represent=Mock(side_effect=represent))
        candidate = dict(face_crop=np.ones((100, 100, 3), np.uint8), quality=0.9)
        first = merger._represent(candidate)
        self.assertIsNotNone(first)
        self.assertIs(merger._represent(candidate), first)
        merger._deepface.represent.assert_called_once()

    def test_pipeline_cancel_and_local_input(self):
        with self.assertRaises(pipeline.AnalysisCancelled):
            pipeline.analyze_video("missing.mp4", cancel_callback=lambda: True)
        with patch.object(pipeline.cv2, "VideoCapture") as capture:
            with self.assertRaises(ValueError):
                pipeline.analyze_video("https://example.test/video.mp4")
            capture.assert_not_called()

    def test_pipeline_releases_capture_on_model_failure(self):
        video = self.directory / "dummy.mp4"
        video.touch()
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: 30.0
        bundle = Mock()
        bundle.get_detector.side_effect = RuntimeError("model failure")
        with (
            patch.object(pipeline.cv2, "VideoCapture", return_value=capture),
            patch.object(pipeline, "get_model_bundle", return_value=bundle),
        ):
            with self.assertRaisesRegex(RuntimeError, "model failure"):
                pipeline.analyze_video(video)
        capture.release.assert_called_once()

    def test_alignment_does_not_rotate_upright_face_180(self):
        geometry = vision.FacialGeometryAnalyzer.__new__(vision.FacialGeometryAnalyzer)
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
        for i in (33, 133, 159, 145):
            landmarks[i] = SimpleNamespace(x=0.3, y=0.4)
        for i in (362, 263, 386, 374):
            landmarks[i] = SimpleNamespace(x=0.7, y=0.4)
        rgb = np.zeros((200, 200, 3), np.uint8)
        original = cv2.getRotationMatrix2D
        with patch.object(vision.cv2, "getRotationMatrix2D", wraps=original) as rotate:
            geometry._aligned_face_from_landmarks(landmarks, rgb, rgb)
        self.assertAlmostEqual(rotate.call_args.args[1], 0, places=4)

    def test_model_diagnostics_survive_redirected_windows_stdout(self):
        # DeepFace prints a Unicode warning during its first import.
        for policy in ("strict", "surrogateescape"):
            buffer = io.BytesIO()
            with (
                self.subTest(errors=policy),
                io.TextIOWrapper(buffer, encoding="cp1252", errors=policy) as stream,
                patch.object(sys, "stdout", stream),
            ):
                vision.configure_model_output()
                print("\u26a0\ufe0f model warning", flush=True)
                self.assertIn(b"model warning", buffer.getvalue())
        with patch.object(sys, "stdout", None):  # pythonw.exe
            vision.configure_model_output()

    def test_empty_model_inputs_and_cache(self):
        detector = vision.FaceDetector.__new__(vision.FaceDetector)
        self.assertEqual(detector.detect(None), [])
        geometry = vision.FacialGeometryAnalyzer.__new__(vision.FacialGeometryAnalyzer)
        data, aligned = geometry.analyze_with_alignment(None)
        self.assertEqual(data["eye_color"]["label"], "Not visible")
        self.assertIsNone(aligned)
        self.assertIs(vision.get_model_bundle(), vision.get_model_bundle())
        bundle = vision.ModelBundle()
        self.assertIs(bundle.get_extended(), bundle.get_extended())

    def test_demographics_fallback_crop(self):
        model = vision.AttributeClassifier.__new__(vision.AttributeClassifier)
        prediction = {"age": 30, "gender": {"Man": 90, "Woman": 10}, "dominant_gender": "Man"}
        model._analyze = Mock(side_effect=[ValueError("bad crop"), prediction])
        image = np.zeros((100, 100, 3), np.uint8)
        self.assertEqual(model.analyze_demographics(image, image.copy()), prediction)

    def test_probability_scales_and_small_iris(self):
        for scale in (1, 100):
            data = {"gender": {"Man": 0.8 * scale, "Woman": 0.2 * scale}, "dominant_gender": "Man"}
            self.assertAlmostEqual(
                agg.probability_from_deepface(data, "gender", "dominant_gender"), 0.8
            )
        geometry = vision.FacialGeometryAnalyzer.__new__(vision.FacialGeometryAnalyzer)
        image = np.zeros((200, 200, 3), np.uint8)
        self.assertEqual(geometry._eye_colour([], image, image, 0.9)["label"], "Not visible")

    def test_capture_protection_registry_toggle_cleanup(self):
        first, second = gui.FaceGUI(), gui.FaceGUI()
        good = protection.ProtectionResult(True, "none", "test")
        with (
            patch.object(protection, "_enable_window_protection", return_value=good),
            patch.object(protection, "remove_window_protection", return_value=good),
        ):
            protection.protect_window(first)
            protection.protect_window(second)
            protection.set_protection_enabled(False)
            self.assertFalse(first.screen_protection_checkbox.isChecked())
            self.assertFalse(second.screen_protection_checkbox.isChecked())
            protection.set_protection_enabled(True)
            first.deleteLater()
            second.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.assertNotIn(first, protection._live_registered_windows())

    def test_worker_cancellation_and_nonblocking_close(self):
        def fake_analysis(*args, cancel_callback=None, **kwargs):
            while not cancel_callback():
                time.sleep(0.01)
            time.sleep(0.15)
            raise pipeline.AnalysisCancelled("test cancellation")

        window = gui.FaceGUI()
        window.video_path = "test.mp4"
        window.show()
        with (
            patch.object(gui, "analyze_video", side_effect=fake_analysis),
            patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
        ):
            window.run_analysis()
            start = time.monotonic()
            window.close()
            self.assertLess(time.monotonic() - start, 0.10)
            deadline = time.monotonic() + 5
            while window.worker is not None and time.monotonic() < deadline:
                APP.processEvents()
                time.sleep(0.01)
            APP.processEvents()
            self.assertIsNone(window.worker)
            self.assertFalse(window.isVisible())
        window.deleteLater()

    def test_downloader_validates_resumed_range(self):
        destination = self.directory / "model.bin"
        destination.with_suffix(".bin.part").write_bytes(b"12345")
        response = Mock(
            status_code=206, headers={"Content-Range": "bytes 0-4/5", "Content-Length": "5"}
        )
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.iter_content.return_value = [b"abcde"]
        with patch.object(setup_models.requests, "get", return_value=response):
            with self.assertRaises(RuntimeError):
                setup_models.download_with_resume(
                    "https://example.test/model", destination, minimum_size=1, attempts=1
                )
        self.assertFalse(destination.exists())

    def test_resumed_download_rejects_contradictory_range_end(self):
        destination = self.directory / "fixture.bin"
        partial = destination.with_suffix(".bin.part")
        # Each body would bring the file to the declared total size, but does
        # not match the advertised response range. Never publish either file.
        for declared in ("bytes 3-99/6", "bytes 3-3/6"):
            with self.subTest(declared=declared):
                partial.write_bytes(b"abc")
                response = Mock(status_code=206, headers={"Content-Range": declared})
                response.__enter__ = Mock(return_value=response)
                response.__exit__ = Mock(return_value=False)
                response.iter_content.return_value = [b"def"]
                with patch.object(setup_models.requests, "get", return_value=response):
                    with self.assertRaises(RuntimeError):
                        setup_models.download_with_resume(
                            "https://example.test/fixture", destination, minimum_size=1, attempts=1
                        )
                self.assertFalse(destination.exists())
                self.assertFalse(partial.exists())

    def test_legacy_text_viewer_parses_exactly_the_displayed_snapshot(self):
        path = self.directory / "report_legacy.txt"
        text = "FACE ATTRIBUTE RESULTS\nVideo name: example.mp4\n"
        path.write_text(text, encoding="utf-8-sig")
        with patch.object(Path, "read_text", autospec=True, side_effect=Path.read_text) as read:
            _, data, displayed = viewer.load_report_data(path)
        self.assertEqual(read.call_count, 1)
        self.assertEqual(displayed, text)
        self.assertEqual(data["video"]["name"], "example.mp4")

    def test_downloader_completed_partial_and_existing_file(self):
        destination = self.directory / "model.bin"
        destination.with_suffix(".bin.part").write_bytes(b"12345")
        response = Mock(status_code=416, headers={"Content-Range": "bytes */5"})
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        with patch.object(setup_models.requests, "get", return_value=response):
            setup_models.download_with_resume(
                "https://example.test/model", destination, minimum_size=1, attempts=1
            )
        self.assertEqual(destination.read_bytes(), b"12345")
        with patch.object(setup_models.requests, "get") as network:
            setup_models.download_with_resume(
                "https://example.test/model", destination, minimum_size=1
            )
            network.assert_not_called()

    def test_face_quality_empty_crop(self):
        result = agg.assess_candidate_quality(None, {})

        self.assertEqual(result["overall_score"], 0.0)
        self.assertEqual(result["category"], "Unusable")
        self.assertIn("Empty face crop", result["issues"])

    def test_face_quality_categories(self):
        cases = [
            (1.00, "Excellent"),
            (0.85, "Excellent"),
            (0.8499, "Good"),
            (0.70, "Good"),
            (0.6999, "Acceptable"),
            (0.50, "Acceptable"),
            (0.4999, "Poor"),
            (0.30, "Poor"),
            (0.20, "Poor"),
            (0.1999, "Unusable"),
            (0.00, "Unusable"),
        ]

        for score, expected in cases:
            with self.subTest(score=score):
                self.assertEqual(agg.classify_quality(score), expected)

    def test_face_quality_uniform_image(self):
        image = np.full((220, 220, 3), 128, dtype=np.uint8)

        geometry = {"landmark_quality": {"label": "Good", "score": 0.90}}

        result = agg.assess_candidate_quality(image, geometry)

        self.assertAlmostEqual(result["overall_score"], 0.61)

        self.assertEqual(result["sharpness"], 0.0)
        self.assertEqual(result["brightness"], 1.0)
        self.assertEqual(result["contrast"], 0.0)
        self.assertEqual(result["resolution"], 1.0)

        self.assertIn("Insufficient sharpness", result["issues"])

        self.assertIn("Low contrast", result["issues"])

    def test_face_quality_illumination(self):
        dark = np.zeros((220, 220, 3), dtype=np.uint8)

        bright = np.full((220, 220, 3), 255, dtype=np.uint8)

        geometry = {"landmark_quality": {"score": 0.90}}

        dark_result = agg.assess_candidate_quality(dark, geometry)

        bright_result = agg.assess_candidate_quality(bright, geometry)

        self.assertIn("Insufficient illumination", dark_result["issues"])

        self.assertIn("Excessive illumination", bright_result["issues"])

    def test_face_quality_small_resolution(self):
        image = np.full((60, 60, 3), 128, dtype=np.uint8)

        result = agg.assess_candidate_quality(image, {"landmark_quality": {"score": 0.35}})

        self.assertAlmostEqual(result["resolution"], 60 / 220)

        self.assertIn("Insufficient face resolution", result["issues"])

        self.assertEqual(result["raw_measurements"]["face_width"], 60)

    def test_face_quality_backward_compatibility(self):
        image = np.full((220, 220, 3), 128, dtype=np.uint8)

        geometry = {"landmark_quality": {"score": 0.90}}

        detailed = agg.assess_candidate_quality(image, geometry)

        original_interface = agg.calculate_candidate_quality(image, geometry)

        self.assertIsInstance(original_interface, float)

        self.assertAlmostEqual(original_interface, detailed["overall_score"])

        self.assertAlmostEqual(original_interface, 0.61)

    def test_candidate_scores_quality_integration(self):
        face = np.full((220, 220, 3), 128, dtype=np.uint8)

        head = np.full((300, 300, 3), 128, dtype=np.uint8)

        geometry = {"landmark_quality": {"label": "Good", "score": 0.90}}

        scores = agg._candidate_scores(face, head, geometry)

        assessment = scores["quality_assessment"]

        self.assertAlmostEqual(scores["quality"], assessment["overall_score"])

        self.assertAlmostEqual(scores["quality"], 0.61)
        self.assertAlmostEqual(scores["face_quality"], 0.5485)
        self.assertAlmostEqual(scores["eye_quality"], 0.705)
        self.assertAlmostEqual(scores["hair_quality"], 0.5635)
        self.assertAlmostEqual(scores["emotion_quality"], 0.5355)
        self.assertAlmostEqual(scores["geometry_quality"], 0.735)

        self.assertIn("raw_measurements", assessment)
        self.assertIn("issues", assessment)

        for key in (
            "quality",
            "face_quality",
            "eye_quality",
            "hair_quality",
            "emotion_quality",
            "geometry_quality",
        ):
            self.assertGreaterEqual(scores[key], 0.0)
            self.assertLessEqual(scores[key], 1.0)

    def test_candidate_scores_independent_head_quality(self):
        face = np.full((220, 220, 3), 128, dtype=np.uint8)

        bright_head = np.full((300, 300, 3), 128, dtype=np.uint8)

        dark_head = np.zeros((300, 300, 3), dtype=np.uint8)

        geometry = {"landmark_quality": {"score": 0.90}}

        good = agg._candidate_scores(face, bright_head, geometry)

        poor = agg._candidate_scores(face, dark_head, geometry)

        self.assertGreater(good["hair_quality"], poor["hair_quality"])

        for key in (
            "quality",
            "face_quality",
            "eye_quality",
            "emotion_quality",
            "geometry_quality",
        ):
            self.assertAlmostEqual(good[key], poor[key])

    def test_head_orientation_frontal(self):
        matrix = np.eye(4, dtype=np.float64)

        result = vision.FacialGeometryAnalyzer._head_orientation(matrix)

        self.assertEqual(result["label"], "Frontal")
        self.assertAlmostEqual(result["yaw"], 0.0)
        self.assertAlmostEqual(result["pitch"], 0.0)
        self.assertAlmostEqual(result["roll"], 0.0)

    def test_head_orientation_rotations(self):
        for axis, key in ((0, "pitch"), (1, "yaw"), (2, "roll")):
            for angle in (-50.0, 50.0):
                with self.subTest(axis=axis, angle=angle):
                    vector = np.zeros(3, dtype=np.float64)
                    vector[axis] = np.radians(angle)

                    rotation, _ = cv2.Rodrigues(vector)

                    matrix = np.eye(4, dtype=np.float64)
                    matrix[:3, :3] = rotation * 1.5
                    matrix[:3, 3] = [2.0, 3.0, -40.0]

                    result = vision.FacialGeometryAnalyzer._head_orientation(matrix)

                    self.assertAlmostEqual(result[key], angle, places=2)

                    self.assertEqual(result["label"], "Large rotation")

    def test_head_orientation_invalid_matrix(self):
        invalid_matrices = (None, np.zeros((4, 4)), np.zeros((3, 3)), np.full((4, 4), np.nan))

        for matrix in invalid_matrices:
            result = vision.FacialGeometryAnalyzer._head_orientation(matrix)

            self.assertEqual(result["label"], "Unknown")
            self.assertIsNone(result["yaw"])
            self.assertIsNone(result["pitch"])
            self.assertIsNone(result["roll"])

    def test_facial_visibility_available(self):
        geometry = {
            "landmark_quality": {"label": "Good", "score": 0.90},
            "eye_color": {"label": "Brown", "score": 0.80},
        }

        result = agg.assess_facial_visibility(geometry)

        self.assertEqual(result["landmarks"], "Available")

        self.assertEqual(result["eye_colour"], "Available")

    def test_facial_visibility_unavailable(self):
        geometry = {
            "landmark_quality": {"label": "Landmarks not found", "score": 0.0},
            "eye_color": {"label": "Not visible", "score": 0.0},
        }

        result = agg.assess_facial_visibility(geometry)

        self.assertEqual(result["landmarks"], "Unavailable")

        self.assertEqual(result["eye_colour"], "Not determinable")

        unknown = agg.assess_facial_visibility({})

        self.assertEqual(unknown["landmarks"], "Unknown")

        self.assertEqual(unknown["eye_colour"], "Unknown")

    def test_quality_statistics_merge(self):
        first = agg.new_quality_statistics()
        second = agg.new_quality_statistics()

        good = {
            "overall_score": 0.80,
            "category": "Good",
            "sharpness": 0.90,
            "brightness": 0.80,
            "contrast": 0.70,
            "resolution": 0.90,
            "landmark_quality": 0.70,
            "issues": [],
            "head_orientation": {"label": "Frontal"},
            "facial_visibility": {"landmarks": "Available", "eye_colour": "Available"},
        }

        poor = {
            "overall_score": 0.10,
            "category": "Unusable",
            "sharpness": 0.10,
            "brightness": 0.10,
            "contrast": 0.10,
            "resolution": 0.10,
            "landmark_quality": 0.10,
            "issues": ["Insufficient sharpness", "Insufficient illumination"],
            "head_orientation": {"label": "Large rotation"},
            "facial_visibility": {"landmarks": "Unavailable", "eye_colour": "Not determinable"},
        }

        agg.record_quality_observation(first, good, True)

        agg.record_quality_observation(first, poor, False)

        agg.record_quality_observation(second, good, True)

        result = agg.summarize_quality_statistics([first, second])

        self.assertEqual(result["evaluated"], 3)
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["rejected"], 1)

        self.assertAlmostEqual(result["average_quality"], 1.70 / 3)

        self.assertAlmostEqual(result["acceptance_rate"], 2 / 3)

        self.assertAlmostEqual(result["component_averages"]["sharpness"], 1.90 / 3)

        self.assertEqual(result["category_distribution"], {"Good": 2, "Unusable": 1})

        self.assertEqual(result["quality_issues"]["Insufficient sharpness"], 1)

        self.assertEqual(
            result["head_orientation_distribution"], {"Frontal": 2, "Large rotation": 1}
        )

        self.assertEqual(result["landmark_availability"], {"Available": 2, "Unavailable": 1})

        self.assertEqual(result["eye_colour_availability"], {"Available": 2, "Not determinable": 1})

    def test_quality_statistics_empty(self):
        result = agg.summarize_quality_statistics([])

        self.assertEqual(result["evaluated"], 0)
        self.assertEqual(result["accepted"], 0)
        self.assertEqual(result["rejected"], 0)

        self.assertIsNone(result["average_quality"])

        self.assertIsNone(result["acceptance_rate"])

        self.assertEqual(result["category"], "Unknown")

        self.assertEqual(result["category_distribution"], {})

    def test_quality_report_rows(self):
        import reporting

        statistics = {
            "average_quality": 0.75,
            "category": "Good",
            "evaluated": 10,
            "accepted": 8,
            "rejected": 2,
            "acceptance_rate": 0.80,
            "component_averages": {"sharpness": 0.90, "brightness": 0.0},
            "quality_issues": {"Insufficient sharpness": 2},
            "head_orientation_distribution": {"Frontal": 8, "Large rotation": 2},
        }

        rows = dict(reporting.quality_report_rows(statistics))

        self.assertEqual(rows["Average quality score"], "75.0%")

        self.assertEqual(rows["Quality category"], "Good")

        self.assertEqual(rows["Candidate acceptance rate"], "80.0%")

        self.assertEqual(rows["Mean sharpness"], "90.0%")

        self.assertEqual(rows["Mean brightness"], "0.0%")

        self.assertEqual(rows["Quality issue: Insufficient sharpness"], 2)

        self.assertEqual(rows["Orientation: Frontal"], 8)

    def test_quality_report_backward_compatibility(self):
        import reporting

        for statistics in (None, {}, [], "invalid"):
            with self.subTest(statistics=statistics):
                rows = dict(reporting.quality_report_rows(statistics))

                self.assertEqual(rows["Quality assessment"], "Not available in this report")

        empty = agg.summarize_quality_statistics([])

        rows = dict(reporting.quality_report_rows(empty))

        self.assertEqual(rows["Average quality score"], "Unknown")

        self.assertEqual(rows["Evaluated candidates"], 0)

    def test_report_contains_quality_statistics(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import reporting

        statistics = agg.new_quality_statistics()

        agg.record_quality_observation(
            statistics,
            {
                "overall_score": 0.75,
                "category": "Good",
                "sharpness": 0.80,
                "brightness": 0.70,
                "contrast": 0.60,
                "resolution": 0.90,
                "landmark_quality": 0.80,
                "issues": [],
            },
            True,
        )

        quality = agg.summarize_quality_statistics([statistics])

        people = [
            {
                "id": 1,
                "age": 30,
                "gender": "Man",
                "gender_confidence": 0.90,
                "quality_statistics": quality,
            }
        ]

        with TemporaryDirectory() as directory:
            generator = reporting.ReportGenerator(directory)

            with patch.object(
                reporting, "encrypt_report_payload", return_value="test_report.txt"
            ) as encrypt:
                generator.save(
                    people,
                    "test.mp4",
                    video_metadata={"fps": 30, "total_frames": 300, "quality_statistics": quality},
                )

                report_text, report_data, _ = encrypt.call_args.args

        self.assertEqual(report_data["summary"]["quality_statistics"], quality)

        self.assertEqual(report_data["people"][0]["quality_statistics"], quality)

        self.assertIn("ANALYSIS-WIDE FACE QUALITY", report_text)

        self.assertIn("QUALITY ASSESSMENT — FACE 1", report_text)

        self.assertIn("75.0%", report_text)

    def test_temporal_presence_recording(self):
        intervals = []

        for frame in (1, 3, 5, 9, 11, 11):
            agg.record_face_presence(intervals, frame, detection_step=2)

        self.assertEqual(intervals, [(1, 5), (9, 11)])

    def test_temporal_presence_summary(self):
        result = agg.summarize_temporal_presence(
            [[(1, 3), (7, 9)]], fps=10.0, detection_step=2, processed_frames=10
        )

        self.assertEqual(result["appearance_count"], 2)

        self.assertAlmostEqual(result["first_seen_seconds"], 0.0)

        self.assertAlmostEqual(result["last_seen_seconds"], 0.8)

        self.assertAlmostEqual(result["visible_duration_seconds"], 0.8)

        self.assertAlmostEqual(result["video_duration_seconds"], 1.0)

        self.assertAlmostEqual(result["video_coverage"], 0.8)

        self.assertAlmostEqual(result["appearances"][0]["duration_seconds"], 0.4)

    def test_temporal_presence_identity_merge(self):
        result = agg.summarize_temporal_presence(
            [[(1, 5)], [(5, 7), (11, 11)]], fps=10.0, detection_step=2, processed_frames=11
        )

        self.assertEqual(result["appearance_count"], 2)

        self.assertAlmostEqual(result["visible_duration_seconds"], 0.9)

        self.assertAlmostEqual(result["video_coverage"], 9 / 11)

        # The final appearance must not extend
        # beyond the actual end of the video.
        self.assertAlmostEqual(result["appearances"][-1]["end_seconds"], 1.1)

    def test_temporal_presence_empty(self):
        result = agg.summarize_temporal_presence(
            [], fps=30.0, detection_step=3, processed_frames=300
        )

        self.assertEqual(result["appearance_count"], 0)

        self.assertEqual(result["visible_duration_seconds"], 0.0)

        self.assertEqual(result["video_coverage"], 0.0)

        self.assertIsNone(result["first_seen_seconds"])

        self.assertIsNone(result["last_seen_seconds"])

        self.assertEqual(result["appearances"], [])

    def test_temporal_timestamp_formatting(self):
        import reporting

        cases = [
            (0.0, "00:00:00.000"),
            (1.5, "00:00:01.500"),
            (65.25, "00:01:05.250"),
            (3661.125, "01:01:01.125"),
            (59.9999, "00:01:00.000"),
            (None, "Unknown"),
            (-1.0, "Unknown"),
            (float("nan"), "Unknown"),
        ]

        for seconds, expected in cases:
            with self.subTest(seconds=seconds):
                self.assertEqual(reporting.format_video_time(seconds), expected)

    def test_temporal_report_rows(self):
        import reporting

        temporal = agg.summarize_temporal_presence(
            [[(1, 3), (7, 9)]], fps=10.0, detection_step=2, processed_frames=10
        )

        rows = dict(reporting.temporal_report_rows(temporal))

        self.assertEqual(rows["First seen"], "00:00:00.000")

        self.assertEqual(rows["Last seen"], "00:00:00.800")

        self.assertEqual(rows["Estimated visible duration"], "00:00:00.800")

        self.assertEqual(rows["Estimated video coverage"], "80.0%")

        self.assertEqual(rows["Appearance count"], 2)

        appearances = reporting.temporal_appearance_rows(temporal)

        self.assertEqual(len(appearances), 2)

        self.assertEqual(
            appearances[0], (1, "00:00:00.000", "00:00:00.200", "00:00:00.400", "00:00:00.400")
        )

        self.assertEqual(
            dict(reporting.temporal_report_rows(None))["Temporal analysis"],
            "Not available in this report",
        )

        self.assertEqual(reporting.temporal_appearance_rows(None), [])

    def test_report_contains_temporal_analysis(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import reporting

        temporal = agg.summarize_temporal_presence(
            [[(1, 3), (7, 9)]], fps=10.0, detection_step=2, processed_frames=10
        )

        people = [
            {
                "id": 1,
                "age": 30,
                "gender": "Man",
                "gender_confidence": 0.90,
                "temporal_analysis": temporal,
            }
        ]

        with TemporaryDirectory() as directory:
            generator = reporting.ReportGenerator(directory)

            with patch.object(
                reporting, "encrypt_report_payload", return_value="test_report.txt"
            ) as encrypt:
                generator.save(people, "test.mp4", video_metadata={"fps": 10, "total_frames": 10})

                report_text, report_data, _ = encrypt.call_args.args

        self.assertEqual(report_data["people"][0]["temporal_analysis"], temporal)

        self.assertIn("TEMPORAL ANALYSIS — FACE 1", report_text)

        self.assertIn("Estimated visible duration", report_text)

        self.assertIn("Estimated video coverage", report_text)

        self.assertIn("80.0%", report_text)

        self.assertIn("Last detection", report_text)

    def test_owned_reports_search_and_isolation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            database = db.DatabaseManager(Path(directory) / "test.db")

            first = database.create_user(
                first_name="First",
                last_name="User",
                username="firstuser",
                email="first@example.com",
                password="TestPassword123!",
            )

            second = database.create_user(
                first_name="Second",
                last_name="User",
                username="seconduser",
                email="second@example.com",
                password="TestPassword123!",
            )

            database.record_report(
                user_id=first["id"],
                file_name="report_first.txt",
                video_source="interview.mp4",
                person_count=1,
                encrypted=True,
            )

            database.record_report(
                user_id=second["id"],
                file_name="report_second.txt",
                video_source="outdoor.mp4",
                person_count=2,
                encrypted=True,
            )

            first_reports = database.list_owned_reports(first["id"])

            second_reports = database.list_owned_reports(second["id"])

            self.assertEqual(len(first_reports), 1)
            self.assertEqual(len(second_reports), 1)

            self.assertEqual(first_reports[0]["file_name"], "report_first.txt")

            self.assertEqual(second_reports[0]["file_name"], "report_second.txt")

            self.assertEqual(len(database.list_owned_reports(first["id"], "INTERVIEW")), 1)

            self.assertEqual(database.list_owned_reports(first["id"], "outdoor"), [])

            self.assertTrue(database.owns_report(first["id"], "report_first.txt"))

            self.assertFalse(database.owns_report(first["id"], "report_second.txt"))

            self.assertEqual(database.list_owned_reports(None), [])

            self.assertFalse(database.owns_report(None, "report_first.txt"))

            self.assertEqual(database.list_owned_reports(first["id"], "' OR 1=1 --"), [])

    def test_report_path_resolution(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import gui

        with TemporaryDirectory() as directory:
            root = Path(directory) / "reports"
            root.mkdir()

            report = root / "report_valid.txt"
            report.write_text("Test content", encoding="utf-8")

            outside = Path(directory) / "report_outside.txt"
            outside.write_text("Outside content", encoding="utf-8")

            self.assertEqual(gui.resolve_report_file(root, "report_valid.txt"), report.resolve())

            invalid_paths = (
                None,
                "",
                "../report_outside.txt",
                "..\\report_outside.txt",
                str(outside.resolve()),
                "report_missing.txt",
                "report_valid.txt:stream",
                "database.db",
            )

            for file_name in invalid_paths:
                with self.subTest(file_name=file_name):
                    self.assertIsNone(gui.resolve_report_file(root, file_name))

    def test_report_search_combined_attributes(self):
        import reporting

        data = {
            "people": [
                {"id": 1, "age": 29, "hair_color": "Brown", "glasses": "No glasses"},
                {"id": 2, "age": 34, "hair_color": "Black", "glasses": "Glasses"},
                {"id": 3, "age": 27, "hair_color": "Brown", "glasses": "Glasses"},
            ]
        }

        result = reporting.match_report_faces(
            data, {"hair_color": "brown", "glasses": "GLASSES", "age_min": 25, "age_max": 30}
        )

        self.assertEqual(result, [3])

        result = reporting.match_report_faces(
            data, {"hair_color": "Brown", "glasses": "Glasses", "age_min": 29}
        )

        self.assertIsNone(result)

    def test_report_search_quality_and_temporal(self):
        import reporting

        data = {
            "people": [
                {
                    "id": 1,
                    "quality_statistics": {"average_quality": 0.85},
                    "temporal_analysis": {
                        "visible_duration_seconds": 25.0,
                        "video_coverage": 0.60,
                        "appearance_count": 3,
                    },
                },
                {
                    "id": 2,
                    "quality_statistics": {"average_quality": 0.60},
                    "temporal_analysis": {
                        "visible_duration_seconds": 40.0,
                        "video_coverage": 0.80,
                        "appearance_count": 4,
                    },
                },
            ]
        }

        result = reporting.match_report_faces(
            data,
            {"quality_min": 0.70, "duration_min": 20, "coverage_min": 0.50, "appearances_min": 2},
        )

        self.assertEqual(result, [1])

        result = reporting.match_report_faces(data, {"quality_min": 0.70, "duration_min": 30})

        self.assertIsNone(result)

        result = reporting.match_report_faces(
            data,
            {"quality_min": 0.85, "duration_min": 25, "coverage_min": 0.60, "appearances_min": 3},
        )

        self.assertEqual(result, [1])

    def test_report_search_old_and_empty_reports(self):
        import reporting

        old_report = {
            "analysis_mode": "Single person",
            "people": [{"id": 1, "age": 30, "hair_color": "Brown"}],
        }

        self.assertEqual(reporting.match_report_faces(old_report, {}), [1])

        self.assertEqual(
            reporting.match_report_faces(
                old_report, {"analysis_mode": "single person", "hair_color": "Brown"}
            ),
            [1],
        )

        self.assertIsNone(reporting.match_report_faces(old_report, {"quality_min": 0.70}))

        self.assertIsNone(reporting.match_report_faces(old_report, {"duration_min": 10}))

        self.assertIsNone(
            reporting.match_report_faces(old_report, {"analysis_mode": "Multiple people"})
        )

        empty_report = {"people": []}

        self.assertEqual(reporting.match_report_faces(empty_report, {}), [])

        self.assertIsNone(reporting.match_report_faces(empty_report, {"age_min": 20}))

    def test_report_search_invalid_filters(self):
        import reporting

        invalid_filters = (
            {"age_min": 40, "age_max": 20},
            {"age_min": -1},
            {"age_max": 150},
            {"quality_min": 1.5},
            {"quality_min": float("nan")},
            {"coverage_min": -0.5},
            {"duration_min": -10},
            {"appearances_min": 1.5},
            {"age_min": True},
            {"hair_color": 123},
            {"unsupported_field": "value"},
        )

        for filters in invalid_filters:
            with self.subTest(filters=filters):
                with self.assertRaises(ValueError):
                    reporting.match_report_faces({"people": []}, filters)

    def test_historical_search_authorization(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock, patch

        import gui

        with TemporaryDirectory() as directory:
            root = Path(directory)

            names = (
                "report_allowed.txt",
                "report_denied.txt",
                "report_foreign.txt",
                "report_plain.txt",
            )

            for name in names:
                (root / name).write_text("Test fixture", encoding="utf-8")

            database = Mock()

            database.list_owned_reports.return_value = [
                {
                    "user_id": 1,
                    "file_name": name,
                    "video_source": "test.mp4",
                    "generated_at": "2026-12-09 12:00:00",
                    "person_count": 1,
                    "encrypted": name != "report_plain.txt",
                }
                for name in names
            ]

            # Simulate an unexpected foreign-owned record.
            database.list_owned_reports.return_value[2]["user_id"] = 2

            database.owns_report.side_effect = lambda user_id, file_name: (
                user_id == 1 and file_name != "report_denied.txt"
            )

            report_data = {"people": [{"id": 1, "hair_color": "Brown"}]}

            with (
                patch.object(gui, "is_encrypted_report", return_value=True),
                patch.object(
                    gui, "decrypt_report_payload", return_value=(report_data, "Report text")
                ) as decrypt,
            ):
                result = gui.search_owned_reports(
                    database, 1, root, filters={"hair_color": "Brown"}
                )

                decrypt.assert_called_once_with((root / "report_allowed.txt").resolve())

            self.assertEqual(len(result["matches"]), 1)

            self.assertEqual(result["matches"][0]["matching_face_ids"], [1])

            self.assertEqual(result["skipped"], 3)
            self.assertFalse(result["cancelled"])

            self.assertNotIn("people", result["matches"][0])

            self.assertNotIn("report_text", result["matches"][0])

    def test_historical_search_cancellation(self):
        from unittest.mock import Mock, patch

        import gui

        database = Mock()

        database.list_owned_reports.return_value = [{"user_id": 1, "file_name": "report_test.txt"}]

        with patch.object(gui, "decrypt_report_payload") as decrypt:
            result = gui.search_owned_reports(database, 1, ".", cancel_callback=lambda: True)

            decrypt.assert_not_called()

        self.assertTrue(result["cancelled"])
        self.assertEqual(result["matches"], [])

    def test_historical_search_date_filter(self):
        from datetime import date
        from unittest.mock import Mock, patch

        import gui

        database = Mock()

        database.list_owned_reports.return_value = [
            {"user_id": 1, "file_name": "report_old.txt", "generated_at": "2026-12-01 12:00:00"}
        ]

        with patch.object(gui, "decrypt_report_payload") as decrypt:
            result = gui.search_owned_reports(
                database, 1, ".", date_from=date(2026, 12, 8), date_to=date(2026, 12, 9)
            )

            decrypt.assert_not_called()

        self.assertEqual(result["matches"], [])
        self.assertEqual(result["skipped"], 0)

        with self.assertRaises(ValueError):
            gui.search_owned_reports(
                database, 1, ".", date_from=date(2026, 12, 9), date_to=date(2026, 12, 1)
            )

    def test_account_password_change(self):
        manager = db.DatabaseManager(self.directory / "password_test.db")

        user = manager.create_user(
            first_name="Test",
            last_name="User",
            username="passworduser",
            email="password@example.test",
            password="Primary-123",
        )

        user_id = user["id"]

        original = manager.get_user_by_username("passworduser", include_credentials=True)

        self.assertTrue(manager.change_password(user_id, "Primary-123", "NewPrimary-789"))

        updated = manager.get_user_by_username("passworduser", include_credentials=True)

        self.assertNotEqual(original["password_hash"], updated["password_hash"])

        self.assertNotEqual(original["password_salt"], updated["password_salt"])

        for credentials in (original, updated):
            self.assertNotIn("secondary_password_hash", credentials)
            self.assertNotIn("secondary_password_salt", credentials)

        self.assertIsNone(manager.authenticate("passworduser", "Primary-123"))

        authenticated = manager.authenticate("passworduser", "NewPrimary-789")

        self.assertIsNotNone(authenticated)
        self.assertEqual(authenticated["id"], user_id)

        with manager._connect() as connection:
            events = connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE user_id = ?
                AND event_type = 'PASSWORD_CHANGED'
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(events, 1)

    def test_account_password_change_rejections(self):
        manager = db.DatabaseManager(self.directory / "password_rejection.db")

        user = manager.create_user(
            first_name="Test",
            last_name="User",
            username="rejectuser",
            email="reject@example.test",
            password="Primary-123",
        )

        user_id = user["id"]

        self.assertFalse(manager.change_password(user_id, "WrongPassword", "NewPrimary-789"))

        with self.assertRaises(db.ValidationError):
            manager.change_password(user_id, "Primary-123", "short")

        with self.assertRaises(db.ValidationError):
            manager.change_password(user_id, "Primary-123", "Primary-123")

        self.assertFalse(manager.change_password(999999, "Primary-123", "NewPrimary-789"))

        self.assertFalse(manager.change_password(None, "Primary-123", "NewPrimary-789"))

        self.assertIsNotNone(manager.authenticate("rejectuser", "Primary-123"))

        self.assertIsNone(manager.authenticate("rejectuser", "NewPrimary-789"))

        with manager._connect() as connection:
            incidents = connection.execute(
                """
                SELECT COUNT(*)
                FROM incidents
                WHERE user_id = ?
                AND incident_code = 'INC-AUTH-03'
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(incidents, 1)

    def test_account_profile_update(self):
        manager = db.DatabaseManager(self.directory / "profile_test.db")

        user = manager.create_user(
            first_name="Original",
            last_name="Name",
            username="originaluser",
            email="original@example.test",
            password="Primary-123",
        )

        user_id = user["id"]

        manager.record_report(
            user_id=user_id,
            file_name="report_owned.txt",
            video_source="video.mp4",
            person_count=1,
            encrypted=True,
        )

        original = manager.get_user_by_username("originaluser", include_credentials=True)

        token = manager.unlock_profile(user_id, "Primary-123")

        self.assertIsNotNone(token)

        updated = manager.update_profile(
            user_id,
            first_name="Updated",
            last_name="Student",
            username="updateduser",
            unlock_token=token,
        )

        self.assertIsNotNone(updated)
        self.assertEqual(updated["id"], user_id)
        self.assertEqual(updated["first_name"], "Updated")
        self.assertEqual(updated["last_name"], "Student")
        self.assertEqual(updated["username"], "updateduser")
        self.assertEqual(updated["email"], "original@example.test")

        self.assertNotIn("password_hash", updated)

        # Multiple saves without entering the password again.
        updated_again = manager.update_profile(
            user_id,
            first_name="Second",
            last_name="Student",
            username="updateduser",
            unlock_token=token,
        )

        self.assertEqual(updated_again["first_name"], "Second")

        stored = manager.get_user_by_username("updateduser", include_credentials=True)

        self.assertEqual(original["password_hash"], stored["password_hash"])

        self.assertEqual(original["password_salt"], stored["password_salt"])

        self.assertEqual(original["created_at"], stored["created_at"])

        self.assertTrue(manager.owns_report(user_id, "report_owned.txt"))

        self.assertIsNone(manager.authenticate("originaluser", "Primary-123"))

        self.assertIsNotNone(manager.authenticate("updateduser", "Primary-123"))

        manager.revoke_profile_unlock(token)

        self.assertIsNone(
            manager.update_profile(
                user_id,
                first_name="Unauthorized",
                last_name="Student",
                username="updateduser",
                unlock_token=token,
            )
        )

        with manager._connect() as connection:
            events = connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE user_id = ?
                AND event_type = 'PROFILE_UPDATED'
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(events, 2)

    def test_account_profile_update_rejections(self):
        manager = db.DatabaseManager(self.directory / "profile_rejection.db")

        first = manager.create_user(
            first_name="First",
            last_name="User",
            username="firstuser",
            email="first@example.test",
            password="Primary-123",
        )

        second = manager.create_user(
            first_name="Second",
            last_name="User",
            username="seconduser",
            email="second@example.test",
            password="Primary-123",
        )

        # Incorrect password must not unlock settings.
        self.assertIsNone(manager.unlock_profile(first["id"], "Incorrect"))

        token = manager.unlock_profile(first["id"], "Primary-123")

        self.assertIsNotNone(token)

        values = {
            "first_name": "First",
            "last_name": "Updated",
            "username": "updateduser",
            "unlock_token": token,
        }

        # Invalid authorization token.
        self.assertIsNone(
            manager.update_profile(first["id"], **dict(values, unlock_token="invalid"))
        )

        # Token cannot authorize another account.
        self.assertIsNone(manager.update_profile(second["id"], **values))

        # Duplicate username.
        with self.assertRaises(db.DuplicateUserError):
            manager.update_profile(first["id"], **dict(values, username="SECONDUSER"))

        # Invalid first name.
        with self.assertRaises(db.ValidationError):
            manager.update_profile(first["id"], **dict(values, first_name=""))

        # Ordinary profile updates cannot modify email.
        with self.assertRaises(TypeError):
            manager.update_profile(first["id"], **values, email="unauthorized@example.test")

        stored = manager.get_user_by_id(first["id"])

        self.assertEqual(stored["username"], "firstuser")
        self.assertEqual(stored["email"], "first@example.test")
        self.assertEqual(stored["last_name"], "User")

        # Password changes invalidate existing authorization.
        self.assertTrue(manager.change_password(first["id"], "Primary-123", "NewPrimary-789"))

        self.assertIsNone(manager.update_profile(first["id"], **values))

        with manager._connect() as connection:
            incidents = connection.execute(
                """
                SELECT COUNT(*)
                FROM incidents
                WHERE user_id = ?
                AND incident_code = 'INC-AUTH-04'
                """,
                (first["id"],),
            ).fetchone()[0]

            events = connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE user_id = ?
                AND event_type = 'PROFILE_UPDATED'
                """,
                (first["id"],),
            ).fetchone()[0]

        self.assertEqual(incidents, 1)
        self.assertEqual(events, 0)

    def test_account_email_masking(self):
        cases = (
            ("johnsmith@gmail.com", "john*****@gmail.com"),
            ("alex@example.com", "al**@example.com"),
            ("a@example.com", "*@example.com"),
            ("invalid", "Unavailable"),
            ("", "Unavailable"),
            (None, "Unavailable"),
        )

        for original, expected in cases:
            with self.subTest(email=original):
                self.assertEqual(gui.mask_email(original), expected)

    def test_totp_generation_and_verification(self):
        import base64

        secret = crypto.generate_totp_secret()

        self.assertEqual(len(secret), 32)

        self.assertNotEqual(secret, crypto.generate_totp_secret())

        uri = crypto.totp_provisioning_uri(secret, "testuser")

        self.assertTrue(uri.startswith("otpauth://totp/"))

        self.assertIn(secret, uri)

        # RFC 6238 SHA-1 test secret.
        known_secret = base64.b32encode(b"12345678901234567890").decode("ascii")

        self.assertEqual(crypto.totp_matching_step(known_secret, "287082", timestamp=59), 1)

        # Previous interval is permitted.
        self.assertEqual(crypto.totp_matching_step(known_secret, "287082", timestamp=89), 1)

        # The code is too old at this point.
        self.assertIsNone(crypto.totp_matching_step(known_secret, "287082", timestamp=119))

        for invalid in ("", "12345", "1234567", "abcdef", "１２３４５６", None, 123456):
            with self.subTest(code=invalid):
                self.assertIsNone(crypto.totp_matching_step(known_secret, invalid, timestamp=59))

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_totp_secret_protection(self):
        secret = crypto.generate_totp_secret()

        protected = crypto.protect_totp_secret(1, secret)

        self.assertIsInstance(protected, bytes)

        self.assertNotIn(secret.encode("ascii"), protected)

        self.assertEqual(crypto.unprotect_totp_secret(1, protected), secret)

        # Another account cannot use the same blob.
        with self.assertRaises(crypto.ReportAccessError):
            crypto.unprotect_totp_secret(2, protected)

        with self.assertRaises(crypto.ReportCryptoError):
            crypto.unprotect_totp_secret(1, b"invalid encrypted secret")

    def make_totp_test_account(self):
        manager = db.DatabaseManager(self.directory / "totp_test.db")

        user = manager.create_user(
            first_name="TOTP",
            last_name="Test",
            username="totpuser",
            email="totp@example.test",
            password="Primary-123",
        )

        user_id = user["id"]
        secret = crypto.generate_totp_secret()

        protected = crypto.protect_totp_secret(user_id, secret)

        with manager._connect() as connection:
            connection.execute(
                """
                INSERT INTO user_totp (
                    user_id,
                    protected_secret,
                    enabled_at
                )
                VALUES (?, ?, ?)
                """,
                (user_id, protected, manager._timestamp()),
            )

        return manager, user_id, secret

    def test_totp_existing_account_compatibility(self):
        manager = db.DatabaseManager(self.directory / "legacy_account.db")

        user = manager.create_user(
            first_name="Legacy",
            last_name="User",
            username="legacyuser",
            email="legacy@example.test",
            password="Primary-123",
        )

        self.assertFalse(manager.is_totp_enabled(user["id"]))

        self.assertFalse(manager.verify_totp(user["id"], "123456"))

        self.assertIsNotNone(manager.authenticate("legacyuser", "Primary-123"))

        self.assertFalse(manager.is_totp_enabled(999999))

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_totp_replay_prevention(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        self.assertTrue(manager.is_totp_enabled(user_id))

        authenticator = pyotp.TOTP(secret)
        timestamp = 1234567890

        code = authenticator.at(timestamp)

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertTrue(manager.verify_totp(user_id, code))

            self.assertFalse(manager.verify_totp(user_id, code))

            # Simulate restarting the application.
            restarted = db.DatabaseManager(manager.database_path)

            self.assertFalse(restarted.verify_totp(user_id, code))

        next_timestamp = timestamp + 30
        next_code = authenticator.at(next_timestamp)

        with patch.object(db, "unix_time", return_value=next_timestamp):
            self.assertTrue(restarted.verify_totp(user_id, next_code))

        with manager._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    last_time_step,
                    failed_attempts,
                    locked_until
                FROM user_totp
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

        self.assertEqual(row["last_time_step"], next_timestamp // 30)

        self.assertEqual(row["failed_attempts"], 0)
        self.assertEqual(row["locked_until"], 0)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_totp_attempt_limit(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        authenticator = pyotp.TOTP(secret)
        timestamp = 1234567890

        with patch.object(db, "unix_time", return_value=timestamp):
            for _ in range(db.TOTP_MAX_ATTEMPTS):
                self.assertFalse(manager.verify_totp(user_id, "invalid"))

            valid_code = authenticator.at(timestamp)

            self.assertFalse(manager.verify_totp(user_id, valid_code))

            restarted = db.DatabaseManager(manager.database_path)

            self.assertFalse(restarted.verify_totp(user_id, valid_code))

        with manager._connect() as connection:
            locked_until = connection.execute(
                """
                SELECT locked_until
                FROM user_totp
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(locked_until, timestamp + db.TOTP_LOCKOUT_SECONDS)

        later = locked_until + 1

        with patch.object(db, "unix_time", return_value=later):
            self.assertTrue(restarted.verify_totp(user_id, authenticator.at(later)))

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_totp_enrollment(self):
        import pyotp

        manager = db.DatabaseManager(self.directory / "enrollment.db")

        user = manager.create_user(
            first_name="TOTP",
            last_name="Enrollment",
            username="enrollmentuser",
            email="enrollment@example.test",
            password="Primary-123",
        )

        user_id = user["id"]

        token = manager.unlock_profile(user_id, "Primary-123")

        secret = crypto.generate_totp_secret()

        timestamp = 1234567890

        code = pyotp.TOTP(secret).at(timestamp)

        self.assertFalse(manager.is_totp_enabled(user_id))

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertTrue(manager.enable_totp(user_id, secret, code, token))

            self.assertTrue(manager.is_totp_enabled(user_id))

            # Enrollment consumes the code.
            self.assertFalse(manager.verify_totp(user_id, code))

            # Existing credentials cannot be overwritten.
            self.assertFalse(manager.enable_totp(user_id, secret, code, token))

        with manager._connect() as connection:
            row = connection.execute(
                """
                SELECT protected_secret, last_time_step
                FROM user_totp
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

            events = connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE user_id = ?
                AND event_type = 'TOTP_ENABLED'
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertNotIn(secret.encode("ascii"), bytes(row["protected_secret"]))

        self.assertEqual(crypto.unprotect_totp_secret(user_id, row["protected_secret"]), secret)

        self.assertEqual(row["last_time_step"], timestamp // 30)

        self.assertEqual(events, 1)

    def test_totp_enrollment_rejections(self):
        import pyotp

        manager = db.DatabaseManager(self.directory / "enrollment_rejection.db")

        user = manager.create_user(
            first_name="TOTP",
            last_name="Test",
            username="rejecttotp",
            email="rejecttotp@example.test",
            password="Primary-123",
        )

        user_id = user["id"]
        secret = crypto.generate_totp_secret()

        timestamp = 1234567890
        code = pyotp.TOTP(secret).at(timestamp)

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertFalse(manager.enable_totp(user_id, secret, code, "invalid-token"))

            token = manager.unlock_profile(user_id, "Primary-123")

            self.assertFalse(manager.enable_totp(user_id, secret, "invalid", token))

            self.assertFalse(manager.enable_totp(user_id, "INVALID", code, token))

            manager.revoke_profile_unlock(token)

            self.assertFalse(manager.enable_totp(user_id, secret, code, token))

        self.assertFalse(manager.is_totp_enabled(user_id))

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_totp_login_enforcement(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        authenticator = pyotp.TOTP(secret)
        code = authenticator.at(timestamp)

        with patch.object(db, "unix_time", return_value=timestamp):
            # A correct TOTP code cannot bypass
            # an incorrect primary password.
            self.assertIsNone(manager.authenticate("totpuser", "Incorrect", totp_code=code))

            # Password-only authentication is blocked.
            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "Primary-123")

            # No successful login has occurred.
            self.assertIsNone(manager.get_user_by_id(user_id)["last_login_at"])

            self.assertIsNone(manager.authenticate("totpuser", "Primary-123", totp_code="invalid"))

            user = manager.authenticate("totpuser", "Primary-123", totp_code=code)

            self.assertIsNotNone(user)
            self.assertEqual(user["id"], user_id)

            self.assertNotIn("password_hash", user)
            self.assertNotIn("protected_secret", user)

            # The same TOTP interval cannot be reused.
            self.assertIsNone(manager.authenticate("totpuser", "Primary-123", totp_code=code))

        with manager._connect() as connection:
            events = connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE user_id = ?
                AND event_type = 'LOGIN'
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(events, 1)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_device_trust_login(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        code = pyotp.TOTP(secret).at(timestamp)

        with patch.object(db, "unix_time", return_value=timestamp):
            # Trust cannot be created using only a password.
            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "Primary-123", remember_device=True)

            self.assertIsNone(manager.device_trust_expires(user_id))

            self.assertIsNone(
                manager.authenticate(
                    "totpuser", "Primary-123", totp_code="invalid", remember_device=True
                )
            )

            self.assertIsNone(manager.device_trust_expires(user_id))

            user = manager.authenticate(
                "totpuser", "Primary-123", totp_code=code, remember_device=True
            )

            self.assertIsNotNone(user)

            expires = manager.device_trust_expires(user_id)

            self.assertEqual(expires, timestamp + db.TRUSTED_DEVICE_SECONDS)

            restarted = db.DatabaseManager(manager.database_path)

            self.assertIsNotNone(restarted.authenticate("totpuser", "Primary-123"))

            self.assertIsNone(restarted.authenticate("totpuser", "Incorrect"))

            # Trust must not override a supplied invalid code.
            self.assertIsNone(
                restarted.authenticate("totpuser", "Primary-123", totp_code="invalid")
            )

            self.assertEqual(restarted.device_trust_expires(user_id), expires)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_device_trust_expiration(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        expires = timestamp + db.TRUSTED_DEVICE_SECONDS

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser",
                    "Primary-123",
                    totp_code=pyotp.TOTP(secret).at(timestamp),
                    remember_device=True,
                )
            )

        with patch.object(db, "unix_time", return_value=expires - 1):
            self.assertIsNotNone(manager.authenticate("totpuser", "Primary-123"))

            self.assertEqual(manager.device_trust_expires(user_id), expires)

        with patch.object(db, "unix_time", return_value=expires):
            self.assertIsNone(manager.device_trust_expires(user_id))

            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "Primary-123")

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_device_trust_revocation(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser",
                    "Primary-123",
                    totp_code=pyotp.TOTP(secret).at(timestamp),
                    remember_device=True,
                )
            )

            self.assertFalse(manager.revoke_device_trust(user_id, "invalid-token"))

            self.assertIsNotNone(manager.device_trust_expires(user_id))

            token = manager.unlock_profile(user_id, "Primary-123")

            self.assertTrue(manager.revoke_device_trust(user_id, token))

            self.assertIsNone(manager.device_trust_expires(user_id))

            self.assertTrue(manager.is_totp_enabled(user_id))

            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "Primary-123")

            manager.revoke_profile_unlock(token)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_device_trust_security(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser",
                    "Primary-123",
                    totp_code=pyotp.TOTP(secret).at(timestamp),
                    remember_device=True,
                )
            )

            path = manager._device_token_path(user_id)
            original = path.read_bytes()

            # Missing device token.
            path.unlink()

            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "Primary-123")

            # Corrupted device token.
            path.write_bytes(b"invalid-token")

            self.assertIsNone(manager.device_trust_expires(user_id))

            # Original token restores valid trust.
            path.write_bytes(original)

            self.assertIsNotNone(manager.device_trust_expires(user_id))

            with patch.object(db, "unix_time", return_value=timestamp + 30):
                self.assertTrue(
                    manager.change_password(
                        user_id,
                        "Primary-123",
                        "NewPrimary-789",
                        totp_code=pyotp.TOTP(secret).at(timestamp + 30),
                    )
                )

            self.assertIsNone(manager.device_trust_expires(user_id))

            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "NewPrimary-789")

        with manager._connect() as connection:
            remaining = connection.execute(
                """
                SELECT COUNT(*)
                FROM trusted_devices
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(remaining, 0)

    def test_totp_login_dialog_device_checkbox(self):
        dialog = gui.TOTPLoginDialog()

        try:
            self.assertTrue(hasattr(dialog, "remember_device"))

            self.assertFalse(dialog.remember_device.isChecked())

            dialog.remember_device.setChecked(True)

            self.assertTrue(dialog.remember_device.isChecked())

            dialog.code_input.setText("123456")
            dialog._submit()

            self.assertEqual(dialog.code, "123456")

            self.assertTrue(dialog.remember_device.isChecked())

        finally:
            dialog.close()
            dialog.deleteLater()

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_recovery_codes_generation(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        authenticator = pyotp.TOTP(secret)

        token = manager.unlock_profile(user_id, "Primary-123")

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertIsNone(
                manager.regenerate_recovery_codes(
                    user_id, authenticator.at(timestamp), "invalid-token"
                )
            )

            self.assertIsNone(manager.regenerate_recovery_codes(user_id, "invalid", token))

            codes = manager.regenerate_recovery_codes(user_id, authenticator.at(timestamp), token)

        self.assertIsNotNone(codes)
        self.assertEqual(len(codes), 8)
        self.assertEqual(len(set(codes)), 8)

        self.assertEqual(manager.recovery_codes_remaining(user_id), 8)

        with manager._connect() as connection:
            rows = connection.execute(
                """
                SELECT code_hash
                FROM recovery_codes
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchall()

        stored = {bytes(row["code_hash"]) for row in rows}

        self.assertEqual(stored, {crypto.hash_recovery_code(user_id, code) for code in codes})

        self.assertTrue(all(len(value) == 32 for value in stored))

        # Regeneration must invalidate every old code.
        with patch.object(db, "unix_time", return_value=timestamp + 30):
            replacements = manager.regenerate_recovery_codes(
                user_id, authenticator.at(timestamp + 30), token
            )

            self.assertIsNotNone(replacements)

            self.assertIsNone(
                manager.authenticate("totpuser", "Primary-123", recovery_code=codes[0])
            )

        self.assertEqual(manager.recovery_codes_remaining(user_id), 8)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_recovery_code_login(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        authenticator = pyotp.TOTP(secret)

        token = manager.unlock_profile(user_id, "Primary-123")

        with patch.object(db, "unix_time", return_value=timestamp):
            codes = manager.regenerate_recovery_codes(user_id, authenticator.at(timestamp), token)

        with patch.object(db, "unix_time", return_value=timestamp + 30):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser",
                    "Primary-123",
                    totp_code=authenticator.at(timestamp + 30),
                    remember_device=True,
                )
            )

            self.assertIsNotNone(manager.device_trust_expires(user_id))

            # Wrong primary password cannot consume a code.
            self.assertIsNone(manager.authenticate("totpuser", "Incorrect", recovery_code=codes[0]))

            self.assertEqual(manager.recovery_codes_remaining(user_id), 8)

            # Recovery login cannot establish device trust.
            self.assertIsNone(
                manager.authenticate(
                    "totpuser", "Primary-123", recovery_code=codes[0], remember_device=True
                )
            )

            user = manager.authenticate("totpuser", "Primary-123", recovery_code=codes[0])

            self.assertIsNotNone(user)
            self.assertEqual(user["id"], user_id)

            self.assertEqual(manager.recovery_codes_remaining(user_id), 7)

            self.assertIsNone(manager.device_trust_expires(user_id))

            self.assertTrue(manager.is_totp_enabled(user_id))

            restarted = db.DatabaseManager(manager.database_path)

            # Used codes remain invalid after restarting.
            self.assertIsNone(
                restarted.authenticate("totpuser", "Primary-123", recovery_code=codes[0])
            )

            with self.assertRaises(db.TOTPRequired):
                restarted.authenticate("totpuser", "Primary-123")

            self.assertIsNotNone(
                restarted.authenticate("totpuser", "Primary-123", recovery_code=codes[1].lower())
            )

            self.assertEqual(restarted.recovery_codes_remaining(user_id), 6)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_recovery_code_shared_lockout(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        authenticator = pyotp.TOTP(secret)

        token = manager.unlock_profile(user_id, "Primary-123")

        with patch.object(db, "unix_time", return_value=timestamp):
            codes = manager.regenerate_recovery_codes(user_id, authenticator.at(timestamp), token)

        current = timestamp + 30

        with patch.object(db, "unix_time", return_value=current):
            for attempt in range(db.TOTP_MAX_ATTEMPTS):
                if attempt % 2 == 0:
                    result = manager.authenticate(
                        "totpuser", "Primary-123", recovery_code="invalid"
                    )

                else:
                    result = manager.authenticate("totpuser", "Primary-123", totp_code="invalid")

                self.assertIsNone(result)

            # Both second-factor methods are now locked.
            self.assertIsNone(
                manager.authenticate("totpuser", "Primary-123", recovery_code=codes[0])
            )

            self.assertIsNone(
                manager.authenticate("totpuser", "Primary-123", totp_code=authenticator.at(current))
            )

            self.assertEqual(manager.recovery_codes_remaining(user_id), 8)

        later = current + db.TOTP_LOCKOUT_SECONDS

        with patch.object(db, "unix_time", return_value=later):
            self.assertIsNotNone(
                manager.authenticate("totpuser", "Primary-123", recovery_code=codes[0])
            )

            self.assertEqual(manager.recovery_codes_remaining(user_id), 7)

    def test_recovery_login_dialog_mode(self):
        dialog = gui.TOTPLoginDialog()

        try:
            self.assertFalse(dialog.recovery_mode.isChecked())

            self.assertEqual(dialog.code_input.maxLength(), 6)

            dialog.remember_device.setChecked(True)
            dialog.recovery_mode.setChecked(True)

            self.assertFalse(dialog.remember_device.isChecked())

            self.assertFalse(dialog.remember_device.isEnabled())

            self.assertEqual(dialog.code_input.maxLength(), 35)

            dialog.recovery_mode.setChecked(False)

            self.assertTrue(dialog.remember_device.isEnabled())

            self.assertEqual(dialog.code_input.maxLength(), 6)

            dialog.recovery_mode.setChecked(True)

            code = "A7F2C019-8B42E6D1-3C90FA27-5D18E4B6"

            dialog.code_input.setText(code)
            dialog._submit()

            self.assertEqual(dialog.code, code.replace("-", ""))

        finally:
            dialog.close()
            dialog.deleteLater()

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_totp_protected_email_change(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        authenticator = pyotp.TOTP(secret)

        original_email = manager.get_user_by_id(user_id)["email"]

        token = manager.unlock_profile(user_id, "Primary-123")

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser",
                    "Primary-123",
                    totp_code=authenticator.at(timestamp),
                    remember_device=True,
                )
            )

        current = timestamp + 30
        valid_code = authenticator.at(current)

        with patch.object(db, "unix_time", return_value=current):
            self.assertIsNotNone(manager.device_trust_expires(user_id))

            # Invalid settings authorization.
            self.assertIsNone(
                manager.change_email(user_id, "updated@example.test", valid_code, "invalid-token")
            )

            # Device trust cannot replace TOTP.
            self.assertIsNone(manager.change_email(user_id, "updated@example.test", None, token))

            # Incorrect TOTP.
            self.assertIsNone(
                manager.change_email(user_id, "updated@example.test", "invalid", token)
            )

            self.assertEqual(manager.get_user_by_id(user_id)["email"], original_email)

            # Invalid email must not consume the code.
            with self.assertRaises(db.ValidationError):
                manager.change_email(user_id, "invalid-email", valid_code, token)

            # Duplicate address must be rejected.
            other = manager.create_user(
                first_name="Other",
                last_name="User",
                username="otheruser",
                email="other@example.test",
                password="Primary-123",
            )

            with self.assertRaises(db.DuplicateUserError):
                manager.change_email(user_id, other["email"], valid_code, token)

            self.assertEqual(
                manager.change_email(user_id, "updated@example.test", valid_code, token),
                "updated@example.test",
            )

            self.assertEqual(manager.get_user_by_id(user_id)["email"], "updated@example.test")

            # Successful modification revokes trust.
            self.assertIsNone(manager.device_trust_expires(user_id))

            # The same code cannot authorize another change.
            self.assertIsNone(
                manager.change_email(user_id, "another@example.test", valid_code, token)
            )

        self.assertEqual(manager.get_user_by_id(user_id)["email"], "updated@example.test")

        with manager._connect() as connection:
            events = connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE user_id = ?
                AND event_type = 'EMAIL_CHANGED'
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(events, 1)

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_totp_protected_password_change(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        authenticator = pyotp.TOTP(secret)
        code = authenticator.at(timestamp)

        with patch.object(db, "unix_time", return_value=timestamp):
            # Missing TOTP.
            self.assertFalse(manager.change_password(user_id, "Primary-123", "NewPrimary-789"))

            # Incorrect TOTP.
            self.assertFalse(
                manager.change_password(
                    user_id, "Primary-123", "NewPrimary-789", totp_code="invalid"
                )
            )

            # Incorrect primary password.
            self.assertFalse(
                manager.change_password(user_id, "Incorrect", "NewPrimary-789", totp_code=code)
            )

            # Both credentials must be correct.
            self.assertTrue(
                manager.change_password(user_id, "Primary-123", "NewPrimary-789", totp_code=code)
            )

            self.assertIsNone(manager.authenticate("totpuser", "Primary-123"))

            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "NewPrimary-789")

            self.assertIsNone(manager.authenticate("totpuser", "NewPrimary-789", totp_code=code))

        with patch.object(db, "unix_time", return_value=timestamp + 30):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser", "NewPrimary-789", totp_code=authenticator.at(timestamp + 30)
                )
            )

        self.assertTrue(manager.is_totp_enabled(user_id))

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_authenticator_replacement(self):
        import pyotp

        manager, user_id, old_secret = self.make_totp_test_account()

        timestamp = 1234567890
        old_auth = pyotp.TOTP(old_secret)

        token = manager.unlock_profile(user_id, "Primary-123")

        with patch.object(db, "unix_time", return_value=timestamp):
            old_codes = manager.regenerate_recovery_codes(user_id, old_auth.at(timestamp), token)

        with patch.object(db, "unix_time", return_value=timestamp + 30):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser",
                    "Primary-123",
                    totp_code=old_auth.at(timestamp + 30),
                    remember_device=True,
                )
            )

        current = timestamp + 60

        new_secret = crypto.generate_totp_secret()
        new_auth = pyotp.TOTP(new_secret)

        with patch.object(db, "unix_time", return_value=current):
            self.assertIsNotNone(manager.device_trust_expires(user_id))

            new_codes = manager.replace_totp(
                user_id, new_secret, new_auth.at(current), token, old_totp_code=old_auth.at(current)
            )

            self.assertIsNotNone(new_codes)
            self.assertEqual(len(new_codes), 8)

            self.assertTrue(set(old_codes).isdisjoint(new_codes))

            self.assertTrue(manager.is_totp_enabled(user_id))

            self.assertIsNone(manager.device_trust_expires(user_id))

            self.assertEqual(manager.recovery_codes_remaining(user_id), 8)

            self.assertIsNone(
                manager.authenticate("totpuser", "Primary-123", recovery_code=old_codes[0])
            )

            with self.assertRaises(db.TOTPRequired):
                manager.authenticate("totpuser", "Primary-123")

            # The replacement confirmation code
            # must not be reusable.
            self.assertIsNone(
                manager.authenticate("totpuser", "Primary-123", totp_code=new_auth.at(current))
            )

        with manager._connect() as connection:
            row = connection.execute(
                """
                SELECT protected_secret
                FROM user_totp
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

        self.assertEqual(crypto.unprotect_totp_secret(user_id, row["protected_secret"]), new_secret)

        with patch.object(db, "unix_time", return_value=current + 30):
            self.assertIsNotNone(
                manager.authenticate("totpuser", "Primary-123", totp_code=new_auth.at(current + 30))
            )

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_authenticator_replacement_recovery(self):
        import pyotp

        manager, user_id, old_secret = self.make_totp_test_account()

        timestamp = 1234567890
        old_auth = pyotp.TOTP(old_secret)

        token = manager.unlock_profile(user_id, "Primary-123")

        with patch.object(db, "unix_time", return_value=timestamp):
            old_codes = manager.regenerate_recovery_codes(user_id, old_auth.at(timestamp), token)

        new_secret = crypto.generate_totp_secret()
        new_auth = pyotp.TOTP(new_secret)

        current = timestamp + 30

        with patch.object(db, "unix_time", return_value=current):
            # Invalid new code must not consume
            # an unused recovery code.
            self.assertIsNone(
                manager.replace_totp(
                    user_id, new_secret, "invalid", token, recovery_code=old_codes[0]
                )
            )

            self.assertEqual(manager.recovery_codes_remaining(user_id), 8)

            new_codes = manager.replace_totp(
                user_id, new_secret, new_auth.at(current), token, recovery_code=old_codes[0]
            )

            self.assertIsNotNone(new_codes)

            self.assertEqual(manager.recovery_codes_remaining(user_id), 8)

            # Previously unused recovery codes
            # must also become invalid.
            self.assertIsNone(
                manager.authenticate("totpuser", "Primary-123", recovery_code=old_codes[1])
            )

            self.assertIsNotNone(
                manager.authenticate("totpuser", "Primary-123", recovery_code=new_codes[0])
            )

            self.assertEqual(manager.recovery_codes_remaining(user_id), 7)

        with patch.object(db, "unix_time", return_value=current + 30):
            self.assertIsNotNone(
                manager.authenticate("totpuser", "Primary-123", totp_code=new_auth.at(current + 30))
            )

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_authenticator_replacement_rejections(self):
        import pyotp

        manager, user_id, old_secret = self.make_totp_test_account()

        timestamp = 1234567890
        old_auth = pyotp.TOTP(old_secret)

        token = manager.unlock_profile(user_id, "Primary-123")

        new_secret = crypto.generate_totp_secret()

        new_code = pyotp.TOTP(new_secret).at(timestamp)

        old_code = old_auth.at(timestamp)

        with patch.object(db, "unix_time", return_value=timestamp):
            self.assertIsNone(
                manager.replace_totp(
                    user_id, new_secret, new_code, "invalid-token", old_totp_code=old_code
                )
            )

            self.assertIsNone(manager.replace_totp(user_id, new_secret, new_code, token))

            self.assertIsNone(
                manager.replace_totp(
                    user_id,
                    new_secret,
                    new_code,
                    token,
                    old_totp_code=old_code,
                    recovery_code="invalid",
                )
            )

            self.assertIsNone(
                manager.replace_totp(user_id, new_secret, new_code, token, old_totp_code="invalid")
            )

            self.assertIsNone(
                manager.replace_totp(user_id, new_secret, "invalid", token, old_totp_code=old_code)
            )

            # Failed replacements must preserve
            # the original authenticator.
            self.assertIsNotNone(
                manager.authenticate("totpuser", "Primary-123", totp_code=old_code)
            )

        with manager._connect() as connection:
            row = connection.execute(
                """
                SELECT protected_secret
                FROM user_totp
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

            events = connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE user_id = ?
                AND event_type = 'TOTP_REPLACED'
                """,
                (user_id,),
            ).fetchone()[0]

        self.assertEqual(crypto.unprotect_totp_secret(user_id, row["protected_secret"]), old_secret)

        self.assertEqual(events, 0)

    def test_authenticator_replacement_dialog(self):
        dialog = gui.TOTPReplacementDialog(
            database=Mock(),
            current_user={"id": 1, "username": "testuser"},
            unlock_token="test-token",
        )

        try:
            self.assertFalse(dialog.use_recovery_checkbox.isChecked())

            self.assertEqual(dialog.old_factor_input.maxLength(), 6)

            dialog.old_factor_input.setText("123456")

            dialog.use_recovery_checkbox.setChecked(True)

            self.assertEqual(dialog.old_factor_input.maxLength(), 35)

            self.assertEqual(dialog.old_factor_input.text(), "")

            dialog.use_recovery_checkbox.setChecked(False)

            self.assertEqual(dialog.old_factor_input.maxLength(), 6)

            self.assertEqual(dialog.code_input.maxLength(), 6)

            self.assertIsNotNone(dialog.scroll_area)

        finally:
            dialog.reject()
            dialog.deleteLater()

    @unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
    def test_secondary_password_removal_migration(self):
        import pyotp

        manager, user_id, secret = self.make_totp_test_account()

        timestamp = 1234567890
        authenticator = pyotp.TOTP(secret)

        token = manager.unlock_profile(user_id, "Primary-123")

        with patch.object(db, "unix_time", return_value=timestamp):
            recovery_codes = manager.regenerate_recovery_codes(
                user_id, authenticator.at(timestamp), token
            )

        # Consume one code first, then establish trust. The two states must
        # coexist in the old database before it is opened by the migration.
        self.assertIsNotNone(
            manager.authenticate("totpuser", "Primary-123", recovery_code=recovery_codes[-1])
        )

        current = timestamp + 30

        with patch.object(db, "unix_time", return_value=current):
            self.assertIsNotNone(
                manager.authenticate(
                    "totpuser",
                    "Primary-123",
                    totp_code=authenticator.at(current),
                    remember_device=True,
                )
            )

        manager.record_report(
            user_id=user_id,
            file_name="report_migration.txt",
            video_source="video.mp4",
            person_count=1,
            encrypted=True,
        )

        manager.record_incident(user_id, "FIXTURE", "Migration integrity check")
        with patch.object(db, "unix_time", return_value=current):
            self.assertFalse(manager.verify_totp(user_id, authenticator.at(current)))

        def snapshot(connection):
            tables = (
                "activity_logs",
                "incidents",
                "reports",
                "user_totp",
                "trusted_devices",
                "recovery_codes",
                "sqlite_sequence",
            )
            rows = {
                name: list(map(tuple, connection.execute(f"SELECT * FROM {name} ORDER BY rowid")))
                for name in tables
            }
            rows["users"] = list(
                map(
                    tuple,
                    connection.execute(
                        "SELECT id, first_name, last_name, username, email, password_hash, "
                        "password_salt, is_approved, created_at, last_login_at FROM users ORDER BY id"
                    ),
                )
            )
            return rows

        token_file = manager._device_token_path(user_id)
        token_before = token_file.read_bytes()
        # Simulate the obsolete database columns.
        with manager._connect() as connection:
            connection.execute(
                """
                ALTER TABLE users
                ADD COLUMN secondary_password_hash
                BLOB NOT NULL DEFAULT X'00'
                """
            )

            connection.execute(
                """
                ALTER TABLE users
                ADD COLUMN secondary_password_salt
                BLOB NOT NULL DEFAULT X'00'
                """
            )

            before = snapshot(connection)

        # Reopening the database triggers migration.
        migrated = db.DatabaseManager(manager.database_path)

        # Check both the first migration and a second run, before any login
        # changes last_login_at, counters, audit entries, codes, or trust.
        for _ in range(2):
            with migrated._connect() as connection:
                self.assertEqual(snapshot(connection), before)
                self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(token_file.read_bytes(), token_before)
            migrated.initialize()

        with migrated._connect() as connection:
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(users)").fetchall()
            }

            self.assertNotIn("secondary_password_hash", columns)

            self.assertNotIn("secondary_password_salt", columns)

            self.assertIn("password_hash", columns)
            self.assertIn("password_salt", columns)

            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])

        self.assertEqual(migrated.get_user_by_id(user_id)["username"], "totpuser")

        self.assertTrue(migrated.owns_report(user_id, "report_migration.txt"))

        self.assertTrue(migrated.is_totp_enabled(user_id))

        self.assertEqual(migrated.recovery_codes_remaining(user_id), 7)

        with patch.object(db, "unix_time", return_value=current):
            self.assertIsNotNone(migrated.device_trust_expires(user_id))

            self.assertIsNotNone(migrated.authenticate("totpuser", "Primary-123"))

            self.assertIsNotNone(
                migrated.authenticate("totpuser", "Primary-123", recovery_code=recovery_codes[0])
            )

        self.assertEqual(migrated.recovery_codes_remaining(user_id), 6)

        self.assertIsNone(
            migrated.authenticate("totpuser", "Primary-123", recovery_code=recovery_codes[-1])
        )

        reopened = db.DatabaseManager(manager.database_path)
        self.assertTrue(reopened.is_totp_enabled(user_id))

    def test_migration_rolls_back_schema_changes_on_integrity_error(self):
        path = self.directory / "inconsistent.db"
        db.DatabaseManager(path)
        # An older file with a pre-existing integrity error: initialization
        # must surface it without partially changing that file's schema.
        with sqlite3.connect(path) as con:
            con.execute("ALTER TABLE users ADD COLUMN secondary_password_hash BLOB")
            con.execute("ALTER TABLE users ADD COLUMN secondary_password_salt BLOB")
            con.execute("DROP INDEX idx_reports_user_time")
            con.execute(
                "INSERT INTO activity_logs(user_id,event_type,event_time) "
                "VALUES(123, 'fixture', '2000-01-01')"
            )
            before = list(con.iterdump())
        con.close()
        with self.assertRaisesRegex(db.DatabaseError, "integrity"):
            db.DatabaseManager(path)
        with sqlite3.connect(path) as con:
            self.assertEqual(list(con.iterdump()), before)
        con.close()

    def test_removed_credential_cannot_authorize(self):
        manager = db.DatabaseManager(self.directory / "legacy.db")
        user = manager.create_user(
            first_name="Test",
            last_name="User",
            username="legacy",
            email="legacy@example.test",
            password="Primary-123",
        )
        obsolete = "Retired-test-credential"
        salt, digest = manager._hash_password(obsolete)
        with manager._connect() as con:
            con.execute("ALTER TABLE users ADD COLUMN secondary_password_hash BLOB")
            con.execute("ALTER TABLE users ADD COLUMN secondary_password_salt BLOB")
            con.execute(
                "UPDATE users SET secondary_password_hash=?, secondary_password_salt=?",
                (digest, salt),
            )
        migrated = db.DatabaseManager(manager.database_path)
        self.assertIsNone(migrated.authenticate("legacy", obsolete))
        self.assertIsNone(migrated.unlock_profile(user["id"], obsolete))
        self.assertFalse(migrated.change_password(user["id"], obsolete, "Another-primary"))
        self.assertEqual(migrated.authenticate("legacy", "Primary-123")["id"], user["id"])

    def test_viewer_rejects_another_accounts_report_before_opening(self):
        manager = db.DatabaseManager(self.directory / "accounts.db")
        accounts = [
            manager.create_user(
                first_name="Test",
                last_name="User",
                username=name,
                email=f"{name}@example.test",
                password="Primary-123",
            )
            for name in ("owner", "visitor")
        ]
        report = Path(reporting.ReportGenerator(self.directory).save([], "test.mp4"))
        manager.record_report(
            user_id=accounts[0]["id"],
            file_name=report.name,
            video_source="test.mp4",
            person_count=0,
        )
        # A logged-out visitor would fail even if the ownership check were missing.
        visitor = manager.authenticate("visitor", "Primary-123")
        self.assertTrue(manager.session_is_current(visitor["id"]))
        window = SimpleNamespace(current_user=visitor, database=manager, result_windows=[])
        with (
            patch.object(gui, "REPORT_DIRECTORY", self.directory),
            patch.object(QMessageBox, "warning") as warn,
            patch.object(gui, "ResultsViewer") as viewer,
        ):
            gui.FaceGUI.open_results_window(window, report)
        warn.assert_called_once()
        viewer.assert_not_called()
        self.assertEqual(window.result_windows, [])

    def test_theme_validation_and_contrast(self):
        import ui_theme

        self.assertEqual(ui_theme.normalize_theme(None), ui_theme.DEFAULT_THEME)

        custom = ui_theme.normalize_theme(
            {"background": "#FFFFFF", "primary": "invalid", "unknown": "#000000"}
        )

        self.assertEqual(custom["background"], "#ffffff")

        self.assertEqual(custom["primary"], ui_theme.DEFAULT_THEME["primary"])

        self.assertNotIn("unknown", custom)

        self.assertEqual(ui_theme.foreground("#000000"), "#ffffff")

        self.assertEqual(ui_theme.foreground("#ffffff"), "#000000")

        stylesheet = ui_theme.build_stylesheet(custom)

        self.assertIn("#ffffff", stylesheet)
        self.assertIn("QPushButton", stylesheet)
        self.assertIn("QTableView", stylesheet)

    def test_theme_persistence(self):
        from PyQt6.QtCore import QSettings

        import ui_theme

        settings = QSettings(str(self.directory / "theme.ini"), QSettings.Format.IniFormat)

        self.assertEqual(ui_theme.load_theme(settings), ui_theme.DEFAULT_THEME)

        custom = ui_theme.DEFAULT_THEME.copy()
        custom["background"] = "#202020"
        custom["primary"] = "#7c3aed"

        ui_theme.save_theme(custom, settings)

        reopened = QSettings(str(self.directory / "theme.ini"), QSettings.Format.IniFormat)

        self.assertEqual(ui_theme.load_theme(reopened), custom)

        reopened.setValue(ui_theme.THEME_SETTINGS_KEY, "invalid json")

        self.assertEqual(ui_theme.load_theme(reopened), ui_theme.DEFAULT_THEME)

    def test_appearance_preview_cancel_and_save(self):
        from PyQt6.QtCore import QSettings
        from PyQt6.QtGui import QColor
        from PyQt6.QtWidgets import QColorDialog

        import ui_theme

        settings = QSettings(str(self.directory / "appearance.ini"), QSettings.Format.IniFormat)

        original = ui_theme.ensure_theme()

        dialog = ui_theme.AppearanceDialog(settings=settings)

        second = None

        try:
            with patch.object(QColorDialog, "getColor", return_value=QColor("#7c3aed")):
                dialog._choose_colour("primary")

            self.assertEqual(ui_theme.ensure_theme()["primary"], "#7c3aed")

            dialog.reject()

            self.assertEqual(ui_theme.ensure_theme(), original)

            second = ui_theme.AppearanceDialog(settings=settings)

            with patch.object(QColorDialog, "getColor", return_value=QColor("#0f766e")):
                second._choose_colour("primary")

            second._save()

            self.assertEqual(ui_theme.load_theme(settings)["primary"], "#0f766e")

        finally:
            dialog.deleteLater()

            if second is not None:
                second.deleteLater()

            ui_theme.apply_theme(original)

    def test_redesigned_workspace_report_search(self):
        manager = db.DatabaseManager(self.directory / "workspace.db")

        user = manager.create_user(
            first_name="Workspace",
            last_name="Test",
            username="workspaceuser",
            email="workspace@example.test",
            password="Primary-123",
        )

        other = manager.create_user(
            first_name="Another",
            last_name="User",
            username="anotheruser",
            email="another@example.test",
            password="Primary-123",
        )

        directory = self.directory / "reports"
        directory.mkdir()

        for filename, video, owner in (
            ("report_first.txt", "first_video.mp4", user["id"]),
            ("report_second.txt", "second_video.mp4", user["id"]),
            ("report_private.txt", "private_video.mp4", other["id"]),
        ):
            path = directory / filename

            path.write_text("Test report", encoding="utf-8")

            manager.record_report(
                user_id=owner,
                file_name=filename,
                video_source=video,
                person_count=1,
                encrypted=False,
            )

        with patch.object(gui, "REPORT_DIRECTORY", directory):
            window = gui.FaceGUI(database=manager, current_user=user)

            try:
                self.assertEqual(window.workspace_tabs.count(), 2)

                self.assertEqual(window.workspace_tabs.tabText(1), "Report History")

                self.assertEqual(window.history_button.text(), "Extended Search")

                # Only this user's reports are listed.
                self.assertEqual(window.report_model.rowCount(), 2)

                window.report_search.setText("first_video")

                window.refresh_reports()

                self.assertEqual(window.report_model.rowCount(), 1)

                self.assertTrue(window.report_combo.currentData().endswith("report_first.txt"))

                window.clear_report_search()

                self.assertEqual(window.report_model.rowCount(), 2)

                window.report_search.setText("private_video")

                window.refresh_reports()

                self.assertEqual(window.report_model.rowCount(), 0)

                self.assertIsNone(window.report_combo.currentData())

                self.assertFalse(window.preview_button.isEnabled())

                window.clear_report_search()

                window.set_running(True)

                self.assertFalse(window.history_button.isEnabled())

                self.assertFalse(window.report_table.isEnabled())

                self.assertFalse(window.appearance_button.isEnabled())

                window.set_running(False)

                self.assertTrue(window.history_button.isEnabled())

            finally:
                window.close()
                window.deleteLater()


T0 = 1800000000
OLD = "Original-123"
NEW = "Changed-456"


class TempDatabase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manager = db.DatabaseManager(self.root / "accounts.db")

    def account(self, name):
        return self.manager.create_user(
            first_name="Test",
            last_name="User",
            username=name,
            email=f"{name}@example.test",
            password=OLD,
        )["id"]

    def rows(self, sql, args=()):
        with self.manager._connect() as con:
            return [tuple(row) for row in con.execute(sql, args)]

    def register_report(self, owner, source="original.mp4"):
        self.manager.record_report(
            user_id=owner, file_name="report_fixed.txt", video_source=source, person_count=1
        )


class PasswordRecoveryTests(TempDatabase):
    def setUp(self):
        super().setUp()
        clock = patch.object(db, "unix_time", return_value=T0)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.uid, self.auth, self.codes = self.enroll("alice")
        self.clock.return_value = T0 + 60

    def enroll(self, name):
        uid = self.account(name)
        token = self.manager.unlock_profile(uid, OLD)
        auth = pyotp.TOTP(security.generate_totp_secret())
        self.clock.return_value = T0
        self.assertTrue(self.manager.enable_totp(uid, auth.secret, auth.at(T0), token))
        self.clock.return_value = T0 + 30
        token = self.manager.unlock_profile(uid, OLD)
        codes = self.manager.regenerate_recovery_codes(uid, auth.at(T0 + 30), token)
        self.assertEqual(len(codes), 8)
        return uid, auth, codes

    def recover(self, **overrides):
        args = dict(
            username="alice",
            totp_code=self.auth.at(self.clock.return_value),
            recovery_code=self.codes[0],
            new_password=NEW,
        )
        args.update(overrides)
        return self.manager.recover_password(**args)

    def state(self):
        return {
            t: self.rows(f"SELECT * FROM {t} ORDER BY rowid")
            for t in (
                "users",
                "reports",
                "trusted_devices",
                "user_totp",
                "recovery_codes",
                "activity_logs",
                "incidents",
            )
        }

    def test_reset_preserves_identity_ownership_and_factors(self):
        self.register_report(self.uid)
        before = self.manager.get_user_by_username("alice", include_credentials=True)
        secret = self.rows("SELECT protected_secret, enabled_at FROM user_totp")
        codes = self.rows("SELECT code_hash, used_at FROM recovery_codes ORDER BY code_hash")
        self.assertTrue(self.recover(username=" ALICE "))
        after = self.manager.get_user_by_username("alice", include_credentials=True)
        for key in ("password_hash", "password_salt"):
            self.assertNotEqual(before.pop(key), after.pop(key))
        self.assertEqual(before, after)
        self.assertTrue(self.manager.owns_report(self.uid, "report_fixed.txt"))
        self.assertEqual(secret, self.rows("SELECT protected_secret, enabled_at FROM user_totp"))
        updated = self.rows("SELECT code_hash, used_at FROM recovery_codes ORDER BY code_hash")
        changed = [(x, y) for x, y in zip(codes, updated, strict=True) if x != y]
        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0][1][0], security.hash_recovery_code(self.uid, self.codes[0]))
        self.assertIsNotNone(changed[0][1][1])
        self.assertEqual(self.manager.recovery_codes_remaining(self.uid), 7)
        self.assertEqual(
            self.rows(
                "SELECT user_id, details FROM activity_logs WHERE event_type='PASSWORD_RECOVERED'"
            ),
            [(self.uid, "Primary password reset; device trust revoked.")],
        )

    def test_reset_revokes_trust_unlocks_and_requires_fresh_login_after_reopen(self):
        t = self.clock.return_value
        self.assertTrue(
            self.manager.authenticate("alice", OLD, totp_code=self.auth.at(t), remember_device=True)
        )
        self.assertIsNotNone(self.manager.device_trust_expires(self.uid))
        another = db.DatabaseManager(self.manager.database_path)
        tokens = [m.unlock_profile(self.uid, OLD) for m in (self.manager, another)]
        self.clock.return_value += 30
        self.assertTrue(self.recover())
        for manager, token in zip((self.manager, another), tokens, strict=True):
            self.assertIsNone(
                manager.update_profile(
                    self.uid,
                    first_name="New",
                    last_name="User",
                    username="alice",
                    unlock_token=token,
                )
            )
        self.assertIsNone(another.device_trust_expires(self.uid))
        self.assertIsNone(another.authenticate("alice", OLD))
        with self.assertRaises(db.TOTPRequired) as challenge:
            another.authenticate("alice", NEW)
        self.assertTrue(challenge.exception.authenticator_only)
        self.assertIsNone(another.authenticate("alice", NEW, recovery_code=self.codes[1]))
        self.assertIsNone(another.authenticate("alice", NEW, totp_code=self.auth.at(t + 30)))
        self.clock.return_value += 30
        self.assertEqual(
            another.authenticate("alice", NEW, totp_code=self.auth.at(t + 60))["id"], self.uid
        )
        self.assertTrue(another.authenticate("alice", NEW, recovery_code=self.codes[1]))

    def test_bad_or_replayed_totp_preserves_unused_recovery_code(self):
        before = self.state()
        for code in ("invalid", self.auth.at(T0 + 30)):
            self.assertFalse(self.recover(totp_code=code))
        after = self.state()
        for t in ("users", "trusted_devices", "reports", "activity_logs", "recovery_codes"):
            self.assertEqual(before[t], after[t])
        self.assertEqual(self.rows("SELECT failed_attempts FROM user_totp"), [(2,)])
        self.assertTrue(self.recover())

    def test_bad_and_used_recovery_codes_do_not_burn_fresh_totp(self):
        self.assertTrue(self.manager.authenticate("alice", OLD, recovery_code=self.codes[1]))
        before = self.state()
        for code in ("invalid", self.codes[1]):
            self.assertFalse(self.recover(recovery_code=code))
        after = self.state()
        for t in ("users", "reports", "trusted_devices", "recovery_codes", "activity_logs"):
            self.assertEqual(before[t], after[t])
        self.assertEqual(self.rows("SELECT failed_attempts FROM user_totp"), [(2,)])
        self.assertTrue(self.recover())

    def test_unknown_unenrolled_and_unapproved_accounts(self):
        self.account("noauth")
        with self.manager._connect() as con:
            con.execute("UPDATE users SET is_approved=0 WHERE id=?", (self.uid,))
        before = self.state()
        for name in ("nosuch", "noauth", "alice", "alice@example.test"):
            self.assertFalse(self.recover(username=name))
        self.assertEqual(self.state(), before)

    def test_invalid_new_passwords_are_atomic(self):
        before = self.state()
        for pwd in (None, "short", "x" * 101, OLD):
            with self.subTest(length=len(pwd) if pwd else 0), self.assertRaises(db.ValidationError):
                self.recover(new_password=pwd)
        self.assertEqual(self.state(), before)

    def test_codes_are_account_bound(self):
        uid, other, codes = self.enroll("other")
        self.clock.return_value = T0 + 60
        # Independently generated six-digit codes can coincide; choose a different
        # interval for this negative test rather than relying on probability.
        while (
            security.totp_matching_step(
                self.auth.secret,
                other.at(self.clock.return_value),
                timestamp=self.clock.return_value,
            )
            is not None
        ):
            self.clock.return_value += 30
        self.assertFalse(self.recover(totp_code=other.at(self.clock.return_value)))
        self.assertFalse(self.recover(recovery_code=codes[0]))
        self.assertEqual(self.manager.recovery_codes_remaining(uid), 8)
        self.assertEqual(self.manager.recovery_codes_remaining(self.uid), 8)

    def test_shared_factor_lockout_survives_reopen(self):
        self.assertIsNone(self.manager.authenticate("alice", OLD, recovery_code="wrong"))
        self.assertFalse(self.recover(recovery_code="wrong"))
        self.assertFalse(self.recover(recovery_code="wrong"))
        self.manager = db.DatabaseManager(self.manager.database_path)
        self.assertFalse(self.recover())
        self.assertIsNone(
            self.manager.authenticate("alice", OLD, totp_code=self.auth.at(self.clock.return_value))
        )
        self.assertEqual(self.manager.recovery_codes_remaining(self.uid), 8)
        self.clock.return_value += db.TOTP_LOCKOUT_SECONDS + 30
        self.assertTrue(self.recover())

    def test_late_write_error_rolls_back_both_factors_and_password(self):
        self.assertTrue(
            self.manager.authenticate(
                "alice", OLD, totp_code=self.auth.at(self.clock.return_value), remember_device=True
            )
        )
        self.clock.return_value += 30
        token = self.manager.unlock_profile(self.uid, OLD)
        with self.manager._connect() as con:
            con.execute("""CREATE TRIGGER reject_event BEFORE INSERT ON activity_logs
                        WHEN NEW.event_type='PASSWORD_RECOVERED'
                        BEGIN SELECT RAISE(ABORT,'test write fault'); END""")
        before = self.state()
        with self.assertRaises(db.DatabaseError):
            self.recover()
        self.assertEqual(self.state(), before)
        self.assertTrue(self.manager.device_trust_expires(self.uid))
        self.assertIsNotNone(
            self.manager.update_profile(
                self.uid, first_name="Test", last_name="User", username="alice", unlock_token=token
            )
        )
        with self.manager._connect() as con:
            con.execute("DROP TRIGGER reject_event")
        self.assertTrue(self.recover())

    def test_stage68_database_migrates_without_changing_existing_login(self):
        with self.manager._connect() as con:
            con.execute("ALTER TABLE user_totp DROP COLUMN require_totp_login")
        for _ in range(2):
            self.manager = db.DatabaseManager(self.manager.database_path)
        self.assertEqual(self.rows("SELECT require_totp_login FROM user_totp"), [(0,)])
        self.assertEqual(self.rows("PRAGMA foreign_key_check"), [])
        self.assertTrue(self.manager.authenticate("alice", OLD, recovery_code=self.codes[1]))
        self.assertTrue(self.recover())

    def test_forgot_button_dialog_validation_and_return_to_login(self):
        authenticated = Mock()
        window = gui.AuthenticationWindow(self.manager, authenticated)
        self.addCleanup(window.close)
        window.login_username.setText("alice")
        window.login_password.setText("discard this")
        observed = []

        def interact():
            dialog = APP.activeModalWidget()
            try:
                self.assertIsInstance(dialog, gui.PasswordRecoveryDialog)
                self.assertEqual(dialog.username.text(), "alice")
                self.assertTrue(dialog.scroll_area.widgetResizable())
                self.assertTrue(dialog.isSizeGripEnabled())
                dialog.resize(380, 310)
                APP.processEvents()
                self.assertGreater(dialog.scroll_area.verticalScrollBar().maximum(), 0)
                dialog.reset_button.click()
                self.assertIn("six-digit", dialog.feedback.text())
                dialog.totp_code.setText(self.auth.at(self.clock.return_value))
                dialog.recovery_code.setText(self.codes[0])
                dialog.new_password.setText(NEW)
                dialog.confirm_password.setText("different")
                dialog.reset_button.click()
                self.assertIn("match", dialog.feedback.text())
                dialog.show_passwords.click()
                self.assertEqual(dialog.new_password.echoMode(), QLineEdit.EchoMode.Normal)
                self.assertEqual(dialog.recovery_code.echoMode(), QLineEdit.EchoMode.Password)
                self.assertEqual(dialog.totp_code.echoMode(), QLineEdit.EchoMode.Password)
                dialog.confirm_password.setText(NEW)
                dialog.reset_button.click()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertFalse(
                    any(
                        f.text()
                        for f in (
                            dialog.totp_code,
                            dialog.recovery_code,
                            dialog.new_password,
                            dialog.confirm_password,
                        )
                    )
                )
            except BaseException as error:
                observed.append(error)
                if dialog:
                    dialog.reject()

        window.show()
        QTimer.singleShot(0, interact)
        window.forgot_password_button.click()
        if observed:
            raise observed[0]
        self.assertEqual(window.tabs.currentWidget(), window.login_tab)
        self.assertEqual(window.login_password.text(), "")
        self.assertIn("fresh", window.notice_label.text())
        authenticated.assert_not_called()
        self.assertEqual(self.manager.recovery_codes_remaining(self.uid), 7)


class ReportOwnershipTests(TempDatabase):
    def test_same_owner_updates_existing_row(self):
        owner = self.account("owner")
        self.register_report(owner)
        ident = self.rows("SELECT id FROM reports")[0][0]
        self.register_report(owner, "updated.mp4")
        self.assertEqual(
            self.rows("SELECT id,user_id,video_source FROM reports"),
            [(ident, owner, "updated.mp4")],
        )

    def test_conflicts_preserve_all_metadata_and_audit(self):
        owner, visitor = self.account("owner"), self.account("visitor")
        self.register_report(owner)
        before = self.rows("SELECT * FROM reports")
        logs = self.rows("SELECT * FROM activity_logs")
        for other in (visitor, None):
            with self.assertRaises(db.ReportOwnershipError):
                self.register_report(other, "rejected.mp4")
        self.assertEqual(self.rows("SELECT * FROM reports"), before)
        self.assertEqual(self.rows("SELECT * FROM activity_logs"), logs)

    def test_windows_case_alias_cannot_register_a_second_owner(self):
        owner, visitor = self.account("owner"), self.account("visitor")
        self.register_report(owner)
        before = self.rows("SELECT * FROM reports")
        with self.assertRaises(db.ReportOwnershipError):
            self.manager.record_report(
                user_id=visitor,
                file_name="report_FIXED.txt",
                video_source="rejected.mp4",
                person_count=2,
            )
        self.assertEqual(self.rows("SELECT * FROM reports"), before)

    def test_legacy_unowned_cannot_be_claimed(self):
        owner = self.account("owner")
        self.register_report(None)
        before = self.rows("SELECT * FROM reports")
        with self.assertRaises(db.ReportOwnershipError):
            self.register_report(owner)
        self.assertEqual(self.rows("SELECT * FROM reports"), before)
        self.register_report(None, "legacy-update.mp4")
        self.assertEqual(
            self.rows("SELECT user_id, video_source FROM reports"), [(None, "legacy-update.mp4")]
        )

    def test_concurrent_conflict_has_one_winner(self):
        owners = [self.account(name) for name in ("first", "second")]
        barrier = threading.Barrier(2)

        def register(owner):
            barrier.wait(timeout=10)
            try:
                self.register_report(owner, f"{owner}.mp4")
            except db.ReportOwnershipError:
                return None
            return owner

        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(register, owners))
        winners = [owner for owner in result if owner is not None]
        self.assertEqual(len(winners), 1)
        self.assertEqual(
            self.rows("SELECT user_id,video_source FROM reports"),
            [(winners[0], f"{winners[0]}.mp4")],
        )

    def test_file_collision_preserves_original_encrypted_report(self):
        generator = reporting.ReportGenerator(self.root / "reports")
        with (
            patch.object(reporting, "datetime", wraps=datetime) as clock,
            patch.object(reporting, "uuid4", return_value=UUID(int=0)),
        ):
            clock.now.return_value = datetime(2026, 1, 1)
            path = Path(generator.save([], "first.mp4"))
            original = path.read_bytes()
            with self.assertRaises(FileExistsError):
                generator.save([], "second.mp4")
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(path.read_bytes(), original)
        self.assertIn("first.mp4", security.decrypt_report_payload(path)[1])


class InterpretationTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "schema_version": 2,
            "encrypted": True,
            "video": {"name": "private_video.mp4", "directory": "C:/Private"},
            "summary": {
                "people_identified": 1,
                "quality_statistics": {
                    "average_quality": 0.81,
                    "category": "Good",
                    "evaluated": 20,
                    "rejected": 4,
                },
            },
            "people": [
                {
                    "id": 1,
                    "age": 29,
                    "hair_color": "Brown",
                    "hair_color_confidence": 0.92,
                    "glasses": "Glasses",
                    "glasses_confidence": 0.62,
                    "eye_color": "Not visible",
                    "samples_analyzed": 8,
                    "quality_statistics": {"average_quality": 0.81, "category": "Good"},
                    "temporal_analysis": {
                        "first_seen_seconds": 1.0,
                        "last_seen_seconds": 25.5,
                        "visible_duration_seconds": 24.5,
                        "appearance_count": 2,
                        "video_coverage": 0.75,
                    },
                }
            ],
        }

    def make_selection(self, facts, ids):
        import json

        import reporting

        sections = {
            key: {
                "text": ("The available measurements should be interpreted cautiously."),
                "ids": ids,
            }
            for key in reporting.AI_SECTIONS
        }

        response = {"model": reporting.AI_MODEL, "done": True, "response": json.dumps(sections)}

        return reporting.parse_ollama_selection(json.dumps(response).encode("utf-8"), facts)

    def test_interpretation_valid_ai_selection(self):
        import reporting

        facts = reporting.build_interpretation_facts(self.data)

        selection = self.make_selection(facts, [0, 1])

        result = reporting.build_report_interpretation(self.data, selection)

        self.assertEqual(result["method"], "AI-assisted generative summary")

        self.assertEqual(set(result["sections"]), set(reporting.AI_SECTIONS))

        for section in result["sections"].values():
            self.assertEqual(section["ids"], [0, 1])

            self.assertIn("interpreted cautiously", section["text"])

        self.assertEqual(result["details"], facts)

        self.assertEqual(result["model"], reporting.AI_MODEL)

    def test_interpretation_empty_and_legacy(self):
        import reporting

        empty = reporting.build_report_interpretation({"people": []})

        text = reporting.format_report_interpretation(empty)

        self.assertIn("0 reported face track(s)", text)

        legacy = reporting.build_report_interpretation({"people": [{"id": 1, "age": 25}]})

        legacy_text = reporting.format_report_interpretation(legacy)

        self.assertIn("25 years", legacy_text)

        self.assertIn("temporal measurements unavailable", legacy_text)

    def test_interpretation_prompt_data_minimization(self):
        import reporting

        facts = reporting.build_interpretation_facts(self.data)

        request = reporting.build_ollama_request(facts)

        self.assertEqual(request["model"], reporting.AI_MODEL)

        self.assertFalse(request["stream"])

        self.assertNotIn("C:/Private", request["prompt"])

        self.assertNotIn("private_video.mp4", request["prompt"])

        with self.assertRaises(ValueError):
            reporting.build_ollama_request(["A" * 20000])

    def test_interpretation_report_facts(self):
        import reporting

        result = reporting.build_report_interpretation(self.data)

        text = reporting.format_report_interpretation(result)

        self.assertIn("29 years", text)
        self.assertIn("92.0%", text)
        self.assertIn("81.0%", text)
        self.assertIn("62.0%", text)
        self.assertIn("65% interpretation", text)
        self.assertIn("00:00:24.500", text)
        self.assertIn("75.0%", text)
        self.assertIn("Eye colour", text)

        self.assertEqual(result["method"], "Rule-based interpretation")

        self.assertIsNone(result["model"])

    def test_interpretation_rejects_invalid_ai_output(self):
        import reporting

        facts = reporting.build_interpretation_facts(self.data)

        for identifiers in ([], [-1], [999999], [0, 0], [True], ["1"], [1.5]):
            with self.subTest(ids=identifiers):
                with self.assertRaises(ValueError):
                    self.make_selection(facts, identifiers)

        with self.assertRaises(ValueError):
            reporting.parse_ollama_selection(b"not valid JSON", facts)

    def test_interpretation_stale_selection_fallback(self):
        import reporting

        facts = reporting.build_interpretation_facts(self.data)

        selection = self.make_selection(facts, [0, 1])

        self.data["people"][0]["age"] = 40

        result = reporting.build_report_interpretation(self.data, selection)

        self.assertEqual(result["method"], "Rule-based interpretation")

        self.assertEqual(result["sections"], {})

        self.assertTrue(any("40 years" in fact for fact in result["details"]))

    def test_interpretation_extended_quality_diagnostics(self):
        import reporting

        self.data["summary"]["quality_statistics"] = {
            "average_quality": 0.483,
            "category": "Poor",
            "evaluated": 561,
            "rejected": 0,
            "acceptance_rate": 1.0,
            "component_averages": {"sharpness": 0.163, "brightness": 0.585},
            "quality_issues": {"Insufficient sharpness": 556},
            "eye_colour_availability": {"Not determinable": 337},
        }

        result = reporting.build_report_interpretation(self.data)

        text = reporting.format_report_interpretation(result)

        self.assertIn("48.3%", text)
        self.assertIn("mean sharpness 16.3%", text)
        self.assertIn("556 of 561", text)
        self.assertIn("99.1%", text)
        self.assertIn("337 of 561", text)
        self.assertIn("60.1%", text)
        self.assertIn("acceptance rate 100.0%", text)

    def test_interpretation_unsupported_ai_numbers(self):
        import reporting

        facts = reporting.build_interpretation_facts(self.data)

        selection = self.make_selection(facts, [0, 1])

        sections = selection["sections"]

        sections["findings"]["text"] = (
            "The analysis contains 99999 confirmed "
            "individuals with perfect classification accuracy."
        )

        with self.assertRaises(ValueError):
            reporting.validate_generated_sections(sections, facts)

        result = reporting.build_report_interpretation(self.data, selection)

        self.assertEqual(result["method"], "Rule-based interpretation")

        self.assertEqual(result["sections"], {})
        self.assertEqual(result["details"], facts)

    def test_interpretation_all_export_formats(self):
        import copy
        import csv
        import io
        import json

        import reporting

        original = copy.deepcopy(self.data)

        facts = reporting.build_interpretation_facts(self.data)

        selection = self.make_selection(facts, [0, 1])

        for fmt in ("txt", "csv", "json", "html"):
            with self.subTest(format=fmt):
                exported = reporting.render_report_export(
                    self.data,
                    "Original report",
                    fmt,
                    include_interpretation=True,
                    ai_selection=selection,
                )

                text = exported.decode("utf-8-sig")

                self.assertIn("29 years", text)

                if fmt == "json":
                    document = json.loads(text)

                    self.assertIn("interpretation", document)

                    self.assertEqual(document["interpretation"]["model"], reporting.AI_MODEL)

                if fmt == "csv":
                    rows = list(csv.DictReader(io.StringIO(text)))

                    interpretation = json.loads(rows[0]["report.interpretation"])

                    self.assertEqual(interpretation["model"], reporting.AI_MODEL)

        self.assertEqual(self.data, original)

        ordinary = reporting.render_report_export(self.data, "Original report", "txt")

        self.assertEqual(ordinary, b"Original report")


if __name__ == "__main__":
    unittest.main()
