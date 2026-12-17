"""Final acceptance checks. All persistent state is created in TemporaryDirectory."""

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import pyotp
from PyQt6.QtCore import QEvent, QObject, QSettings, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox

import analysis
import database as db
import gui
import reporting
import results_viewer
import security
import ui_theme

APP = QApplication.instance() or QApplication([])
PASSWORD = "Example-primary-123"
NOW = 1800000000


class AccountBoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(gui, "REPORT_DIRECTORY", self.root / "reports"))
        self.path = self.root / "fixture.db"
        self.manager = db.DatabaseManager(self.path)
        self.info = dict(
            username="reader",
            first_name="Test",
            last_name="Person",
            email="test@example.test",
            password=PASSWORD,
        )
        self.user = self.manager.create_user(**self.info)
        self.uid = self.user["id"]

    def login(self):
        return self.manager.authenticate("reader", PASSWORD)

    def test_failed_activity_insert_rolls_back_report_registration(self):
        with self.manager._connect() as con:
            con.execute(
                "CREATE TRIGGER reject_log BEFORE INSERT ON activity_logs "
                "WHEN NEW.event_type='REPORT_GENERATED' "
                "BEGIN SELECT RAISE(ABORT, 'fixture log error'); END"
            )
        with self.assertRaisesRegex(db.DatabaseError, "fixture log error"):
            self.manager.record_report(
                user_id=self.uid,
                file_name="report_fixture.txt",
                video_source="demo.avi",
                person_count=1,
            )
        self.assertEqual(self.manager.list_owned_reports(self.uid), [])

    def test_settings_disable_sensitive_actions_when_factor_status_is_lost(self):
        token = self.manager.unlock_profile(self.uid, PASSWORD)
        settings = gui.AccountSettingsDialog(self.manager, self.user, token)
        self.addCleanup(settings.reject)
        with patch.object(
            self.manager, "is_totp_enabled", side_effect=[True, db.DatabaseError(), True]
        ):
            settings._refresh_totp_status()
            self.assertTrue(settings.change_email_button.isEnabled())
            settings._refresh_totp_status()
            self.assertFalse(settings.enable_totp_button.isEnabled())
            self.assertFalse(settings.change_email_button.isEnabled())
            self.assertIn("unavailable", settings.totp_status.text())
            settings._refresh_totp_status()
            self.assertTrue(settings.change_email_button.isEnabled())

    def test_boolean_measurements_do_not_appear_as_perfect_scores(self):
        people = [
            {"id": 1, "glasses": "Glasses", "glasses_confidence": True},
            {"id": 2, "glasses": "Glasses", "glasses_confidence": 0.81},
        ]
        data = {"people": people, "summary": {"quality_statistics": {"average_quality": True}}}
        path = security.encrypt_report_payload("Test", data, self.root / "report_bool.txt")
        viewer = results_viewer.ResultsViewer(path, require_encrypted=True)
        self.addCleanup(viewer.close)
        viewer.confidence_sort_checkbox.setChecked(True)
        viewer.show_attribute(4)
        table = viewer.sorted_table
        self.assertEqual(table.item(0, 0).text(), "2")
        self.assertEqual(table.item(0, 2).text(), "81.0%")
        self.assertEqual(table.item(1, 2).text(), "—")
        self.assertIsNone(table.item(1, 2).data(Qt.ItemDataRole.UserRole))
        self.assertIn("unavailable", viewer.quality_summary.text())

    def test_search_reuses_constraints_and_keeps_matches_on_one_face(self):
        filters = {"analysis_mode": "Single", "age_max": 35, "coverage_min": 0.5}
        match = reporting.compile_report_filter(filters)
        report = {
            "analysis_mode": "single",
            "people": [
                {"id": 1, "age": 20, "temporal_analysis": {"video_coverage": 0.4}},
                {"id": 2, "age": 36, "temporal_analysis": {"video_coverage": 0.9}},
            ],
        }
        self.assertIsNone(match(report))
        report["people"][1]["age"] = 35
        self.assertEqual(match(report), [2])
        self.assertIsNone(match(dict(report, analysis_mode="Other")))
        self.assertEqual(match(report), [2])
        self.assertEqual(filters["analysis_mode"], "Single")

    def test_sort_refresh_and_quick_access_preserve_report_identity(self):
        generator = reporting.ReportGenerator(gui.REPORT_DIRECTORY)
        paths = {}
        for name in ("Zeta.avi", "Alpha.avi"):
            report = Path(generator.save([], name))
            paths[name] = report
            self.manager.record_report(
                user_id=self.uid, file_name=report.name, video_source=name, person_count=0
            )
        main = gui.FaceGUI(self.manager, self.login())
        self.addCleanup(main.close)
        main.report_table.sortByColumn(1, Qt.SortOrder.AscendingOrder)
        main.refresh_reports(select_path=paths["Zeta.avi"])
        self.assertEqual(main.report_table.currentIndex().row(), 1)
        self.assertEqual(Path(main.report_combo.currentData()), paths["Zeta.avi"])
        with patch.object(main, "open_results_window") as opened:
            index = main.report_model.index(0, 1)
            main.quick_table.activated.emit(index)
            opened.assert_called_once_with(str(paths["Alpha.avi"]))
            main.report_search.setText("not-present")
            main.refresh_reports()
            main.set_running(False)
            self.assertFalse(main.preview_button.isEnabled())
            self.assertTrue(main.quick_table.isHidden())
            self.assertFalse(main.quick_empty.isHidden())

    def test_evidence_stays_in_viewer_and_stale_commentary_falls_back(self):
        class Watch(QObject):
            def __init__(self):
                super().__init__()
                self.popups = []

            def eventFilter(self, obj, event):
                if event.type() == QEvent.Type.Show and isinstance(obj, QLabel) and obj.isWindow():
                    self.popups.append(obj.objectName())
                return False

        watch = Watch()
        APP.installEventFilter(watch)
        self.addCleanup(APP.removeEventFilter, watch)
        report = reporting.ReportGenerator(self.root).save([{"id": 1, "age": 30}], "example.avi")
        viewer = results_viewer.ResultsViewer(report)
        self.addCleanup(viewer.close)
        viewer.tabs.setCurrentWidget(viewer.interpretation_tab)
        viewer.show()
        facts = viewer._ai_facts
        sample = "Review these observations against the source footage."
        viewer.interpretation_selection = {
            "fingerprint": reporting.interpretation_fingerprint(facts),
            "sections": {key: {"text": sample, "ids": [0]} for key in reporting.AI_SECTIONS},
        }
        viewer._refresh_interpretation()

        def labels():
            return [
                item.text()
                for item in viewer.interpretation_view.widget().findChildren(QLabel)
                if not item.isHidden()
            ]

        self.assertEqual(labels().count(sample), 4)
        self.assertFalse(viewer.evidence_toggle.isChecked())
        viewer.evidence_toggle.click()
        self.assertIn("[1]   " + facts[0], " ".join(labels()))
        viewer.interpretation_selection["fingerprint"] = "obsolete"
        viewer._refresh_interpretation()
        self.assertNotIn(sample, labels())
        self.assertTrue(viewer.evidence_toggle.isChecked())
        self.assertEqual(watch.popups, [])

    def test_capture_switch_separates_request_from_windows_result(self):
        main = gui.FaceGUI(self.manager, self.login())
        self.addCleanup(main.close)
        switch = main.screen_protection_checkbox
        with patch.object(ui_theme, "is_protection_enabled", return_value=True):
            main._update_screen_protection_status(
                security.ProtectionResult(False, "failed", "test")
            )
            self.assertTrue(switch.isChecked())
            self.assertEqual(switch.text(), "Screen capture protection: On")
            self.assertIn("could not apply", main.screen_protection_status.text())
            self.assertEqual(switch.accessibleDescription(), main.screen_protection_status.text())
        with patch.object(ui_theme, "is_protection_enabled", return_value=False):
            main._update_screen_protection_status(security.ProtectionResult(True, "none", "test"))
            self.assertFalse(switch.isChecked())
            self.assertEqual(switch.text(), "Screen capture protection: Off")
            self.assertIn("allows", main.screen_protection_status.text())

    def search_dialog(self):
        dialog = gui.ReportSearchDialog(self.manager, self.uid, self.root)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        return dialog

    def finish_search(self, dialog):
        worker = dialog.worker
        self.assertIsNotNone(worker)
        self.assertTrue(worker.wait(5000), "Report search did not stop")
        QTest.qWait(20)
        self.assertIsNone(dialog.worker)
        self.assertFalse(dialog.cancel_button.isEnabled())
        self.assertTrue(dialog.search_button.isEnabled())

    def test_extended_search_dialog_runs_worker_and_opens_only_matching_report(self):
        generator = reporting.ReportGenerator(self.root)
        other = self.manager.create_user(
            **dict(self.info, username="another", email="other@example.test")
        )
        for owner in (other["id"], self.uid):
            report = Path(
                generator.save(
                    [
                        {"id": 1, "age": 20},
                        {
                            "id": 2,
                            "age": 37,
                            "hair_color": "Brown",
                            "quality_statistics": {"average_quality": 0.8},
                        },
                    ],
                    "sample.avi",
                )
            )
            self.manager.record_report(
                user_id=owner, file_name=report.name, video_source="sample.avi", person_count=2
            )
        dialog = self.search_dialog()
        dialog.query_input.setText("sample")
        dialog.text_filters["hair_color"].setText("brown")
        dialog.numeric_filters["quality_min"].setText("75")
        dialog.numeric_filters["age_min"].setText("40")
        dialog._start_search()
        self.assertFalse(dialog.search_button.isEnabled())
        self.assertFalse(dialog.query_input.isEnabled())
        self.assertTrue(dialog.cancel_button.isEnabled())
        self.finish_search(dialog)
        self.assertEqual(dialog.results_table.rowCount(), 0)
        self.assertFalse(dialog.open_button.isEnabled())
        dialog.numeric_filters["age_min"].setText("30")
        dialog.search_button.click()
        self.finish_search(dialog)
        self.assertEqual(dialog.results_table.rowCount(), 1)
        self.assertEqual(dialog.results_table.item(0, 3).text(), "2")
        self.assertTrue(dialog.open_button.isEnabled())
        dialog.open_button.click()
        self.assertEqual(Path(dialog.selected_report), report.resolve())
        self.assertEqual(dialog.result(), gui.QDialog.DialogCode.Accepted)

    def test_extended_search_recovers_after_database_error_without_exposing_details(self):
        dialog = self.search_dialog()
        with (
            patch.object(
                self.manager,
                "list_owned_reports",
                side_effect=db.DatabaseError("private-fixture-marker"),
            ),
            self.assertLogs("gui", level="ERROR") as log,
        ):
            dialog._start_search()
            self.finish_search(dialog)
        status = dialog.status_label.text()
        self.assertIn("Search failed", status)
        self.assertNotIn("private-fixture-marker", status + str(log.output))
        dialog.search_button.click()
        self.finish_search(dialog)
        self.assertIn("0 matching report", dialog.status_label.text())

    def test_extended_search_close_waits_for_worker_cancellation(self):
        dialog = self.search_dialog()
        entered, release = threading.Event(), threading.Event()

        def delayed_lookup(*args, **kwargs):
            entered.set()
            release.wait(5)
            return []

        with patch.object(self.manager, "list_owned_reports", side_effect=delayed_lookup):
            dialog.show()
            try:
                dialog._start_search()
                self.assertTrue(entered.wait(3))
                dialog.close()
                self.assertTrue(dialog.worker.isInterruptionRequested())
                self.assertTrue(dialog.isVisible())
            finally:
                release.set()
                if dialog.worker is not None and dialog.worker.isRunning():
                    dialog.worker.wait(5000)
            self.finish_search(dialog)
        self.assertFalse(dialog.isVisible())
        self.assertIsNone(dialog.selected_report)

    def test_password_type_and_blank_rejected_without_affecting_existing_login(self):
        for bad in (123456789, " " * 12):
            with self.assertRaises(db.ValidationError):
                self.manager.create_user(
                    **dict(self.info, username="unused", password=bad, email="unused@example.test")
                )
        self.assertTrue(self.login())

    def test_password_limit_shared_and_persistent(self):
        with patch.object(db, "unix_time", return_value=NOW):
            for _ in range(db.PASSWORD_MAX_ATTEMPTS - 1):
                self.assertIsNone(self.manager.authenticate("reader", "incorrect"))
            self.assertIsNone(self.manager.unlock_profile(self.uid, "incorrect"))
            self.manager = db.DatabaseManager(self.path)
            self.assertIsNone(self.login())
            self.assertIsNone(self.manager.unlock_profile(self.uid, PASSWORD))
            self.assertFalse(self.manager.change_password(self.uid, PASSWORD, "NewPassword123"))
        with patch.object(db, "unix_time", return_value=NOW + db.PASSWORD_LOCKOUT_SECONDS):
            self.assertTrue(self.login())
            with self.manager._connect() as con:
                self.assertEqual(
                    con.execute("SELECT COUNT(*) FROM password_attempts").fetchone()[0], 0
                )

    def test_old_schema_creates_limit_table_idempotently(self):
        with self.manager._connect() as con:
            con.execute("DROP TABLE password_attempts")
        self.manager.initialize()
        self.manager.initialize()
        with self.manager._connect() as con:
            self.assertEqual(con.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            self.assertFalse(con.execute("PRAGMA foreign_key_check").fetchall())
        self.assertEqual(self.login()["id"], self.uid)

    def test_session_and_viewers_expire_after_other_connection_changes_password(self):
        self.assertTrue(self.login())
        main = gui.FaceGUI(self.manager, self.user)
        self.addCleanup(main.close)
        main._session_timer.start()
        self.assertTrue(main._check_session())
        ended = Mock()
        main.logout_requested.connect(ended)
        other = db.DatabaseManager(self.path)
        self.assertTrue(other.change_password(self.uid, PASSWORD, "Primary-New-123"))
        self.assertFalse(main._check_session())
        ended.assert_called_once()
        self.assertFalse(main._check_session())
        self.assertFalse(self.manager.session_is_current(self.uid))

    def test_session_revocation_and_withdrawn_approval_block_report_access(self):
        self.login()
        self.manager.record_report(
            user_id=self.uid,
            file_name="report_test.txt",
            video_source="example.avi",
            person_count=0,
        )
        self.manager.end_session()
        self.assertFalse(self.manager.session_is_current(self.uid))
        self.assertTrue(self.login())
        with self.manager._connect() as con:
            con.execute("UPDATE users SET is_approved=0 WHERE id=?", (self.uid,))
        self.assertFalse(self.manager.session_is_current(self.uid))
        self.assertFalse(self.manager.owns_report(self.uid, "report_test.txt"))
        self.assertEqual(self.manager.list_owned_reports(self.uid), [])
        self.assertIsNone(self.login())

    def test_authenticator_rotation_expires_other_settings_grant(self):
        with patch.object(db, "unix_time", return_value=NOW):
            auth = pyotp.TOTP(security.generate_totp_secret())
            token = self.manager.unlock_profile(self.uid, PASSWORD)
            self.assertTrue(self.manager.enable_totp(self.uid, auth.secret, auth.at(NOW), token))
        other = db.DatabaseManager(self.path)
        stale = other.unlock_profile(self.uid, PASSWORD)
        new = pyotp.TOTP(security.generate_totp_secret())
        with patch.object(db, "unix_time", return_value=NOW + 60):
            self.assertTrue(
                self.manager.replace_totp(
                    self.uid, new.secret, new.at(NOW + 60), token, old_totp_code=auth.at(NOW + 60)
                )
            )
        self.assertIsNone(
            other.update_profile(
                self.uid,
                first_name="Changed",
                last_name="Person",
                username="reader",
                unlock_token=stale,
            )
        )

    def test_concurrent_totp_is_accepted_exactly_once(self):
        auth = pyotp.TOTP(security.generate_totp_secret())
        with patch.object(db, "unix_time", return_value=NOW):
            self.assertTrue(
                self.manager.enable_totp(
                    self.uid,
                    auth.secret,
                    auth.at(NOW),
                    self.manager.unlock_profile(self.uid, PASSWORD),
                )
            )
        managers = [db.DatabaseManager(self.path) for _ in range(2)]
        code = auth.at(NOW + 60)
        with patch.object(db, "unix_time", return_value=NOW + 60), ThreadPoolExecutor(2) as pool:
            result = list(pool.map(lambda m: m.verify_totp(self.uid, code), managers))
        self.assertCountEqual(result, [True, False])

    def test_registered_encrypted_report_never_falls_back_to_legacy_data(self):
        self.login()
        report = self.root / "report_fixture.txt"
        report.write_text("FACE ATTRIBUTE RESULTS\n", encoding="utf-8")
        report.with_suffix(".json").write_text('{"people":[]}', encoding="utf-8")
        self.manager.record_report(
            user_id=self.uid,
            file_name=report.name,
            video_source="sample.avi",
            person_count=0,
            encrypted=True,
        )
        self.assertEqual(results_viewer.load_report_data(report)[1], {"people": []})
        with patch.object(gui, "REPORT_DIRECTORY", self.root):
            window = gui.FaceGUI(self.manager, self.user)
            self.addCleanup(window.close)
            with patch.object(QMessageBox, "critical") as warn:
                window.open_results_window(report)
                warn.assert_called_once()
            self.assertEqual(window.result_windows, [])

    def test_report_registration_failure_never_claims_viewer_success(self):
        window = gui.FaceGUI(self.manager, self.login())
        self.addCleanup(window.close)
        window._session_timer.start()
        report = reporting.ReportGenerator(gui.REPORT_DIRECTORY).save([], "sample.avi")
        with (
            patch.object(
                self.manager, "record_report", side_effect=db.DatabaseError("fixture")
            ) as record,
            patch.object(window, "open_results_window") as opened,
            patch.object(QMessageBox, "critical") as failed,
            patch.object(QMessageBox, "information") as success,
        ):
            window.analysis_finished(0, report)
        record.assert_called_once()
        self.assertTrue(record.call_args.kwargs["encrypted"])
        failed.assert_called_once()
        success.assert_not_called()
        opened.assert_not_called()
        self.assertIsNone(window.report_path)

    def test_invalid_export_paths_and_partial_write_cleanup(self):
        folder = self.root / "destination"
        folder.mkdir()
        target = folder / "sample.csv"
        with self.assertRaises(ValueError):
            reporting.validate_export_destination(folder / ".." / "file.csv", "csv")
        with patch.object(Path, "is_junction", autospec=True, side_effect=lambda p: p == folder):
            with self.assertRaises(ValueError):
                reporting.validate_export_destination(target, "csv")
        with patch.object(reporting.os, "fsync", side_effect=OSError("test I/O failure")):
            with self.assertRaises(OSError):
                reporting.write_report_export(target, b"synthetic", "csv")
        self.assertFalse(target.exists())

    def test_undecodable_capture_released_without_misleading_empty_report(self):
        path = self.root / "invalid.avi"
        path.write_bytes(b"synthetic invalid input")
        for grabbed in (False, True):
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.return_value = float("nan")
            capture.grab.side_effect = [grabbed, False]
            capture.retrieve.return_value = (False, None)
            with (
                patch.object(analysis.cv2, "VideoCapture", return_value=capture),
                patch.object(analysis, "get_model_bundle"),
                patch.object(analysis, "ReportGenerator") as report,
            ):
                with self.assertRaisesRegex(ValueError, "no decodable"):
                    analysis.analyze_video(path)
                capture.release.assert_called_once()
                report.assert_not_called()

    def test_empty_corrupt_and_unsupported_files_do_not_publish_reports(self):
        for name, data in (
            ("empty.avi", b""),
            ("corrupt.mp4", b"unreadable video data"),
            ("unsupported.txt", b"plain text"),
        ):
            path = self.root / name
            path.write_bytes(data)
            with self.subTest(name=name), patch.object(analysis, "ReportGenerator") as report:
                with self.assertRaises((ValueError, RuntimeError)):
                    analysis.analyze_video(path)
                report.assert_not_called()

    def test_legacy_sidecar_and_source_link_guards(self):
        path = self.root / "report_legacy.txt"
        path.write_text("FACE ATTRIBUTE RESULTS\n", encoding="utf-8")
        sidecar = path.with_suffix(".json")
        sidecar.write_text('{"people":[]}', encoding="utf-8")
        for linked in (path, sidecar):
            with patch.object(
                Path, "is_symlink", autospec=True, side_effect=lambda p, target=linked: p == target
            ):
                if linked == path:
                    self.assertIsNone(gui.resolve_report_file(self.root, path.name))
                else:
                    with self.assertRaises(ValueError):
                        results_viewer.load_report_data(path)

    def test_worker_does_not_display_paths_or_raw_exception(self):
        worker = gui.AnalysisWorker("synthetic.avi", False)
        errors = []
        worker.analysis_failed.connect(errors.append)
        with (
            patch.object(gui, "analyze_video", side_effect=RuntimeError("private-fixture-marker")),
            self.assertLogs("gui", level="ERROR") as log,
        ):
            worker.run()
        self.assertEqual(len(errors), 1)
        self.assertNotIn("private-fixture-marker", str(errors) + str(log.output))
        self.assertNotIn("Traceback", errors[0])


class InterpretationBoundaryTests(unittest.TestCase):
    def test_single_track_quality_deduplication_retains_reference_scope(self):
        quality = {"average_quality": 0.815, "evaluated": 42, "quality_issues": {"Blur": 3}}
        data = {
            "summary": {"quality_statistics": quality},
            "people": [{"id": 7, "quality_statistics": quality}],
        }
        facts = reporting.build_interpretation_facts(data)
        self.assertEqual(sum("average image quality" in f for f in facts), 1)
        self.assertIn("Face 7", facts[1])
        self.assertIn("3 of 42", facts[1])
        sections = {
            k: {"text": "The quality measurements warrant caution.", "ids": [1]}
            for k in reporting.AI_SECTIONS
        }
        selection = {
            "fingerprint": reporting.interpretation_fingerprint(facts),
            "sections": sections,
        }
        exported = json.loads(
            reporting.render_report_export(
                data, "text", "json", include_interpretation=True, ai_selection=selection
            )
        )
        self.assertEqual(exported["interpretation"]["sections"], sections)
        data["people"][0]["quality_statistics"] = {"average_quality": 0.5}
        changed = reporting.build_report_interpretation(data, selection)
        self.assertFalse(changed["sections"])
        self.assertEqual(sum("average image quality" in f for f in changed["details"]), 2)

    def test_rejects_signed_and_exponential_claims_and_empty_paragraphs(self):
        for text in (
            "Detected a duration of -3 seconds.",
            "The estimated duration is 3e3 seconds.",
            " " * 50,
        ):
            sections = {k: {"text": text, "ids": [0]} for k in reporting.AI_SECTIONS}
            with self.assertRaises(ValueError):
                reporting.validate_generated_sections(sections, ["The duration is 3 seconds."])

    def test_duplicate_json_keys_are_rejected(self):
        raw = b'{"first":1,"first":2}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reporting.parse_ollama_selection(raw, ["synthetic"])


class AppearanceBoundaryTests(unittest.TestCase):
    def test_default_and_custom_legacy_themes_migrate_without_rewriting(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        settings = QSettings(str(Path(directory) / "theme.ini"), QSettings.Format.IniFormat)
        key = "appearance/theme_v1"
        settings.setValue(key, json.dumps(ui_theme.LEGACY_DEFAULT))
        self.assertEqual(ui_theme.load_theme(settings), ui_theme.DEFAULT_THEME)
        customized = dict(ui_theme.LEGACY_DEFAULT, primary="#ff9911")
        settings.setValue(key, json.dumps(customized))
        self.assertEqual(ui_theme.load_theme(settings), customized)
        ui_theme.save_theme(ui_theme.DEFAULT_THEME, settings)
        self.assertEqual(ui_theme.load_theme(settings), ui_theme.DEFAULT_THEME)
        self.assertEqual(json.loads(settings.value(key)), customized)

    def test_text_selection_and_action_contrast(self):
        for theme in (
            ui_theme.DEFAULT_THEME,
            {key: "#efefef" for key in ui_theme.DEFAULT_THEME},
            dict(ui_theme.DEFAULT_THEME, panel="#ffffff", background="#787878"),
        ):
            c = ui_theme.tokens(theme)
            for ink, base in (
                ("ink", "bg"),
                ("muted", "bg"),
                ("copy", "panel"),
                ("note", "panel"),
                ("hint", "field"),
                ("text", "row"),
            ):
                self.assertGreaterEqual(ui_theme.contrast(c[ink], c[base]), 4.5)
            for base in ("selected", "accent", "button"):
                self.assertGreaterEqual(
                    ui_theme.contrast(ui_theme.foreground(c[base]), c[base]), 4.5
                )
            for ink in ("edge", "focus", "selected"):
                self.assertGreaterEqual(ui_theme.contrast(c[ink], c["field"]), 3)
