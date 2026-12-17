import copy
import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pyotp
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

import database as db
import gui
import security
from reporting import render_report_export


class ReportExportTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "schema_version": 2,
            "encrypted": True,
            "generated": "2026-12-10 15:00:00",
            "video": {"name": "Žmogus.mp4"},
            "summary": {"people_identified": 2},
            "text_report": "reports/report_test.txt",
            "people": [
                {
                    "id": 1,
                    "age": 30,
                    "hair_color": "Brown",
                    "hair_color_confidence": 0.9,
                    "quality_statistics": {"average_quality": 0.8},
                    "temporal_analysis": {
                        "appearances": [{"start_seconds": 1.0, "end_seconds": 5.0}]
                    },
                },
                {"id": 2, "age": 40, "glasses": "Glasses"},
            ],
        }

        self.report_text = "FACE ATTRIBUTE RESULTS\nŽmogus\n"

    def render(self, fmt):
        return render_report_export(self.data, self.report_text, fmt)

    def csv_rows(self):
        return list(csv.DictReader(io.StringIO(self.render("csv").decode("utf-8-sig"))))

    def test_txt_preserves_original_text(self):
        self.assertEqual(self.render("txt").decode("utf-8"), self.report_text)

    def test_json_preserves_structured_data(self):
        data = json.loads(self.render("json"))

        self.assertEqual(data["people"], self.data["people"])

        self.assertEqual(data["summary"], self.data["summary"])

        self.assertEqual(data["video"], self.data["video"])

        self.assertFalse(data["encrypted"])

        self.assertNotIn("text_report", data)

    def test_csv_rows_and_nested_data(self):
        rows = self.csv_rows()

        self.assertEqual(len(rows), 2)

        self.assertEqual([row["person.id"] for row in rows], ["1", "2"])

        self.assertEqual(rows[0]["person.hair_color_confidence"], "0.9")

        self.assertEqual(
            json.loads(rows[0]["person.quality_statistics"]),
            self.data["people"][0]["quality_statistics"],
        )

        self.assertEqual(
            json.loads(rows[0]["person.temporal_analysis"]),
            self.data["people"][0]["temporal_analysis"],
        )

        self.assertEqual(rows[1]["person.hair_color"], "")

    def test_csv_formula_mitigation(self):
        self.data["people"][0]["hair_color"] = "  =1+1"

        self.data["people"][0]["glasses"] = "\t@SUM(1,2)"

        rows = self.csv_rows()

        self.assertEqual(rows[0]["person.hair_color"], "'  =1+1")

        self.assertEqual(rows[0]["person.glasses"], "'\t@SUM(1,2)")

    def test_html_escapes_untrusted_content(self):
        self.report_text = "<script>alert(1)</script>\nŽmogus"

        self.data["people"][0]["hair_color"] = "</pre><img src=x>"

        page = self.render("html").decode("utf-8")

        self.assertIn("&lt;script&gt;", page)

        self.assertIn("&lt;/pre&gt;&lt;img src=x&gt;", page)

        self.assertIn("Žmogus", page)

        self.assertNotIn("<script>", page)
        self.assertNotIn("<img", page)

        self.assertIn("Content-Security-Policy", page)

    def test_empty_report_and_legacy(self):
        self.data = {"schema_version": 0, "people": [], "summary": {"people_identified": 0}}

        rows = self.csv_rows()

        self.assertEqual(len(rows), 1)

        self.assertEqual(rows[0]["record_type"], "report")

        self.assertEqual(json.loads(self.render("json"))["people"], [])

        self.assertTrue(self.render("html"))

        self.assertEqual(self.render("txt"), self.report_text.encode("utf-8"))

    def test_invalid_input_and_no_mutation(self):
        original = copy.deepcopy(self.data)

        for fmt in ("TXT", "csv", "json", "html"):
            self.render(fmt)

        self.assertEqual(self.data, original)

        with self.assertRaises(ValueError):
            self.render("pdf")

        with self.assertRaises(ValueError):
            render_report_export({"people": [None]}, "text", "json")


@unittest.skipUnless(os.name == "nt", "DPAPI is Windows-specific")
class ExportAuthorizationTests(unittest.TestCase):
    PASSWORD = "Primary-123"
    TIMESTAMP = 1800000000
    REPORT = "report_export_test.txt"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        self.manager = db.DatabaseManager(Path(temporary.name) / "exports.db")

        self.user_id = self.create_account("exportuser")

        self.authenticator = pyotp.TOTP(security.generate_totp_secret())

        clock_patch = patch.object(db, "unix_time", return_value=self.TIMESTAMP)

        self.clock = clock_patch.start()
        self.addCleanup(clock_patch.stop)

        token = self.manager.unlock_profile(self.user_id, self.PASSWORD)

        self.assertTrue(
            self.manager.enable_totp(
                self.user_id,
                self.authenticator.secret,
                self.authenticator.at(self.TIMESTAMP),
                token,
            )
        )

        self.manager.revoke_profile_unlock(token)

        self.clock.return_value += 30

        self.register_report(self.user_id, self.REPORT)

    def create_account(self, username):
        return self.manager.create_user(
            first_name="Export",
            last_name="Test",
            username=username,
            email=f"{username}@example.test",
            password=self.PASSWORD,
        )["id"]

    def register_report(self, owner, filename, encrypted=True):
        self.manager.record_report(
            user_id=owner,
            file_name=filename,
            video_source="test.mp4",
            person_count=1,
            encrypted=encrypted,
        )

    def current_code(self):
        return self.authenticator.at(self.clock.return_value)

    def authorize(self, **overrides):
        arguments = {
            "user_id": self.user_id,
            "file_name": self.REPORT,
            "password": self.PASSWORD,
            "totp_code": self.current_code(),
        }

        arguments.update(overrides)

        return self.manager.authorize_report_export(**arguments)

    def authorization_count(self):
        with self.manager._connect() as connection:
            return connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE event_type =
                    'REPORT_EXPORT_AUTHORIZED'
                """
            ).fetchone()[0]

    def test_export_authorization_and_replay(self):
        original_login = self.manager.get_user_by_id(self.user_id)["last_login_at"]

        self.assertTrue(self.authorize())

        # The same TOTP interval cannot be reused.
        self.assertFalse(self.authorize())

        self.assertEqual(self.authorization_count(), 1)

        # Export authorization must not create
        # a new login event or change login time.
        self.assertEqual(self.manager.get_user_by_id(self.user_id)["last_login_at"], original_login)

        self.clock.return_value += 30

        self.assertTrue(self.authorize())

        self.assertEqual(self.authorization_count(), 2)

    def test_export_rejects_wrong_password(self):
        self.assertFalse(self.authorize(password="Incorrect"))

        self.assertEqual(self.authorization_count(), 0)

        # Wrong password must not consume
        # the otherwise valid TOTP code.
        self.assertTrue(self.authorize())

    def test_export_requires_report_ownership(self):
        other = self.create_account("otheruser")

        self.register_report(other, "report_other.txt")

        self.register_report(None, "report_unowned.txt")

        self.register_report(self.user_id, "report_unencrypted.txt", encrypted=False)

        for filename in (
            "report_other.txt",
            "report_unowned.txt",
            "report_unencrypted.txt",
            "report_missing.txt",
            "../report_export_test.txt",
        ):
            with self.subTest(filename=filename):
                self.assertFalse(self.authorize(file_name=filename))

        self.assertFalse(self.authorize(user_id=True))

        self.assertEqual(self.authorization_count(), 0)

        # Rejected ownership requests must not
        # consume the valid authenticator code.
        self.assertTrue(self.authorize())

    def test_export_requires_totp_and_approval(self):
        other = self.create_account("legacyuser")

        self.register_report(other, "report_legacy.txt")

        self.assertFalse(self.authorize(user_id=other, file_name="report_legacy.txt"))

        with self.manager._connect() as connection:
            connection.execute(
                """
                UPDATE users
                SET is_approved = 0
                WHERE id = ?
                """,
                (self.user_id,),
            )

        self.assertFalse(self.authorize())

        self.assertEqual(self.authorization_count(), 0)

        with self.manager._connect() as connection:
            connection.execute(
                """
                UPDATE users
                SET is_approved = 1
                WHERE id = ?
                """,
                (self.user_id,),
            )

        self.assertTrue(self.authorize())

    def test_export_trusted_device_cannot_bypass(self):
        self.assertIsNotNone(
            self.manager.authenticate(
                "exportuser", self.PASSWORD, totp_code=self.current_code(), remember_device=True
            )
        )

        self.assertIsNotNone(self.manager.device_trust_expires(self.user_id))

        # Ordinary trusted-device login works.
        self.assertIsNotNone(self.manager.authenticate("exportuser", self.PASSWORD))

        # Export still requires a fresh TOTP code.
        self.assertFalse(self.authorize(totp_code=None))

        self.assertFalse(self.authorize())

        self.clock.return_value += 30

        self.assertTrue(self.authorize())

        # Export verification does not revoke
        # an otherwise valid trusted device.
        self.assertIsNotNone(self.manager.device_trust_expires(self.user_id))

    def test_export_shared_totp_lockout(self):
        for attempt in range(db.TOTP_MAX_ATTEMPTS):
            if attempt % 2 == 0:
                result = self.authorize(totp_code="invalid")

            else:
                result = self.manager.verify_totp(self.user_id, "invalid")

            self.assertFalse(result)

        # Both exports and ordinary TOTP login
        # are blocked by the shared lockout.
        self.assertFalse(self.authorize())

        self.assertIsNone(
            self.manager.authenticate("exportuser", self.PASSWORD, totp_code=self.current_code())
        )

        self.assertEqual(self.authorization_count(), 0)

        self.clock.return_value += db.TOTP_LOCKOUT_SECONDS

        self.assertTrue(self.authorize())

    def test_export_requires_login_after_recovery(self):
        # Simulate the pending-login state
        # established by successful password recovery.
        with self.manager._connect() as connection:
            connection.execute(
                """
                UPDATE user_totp
                SET require_totp_login = 1
                WHERE user_id = ?
                """,
                (self.user_id,),
            )

        self.assertFalse(self.authorize())

        self.assertEqual(self.authorization_count(), 0)

        self.assertIsNotNone(
            self.manager.authenticate("exportuser", self.PASSWORD, totp_code=self.current_code())
        )

        self.clock.return_value += 30

        self.assertTrue(self.authorize())

    def test_export_authorization_rollback(self):
        # Force the authorization log to fail.
        with self.manager._connect() as connection:
            connection.execute(
                """
                CREATE TRIGGER reject_export_authorization
                BEFORE INSERT ON activity_logs
                WHEN NEW.event_type =
                    'REPORT_EXPORT_AUTHORIZED'
                BEGIN
                    SELECT RAISE(
                        ABORT,
                        'Simulated authorization failure'
                    );
                END
                """
            )

        with self.assertRaises(db.DatabaseError):
            self.authorize()

        self.assertEqual(self.authorization_count(), 0)

        with self.manager._connect() as connection:
            connection.execute(
                """
                DROP TRIGGER
                    reject_export_authorization
                """
            )

        # Transaction rollback must preserve
        # the unused TOTP interval.
        self.assertTrue(self.authorize())

    def prepare_export_source(self):
        root = self.manager.database_path.parent

        self.report_root = root / "reports"
        self.output_directory = root / "exports"

        self.report_root.mkdir(exist_ok=True)
        self.output_directory.mkdir(exist_ok=True)

        patch_reports = patch.object(gui, "REPORT_DIRECTORY", self.report_root)

        patch_reports.start()
        self.addCleanup(patch_reports.stop)

        self.source = self.report_root / self.REPORT

        self.source_data = {
            "schema_version": 2,
            "encrypted": True,
            "video": {"name": "Žmogus.mp4"},
            "summary": {"people_identified": 0},
            "people": [],
        }

        self.source_text = "FACE ATTRIBUTE RESULTS\nŽmogus\n"

        security.encrypt_report_payload(
            self.source_text, self.source_data, self.source, create_only=True
        )

    def export(self, **overrides):
        arguments = {
            "database": self.manager,
            "user_id": self.user_id,
            "file_name": self.REPORT,
            "format_name": "json",
            "destination": (self.output_directory / "export.json"),
            "password": self.PASSWORD,
            "totp_code": self.current_code(),
        }

        arguments.update(overrides)

        return gui.export_owned_report(**arguments)

    def completed_export_count(self):
        with self.manager._connect() as connection:
            return connection.execute(
                """
                SELECT COUNT(*)
                FROM activity_logs
                WHERE event_type = 'REPORT_EXPORTED'
                """
            ).fetchone()[0]

    def test_complete_export_all_formats(self):
        self.prepare_export_source()

        original = self.source.read_bytes()

        for fmt in ("txt", "csv", "json", "html"):
            with self.subTest(format=fmt):
                target = self.output_directory / f"export.{fmt}"

                path, logged = self.export(format_name=fmt, destination=target)

                self.assertEqual(path, target.resolve())

                self.assertTrue(logged)
                self.assertTrue(path.is_file())

                self.assertEqual(
                    path.read_bytes(), render_report_export(self.source_data, self.source_text, fmt)
                )

                self.assertEqual(self.source.read_bytes(), original)

                self.assertFalse(security.is_encrypted_report(path))

                self.clock.return_value += 30

        self.assertEqual(self.completed_export_count(), 4)

    def test_complete_export_rejects_unauthorized(self):
        self.prepare_export_source()

        other = self.create_account("visitor")

        for overrides in (
            {"password": "Incorrect"},
            {"totp_code": "invalid"},
            {"user_id": other},
            {"file_name": "../report_export_test.txt"},
            {"file_name": "report_missing.txt"},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(gui.ExportAuthorizationError):
                    self.export(**overrides)

        self.assertEqual(list(self.output_directory.iterdir()), [])

        self.assertEqual(self.completed_export_count(), 0)

        # A valid request still succeeds.
        path, logged = self.export()

        self.assertTrue(path.exists())
        self.assertTrue(logged)

    def test_export_destination_protection(self):
        self.prepare_export_source()

        existing = self.output_directory / "existing.json"

        existing.write_bytes(b"do not replace")

        with self.assertRaises(FileExistsError):
            self.export(destination=existing)

        self.assertEqual(existing.read_bytes(), b"do not replace")

        with self.assertRaises(ValueError):
            self.export(destination=(self.report_root / "plaintext.json"))

        with self.assertRaises(ValueError):
            self.export(destination=(gui.BASE_DIRECTORY / "plaintext.json"))

        with self.assertRaises(ValueError):
            self.export(destination=(self.output_directory / "wrong.txt"))

        with self.assertRaises(ValueError):
            self.export(destination=Path("relative.json"))

        # Destination errors occur before TOTP
        # verification and do not consume the code.
        self.assertEqual(self.authorization_count(), 0)

        self.assertEqual(self.completed_export_count(), 0)

        path, logged = self.export()

        self.assertTrue(path.exists())
        self.assertTrue(logged)

    def test_export_write_failure_not_logged_as_success(self):
        self.prepare_export_source()

        with patch.object(
            gui, "write_report_export", side_effect=OSError("Simulated write failure")
        ):
            with self.assertRaises(OSError):
                self.export()

        self.assertEqual(self.authorization_count(), 1)

        self.assertEqual(self.completed_export_count(), 0)

        self.assertEqual(list(self.output_directory.iterdir()), [])

        # Authorization was already consumed.
        with self.assertRaises(gui.ExportAuthorizationError):
            self.export()

        self.clock.return_value += 30

        path, logged = self.export()

        self.assertTrue(path.exists())
        self.assertTrue(logged)

    def test_export_logging_failure_preserves_created_file(self):
        self.prepare_export_source()

        with patch.object(
            self.manager,
            "record_activity",
            side_effect=db.DatabaseError("Simulated logging failure"),
        ):
            path, logged = self.export()

        self.assertTrue(path.exists())
        self.assertFalse(logged)

        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["people"], [])

        self.assertEqual(self.completed_export_count(), 0)

    def test_verify_exports_to_selected_path_without_reopening_browse(self):
        self.prepare_export_source()
        self.application = QApplication.instance() or QApplication([])
        for action in ("enter", "click"):
            with self.subTest(action=action):
                dialog = gui.ExportReportDialog(
                    self.manager, self.user_id, self.REPORT, lambda: True
                )
                self.addCleanup(dialog.close)
                dialog.show()
                self.application.processEvents()
                target = self.output_directory / f"my.report {action}.json"
                with patch.object(
                    gui.QFileDialog, "getSaveFileName", return_value=("", "")
                ) as browse:
                    dialog.format_combo.setCurrentIndex(dialog.format_combo.findData("json"))
                    self.assertFalse(dialog.destination_input.text())
                    dialog.destination_input.setText(str(target))
                    dialog.confirm_checkbox.setChecked(True)
                    dialog.password_input.setText(self.PASSWORD)
                    dialog.totp_input.setText(self.current_code())
                    dialog.totp_input.setFocus()
                    with (
                        patch.object(QMessageBox, "information"),
                        patch.object(QMessageBox, "warning") as warning,
                    ):
                        if action == "enter":
                            QTest.keyClick(dialog.totp_input, Qt.Key.Key_Return)
                        else:
                            QTest.mouseClick(dialog.export_button, Qt.MouseButton.LeftButton)
                    browse.assert_not_called()
                    warning.assert_not_called()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertEqual(dialog.export_path, target)
                self.assertEqual(
                    json.loads(target.read_text("utf-8"))["video"], self.source_data["video"]
                )
                self.clock.return_value += 30
        self.assertEqual(self.completed_export_count(), 2)

    def _login_for_batch(self):
        self.assertTrue(
            self.manager.authenticate("exportuser", self.PASSWORD, totp_code=self.current_code())
        )
        self.clock.return_value += 30

    def test_batch_one_fresh_code_for_35_reports_and_no_replay(self):
        self.prepare_export_source()
        self._login_for_batch()
        self.application = QApplication.instance() or QApplication([])
        names = tuple(f"report_batch_{n:02}.txt" for n in range(35))
        for i, name in enumerate(names):
            self.register_report(self.user_id, name)
            security.encrypt_report_payload(
                self.source_text,
                dict(self.source_data, sample=i),
                self.report_root / name,
                create_only=True,
            )
        dialog = gui.ExportReportDialog(
            self.manager,
            self.user_id,
            None,
            lambda: True,
            fixed_destination=self.output_directory,
            batch_files=names,
        )
        self.addCleanup(dialog.close)
        dialog.show()
        self.application.processEvents()
        self.assertIn("35", dialog.export_button.text())
        self.assertFalse(dialog.format_combo.isEnabled())
        self.assertEqual(
            dialog.findChild(gui.QPlainTextEdit).toPlainText().splitlines(), list(names)
        )
        dialog.password_input.setText(self.PASSWORD)
        dialog.totp_input.setText(self.current_code())
        dialog.confirm_checkbox.setChecked(True)
        with (
            patch.object(QMessageBox, "information") as success,
            patch.object(QMessageBox, "warning") as warn,
            patch.object(QMessageBox, "critical") as fail,
            patch.object(
                self.manager,
                "_verify_totp_in_transaction",
                wraps=self.manager._verify_totp_in_transaction,
            ) as verify,
        ):
            QTest.keyClick(dialog.totp_input, Qt.Key.Key_Return)
            warn.assert_not_called()
            fail.assert_not_called()
            success.assert_called_once()
            verify.assert_called_once()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(dialog.export_path, self.output_directory)
        self.assertEqual(self.completed_export_count(), 35)
        self.assertEqual(self.authorization_count(), 35)
        self.assertEqual(len(list(self.output_directory.iterdir())), 35)
        for i, name in enumerate(names):
            target = self.output_directory / Path(name).with_suffix(".json")
            self.assertEqual(json.loads(target.read_text("utf8"))["sample"], i)
        self.assertFalse(self.authorize())
        self.assertFalse(
            self.manager.authorize_report_batch(
                self.user_id, names, self.PASSWORD, self.current_code()
            )
        )

    def test_batch_rejects_mixed_ownership_duplicates_stale_session_and_bad_factors(self):
        other = self.create_account("otheruser")
        self.register_report(other, "report_other.txt")

        def attempt(names, password=self.PASSWORD, code=None):
            return self.manager.authorize_report_batch(
                self.user_id, names, password, code if code is not None else self.current_code()
            )

        selected = (self.REPORT,)
        self.assertFalse(attempt(selected))
        self._login_for_batch()
        self.assertFalse(attempt(()))
        self.assertFalse(attempt(selected * 2))
        self.assertFalse(attempt(selected + ("report_other.txt",)))
        self.assertFalse(attempt(selected, password="wrong"))
        self.assertFalse(attempt(selected, code="invalid"))
        self.assertEqual(self.authorization_count(), 0)
        self.assertTrue(attempt(selected))
        self.manager.end_session()
        self.clock.return_value += 30
        self.assertFalse(attempt(selected))

    def test_batch_preflight_collision_and_logout_mid_export(self):
        self.prepare_export_source()
        self._login_for_batch()
        second = "report_second.txt"
        self.register_report(self.user_id, second)
        security.encrypt_report_payload(
            self.source_text, self.source_data, self.report_root / second, create_only=True
        )

        def run(names):
            gui.export_report_batch(
                self.manager,
                self.user_id,
                names,
                self.output_directory,
                self.PASSWORD,
                self.current_code(),
                lambda: True,
            )

        names = (self.REPORT, second)
        conflict = self.output_directory / "report_second.json"
        conflict.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            run(names)
        self.assertEqual(conflict.read_bytes(), b"existing")
        conflict.unlink()
        self.assertEqual(self.authorization_count(), 0)
        self.assertEqual(list(self.output_directory.iterdir()), [])
        write = gui.write_report_export

        def expire(*args):
            target = write(*args)
            self.manager.end_session()
            return target

        with patch.object(gui, "write_report_export", side_effect=expire):
            with self.assertRaises(gui.ExportAuthorizationError):
                run(names)
        self.assertEqual(self.completed_export_count(), 1)
        self.assertFalse((self.output_directory / "report_second.json").exists())

    def test_fixed_batch_target_is_displayed_and_used_after_rejected_export(self):
        self.prepare_export_source()
        self.application = QApplication.instance() or QApplication([])
        target = self.output_directory / "fixed report.json"
        dialog = gui.ExportReportDialog(
            self.manager, self.user_id, self.REPORT, lambda: True, fixed_destination=target
        )
        self.addCleanup(dialog.close)
        dialog.show()
        self.application.processEvents()
        self.assertIn(str(target), [label.text() for label in dialog.findChildren(gui.QLabel)])
        self.assertNotIn("Browse", [b.text() for b in dialog.findChildren(gui.QPushButton)])
        self.assertFalse(dialog.format_combo.isEnabled())
        self.assertEqual(dialog.format_combo.currentData(), "json")
        dialog.confirm_checkbox.setChecked(True)
        with (
            patch.object(gui.QFileDialog, "getSaveFileName", return_value=("", "")) as browse,
            patch.object(QMessageBox, "warning") as warning,
            patch.object(QMessageBox, "information"),
        ):
            dialog.password_input.setText("wrong-test-password")
            dialog.totp_input.setText(self.current_code())
            dialog.export_button.click()
            self.assertEqual(warning.call_args.args[1], "Export authorization failed")
            self.assertFalse(target.exists())
            dialog.password_input.setText(self.PASSWORD)
            dialog.totp_input.setText(self.current_code())
            QTest.keyClick(dialog.totp_input, Qt.Key.Key_Return)
            browse.assert_not_called()
        self.assertEqual(dialog.export_path, target)
        self.assertEqual(list(self.output_directory.iterdir()), [target])
        self.assertEqual(json.loads(target.read_text("utf-8"))["video"], self.source_data["video"])

    def test_format_and_validation_keep_the_selected_destination(self):
        self.prepare_export_source()
        self.application = QApplication.instance() or QApplication([])
        dialog = gui.ExportReportDialog(self.manager, self.user_id, self.REPORT, lambda: True)
        self.addCleanup(dialog.close)
        target = self.output_directory / "custom.name.txt"
        with patch.object(
            gui.QFileDialog, "getSaveFileName", return_value=(str(target), "")
        ) as browse:
            dialog._choose_destination()
            browse.return_value = ("", "")
            dialog._choose_destination()
            self.assertEqual(browse.call_args.args[2], str(target))
            self.assertEqual(dialog.destination_input.text(), str(target))
            self.assertEqual(dialog.destination_input.toolTip(), str(target))
            browse.reset_mock()
            for fmt in ("csv", "html", "json"):
                dialog.format_combo.setCurrentIndex(dialog.format_combo.findData(fmt))
                self.assertEqual(
                    dialog.destination_input.text(), str(target.with_suffix("." + fmt))
                )
            dialog.confirm_checkbox.setChecked(True)
            with patch.object(QMessageBox, "warning") as warning:
                dialog.export_button.click()
                self.assertEqual(warning.call_args.args[1], "Missing password")
                dialog.password_input.setText(self.PASSWORD)
                dialog.export_button.click()
                self.assertEqual(warning.call_args.args[1], "Invalid verification code")
            browse.assert_not_called()
            self.assertEqual(dialog.destination_input.text(), str(target.with_suffix(".json")))
            self.assertFalse(any(self.output_directory.iterdir()))

    def test_export_dialog_and_viewer(self):
        self.prepare_export_source()

        # Keep a strong reference if this test creates the only QApplication.
        self.application = QApplication.instance() or QApplication([])

        callback = Mock()

        viewer = gui.ResultsViewer(str(self.source), export_callback=callback)

        dialog = None

        try:
            self.assertTrue(viewer.export_button.isEnabled())

            viewer.export_button.click()

            callback.assert_called_once_with(viewer)

            dialog = gui.ExportReportDialog(
                database=self.manager,
                user_id=self.user_id,
                file_name=self.REPORT,
                session_valid=lambda: True,
                parent=viewer,
            )

            self.assertFalse(dialog.export_button.isEnabled())

            dialog.format_combo.setCurrentIndex(dialog.format_combo.findData("json"))

            target = self.output_directory / "dialog.json"

            dialog.destination_input.setText(str(target))

            dialog.password_input.setText(self.PASSWORD)

            dialog.totp_input.setText(self.current_code())

            # The acknowledgement is mandatory.
            dialog._submit()

            self.assertFalse(target.exists())

            dialog.confirm_checkbox.setChecked(True)

            self.assertTrue(dialog.export_button.isEnabled())

            with patch.object(QMessageBox, "information"):
                dialog._submit()

            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

            self.assertTrue(target.exists())

            self.assertEqual(dialog.password_input.text(), "")

            self.assertEqual(dialog.totp_input.text(), "")

            self.assertEqual(self.completed_export_count(), 1)

        finally:
            if dialog is not None:
                dialog.close()
                dialog.deleteLater()

            viewer.close()
            viewer.deleteLater()


if __name__ == "__main__":
    unittest.main()
