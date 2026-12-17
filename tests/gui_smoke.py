"""Exercise the actual Qt entry point with a temporary DB and local test account.

python tests/gui_smoke.py
No changes are made to face_studio.db or the user's reports.
"""

import ctypes
import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unittest.mock import patch

import pyotp
from PyQt6 import sip
from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

import database as db
import gui
import security as protection
from gui import AuthenticationWindow
from reporting import ReportGenerator


class VerifiedApplication(QApplication):
    def __init__(self, arguments):
        super().__init__(arguments)
        QTimer.singleShot(250, self.verify)

    def open_from_history(self, main):
        # Drive the actual modal dialog, including its queued worker completion.
        failures = []

        def search():
            dialog = main.history_dialog
            try:
                assert isinstance(dialog, gui.ReportSearchDialog) and dialog.isVisible()
                dialog.query_input.setText("smoke_test")
                dialog.numeric_filters["age_min"].setText("29")
                dialog.search_button.click()
                assert dialog.worker is not None
                assert dialog.worker.wait(5000), "History search timed out"
                QTest.qWait(20)
                assert dialog.worker is None and dialog.results_table.rowCount() == 1
                assert dialog.results_table.item(0, 3).text() == "1"
                assert dialog.open_button.isEnabled()
                dialog.open_button.click()
                assert dialog.result() == gui.QDialog.DialogCode.Accepted
            except Exception as error:
                failures.append(error)
                if dialog is not None:
                    dialog.reject()

        main.workspace_tabs.setCurrentIndex(1)
        QTimer.singleShot(0, search)
        main.history_button.click()
        if failures:
            raise failures[0]
        assert len(main.result_windows) == 1 and main.result_windows[0].isVisible()
        print("EXTENDED_SEARCH_TO_VIEWER_OK", flush=True)

    def check_security_dialogs(self, database):
        # A separate disposable account keeps the original logout/relogin
        # scenario intact. Never persist screenshots of enrollment secrets.
        user = database.create_user(
            first_name="Test",
            last_name="Factor",
            username="factoruser",
            email="factor@example.test",
            password="Primary-123",
        )
        previous = None
        tick = 1800000000
        for kind in (gui.AccountSettingsDialog, gui.TOTPSetupDialog, gui.TOTPReplacementDialog):
            token = database.unlock_profile(user["id"], "Primary-123")
            assert token is not None
            dialog = kind(database, user, token)
            try:
                dialog.resize(460, 360)
                dialog.show()
                self.processEvents()
                assert dialog.isVisible() and dialog.isSizeGripEnabled()
                bar = dialog.scroll_area.verticalScrollBar()
                assert dialog.scroll_area.widgetResizable() and bar.maximum() > 0
                bar.setValue(bar.maximum())
                assert bar.value() == bar.maximum()
                if kind is gui.AccountSettingsDialog:
                    continue
                assert not dialog.qr_label.pixmap().isNull()
                factor = pyotp.TOTP(dialog.secret)
                if kind is gui.TOTPReplacementDialog:
                    assert previous is not None
                    dialog.old_factor_input.setText(previous.at(tick))
                dialog.code_input.setText(factor.at(tick))
                with (
                    patch.object(db, "unix_time", return_value=tick),
                    patch.object(
                        QMessageBox,
                        "warning",
                        side_effect=AssertionError("Factor confirmation rejected"),
                    ),
                ):
                    dialog._confirm()
                assert dialog.result() == gui.QDialog.DialogCode.Accepted
                assert database.is_totp_enabled(user["id"])
                assert dialog.secret is None
                if kind is gui.TOTPReplacementDialog:
                    assert len(dialog.replacement_codes) == 8
                previous = factor
                tick += 30
            finally:
                if dialog.isVisible():
                    dialog.reject()
                dialog.deleteLater()
                database.revoke_profile_unlock(token)
        print(
            "SETTINGS_AND_AUTHENTICATOR_DIALOGS_OK: resize, scroll, QR, enrollment and replacement",
            flush=True,
        )

    def verify(self):
        try:
            self.processEvents()
            auth = next(w for w in self.topLevelWidgets() if isinstance(w, AuthenticationWindow))
            assert auth.isVisible()
            assert auth.tabs.currentWidget() is auth.registration_tab
            output = Path(".audit/gui-smoke")
            output.mkdir(parents=True, exist_ok=True)
            auth.grab().save(str(output / "authentication.png"))
            print("AUTHENTICATION_WINDOW_OK: visible; fresh DB registration enabled", flush=True)
            for field, value in (
                (auth.first_name, "Test"),
                (auth.last_name, "Student"),
                (auth.register_username, "smokeuser"),
                (auth.email, "smoke@example.test"),
                (auth.register_password, "Primary-123"),
                (auth.repeat_password, "Primary-123"),
            ):
                field.setText(value)
            auth._register()
            main = next(w for w in self.topLevelWidgets() if isinstance(w, gui.FaceGUI))
            assert main.isVisible() and main.current_user["username"] == "smokeuser"
            assert not auth.isVisible()
            print("REGISTRATION_LOGIN_MAIN_WINDOW_OK", flush=True)
            self.processEvents()
            main.grab().save(str(output / "main.png"))
            self.check_security_dialogs(main.database)
            report = ReportGenerator(gui.REPORT_DIRECTORY).save(
                [{"id": 1, "age": 30, "glasses": "Uncertain"}], "test.mp4"
            )
            main.database.record_report(
                user_id=main.current_user["id"],
                file_name=Path(report).name,
                video_source="smoke_test.mp4",
                person_count=1,
                encrypted=True,
            )
            main.open_results_window(report)
            assert len(main.result_windows) == 1 and main.result_windows[0].isVisible()
            self.processEvents()
            main.result_windows[0].grab().save(str(output / "results.png"))
            print("ENCRYPTED_REPORT_VIEWER_OK: visible; in-memory decryption", flush=True)
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetWindowDisplayAffinity.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint),
            ]
            user32.GetWindowDisplayAffinity.restype = ctypes.c_int
            for enabled in (False, True):
                result = protection.set_protection_enabled(enabled)
                assert main.screen_protection_checkbox.isChecked() == enabled
                values = []
                for window in (main, main.result_windows[0]):
                    affinity = ctypes.c_uint()
                    assert user32.GetWindowDisplayAffinity(
                        int(window.winId()), ctypes.byref(affinity)
                    )
                    values.append(affinity.value)
                assert result.success, result.message
                assert all(value in ((1, 17) if enabled else (0,)) for value in values)
                print(f"CAPTURE_AFFINITY_OK: enabled={enabled} main/viewer={values}", flush=True)

            previous_viewer = main.result_windows[0]

            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                main.logout_button.click()

            assert not main.isVisible()
            assert not previous_viewer.isVisible()
            assert main.current_user == {}

            self.processEvents()

            assert not any(
                isinstance(window, gui.FaceGUI) and window.isVisible()
                for window in self.topLevelWidgets()
            )

            new_auth = next(
                window
                for window in self.topLevelWidgets()
                if isinstance(window, AuthenticationWindow) and window.isVisible()
            )

            print("LOGOUT_OK: report viewers closed; authentication window restored", flush=True)

            new_auth.login_username.setText("smokeuser")

            new_auth.login_password.setText("Primary-123")

            new_auth._login()

            new_main = next(
                window
                for window in self.topLevelWidgets()
                if isinstance(window, gui.FaceGUI) and window.isVisible()
            )

            assert new_main is not main

            assert new_main.current_user["username"] == "smokeuser"

            assert len(new_main.result_windows) == 0

            print("RELOGIN_OK: new authenticated session", flush=True)

            self.open_from_history(new_main)

            assert len(new_main.result_windows) == 1
            assert new_main.result_windows[0].isVisible()

            print("REPORT_ACCESS_AFTER_RELOGIN_OK", flush=True)

            # Simulate another local instance changing this disposable account.
            existing_viewer = new_main.result_windows[0]
            service = new_main.ai_service
            other = db.DatabaseManager(new_main.database.database_path)
            assert other.change_password(new_main.current_user["id"], "Primary-123", "Changed-456")
            # Wait for the production timer rather than forcing the validity check.
            for _ in range(60):
                if sip.isdeleted(new_main) or not new_main.isVisible():
                    break
                QTest.qWait(100)
            assert sip.isdeleted(new_main) or not new_main.isVisible()
            assert sip.isdeleted(existing_viewer) or not existing_viewer.isVisible()
            assert not new_main.current_user and service.closed
            returned = next(
                w
                for w in self.topLevelWidgets()
                if isinstance(w, AuthenticationWindow) and w.isVisible()
            )
            print(
                "SESSION_EXPIRY_OK: changed password closed viewer and returned to login",
                flush=True,
            )
            returned.close()

            print("GUI_SMOKE_OK", flush=True)
            self.exit(0)
        except Exception:
            traceback.print_exc()
            self.exit(1)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Smoke checks require assertions. Run without -O.")
    with tempfile.TemporaryDirectory() as temporary:
        gui.BASE_DIRECTORY = Path(temporary)
        gui.REPORT_DIRECTORY = Path(temporary) / "reports"
        gui.QApplication = VerifiedApplication
        gui.start_application()
