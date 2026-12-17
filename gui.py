from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import logging
import sys
import threading
import warnings
from datetime import date, datetime
from pathlib import Path

import qrcode

logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QFont, QImage, QPainter, QPixmap, QStandardItem
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from analysis import AnalysisCancelled, analyze_video
from database import DatabaseError, DuplicateUserError, TOTPRequired, ValidationError
from reporting import (
    compile_report_filter,
    render_report_export,
    validate_export_destination,
    write_report_export,
)
from results_viewer import ResultsViewer
from security import (
    ReportCryptoError,
    decrypt_report_payload,
    generate_totp_secret,
    install_window_protection,
    is_encrypted_report,
    normalize_recovery_code,
    protect_window,
    set_protection_enabled,
    totp_provisioning_uri,
)
from ui_theme import (
    StudioCheckBox,
    build_main_workspace,
    configure_table,
    create_button,
    create_card,
    ensure_theme,
    fit_window,
    open_appearance_dialog,
    set_status_tone,
    setup_protection,
    show_protection,
    style_factor_input,
    sync_report_selection,
    wrapping_form,
)
from ui_theme import label as ui_label

BASE_DIRECTORY = Path(__file__).resolve().parent
REPORT_DIRECTORY = BASE_DIRECTORY / "reports"


def resolve_report_file(directory, file_name):
    """Resolve an existing report within its designated directory."""

    if not isinstance(file_name, str) or not file_name:
        return None

    if any(char in file_name for char in ("/", "\\", ":")):
        return None

    if not file_name.startswith("report_"):
        return None

    if not file_name.lower().endswith(".txt"):
        return None

    try:
        root = Path(directory).resolve()
        candidate = root / file_name

        if candidate.is_symlink() or candidate.is_junction():
            return None

        resolved = candidate.resolve(strict=True)

        if resolved.parent != root:
            return None

        if not resolved.is_file():
            return None

        return resolved

    except (OSError, ValueError, RuntimeError):
        return None


class ExportAuthorizationError(Exception):
    pass


def export_owned_report(
    database,
    user_id,
    file_name,
    format_name,
    destination,
    password,
    totp_code,
    *,
    include_interpretation=False,
    ai_selection=None,
):
    """Authorize and create one plaintext report export."""

    return _export_selection(
        database,
        user_id,
        ((file_name, destination),),
        format_name,
        password,
        totp_code,
        include_interpretation=include_interpretation,
        ai_selection=ai_selection,
    )


def export_report_batch(
    database, user_id, file_names, directory, password, totp_code, session_valid
):
    """Export a reviewed list in one operation. No authorization survives this call."""
    if (
        not callable(session_valid)
        or not isinstance(file_names, tuple)
        or not 1 <= len(file_names) <= 35
    ):
        raise ValueError("Select between 1 and 35 reports.")
    selection = tuple(
        (name, directory / Path(name).with_suffix(".json").name) for name in file_names
    )
    return _export_selection(
        database, user_id, selection, "json", password, totp_code, session_valid=session_valid
    )


def _export_selection(
    database,
    user_id,
    selection,
    format_name,
    password,
    totp_code,
    *,
    include_interpretation=False,
    ai_selection=None,
    session_valid=None,
):
    batch = session_valid is not None
    if batch and not session_valid():
        raise ExportAuthorizationError("Session expired. Sign in again.")
    if not batch and len(selection) != 1:
        raise ExportAuthorizationError("Batch export requires a signed-in session.")

    protected_directories = (
        BASE_DIRECTORY,
        REPORT_DIRECTORY,
        database.database_path.with_name(database.database_path.name + ".trusted"),
    )
    # Preflight the complete selection before consuming a code or creating any files.
    plan = []
    targets = set()
    for file_name, destination in selection:
        source = resolve_report_file(REPORT_DIRECTORY, file_name)
        if (
            source is None
            or not database.owns_report(user_id, file_name)
            or not is_encrypted_report(source)
        ):
            raise ExportAuthorizationError(
                "This report is unavailable or does not belong to your account."
            )
        target = validate_export_destination(destination, format_name, protected_directories)
        if target in targets:
            raise ValueError("Duplicate export destination.")
        targets.add(target)
        plan.append((file_name, source, target))

    if batch:
        authorized = database.authorize_report_batch(
            user_id, tuple(item[0] for item in plan), password, totp_code
        )
    else:
        authorized = database.authorize_report_export(
            user_id=user_id, file_name=plan[0][0], password=password, totp_code=totp_code
        )
    if not authorized:
        raise ExportAuthorizationError(
            "The password or authenticator code was rejected, or export authorization is unavailable."
        )

    logged = True
    for file_name, source, target in plan:
        if batch and (not session_valid() or not database.session_is_current(user_id)):
            raise ExportAuthorizationError("Session expired. Reopen the queue to resume.")
        current_source = resolve_report_file(REPORT_DIRECTORY, file_name)
        if (
            current_source != source
            or not database.owns_report(user_id, file_name)
            or not is_encrypted_report(source)
        ):
            raise ExportAuthorizationError("The report is no longer available.")
        report_data, report_text = decrypt_report_payload(source)
        content = render_report_export(
            report_data,
            report_text,
            format_name,
            include_interpretation=include_interpretation,
            ai_selection=ai_selection,
        )
        if batch and not database.session_is_current(user_id):
            raise ExportAuthorizationError("Session expired. Reopen the queue to resume.")
        exported_path = write_report_export(target, content, format_name, protected_directories)
        try:
            database.record_activity(
                user_id, "REPORT_EXPORTED", f"Report {file_name} exported as {format_name.upper()}."
            )
        except DatabaseError:
            logged = False
            logging.getLogger(__name__).warning("Recording completed report export failed")

    return (exported_path.parent if batch else exported_path), logged


def search_owned_reports(
    database,
    user_id,
    report_directory,
    query="",
    filters=None,
    date_from=None,
    date_to=None,
    cancel_callback=None,
    progress_callback=None,
):
    """Search authorized encrypted reports in memory."""

    # Validate even for an empty history; reuse across all authorized reports.
    match = compile_report_filter(dict(filters or {}))

    if date_from and date_to and date_from > date_to:
        raise ValueError("Start date cannot exceed end date.")

    records = database.list_owned_reports(user_id, query=query)

    matches = []
    skipped = 0
    total = len(records)

    for index, record in enumerate(records):
        if cancel_callback and cancel_callback():
            break

        try:
            if record.get("user_id") != user_id:
                skipped += 1
                continue

            if date_from or date_to:
                generated = date.fromisoformat(str(record["generated_at"])[:10])

                if date_from and generated < date_from:
                    continue

                if date_to and generated > date_to:
                    continue

            if not database.owns_report(user_id, record["file_name"]):
                skipped += 1
                continue

            report_path = resolve_report_file(report_directory, record["file_name"])

            if report_path is None:
                skipped += 1
                continue

            if not record.get("encrypted") or not is_encrypted_report(report_path):
                skipped += 1
                continue

            report_data, report_text = decrypt_report_payload(report_path)

            try:
                face_ids = match(report_data)

                if face_ids is not None:
                    matches.append(
                        {
                            "file_name": record["file_name"],
                            "report_path": str(report_path),
                            "video_source": record.get("video_source") or "",
                            "generated_at": record.get("generated_at") or "",
                            "person_count": record.get("person_count", 0),
                            "matching_face_ids": face_ids,
                        }
                    )

            finally:
                # Do not retain decrypted report contents.
                del report_data
                del report_text

        except (DatabaseError, ReportCryptoError, OSError, ValueError, TypeError, KeyError):
            # One missing, unreadable or malformed historical report should not end a search.
            skipped += 1
        except Exception as error:
            # Preserve the remaining results, but make unexpected failures diagnosable.
            # Do not log filenames, decrypted data or the exception message.
            logging.getLogger(__name__).warning(
                "Unexpected report search failure: %s", type(error).__name__
            )
            skipped += 1

        finally:
            if progress_callback:
                progress_callback(index + 1, total)

    return {
        "matches": matches,
        "skipped": skipped,
        "cancelled": bool(cancel_callback and cancel_callback()),
    }


class ReportSearchWorker(QThread):
    progress_changed = pyqtSignal(int, int)

    def __init__(
        self, database, user_id, report_directory, query, filters, date_from, date_to, parent=None
    ):
        super().__init__(parent)

        self.database = database
        self.user_id = user_id
        self.report_directory = report_directory
        self.query = query
        self.filters = dict(filters)
        self.date_from = date_from
        self.date_to = date_to

        self.result = None
        self.error = None

    def request_cancel(self):
        self.requestInterruption()

    def run(self):
        try:
            self.result = search_owned_reports(
                database=self.database,
                user_id=self.user_id,
                report_directory=self.report_directory,
                query=self.query,
                filters=self.filters,
                date_from=self.date_from,
                date_to=self.date_to,
                cancel_callback=self.isInterruptionRequested,
                progress_callback=self.progress_changed.emit,
            )

        except Exception as error:
            logging.getLogger(__name__).error("Report search failed (%s)", type(error).__name__)
            self.error = "Unable to search report history. Please try again."


class AnalysisWorker(QThread):
    progress_changed = pyqtSignal(int)
    status_changed = pyqtSignal(str)
    analysis_complete = pyqtSignal(int, str)
    analysis_failed = pyqtSignal(str)
    analysis_cancelled = pyqtSignal()

    def __init__(self, video_path, single_person_mode, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.single_person_mode = single_person_mode
        self._cancel_event = threading.Event()

    def request_cancel(self):
        self._cancel_event.set()
        self.requestInterruption()

    def run(self):
        try:
            count, report_path = analyze_video(
                self.video_path,
                progress_callback=self.progress_changed.emit,
                status_callback=self.status_changed.emit,
                single_person_mode=self.single_person_mode,
                cancel_callback=self._cancel_event.is_set,
            )
            self.analysis_complete.emit(count, report_path)
        except AnalysisCancelled:
            self.analysis_cancelled.emit()
        except Exception as error:
            logging.getLogger(__name__).error("Video analysis failed (%s)", type(error).__name__)
            if isinstance(error, FileNotFoundError):
                message = "A required file is missing. Check the video and run setup_models.py."
            elif isinstance(error, ValueError):
                message = "No usable video data. Choose a readable local video file."
            else:
                message = "Analysis could not finish. Check the video and local model setup."
            self.analysis_failed.emit(message)


class _ProtectedDialog(QDialog):
    """Common display protection for account and report dialogs."""

    capture_warning_title = ""

    def showEvent(self, event):
        super().showEvent(event)
        result = protect_window(self)
        if self.capture_warning_title:
            suffix = "" if result.success else " [capture protection unavailable]"
            self.setWindowTitle(self.capture_warning_title + suffix)

    def _scroll_body(self, *, margin, spacing):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(self.scroll_area, 1)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.setSpacing(spacing)
        self.scroll_area.setWidget(content)
        return outer, layout


def _remember_device_box():
    box = StudioCheckBox("Remember this device for 30 days")
    box.setToolTip(
        "Skip TOTP during ordinary login for 30 days. Your primary password will still be required."
    )
    return box


def _is_totp_code(code):
    return len(code) == 6 and code.isascii() and code.isdigit()


def _verification_input(placeholder, height):
    field = QLineEdit()
    field.setPlaceholderText(placeholder)
    field.setMaxLength(6)
    field.setMinimumHeight(height)
    field.setAlignment(Qt.AlignmentFlag.AlignCenter)
    field.setAccessibleName("Verification code")
    return field


class ReportSearchDialog(_ProtectedDialog):
    capture_warning_title = "Historical Report Search"

    def __init__(self, database, user_id, report_directory, parent=None):
        super().__init__(parent)

        self.database = database
        self.user_id = user_id
        self.report_directory = report_directory

        self.worker = None
        self.selected_report = None
        self.close_when_finished = False

        self.text_filters = {}
        self.numeric_filters = {}

        self.setWindowTitle(self.capture_warning_title)

        fit_window(self, 1150, 760)
        self.setMinimumSize(760, 390)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        heading = QLabel("Extended search")
        heading.setObjectName("header")
        layout.addWidget(heading)

        description = QLabel(
            "Search reports belonging to your account. "
            "Combined facial filters must match the same "
            "reported face. Attribute matches do not verify identity."
        )

        description.setWordWrap(True)
        layout.addWidget(description)

        description.setObjectName("hint")
        layout.setSpacing(10)
        columns = QHBoxLayout()
        columns.setSpacing(16)
        sidebar = QVBoxLayout()
        filters_area = QScrollArea()
        filters_area.setWidgetResizable(True)
        filters_area.setMinimumWidth(316)
        filters_area.setMaximumWidth(385)
        pane = QWidget()
        filters_area.setWidget(pane)
        groups = QVBoxLayout(pane)
        groups.setContentsMargins(0, 0, 8, 0)
        groups.setSpacing(10)

        def group(title):
            card, box = create_card(title)
            form = wrapping_form()
            form.setSpacing(8)
            box.addLayout(form)
            groups.addWidget(card)
            return form

        metadata_form = group("Report filters")

        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("File or video")

        metadata_form.addRow("Search text:", self.query_input)

        self.date_from_input = QLineEdit()
        self.date_to_input = QLineEdit()
        for caption, field in (("From", self.date_from_input), ("Through", self.date_to_input)):
            field.setPlaceholderText("YYYY-MM-DD")
            metadata_form.addRow(caption, field)

        self.analysis_mode_input = QComboBox()
        self.analysis_mode_input.addItem("Any analysis mode", None)

        self.analysis_mode_input.addItem("Single person", "Single-person video")

        self.analysis_mode_input.addItem(
            "Multiple people", "Automatic multi-person tracking with identity merging"
        )

        metadata_form.addRow("Analysis mode:", self.analysis_mode_input)

        attribute_form = group("Facial attributes")

        attributes = (
            ("glasses", "Glasses", "Glasses"),
            ("hair_color", "Hair colour", "Brown"),
            ("hair_length", "Hair length", "Short"),
            ("eye_color", "Eye colour", "Blue"),
            ("face_shape", "Face shape", "Oval"),
            ("facial_hair", "Facial hair", "Beard"),
            ("eye_shape", "Eye shape", "Almond"),
            ("nose_shape", "Nose proportions", ""),
        )

        for key, label, example in attributes:
            field = QLineEdit()
            field.setPlaceholderText(f"Any (e.g. {example})" if example else "Any")

            self.text_filters[key] = field

            attribute_form.addRow(f"{label}:", field)

        numeric_form = group("Measurements")

        numeric_fields = (
            ("age_min", "Minimum estimated age", "25"),
            ("age_max", "Maximum estimated age", "35"),
            ("quality_min", "Minimum quality (%)", "70"),
            ("duration_min", "Min. visible time (s)", "10"),
            ("coverage_min", "Min. video coverage (%)", "50"),
            ("appearances_min", "Minimum appearances", "2"),
        )

        for key, label, example in numeric_fields:
            field = QLineEdit()
            field.setPlaceholderText(f"Disabled (e.g. {example})")

            self.numeric_filters[key] = field

            numeric_form.addRow(f"{label}:", field)

        groups.addStretch()
        sidebar.addWidget(filters_area, 1)
        columns.addLayout(sidebar)
        results = QVBoxLayout()
        columns.addLayout(results, 1)
        layout.addLayout(columns, 1)
        actions = QHBoxLayout()

        self.search_button = create_button(
            "Search", "primaryButton", height=None, clicked=self._start_search
        )

        self.reset_button = QPushButton("Reset")

        self.cancel_button = QPushButton("Cancel Search")
        self.cancel_button.setEnabled(False)

        actions.addWidget(self.search_button, 2)
        actions.addWidget(self.reset_button, 1)
        actions.addWidget(self.cancel_button, 1)

        sidebar.addLayout(actions)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setAccessibleName("Report search progress")
        self.progress.setTextVisible(False)
        self.progress.setValue(0)

        results.addWidget(self.progress)

        self.status_label = ui_label("Enter filters and press Search.", "body")

        results.addWidget(self.status_label)

        self.results_table = QTableWidget(0, 5)
        self.results_table.setHorizontalHeaderLabels(
            ["Video", "Generated", "Total faces", "Matching faces", "Report filename"]
        )

        configure_table(self.results_table)
        self.results_table.setAccessibleName("Matching reports")
        header = self.results_table.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.results_table.setSortingEnabled(True)

        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        self.results_table.setColumnWidth(4, 310)
        header.setStretchLastSection(True)

        results.addWidget(self.results_table, 1)

        bottom = QHBoxLayout()

        self.open_button = create_button(
            "Open Selected Report", "primaryButton", height=None, clicked=self._open_selected_report
        )

        self.open_button.setEnabled(False)

        self.close_button = QPushButton("Close")

        bottom.addStretch()
        bottom.addWidget(self.close_button)
        bottom.addWidget(self.open_button)

        results.addLayout(bottom)

        self.reset_button.clicked.connect(self._reset_filters)

        self.cancel_button.clicked.connect(self._cancel_search)

        self.close_button.clicked.connect(self.reject)

        self.results_table.cellDoubleClicked.connect(self._open_selected_report)

        self.query_input.returnPressed.connect(self._start_search)

    def _collect_filters(self):
        filters = {}

        mode = self.analysis_mode_input.currentData()

        if mode is not None:
            filters["analysis_mode"] = mode

        for key, field in self.text_filters.items():
            value = field.text().strip()

            if value:
                filters[key] = value

        for key, field in self.numeric_filters.items():
            value = field.text().strip()

            if not value:
                continue

            try:
                number = float(value)

            except ValueError as error:
                raise ValueError(f"Invalid numeric value: {key}") from error

            if key in ("quality_min", "coverage_min"):
                number /= 100.0

            filters[key] = number

        start = self.date_from_input.text().strip()
        end = self.date_to_input.text().strip()

        try:
            date_from = date.fromisoformat(start) if start else None

            date_to = date.fromisoformat(end) if end else None

        except ValueError as error:
            raise ValueError("Enter dates using YYYY-MM-DD.") from error

        if date_from is not None and date_to is not None and date_from > date_to:
            raise ValueError("Start date cannot exceed end date.")

        compile_report_filter(filters)

        return filters, date_from, date_to

    def _reset_filters(self):
        if self.worker is not None:
            return

        self.query_input.clear()
        self.date_from_input.clear()
        self.date_to_input.clear()

        self.analysis_mode_input.setCurrentIndex(0)

        for field in (*self.text_filters.values(), *self.numeric_filters.values()):
            field.clear()

        self.results_table.setRowCount(0)
        self.open_button.setEnabled(False)
        self.progress.setValue(0)

        self.status_label.setText("Search filters cleared.")

    def _set_running(self, running):
        for control in (
            self.query_input,
            self.date_from_input,
            self.date_to_input,
            self.analysis_mode_input,
            *self.text_filters.values(),
            *self.numeric_filters.values(),
            self.search_button,
            self.reset_button,
            self.results_table,
        ):
            control.setEnabled(not running)

        self.open_button.setEnabled(not running and self.results_table.currentRow() >= 0)
        self.cancel_button.setEnabled(running)

    def _start_search(self):
        if self.worker is not None:
            return

        try:
            filters, date_from, date_to = self._collect_filters()

        except ValueError as error:
            QMessageBox.warning(self, "Invalid search filters", str(error))
            return

        self.results_table.setRowCount(0)
        self.progress.setValue(0)

        self.status_label.setText("Searching authorized reports...")

        self.worker = ReportSearchWorker(
            database=self.database,
            user_id=self.user_id,
            report_directory=self.report_directory,
            query=self.query_input.text().strip(),
            filters=filters,
            date_from=date_from,
            date_to=date_to,
            parent=self,
        )

        self.worker.progress_changed.connect(self._update_progress)

        self.worker.finished.connect(self._search_finished)

        self._set_running(True)
        self.worker.start()

    def _update_progress(self, current, total):
        percentage = int(current / total * 100) if total else 100

        self.progress.setValue(percentage)

        self.status_label.setText(f"Searching reports: {current}/{total}")

    def _cancel_search(self):
        if self.worker is not None:
            self.worker.request_cancel()

            self.cancel_button.setEnabled(False)

            self.status_label.setText("Cancelling search...")

    def _search_finished(self):
        worker = self.worker

        if worker is None:
            return

        result = worker.result
        error = worker.error

        self.worker = None
        worker.deleteLater()

        if self.close_when_finished:
            self._set_running(False)
            super().reject()
            return

        if error is not None:
            self.status_label.setText(f"Search failed: {error}")

        elif result is not None:
            if result["cancelled"]:
                self.status_label.setText("Search cancelled.")

            else:
                self._populate_results(result["matches"])

                self.progress.setValue(100)

                self.status_label.setText(
                    f"{len(result['matches'])} "
                    f"matching report(s). "
                    f"{result['skipped']} unavailable "
                    "or unreadable report(s) skipped."
                )

        self._set_running(False)

    def _populate_results(self, matches):
        self.results_table.setSortingEnabled(False)
        self.results_table.clearContents()
        self.results_table.setRowCount(len(matches))

        for row, record in enumerate(matches):
            face_ids = record["matching_face_ids"]

            values = (
                Path(record["video_source"]).name or "Unknown video",
                record["generated_at"],
                record["person_count"],
                ", ".join(map(str, face_ids)) or "No faces",
                record["file_name"],
            )

            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                if column == 2 and isinstance(value, int):
                    item.setData(Qt.ItemDataRole.DisplayRole, value)

                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, record["report_path"])

                self.results_table.setItem(row, column, item)

        self.results_table.setSortingEnabled(True)
        if matches:
            self.results_table.selectRow(0)

        self.results_table.resizeRowsToContents()

    def _open_selected_report(self, *_args):
        if self.worker is not None:
            return

        row = self.results_table.currentRow()

        if row < 0:
            return

        item = self.results_table.item(row, 0)

        if item is None:
            return

        self.selected_report = item.data(Qt.ItemDataRole.UserRole)

        if self.selected_report:
            self.accept()

    def reject(self):
        if self.worker is not None:
            self.close_when_finished = True
            self._cancel_search()
            return

        super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self.close_when_finished = True
            self._cancel_search()
            event.ignore()
            return

        super().closeEvent(event)


def mask_email(email):
    """Hide approximately half of the email's local part."""

    if not isinstance(email, str) or "@" not in email:
        return "Unavailable"

    local, domain = email.rsplit("@", 1)

    if not local or not domain:
        return "Unavailable"

    visible_count = len(local) // 2

    masked_local = local[:visible_count] + "*" * (len(local) - visible_count)

    return f"{masked_local}@{domain}"


def create_totp_qr_pixmap(uri):
    """Render a QR code entirely in memory."""

    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)

    qr.add_data(uri)
    qr.make(fit=True)

    matrix = qr.get_matrix()
    scale = 6
    size = len(matrix) * scale

    image = QImage(size, size, QImage.Format.Format_RGB32)

    image.fill(Qt.GlobalColor.white)

    painter = QPainter(image)

    try:
        for y, row in enumerate(matrix):
            for x, dark in enumerate(row):
                if dark:
                    painter.fillRect(x * scale, y * scale, scale, scale, Qt.GlobalColor.black)

    finally:
        painter.end()

    return QPixmap.fromImage(image)


class TOTPSetupDialog(_ProtectedDialog):
    def __init__(self, database, current_user, unlock_token, parent=None):
        super().__init__(parent)

        self.database = database
        self.current_user = current_user
        self.unlock_token = unlock_token

        self.secret = generate_totp_secret()
        self.attempts = 0

        self.setWindowTitle("Set Up Two-Factor Authentication")

        fit_window(self, 540, 690)
        self.setMinimumSize(420, 350)
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self._build_ui()

    def _build_ui(self):
        _, layout = self._scroll_body(margin=24, spacing=12)
        self.setup_layout = layout
        layout.addWidget(ui_label("Set Up Two-Factor Authentication", "header"))

        instructions = QLabel(
            "1. Open your authenticator application.\n"
            "2. Add a new account by scanning the QR code.\n"
            "3. Enter the generated six-digit code."
        )

        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        uri = totp_provisioning_uri(self.secret, self._provisioning_name())
        self.qr_label = QLabel()
        self.qr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.qr_label.setPixmap(create_totp_qr_pixmap(uri))

        layout.addWidget(self.qr_label)

        manual_label = QLabel("Manual setup key")

        layout.addWidget(manual_label)

        self.secret_input = QLineEdit(self.secret)
        manual_label.setBuddy(self.secret_input)

        self.secret_input.setReadOnly(True)
        self.secret_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.secret_input.setMinimumHeight(36)

        layout.addWidget(self.secret_input)

        self.show_secret = StudioCheckBox("Show manual setup key")
        self.show_secret.toggled.connect(self._toggle_secret)

        layout.addWidget(self.show_secret)

        code_label = QLabel("Verification code")

        layout.addWidget(code_label)

        self.code_input = _verification_input("Enter six-digit code", 42)
        layout.addWidget(self.code_input)

        self.remember_device = _remember_device_box()
        layout.addWidget(self.remember_device)

        notice = QLabel(
            "Keep your setup key private. "
            "Anyone with this key can generate "
            "your verification codes."
        )

        notice.setWordWrap(True)
        notice.setObjectName("warning")
        layout.addWidget(notice)

        self.enable_button = create_button(
            "Verify and Enable TOTP", "primaryButton", height=42, clicked=self._confirm
        )

        self.setup_actions = QHBoxLayout()
        self.setup_actions.addStretch()
        layout.addLayout(self.setup_actions)

        self.code_input.returnPressed.connect(self._confirm)

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)

        self.setup_actions.addWidget(cancel_button)
        self.setup_actions.addWidget(self.enable_button)

    def _provisioning_name(self):
        return self.current_user["username"]

    def _toggle_secret(self, checked):
        self.secret_input.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )

    def _save_totp(self, code):
        return self.database.enable_totp(
            user_id=self.current_user["id"],
            secret=self.secret,
            code=code,
            unlock_token=self.unlock_token,
        )

    def _confirm(self):
        code = self.code_input.text().strip()

        if not _is_totp_code(code):
            QMessageBox.warning(self, "Invalid code", "Enter exactly six digits.")
            return

        self.code_input.clear()

        try:
            enabled = self._save_totp(code)

        except DatabaseError:
            QMessageBox.critical(self, "Setup failed", "The TOTP credential could not be saved.")
            return

        if not enabled:
            self.attempts += 1

            if self.attempts >= 5:
                QMessageBox.warning(
                    self,
                    "Setup cancelled",
                    "Too many unsuccessful attempts. Restart the setup process.",
                )

                self.reject()
                return

            QMessageBox.warning(
                self,
                "Verification failed",
                "Incorrect code or invalid authorization. "
                "Check your authenticator and device time.",
            )
            return

        self.accept()

    def done(self, result):
        self.secret_input.clear()
        self.code_input.clear()
        self.qr_label.clear()

        self.secret = None
        self.unlock_token = None

        super().done(result)


class TOTPReplacementDialog(TOTPSetupDialog):
    def __init__(self, database, current_user, unlock_token, parent=None):
        super().__init__(database, current_user, unlock_token, parent)

        self.replacement_codes = None

        self.setWindowTitle("Replace Authenticator")

        fit_window(self, 600, 720)

        self.enable_button.setText("Verify and Replace Authenticator")

        layout = self.setup_layout

        position = layout.indexOf(self.setup_actions)

        notice = QLabel(
            "Add the new QR code as a separate account "
            "in your authenticator application. "
            "Do not remove the old authenticator "
            "until replacement succeeds."
        )

        notice.setWordWrap(True)
        notice.setObjectName("warning")

        layout.insertWidget(position, notice)

        self.old_factor_label = QLabel("Current authenticator code")

        layout.insertWidget(position + 1, self.old_factor_label)

        self.old_factor_input = QLineEdit()
        self.old_factor_label.setBuddy(self.old_factor_input)

        self.old_factor_input.setMaxLength(6)
        self.old_factor_input.setMinimumHeight(36)
        self.old_factor_input.setPlaceholderText("Enter code from your old authenticator")

        layout.insertWidget(position + 2, self.old_factor_input)

        self.use_recovery_checkbox = StudioCheckBox(
            "I no longer have access to my old authenticator"
        )

        self.use_recovery_checkbox.toggled.connect(self._toggle_old_factor)

        layout.insertWidget(position + 3, self.use_recovery_checkbox)

        warning = QLabel(
            "Replacing your authenticator will revoke "
            "device trust and invalidate all previous "
            "recovery codes. New recovery codes "
            "will be generated."
        )

        warning.setWordWrap(True)

        layout.insertWidget(position + 4, warning)

    def _provisioning_name(self):
        suffix = datetime.now().strftime("%Y%m%d-%H%M%S")

        return f"{self.current_user['username']} (replacement {suffix})"

    def _toggle_old_factor(self, enabled):
        self.old_factor_input.clear()

        if enabled:
            self.old_factor_label.setText("Unused recovery code")

            self.old_factor_input.setMaxLength(35)
            self.old_factor_input.setEchoMode(QLineEdit.EchoMode.Password)
            self.old_factor_input.setPlaceholderText("Enter one unused recovery code")

        else:
            self.old_factor_label.setText("Current authenticator code")

            self.old_factor_input.setMaxLength(6)
            self.old_factor_input.setEchoMode(QLineEdit.EchoMode.Normal)
            self.old_factor_input.setPlaceholderText("Enter code from your old authenticator")

    def _save_totp(self, code):
        old_factor = self.old_factor_input.text().strip()

        self.old_factor_input.clear()

        recovering = self.use_recovery_checkbox.isChecked()
        self.replacement_codes = self.database.replace_totp(
            self.current_user["id"],
            self.secret,
            code,
            self.unlock_token,
            recovery_code=old_factor if recovering else None,
            old_totp_code=None if recovering else old_factor,
        )

        return self.replacement_codes is not None

    def done(self, result):
        self.old_factor_input.clear()

        if result != QDialog.DialogCode.Accepted:
            self.replacement_codes = None

        super().done(result)


class RecoveryCodesDialog(_ProtectedDialog):
    def __init__(self, codes, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Recovery Codes")
        fit_window(self, 620, 480)
        self.setMinimumSize(420, 350)
        self.setSizeGripEnabled(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(10)

        heading = QLabel("Your recovery codes")
        heading.setObjectName("header")
        heading.setWordWrap(True)

        layout.addWidget(heading)

        description = QLabel(
            "Store these codes somewhere safe and private. "
            "Each code can be used once instead of a "
            "verification code from your authenticator."
        )

        description.setWordWrap(True)
        layout.addWidget(description)

        self.codes_view = QPlainTextEdit()
        self.codes_view.setPlainText("\n".join(codes))
        self.codes_view.setReadOnly(True)
        self.codes_view.setObjectName("codes")

        layout.addWidget(self.codes_view, 1)

        warning = QLabel(
            "These codes will only be displayed once. "
            "They cannot be retrieved after this "
            "window is closed."
        )

        warning.setWordWrap(True)
        warning.setObjectName("warning")

        layout.addWidget(warning)

        self.saved_checkbox = StudioCheckBox("I have saved my recovery codes")

        layout.addWidget(self.saved_checkbox)

        self.finish_button = create_button("Done", "primaryButton", height=40, clicked=self.accept)

        self.finish_button.setEnabled(False)

        self.saved_checkbox.toggled.connect(self.finish_button.setEnabled)

        layout.addWidget(self.finish_button, 0, Qt.AlignmentFlag.AlignRight)

    def reject(self):
        if not self.saved_checkbox.isChecked():
            answer = QMessageBox.question(
                self,
                "Close recovery codes?",
                "These codes cannot be displayed again. Are you sure you want to close?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

        super().reject()

    def done(self, result):
        self.codes_view.clear()
        super().done(result)


class AccountSettingsDialog(_ProtectedDialog):
    capture_warning_title = "Account Settings"

    def __init__(self, database, current_user, unlock_token, parent=None):
        super().__init__(parent)

        self.database = database
        self.current_user = current_user
        self.unlock_token = unlock_token

        self.setWindowTitle(self.capture_warning_title)

        fit_window(self, 720, 700)
        self.setMinimumSize(420, 350)
        self.setSizeGripEnabled(True)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self._build_ui()

    def _build_ui(self):
        outer_layout, layout = self._scroll_body(margin=16, spacing=9)
        outer_layout.setSpacing(0)
        layout.parentWidget().setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        heading = QLabel("Account Settings")
        heading.setObjectName("header")

        layout.addWidget(heading)

        information = QLabel("View your account information and manage your primary password.")
        information.setWordWrap(True)

        layout.addWidget(information)

        self._add_profile(layout)
        self._add_password_form(layout)
        self._add_security_controls(layout)
        layout.addStretch()

        close_button = create_button("Close", "secondaryButton", height=None, clicked=self.reject)

        footer = QHBoxLayout()
        footer.setContentsMargins(24, 10, 24, 10)
        footer.addStretch()
        footer.addWidget(close_button)

        outer_layout.addLayout(footer)

    def _add_profile(self, layout):
        profile_card = QFrame()
        profile_card.setObjectName("card")

        profile_layout = wrapping_form(profile_card, expand=True)

        self.profile_inputs = {}

        editable_fields = (
            ("First name", "first_name", 50),
            ("Last name", "last_name", 50),
            ("Username", "username", 20),
        )

        for label, key, maximum_length in editable_fields:
            field = QLineEdit()
            field.setText(str(self.current_user.get(key) or ""))
            field.setMinimumHeight(36)
            field.setMaxLength(maximum_length)

            self.profile_inputs[key] = field

            profile_layout.addRow(f"{label}:", field)

        self.masked_email = QLineEdit(mask_email(self.current_user.get("email")))
        self.masked_email.setReadOnly(True)
        self.masked_email.setMinimumHeight(36)
        self.masked_email.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.masked_email.setToolTip("Email changes will require two-factor authentication.")

        profile_layout.addRow("Email:", self.masked_email)

        self.change_email_button = create_button(
            "Change Email Address", "primaryButton", height=36, clicked=self._change_email
        )

        self.change_email_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.change_email_button.setAutoDefault(False)
        self.change_email_button.setEnabled(False)

        profile_layout.addRow("", self.change_email_button)

        email_notice = QLabel("Email changes require two-factor verification.")
        email_notice.setObjectName("hint")
        email_notice.setWordWrap(True)

        profile_layout.addRow("", email_notice)

        readonly_fields = (("Account created", "created_at"), ("Last login", "last_login_at"))

        for label, key in readonly_fields:
            value = QLabel(str(self.current_user.get(key) or "Unknown"))
            value.setTextFormat(Qt.TextFormat.PlainText)
            value.setWordWrap(True)

            profile_layout.addRow(f"{label}:", value)

        self.save_profile_button = create_button(
            "Save profile", "primaryButton", height=40, clicked=self._save_profile
        )

        self.save_profile_button.setAutoDefault(False)

        profile_layout.addRow("", self.save_profile_button)
        self.save_profile_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

        layout.addWidget(profile_card)

    def _add_password_form(self, layout):
        section, section_layout = create_card("Change primary password")
        layout.addWidget(section)

        password_form = wrapping_form(expand=True)

        self.current_password = QLineEdit()
        self.new_password = QLineEdit()
        self.confirm_password = QLineEdit()

        for field in (self.current_password, self.new_password, self.confirm_password):
            field.setEchoMode(QLineEdit.EchoMode.Password)
            field.setMinimumHeight(38)
            field.setMaxLength(100)

        self.current_password.setPlaceholderText("Enter current password")

        self.new_password.setPlaceholderText("Enter new password")

        self.confirm_password.setPlaceholderText("Repeat new password")

        password_form.addRow("Current password:", self.current_password)
        password_form.addRow("New password:", self.new_password)
        password_form.addRow("Confirm password:", self.confirm_password)

        section_layout.addLayout(password_form)

        self.show_passwords = StudioCheckBox("Show passwords")
        self.show_passwords.toggled.connect(self._toggle_password_visibility)

        section_layout.addWidget(self.show_passwords)

        self.change_button = create_button(
            "Change Password", "primaryButton", height=40, clicked=self._change_password
        )

        section_layout.addWidget(self.change_button, 0, Qt.AlignmentFlag.AlignRight)

    def _add_security_controls(self, layout):
        section, section_layout = create_card("Two-factor authentication")
        layout.addWidget(section)

        self.totp_status = QLabel()
        self.totp_status.setWordWrap(True)

        section_layout.addWidget(self.totp_status)

        self.enable_totp_button = create_button(
            "Set Up Authenticator", "primaryButton", height=40, clicked=self._setup_totp
        )

        section_layout.addWidget(self.enable_totp_button, 0, Qt.AlignmentFlag.AlignRight)

        self._refresh_totp_status()

        self.trust_checkbox = StudioCheckBox("Remember this device for 30 days")
        self.trust_checkbox.setEnabled(False)
        self.trust_checkbox.clicked.connect(self._device_trust_clicked)

        section_layout.addWidget(self.trust_checkbox)

        self.trust_status = QLabel()
        self.trust_status.setWordWrap(True)

        section_layout.addWidget(self.trust_status)

        self._refresh_device_trust()

        section, section_layout = create_card("Recovery codes")
        layout.addWidget(section)

        self.recovery_status = QLabel()
        self.recovery_status.setWordWrap(True)

        section_layout.addWidget(self.recovery_status)

        self.generate_recovery_button = create_button(
            "Generate Recovery Codes",
            "primaryButton",
            height=40,
            clicked=self._generate_recovery_codes,
        )

        section_layout.addWidget(self.generate_recovery_button, 0, Qt.AlignmentFlag.AlignRight)

        self._refresh_recovery_codes()

    def _refresh_recovery_codes(self):
        try:
            enabled = self.database.is_totp_enabled(self.current_user["id"])

            remaining = self.database.recovery_codes_remaining(self.current_user["id"])

        except DatabaseError:
            self.recovery_status.setText("Recovery code status unavailable.")

            self.generate_recovery_button.setEnabled(False)
            return

        self.generate_recovery_button.setEnabled(enabled)

        if not enabled:
            self.recovery_status.setText("Enable two-factor authentication first.")

            return

        if remaining == 0:
            self.recovery_status.setText(
                "No unused recovery codes available. "
                "Generate backup codes to protect "
                "your account from authenticator loss."
            )

            set_status_tone(self.recovery_status, "warning")

            self.generate_recovery_button.setText("Generate Recovery Codes")

        else:
            self.recovery_status.setText(f"{remaining} of 8 recovery codes remaining.")

            set_status_tone(self.recovery_status, "success" if remaining > 2 else "warning")

            self.generate_recovery_button.setText("Regenerate Recovery Codes")

    def _generate_recovery_codes(self):
        answer = QMessageBox.question(
            self,
            "Generate recovery codes?",
            "Generating new recovery codes permanently "
            "invalidates all previous codes.\n\n"
            "Do you want to continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if answer != QMessageBox.StandardButton.Yes:
            return

        code, accepted = QInputDialog.getText(
            self,
            "Verify Your Identity",
            "Enter a fresh six-digit authenticator code:",
            QLineEdit.EchoMode.Normal,
        )

        if not accepted:
            return

        try:
            codes = self.database.regenerate_recovery_codes(
                self.current_user["id"], code.strip(), self.unlock_token
            )

        except DatabaseError:
            QMessageBox.critical(
                self, "Generation failed", "Recovery codes could not be generated."
            )
            return

        finally:
            del code

        if codes is None:
            QMessageBox.warning(
                self,
                "Verification failed",
                "Your verification code was rejected. "
                "It may be incorrect, previously used, "
                "or verification may be temporarily locked.",
            )
            return

        dialog = RecoveryCodesDialog(codes, parent=self)

        codes.clear()

        try:
            dialog.exec()

        finally:
            dialog.deleteLater()

        self._refresh_recovery_codes()

    def _refresh_device_trust(self):
        try:
            expires = self.database.device_trust_expires(self.current_user["id"])

        except DatabaseError:
            self.trust_checkbox.setChecked(False)
            self.trust_checkbox.setEnabled(False)

            self.trust_status.setText("Device trust status unavailable.")

            return

        trusted = expires is not None

        self.trust_checkbox.setChecked(trusted)
        self.trust_checkbox.setEnabled(trusted)

        if trusted:
            expiration = datetime.fromtimestamp(expires).strftime("%Y-%m-%d %H:%M")

            self.trust_status.setText(
                f"Trusted until: {expiration}\n"
                "Uncheck the option to require "
                "TOTP on your next login."
            )

            set_status_tone(self.trust_status, "success")

        else:
            self.trust_status.setText(
                "Device not trusted. You can remember this device after successful TOTP login."
            )

            set_status_tone(self.trust_status, "neutral")

    def _device_trust_clicked(self, checked):
        if checked:
            self._refresh_device_trust()
            return

        try:
            revoked = self.database.revoke_device_trust(self.current_user["id"], self.unlock_token)

        except DatabaseError:
            revoked = False

        self._refresh_device_trust()

        if not revoked:
            QMessageBox.warning(self, "Revocation failed", "Device trust could not be revoked.")
            return

        QMessageBox.information(
            self,
            "Device trust revoked",
            "Two-factor authentication will be required the next time you log in.",
        )

    def _refresh_totp_status(self):
        try:
            enabled = self.database.is_totp_enabled(self.current_user["id"])

        except DatabaseError:
            self.change_email_button.setEnabled(False)
            set_status_tone(self.totp_status, "warning")
            self.totp_status.setText("Authentication status unavailable")

            self.enable_totp_button.setEnabled(False)
            return

        self.change_email_button.setEnabled(enabled)
        self.enable_totp_button.setEnabled(True)

        if enabled:
            self.totp_status.setText("Enabled — authenticator application")

            set_status_tone(self.totp_status, "success")

            self.enable_totp_button.setText("Replace Authenticator")

        else:
            self.totp_status.setText("Disabled — password-only authentication")

            set_status_tone(self.totp_status, "warning")

            self.enable_totp_button.setText("Set Up Authenticator")

    def _setup_totp(self):
        if not self.unlock_token:
            return

        try:
            replacing = self.database.is_totp_enabled(self.current_user["id"])

        except DatabaseError:
            QMessageBox.critical(
                self, "Authentication error", "Could not retrieve authenticator status."
            )
            return

        if replacing:
            dialog = TOTPReplacementDialog(
                database=self.database,
                current_user=self.current_user,
                unlock_token=self.unlock_token,
                parent=self,
            )

        else:
            dialog = TOTPSetupDialog(
                database=self.database,
                current_user=self.current_user,
                unlock_token=self.unlock_token,
                parent=self,
            )

        replacement_codes = None

        try:
            result = dialog.exec()

            if replacing and result == QDialog.DialogCode.Accepted:
                replacement_codes = dialog.replacement_codes

                dialog.replacement_codes = None

        finally:
            dialog.deleteLater()

        self._refresh_totp_status()
        self._refresh_device_trust()
        self._refresh_recovery_codes()

        if result != QDialog.DialogCode.Accepted:
            return

        if replacing:
            QMessageBox.information(
                self,
                "Authenticator replaced",
                "Your new authenticator has been configured.\n\n"
                "Previous recovery codes and device trust "
                "have been invalidated.",
            )

            if replacement_codes:
                recovery_dialog = RecoveryCodesDialog(replacement_codes, parent=self)

                replacement_codes.clear()

                try:
                    recovery_dialog.exec()

                finally:
                    recovery_dialog.deleteLater()

            self.accept()

        else:
            QMessageBox.information(
                self,
                "Two-factor authentication enabled",
                "Your authenticator has been configured.\n\n"
                "Your next login will require your "
                "password and a new verification code.",
            )

            self.accept()

    def _change_email(self):
        new_email, accepted = QInputDialog.getText(
            self, "Change Email Address", "Enter your new email address:", QLineEdit.EchoMode.Normal
        )

        if not accepted:
            return

        new_email = new_email.strip()

        if not new_email:
            QMessageBox.warning(self, "Invalid email", "Enter a new email address.")
            return

        code, accepted = QInputDialog.getText(
            self,
            "Verify Your Identity",
            "Enter a fresh six-digit authenticator code:",
            QLineEdit.EchoMode.Normal,
        )

        if not accepted:
            return

        try:
            updated_email = self.database.change_email(
                self.current_user["id"], new_email, code.strip(), self.unlock_token
            )

        except (ValidationError, DuplicateUserError) as error:
            QMessageBox.warning(self, "Invalid email", str(error))
            return

        except DatabaseError:
            QMessageBox.critical(
                self, "Email change failed", "The email address could not be updated."
            )
            return

        finally:
            del code

        if updated_email is None:
            QMessageBox.warning(
                self,
                "Verification failed",
                "The authenticator code was rejected or authorization is no longer valid.",
            )
            return

        self.current_user["email"] = updated_email

        self.masked_email.setText(mask_email(updated_email))

        self._refresh_device_trust()

        QMessageBox.information(
            self,
            "Email updated",
            "Your email address has been updated.\n\nExisting device trust has been revoked.",
        )

    def _save_profile(self):
        values = {key: field.text().strip() for key, field in self.profile_inputs.items()}

        if any(not value for value in values.values()):
            QMessageBox.warning(
                self, "Missing information", "Complete all editable account fields."
            )
            return

        if all(value == self.current_user.get(key) for key, value in values.items()):
            QMessageBox.information(self, "No changes", "Account information has not changed.")
            return

        try:
            updated = self.database.update_profile(
                self.current_user["id"],
                first_name=values["first_name"],
                last_name=values["last_name"],
                username=values["username"],
                unlock_token=self.unlock_token,
            )

        except (ValidationError, DuplicateUserError) as error:
            QMessageBox.warning(self, "Invalid account information", str(error))
            return

        except DatabaseError as error:
            QMessageBox.critical(self, "Database error", str(error))
            self.change_email_button.setEnabled(False)
            return

        if updated is None:
            QMessageBox.warning(
                self,
                "Authorization required",
                "Your settings authorization is no longer valid. Reopen Account Settings.",
            )

            self.reject()
            return

        self.current_user = updated

        for key, field in self.profile_inputs.items():
            field.setText(str(updated.get(key) or ""))

        QMessageBox.information(
            self, "Account updated", "Your account information was successfully updated."
        )

    def _toggle_password_visibility(self, checked):
        mode = QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password

        for field in (self.current_password, self.new_password, self.confirm_password):
            field.setEchoMode(mode)

    def _clear_password_fields(self):
        self.current_password.clear()
        self.new_password.clear()
        self.confirm_password.clear()
        self.show_passwords.setChecked(False)

    def _change_password(self):
        current = self.current_password.text()
        new = self.new_password.text()
        confirmation = self.confirm_password.text()

        if not current or not new or not confirmation:
            QMessageBox.warning(self, "Missing information", "Complete all password fields.")
            return

        if len(new) < 8:
            QMessageBox.warning(
                self, "Invalid password", "The new password must contain at least eight characters."
            )
            return

        if new != confirmation:
            QMessageBox.warning(
                self, "Passwords do not match", "Enter the same new password twice."
            )
            return

        if current == new:
            QMessageBox.warning(
                self, "Invalid password", "The new password must differ from the current password."
            )
            return

        code = None

        try:
            totp_enabled = self.database.is_totp_enabled(self.current_user["id"])

            if totp_enabled:
                code, accepted = QInputDialog.getText(
                    self,
                    "Verify Your Identity",
                    "Enter a fresh six-digit authenticator code:",
                    QLineEdit.EchoMode.Normal,
                )

                if not accepted:
                    return

                code = code.strip()

            changed = self.database.change_password(
                self.current_user["id"], current, new, totp_code=code
            )

        except ValidationError as error:
            QMessageBox.warning(self, "Invalid password", str(error))
            return

        except DatabaseError:
            QMessageBox.critical(
                self, "Password change failed", "The password could not be updated."
            )
            return

        finally:
            self._clear_password_fields()

            del current
            del new
            del confirmation
            del code

        if not changed:
            QMessageBox.warning(
                self,
                "Verification failed",
                "The current password or authenticator code was rejected.",
            )
            return

        QMessageBox.information(
            self,
            "Password changed",
            "Your primary password was successfully "
            "changed.\n\n"
            "Existing device trust has been revoked.",
        )

        self.accept()

    def done(self, result):
        self.database.revoke_profile_unlock(self.unlock_token)

        self.unlock_token = None
        self._clear_password_fields()

        super().done(result)


class ExportReportDialog(_ProtectedDialog):
    def __init__(
        self,
        database,
        user_id,
        file_name,
        session_valid,
        parent=None,
        *,
        ai_selection=None,
        fixed_destination: Path | None = None,
        batch_files: tuple[str, ...] = (),
    ):
        super().__init__(parent)

        self.database = database
        self.user_id = user_id
        self.file_name = file_name
        self.session_valid = session_valid
        self.export_path = None
        self.ai_selection = ai_selection
        self._fixed_destination = fixed_destination
        self._batch_files = tuple(batch_files)
        if self._batch_files and (not fixed_destination or file_name is not None):
            raise ValueError("A batch requires a fixed directory and a list of reports.")

        self.setWindowTitle("Export Analysis Report")
        fit_window(self, 690, 680)
        self.setMinimumSize(420, 350)
        self.setSizeGripEnabled(True)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)

        outer_layout, layout = self._scroll_body(margin=24, spacing=14)

        heading = QLabel("Secure export")
        heading.setObjectName("header")
        heading.setWordWrap(True)

        layout.addWidget(heading)

        if self._batch_files:
            heading.setText(f"Export {len(self._batch_files)} reports")
            selection = QPlainTextEdit()
            selection.setAccessibleName("Reports in this batch")
            selection.setReadOnly(True)
            selection.setPlainText("\n".join(self._batch_files))
            selection.setMaximumHeight(100)
            layout.addWidget(selection)
            description = QLabel(
                "One fresh code authorizes only the listed reports. "
                "Each report will be saved as a separate unencrypted JSON file."
            )
        else:
            report_label = QLabel(file_name)
            report_label.setTextFormat(Qt.TextFormat.PlainText)
            report_label.setWordWrap(True)
            layout.addWidget(report_label)

            description = QLabel(
                "Create a separate copy of this report. "
                "The original encrypted report "
                "will remain unchanged."
            )

        description.setWordWrap(True)
        layout.addWidget(description)

        self.format_combo = QComboBox()

        for label, value in (
            ("TXT — Formatted text", "txt"),
            ("CSV — Spreadsheet data", "csv"),
            ("JSON — Structured data", "json"),
            ("HTML — Browser-readable report", "html"),
        ):
            self.format_combo.addItem(label, value)

        form = wrapping_form(expand=True)

        form.addRow("Export format:", self.format_combo)

        if fixed_destination is None:
            self.destination_input = QLineEdit()
            self.destination_input.setReadOnly(True)
            self.destination_input.setAccessibleName("Export destination")
            self.destination_input.setPlaceholderText("Choose an export destination")
            self.destination_input.textChanged.connect(self.destination_input.setToolTip)
            destination_row = QHBoxLayout()
            browse_button = create_button(
                "Browse", "secondaryButton", height=None, clicked=self._choose_destination
            )
            browse_button.setAutoDefault(False)
            destination_row.addWidget(self.destination_input, 1)
            destination_row.addWidget(browse_button)
            form.addRow("Destination:", destination_row)
        else:
            index = self.format_combo.findData(
                "json" if self._batch_files else fixed_destination.suffix[1:].lower()
            )
            if index < 0 or not fixed_destination.is_absolute():
                raise ValueError("Invalid fixed export destination.")
            self.format_combo.setCurrentIndex(index)
            self.format_combo.setEnabled(False)
            # Show the entire batch target, not just the end of a long path.
            destination_label = QLabel(str(fixed_destination))
            destination_label.setTextFormat(Qt.TextFormat.PlainText)
            destination_label.setWordWrap(True)
            destination_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            form.addRow("Batch destination:", destination_label)

        self.password_input = QLineEdit()
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_input.setMaxLength(100)
        self.password_input.setPlaceholderText("Enter your primary password")

        self.totp_input = QLineEdit()
        self.totp_input.setMaxLength(6)
        self.totp_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.totp_input.setPlaceholderText("Fresh six-digit authenticator code")

        destination_card, details = create_card("File and content")
        details.addLayout(form)
        layout.addWidget(destination_card)
        authorization, checks = create_card("Verify your identity")
        form = wrapping_form()
        form.addRow("Primary password:", self.password_input)
        form.addRow("Authenticator code:", self.totp_input)

        checks.addLayout(form)
        layout.addWidget(authorization)

        self.format_combo.currentIndexChanged.connect(self._format_changed)

        warning = ui_label(
            "Plaintext copy: anyone with access to the exported file can read it without signing in.",
            "warning",
        )
        layout.addWidget(warning)

        self.include_interpretation_checkbox = StudioCheckBox("Include report interpretation")

        details.addWidget(self.include_interpretation_checkbox)
        self.confirm_checkbox = StudioCheckBox("I understand this copy will not be encrypted.")

        if self._batch_files:
            self.include_interpretation_checkbox.hide()
            self.confirm_checkbox.setText("I understand these files will not be encrypted.")
        layout.addWidget(self.confirm_checkbox)
        layout.addStretch()

        self.export_button = create_button(
            "Verify and Export", "primaryButton", height=42, clicked=self._submit
        )
        self.export_button.setDefault(True)
        self.export_button.setEnabled(False)
        self._format_changed()

        self.confirm_checkbox.toggled.connect(self.export_button.setEnabled)

        cancel_button = create_button("Cancel", "secondaryButton", height=None, clicked=self.reject)
        cancel_button.setAutoDefault(False)

        footer = QHBoxLayout()
        footer.setContentsMargins(24, 10, 24, 16)
        footer.addStretch()
        footer.addWidget(cancel_button)
        footer.addWidget(self.export_button)

        outer_layout.addLayout(footer)

    def _format_changed(self, *_):
        format_name = self.format_combo.currentData()
        if self._fixed_destination is None and (destination := self.destination_input.text()):
            self.destination_input.setText(str(Path(destination).with_suffix("." + format_name)))
        if self._batch_files:
            self.export_button.setText(f"Verify and Export {len(self._batch_files)} Reports")
        else:
            self.export_button.setText("Verify and Export " + format_name.upper())

    def _choose_destination(self):
        if self._fixed_destination is not None:
            return
        format_name = self.format_combo.currentData()

        directory = Path.home() / "Documents"

        if not directory.is_dir():
            directory = Path.home()

        suggested = self.destination_input.text() or str(
            directory / f"{Path(self.file_name).stem}_export.{format_name}"
        )

        destination, _ = QFileDialog.getSaveFileName(
            self,
            "Choose Export Destination",
            suggested,
            (f"{format_name.upper()} files (*.{format_name})"),
            options=(QFileDialog.Option.DontConfirmOverwrite),
        )

        if not destination:
            return

        target = Path(destination)

        if not target.suffix:
            target = target.with_suffix("." + format_name)

        self.destination_input.setText(str(target))

    def _submit(self):
        if not self.session_valid():
            QMessageBox.warning(
                self, "Session unavailable", "Sign in again before exporting reports."
            )

            self.reject()
            return

        if not self.confirm_checkbox.isChecked():
            return

        destination = (
            str(self._fixed_destination)
            if self._fixed_destination is not None
            else self.destination_input.text()
        )
        password = self.password_input.text()
        code = self.totp_input.text().strip()

        if not destination:
            QMessageBox.warning(self, "Missing destination", "Choose an export destination.")
            return

        if not password:
            QMessageBox.warning(self, "Missing password", "Enter your primary password.")
            self.password_input.setFocus()
            return

        if not _is_totp_code(code):
            QMessageBox.warning(
                self, "Invalid verification code", "Enter a fresh six-digit authenticator code."
            )
            return

        try:
            if self._batch_files:
                path, logged = export_report_batch(
                    self.database,
                    self.user_id,
                    self._batch_files,
                    self._fixed_destination,
                    password,
                    code,
                    self.session_valid,
                )
            else:
                path, logged = export_owned_report(
                    database=self.database,
                    user_id=self.user_id,
                    file_name=self.file_name,
                    format_name=self.format_combo.currentData(),
                    destination=destination,
                    password=password,
                    totp_code=code,
                    include_interpretation=(self.include_interpretation_checkbox.isChecked()),
                    ai_selection=self.ai_selection,
                )

        except ExportAuthorizationError as error:
            QMessageBox.warning(self, "Export authorization failed", str(error))
            return

        except FileExistsError:
            QMessageBox.warning(
                self,
                "File already exists",
                "Reopen the queue to skip completed exports. No files were overwritten."
                if self._batch_files
                else "Choose a different filename. Existing files cannot be overwritten.",
            )
            return

        except ValueError as error:
            QMessageBox.warning(self, "Invalid export", str(error))
            return

        except (DatabaseError, ReportCryptoError, OSError, RuntimeError):
            QMessageBox.critical(
                self,
                "Export failed",
                "Batch interrupted. Completed files are preserved. Reopen the queue to resume."
                if self._batch_files
                else "The export could not be completed. Check the selected destination.",
            )
            return

        finally:
            self.password_input.clear()
            self.totp_input.clear()

            del password
            del code

        self.export_path = path
        subject = f"{len(self._batch_files)} reports" if self._batch_files else "Report"

        if logged:
            QMessageBox.information(
                self, "Export completed", f"{subject} successfully exported to:\n\n{path}"
            )

        else:
            QMessageBox.warning(
                self,
                "Export created",
                f"{subject} exported to:\n\n{path}\n\n"
                "However, the export activity "
                "could not be recorded.",
            )

        self.accept()

    def done(self, result):
        self.password_input.clear()
        self.totp_input.clear()

        super().done(result)


class FaceGUI(QWidget):
    logout_requested = pyqtSignal()

    def __init__(self, database=None, current_user=None):
        super().__init__()
        self.database = database
        self.current_user = current_user or {}
        self.video_path = None
        self.report_path = None
        self.worker = None
        self.result_windows = []
        self._session_timer = QTimer(self)
        self._session_timer.setInterval(3000)
        self._session_timer.timeout.connect(self._check_session)
        self._session_expired = False
        self._logout_recorded = False
        self._close_pending = False
        self._capture_protection_result = None
        build_main_workspace(self)
        ensure_theme()
        self.refresh_reports()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_capture_protection)

    def _apply_capture_protection(self):
        self._capture_protection_result = protect_window(self)
        self._update_screen_protection_status(self._capture_protection_result)

        if hasattr(self, "output") and not self._capture_protection_result.success:
            self.output.append(
                "WARNING: The screen-capture protection setting could not "
                "be applied. " + self._capture_protection_result.message
            )

    def _update_screen_protection_status(self, result=None):
        if hasattr(self, "screen_protection_status"):
            show_protection(self.screen_protection_checkbox, self.screen_protection_status, result)

    def _toggle_screen_protection(self, checked):
        result = set_protection_enabled(bool(checked))
        self._capture_protection_result = result
        self._update_screen_protection_status(result)

        if hasattr(self, "output"):
            action = "enabled" if checked else "disabled"
            self.output.append(f"Screen-capture protection {action}. " + result.message)

        if not result.success:
            QMessageBox.warning(self, "Screen protection", result.message)

    def _check_session(self):
        """Close stale sessions without destroying a running analysis or search thread."""
        if self._logout_recorded:
            return False
        if not self._session_timer.isActive():
            return not self._session_expired
        try:
            if not self._session_expired and self.database.session_is_current(
                self.current_user.get("id")
            ):
                return True
        except DatabaseError:
            logging.getLogger(__name__).warning("Could not verify the active account")
        self._session_expired = True
        # A settings operation can itself change the credential. Let its modal
        # confirmation (including newly issued recovery codes) finish first.
        if getattr(self, "history_dialog", None) is not None:
            self.history_dialog.reject()
            return False
        if QApplication.activeModalWidget() is not None:
            return False
        if self.worker is not None:
            self.cancel_analysis()
            return False
        self._session_timer.stop()
        self.logout_requested.emit()
        return False

    def select_video(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Choose video", "", "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv);;All Files (*)"
        )
        if file_name:
            self.video_path = file_name
            path = Path(file_name)
            self.video_label.setText(
                self.video_label.fontMetrics().elidedText(
                    path.name, Qt.TextElideMode.ElideMiddle, max(145, self.video_label.width() - 8)
                )
            )
            self.video_label.setToolTip(file_name)
            try:
                self.video_meta.setText(
                    f"{path.suffix[1:].upper()}   /   {path.stat().st_size / 1048576:.1f} MiB"
                )
            except OSError:
                self.video_meta.setText("File information unavailable")
            set_status_tone(self.status_label)
            self.status_label.setText("Video selected")
            self.progress.setValue(0)

    def run_analysis(self):
        if not self._check_session():
            return
        service = getattr(self, "ai_service", None)
        if service is not None and service.busy:
            QMessageBox.information(
                self,
                "AI generation running",
                "Finish or cancel the AI request before starting video analysis.",
            )
            return
        if not self.video_path:
            QMessageBox.warning(self, "No video", "Choose a video first.")
            return
        if self.worker is not None:
            return

        self.output.clear()
        self.progress.setValue(0)
        self.report_path = None
        self.set_running(True)
        set_status_tone(self.status_label)
        self.status_label.setText("Starting")

        single_person_mode = bool(self.mode_combo.currentData())
        mode_name = self.mode_combo.currentText()
        self.output.append(f"Video: {self.video_path}")
        self.output.append(f"Mode: {mode_name}")
        self.output.append("Analysis strategy: automatic best-quality mode\n")

        self.worker = AnalysisWorker(self.video_path, single_person_mode, parent=self)
        self.worker.progress_changed.connect(self.progress.setValue)
        self.worker.status_changed.connect(self.update_status)
        self.worker.analysis_complete.connect(self.analysis_finished)
        self.worker.analysis_failed.connect(self.analysis_failed)
        self.worker.analysis_cancelled.connect(self.analysis_cancelled)
        self.worker.finished.connect(self.worker_finished)
        self.worker.start()

    def cancel_analysis(self):
        if self.worker is None or not self.worker.isRunning():
            return

        self.cancel_button.setEnabled(False)
        self.status_label.setText("Cancelling...")
        self.output.append(
            "\nCancellation requested. The current model inference may need "
            "to finish before the analysis stops."
        )
        self.worker.request_cancel()

    def update_status(self, message):
        self.status_label.setText(message)
        self.output.append(message)
        scrollbar = self.output.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def set_running(self, running):
        service = getattr(self, "ai_service", None)
        if service is not None:
            service.set_analysis_running(running)
        for control in (
            self.account_button,
            self.logout_button,
            self.select_button,
            self.analyze_button,
            self.mode_combo,
            self.refresh_button,
            self.quick_table,
            self.report_combo,
            self.history_button,
            self.report_table,
            self.appearance_button,
            self.report_search,
            self.search_reports_button,
            self.clear_report_search_button,
        ):
            control.setEnabled(not running)
        self.preview_button.setEnabled(not running and self.report_model.rowCount() > 0)
        self.cancel_button.setEnabled(running)

    def worker_finished(self):
        worker = self.sender()
        if worker is not None and worker is not self.worker:
            return
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self.set_running(False)
        if self._close_pending:
            QTimer.singleShot(0, self.close)

    def analysis_finished(self, count, report_path):
        if self._close_pending or not self._check_session():
            return
        self.report_path = report_path
        self.progress.setValue(100)
        self.status_label.setText("Finished")
        set_status_tone(self.status_label, "success")
        if self.database is not None and self.current_user.get("id"):
            try:
                self.database.record_report(
                    user_id=self.current_user["id"],
                    file_name=Path(report_path).name,
                    video_source=self.video_path or "",
                    person_count=count,
                    encrypted=is_encrypted_report(report_path),
                )
            except DatabaseError:
                self.report_path = None
                self.status_label.setText("Report registration failed")
                set_status_tone(self.status_label, "danger")
                QMessageBox.critical(
                    self,
                    "Report unavailable",
                    "Analysis finished, but account ownership could not be recorded. "
                    "The report was not opened.",
                )
                return

        self.report_search.clear()
        self.refresh_reports(select_path=report_path)
        self.open_results_window(report_path)

        QMessageBox.information(
            self,
            "Analysis finished",
            f"Detected people: {count}\n\nReport:\n{Path(report_path).name}",
        )

    def analysis_cancelled(self):
        if self._close_pending:
            return
        self.status_label.setText("Cancelled")
        self.output.append("\n===== ANALYSIS CANCELLED =====\nNo report was generated.")

    def analysis_failed(self, error_message):
        if self._close_pending:
            return
        self.status_label.setText("Failed")
        set_status_tone(self.status_label, "danger")
        self.output.append(f"\nERROR:\n{error_message}")
        QMessageBox.critical(self, "Analysis error", error_message)

    def request_logout(self):
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Analysis running",
                "Finish or cancel the current analysis before logging out.",
            )
            return

        if getattr(self, "history_dialog", None) is not None:
            return

        answer = QMessageBox.question(
            self,
            "Confirm logout",
            "Are you sure you want to log out?\n\nAll open report viewers will be closed.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if answer == QMessageBox.StandardButton.Yes:
            self.logout_requested.emit()

    def open_account_settings(self):
        if not self._check_session():
            return
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Analysis running",
                "Finish or cancel the current analysis before managing your account.",
            )
            return

        user_id = self.current_user.get("id")

        if self.database is None or not user_id:
            QMessageBox.warning(self, "Access denied", "An authenticated account is required.")
            return

        password, accepted = QInputDialog.getText(
            self,
            "Unlock Account Settings",
            "Enter your current password:",
            QLineEdit.EchoMode.Password,
        )

        if not accepted or not password:
            return

        try:
            token = self.database.unlock_profile(user_id, password)

        except DatabaseError:
            QMessageBox.critical(self, "Database error", "Account verification failed.")
            return

        finally:
            del password

        if token is None:
            QMessageBox.warning(self, "Access denied", "Incorrect password or unavailable account.")
            return

        dialog = None

        try:
            user = self.database.get_user_by_id(user_id)

            if not user or not user["is_approved"]:
                QMessageBox.warning(self, "Account unavailable", "Your account is unavailable.")
                return

            dialog = AccountSettingsDialog(
                database=self.database, current_user=user, unlock_token=token, parent=self
            )

            dialog.exec()

            self.current_user = dict(dialog.current_user)

            self.account_label.setText(self.current_user["username"])
            self.account_label.setToolTip(self.current_user["username"])

        except DatabaseError:
            QMessageBox.critical(self, "Database error", "Could not retrieve account information.")

        finally:
            self.database.revoke_profile_unlock(token)

            if dialog is not None:
                dialog.deleteLater()

    def open_history_search(self):
        if not self._check_session():
            return
        if self.worker is not None:
            QMessageBox.information(
                self,
                "Analysis running",
                "Finish or cancel the current analysis before searching reports.",
            )
            return

        user_id = self.current_user.get("id")

        if self.database is None or not user_id:
            QMessageBox.warning(self, "Access denied", "An authenticated account is required.")
            return

        dialog = ReportSearchDialog(
            database=self.database, user_id=user_id, report_directory=REPORT_DIRECTORY, parent=self
        )

        self.history_dialog = dialog

        try:
            result = dialog.exec()
            selected_report = dialog.selected_report

        finally:
            self.history_dialog = None
            dialog.deleteLater()

        if result == QDialog.DialogCode.Accepted and selected_report:
            self.open_results_window(selected_report)

    def clear_report_search(self):
        self.report_search.clear()
        self.refresh_reports()

    def refresh_reports(self, select_path=None):
        """Refresh only reports owned by the current account."""

        REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)

        current_path = str(select_path) if select_path else self.report_combo.currentData()

        user_id = self.current_user.get("id")

        query = self.report_search.text()

        reports = []

        if self.database is not None and user_id:
            try:
                reports = self.database.list_owned_reports(user_id, query=query)

            except Exception:
                logging.getLogger(__name__).exception("Could not retrieve owned reports")

        selection_model = self.report_table.selectionModel()

        old_combo_block = self.report_combo.blockSignals(True)

        old_selection_block = selection_model.blockSignals(True)

        selected_row = -1

        try:
            self.report_model.removeRows(0, self.report_model.rowCount())

            for record in reports:
                report = resolve_report_file(REPORT_DIRECTORY, record["file_name"])

                if report is None:
                    continue

                video_source = record.get("video_source") or ""

                video_name = Path(video_source).name if video_source else "Unknown"

                generated = str(record.get("generated_at") or "Unknown")

                protection = "Encrypted" if is_encrypted_report(report) else "Unencrypted"

                report_item = QStandardItem(report.name)
                report_item.setData(str(report), Qt.ItemDataRole.UserRole)
                report_item.setToolTip(report.name)

                video_item = QStandardItem(video_name)
                video_item.setToolTip(str(video_source))

                row_number = self.report_model.rowCount()

                self.report_model.appendRow(
                    [report_item, video_item, QStandardItem(generated), QStandardItem(protection)]
                )

                if current_path and str(report) == str(current_path):
                    selected_row = row_number

            total = self.report_model.rowCount()

            for table, empty in (
                (self.quick_table, self.quick_empty),
                (self.report_table, self.empty_history),
            ):
                table.setVisible(total > 0)
                empty.setVisible(total == 0)
                empty.setText(
                    "No matching reports. Reset your history search."
                    if query.strip()
                    else "No reports yet. Run an analysis to create your first encrypted report."
                )
            header = self.report_table.horizontalHeader()
            if total and header.sortIndicatorSection() >= 0:
                selected = self.report_model.item(max(0, selected_row))
                self.report_model.sort(header.sortIndicatorSection(), header.sortIndicatorOrder())
                selected_row = selected.row() if selected_row >= 0 else 0
            if total == 0:
                self.report_combo.setCurrentIndex(-1)

                self.report_count.setText(
                    "No matching reports"
                    if query.strip()
                    else "No reports available for this account"
                )

            else:
                if selected_row < 0:
                    selected_row = 0

                self.report_combo.setCurrentIndex(selected_row)

                self.report_count.setText(f"{total} report{'' if total == 1 else 's'}")

            self.preview_button.setEnabled(total > 0 and self.worker is None)

        finally:
            self.report_combo.blockSignals(old_combo_block)

            selection_model.blockSignals(old_selection_block)

        sync_report_selection(self)

    def preview_selected_report(self):
        report_path = self.report_combo.currentData()

        if not report_path:
            QMessageBox.information(self, "No results", "There are no results to view.")
            return

        self.open_results_window(report_path)

    def open_results_window(self, report_path):
        """Open a report after verifying ownership and location."""

        user_id = self.current_user.get("id")

        authorized = False
        safe_path = None

        try:
            requested_path = Path(report_path)

            safe_path = resolve_report_file(REPORT_DIRECTORY, requested_path.name)

            authorized = (
                self.database is not None
                and bool(user_id)
                and safe_path is not None
                and not requested_path.is_symlink()
                and requested_path.resolve(strict=True) == safe_path
                and (metadata := self.database.owned_report_info(user_id, safe_path.name))
                is not None
                and self.database.session_is_current(user_id)
            )

        except Exception:
            logging.getLogger(__name__).exception("Report authorization failed")

        if not authorized:
            QMessageBox.warning(
                self,
                "Access denied",
                "This report is unavailable or does not belong to your account.",
            )
            return

        try:
            viewer = ResultsViewer(
                str(safe_path),
                parent=None,
                require_encrypted=bool(metadata["encrypted"]),
                export_callback=lambda opened_viewer: self._export_results(
                    opened_viewer, user_id, safe_path.name
                ),
            )

        except Exception as error:
            logging.getLogger(__name__).warning(
                "Report could not be opened (%s)", type(error).__name__
            )
            QMessageBox.critical(
                self, "Could not open results", "Report unavailable, unreadable or damaged."
            )
            return

        viewer.attach_ai_service(getattr(self, "ai_service", None))
        self.result_windows.append(viewer)

        viewer.destroyed.connect(
            lambda _object=None, window=viewer: self._forget_results_window(window)
        )

        viewer.show()
        viewer.raise_()
        viewer.activateWindow()

    def _export_results(self, viewer, user_id, file_name):
        def session_valid():
            return (
                self.database is not None
                and self.current_user.get("id") == user_id
                and viewer in self.result_windows
                and self._check_session()
                and not self._logout_recorded
                and not self._close_pending
            )

        if not session_valid():
            QMessageBox.warning(self, "Access denied", "An authenticated session is required.")
            return

        try:
            enabled = self.database.is_totp_enabled(user_id)

        except DatabaseError:
            QMessageBox.critical(
                viewer, "Export unavailable", "Could not retrieve account security status."
            )
            return

        if not enabled:
            QMessageBox.warning(
                viewer,
                "Authenticator required",
                "Enable two-factor authentication in "
                "Account Settings before exporting "
                "unencrypted reports.",
            )
            return

        dialog = ExportReportDialog(
            database=self.database,
            user_id=user_id,
            file_name=file_name,
            session_valid=session_valid,
            parent=viewer,
            ai_selection=viewer.interpretation_selection,
        )

        try:
            dialog.exec()

        finally:
            dialog.deleteLater()

    def _forget_results_window(self, window):
        if window in self.result_windows:
            self.result_windows.remove(window)

    def _record_logout_once(self):
        if self._logout_recorded:
            return

        self._logout_recorded = True
        self._session_timer.stop()
        if self.database is not None:
            self.database.end_session()
        service = getattr(self, "ai_service", None)
        if service is not None:
            service.shutdown()

        if self.database is not None and self.current_user.get("id"):
            try:
                self.database.record_activity(
                    self.current_user["id"], "LOGOUT", "Application window closed."
                )
            except Exception:
                logging.getLogger(__name__).exception("Recording logout failed")

    def closeEvent(self, event: QCloseEvent):
        dialog = getattr(self, "history_dialog", None)

        if dialog is not None:
            dialog.reject()
            event.ignore()
            return
        if self.worker is not None:
            if not self._close_pending and self.worker.isRunning():
                answer = QMessageBox.question(
                    self,
                    "Analysis running",
                    "Cancel the current analysis and close the application?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    event.ignore()
                    return
            self._close_pending = True
            self.cancel_analysis()
            # Keep processing Qt events. In-flight native inference may need time
            # to return; never destroy a running thread or block the GUI with wait().
            event.ignore()
            return
        self._record_logout_once()
        for window in list(self.result_windows):
            window.close()
        event.accept()


def start_application():
    from vision_models import configure_model_output

    configure_model_output()
    application = QApplication(sys.argv)
    install_window_protection(application)
    application.setFont(QFont("Segoe UI", 10))
    ensure_theme()

    from database import DatabaseManager

    try:
        database = DatabaseManager(BASE_DIRECTORY / "face_studio.db")
    except Exception as error:
        logging.getLogger(__name__).exception("Database startup failed")
        QMessageBox.critical(None, "Startup error", str(error))
        sys.exit(1)

    windows = {}

    def show_authentication_window():
        authentication_window = AuthenticationWindow(database, show_main_window)

        windows["authentication"] = authentication_window

        authentication_window.show()
        authentication_window.raise_()
        authentication_window.activateWindow()

        return authentication_window

    def logout_main_window(main_window):
        if windows.get("main") is not main_window:
            return

        if main_window.worker is not None:
            return

        if getattr(main_window, "history_dialog", None) is not None:
            return

        # Show authentication before closing the main
        # window so Qt does not exit the application.
        authentication_window = show_authentication_window()

        if not main_window.close():
            authentication_window.close()
            authentication_window.deleteLater()
            windows.pop("authentication", None)
            return

        # Existing closeEvent handles viewer closing
        # and recording the logout event.
        for viewer in list(main_window.result_windows):
            viewer.deleteLater()

        main_window.result_windows.clear()

        # Remove authenticated account information.
        main_window.current_user = {}
        main_window.report_path = None
        main_window.video_path = None

        windows.pop("main", None)

        main_window.deleteLater()

    def show_main_window(user):
        main_window = FaceGUI(database=database, current_user=user)

        main_window.logout_requested.connect(lambda: logout_main_window(main_window))
        main_window._session_timer.start()

        windows["main"] = main_window
        from ai_service import LocalAIService

        main_window.ai_service = LocalAIService(main_window)
        main_window.ai_status_label.setText(main_window.ai_service.status)
        main_window.ai_service.status_changed.connect(main_window.ai_status_label.setText)
        application.aboutToQuit.connect(main_window.ai_service.shutdown)
        QTimer.singleShot(0, main_window.ai_service.prepare)

        main_window.show()
        main_window.raise_()
        main_window.activateWindow()

        old_authentication = windows.pop("authentication", None)

        if old_authentication is not None:
            old_authentication.deleteLater()

    show_authentication_window()

    sys.exit(application.exec())


class TOTPLoginDialog(_ProtectedDialog):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.code = None

        self.setWindowTitle("Two-Factor Authentication")

        fit_window(self, 530, 395)
        self.setMinimumSize(380, 300)
        self.setSizeGripEnabled(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        heading = QLabel("Two-factor authentication")
        heading.setObjectName("header")
        heading.setWordWrap(True)

        layout.addWidget(heading)

        description = QLabel(
            "Enter the six-digit verification code from your authenticator application."
        )

        description.setWordWrap(True)
        self.factor_description = description
        layout.addWidget(description)

        self.code_input = _verification_input("000000", 52)
        style_factor_input(self.code_input)
        layout.addWidget(self.code_input)

        # Trusted-device authorization.
        self.remember_device = _remember_device_box()
        layout.addWidget(self.remember_device)

        self.trust_description = QLabel(
            "Only enable this option on a private computer that you trust."
        )

        self.trust_description.setWordWrap(True)
        self.trust_description.setObjectName("hint")

        layout.addWidget(self.trust_description)
        self.recovery_mode = StudioCheckBox("Use a recovery code instead")
        self.recovery_mode.setChecked(False)
        self.recovery_mode.toggled.connect(self._toggle_recovery_mode)

        layout.addWidget(self.recovery_mode)

        self.recovery_notice = QLabel(
            "Device trust is unavailable when signing in with a recovery code."
        )

        self.recovery_notice.setWordWrap(True)
        self.recovery_notice.setObjectName("hint")
        self.recovery_notice.hide()

        layout.addWidget(self.recovery_notice)

        self.verify_button = create_button(
            "Verify and Sign In", "primaryButton", height=42, clicked=self._submit
        )

        self.code_input.returnPressed.connect(self._submit)

        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(self.verify_button)

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)

        actions.addWidget(cancel_button)
        layout.addLayout(actions)

    def showEvent(self, event):
        super().showEvent(event)

        self.code_input.setFocus()

    def _toggle_recovery_mode(self, enabled):
        self.code_input.clear()

        self.remember_device.setChecked(False)
        self.remember_device.setEnabled(not enabled)
        self.remember_device.setVisible(not enabled)

        self.trust_description.setVisible(not enabled)
        self.recovery_notice.setVisible(enabled)

        if enabled:
            self.code_input.setEchoMode(QLineEdit.EchoMode.Password)
            self.code_input.setMaxLength(35)
            self.code_input.setPlaceholderText("XXXXXXXX-XXXXXXXX-XXXXXXXX-XXXXXXXX")

            style_factor_input(self.code_input, recovery=True)

        else:
            self.code_input.setEchoMode(QLineEdit.EchoMode.Normal)
            self.code_input.setMaxLength(6)
            self.code_input.setPlaceholderText("000000")

            style_factor_input(self.code_input)

        self.factor_description.setText(
            "Enter one unused recovery code for this account."
            if enabled
            else "Enter the six-digit verification code from your authenticator application."
        )
        self.code_input.setAccessibleName("Recovery code" if enabled else "Authenticator code")
        self.code_input.setFocus()

    def _submit(self):
        code = self.code_input.text().strip()

        if self.recovery_mode.isChecked():
            normalized = normalize_recovery_code(code)

            if normalized is None:
                QMessageBox.warning(self, "Invalid recovery code", "Enter a valid recovery code.")
                return

            self.code = normalized

        else:
            if not _is_totp_code(code):
                QMessageBox.warning(self, "Invalid verification code", "Enter exactly six digits.")
                return

            self.code = code

        self.code_input.clear()
        self.accept()

    def done(self, result):
        self.code_input.clear()

        if result != QDialog.DialogCode.Accepted:
            self.code = None

        super().done(result)


class PasswordRecoveryDialog(_ProtectedDialog):
    """Verify both offline factors; a successful reset never starts a session."""

    def __init__(self, database, username="", parent=None):
        super().__init__(parent)
        self.database = database
        self.setWindowTitle("Reset Primary Password")
        fit_window(self, 565, 500)
        self.setMinimumSize(360, 300)
        self.setSizeGripEnabled(True)
        outer = QVBoxLayout(self)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        outer.addWidget(self.scroll_area)
        body = QWidget()
        layout = QVBoxLayout(body)
        self.scroll_area.setWidget(body)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(14)
        layout.addWidget(ui_label("Reset primary password", "header"))
        hint = QLabel(
            "Enter a current authenticator code and one unused recovery code "
            "generated for this account. Both are required."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form = wrapping_form()
        layout.addLayout(form)

        form.setSpacing(10)
        self.username = QLineEdit(username)
        form.addRow("Username", self.username)
        self.totp_code = QLineEdit()
        self.recovery_code = QLineEdit()
        self.new_password = QLineEdit()
        self.confirm_password = QLineEdit()
        for label, field in (
            ("Authenticator code", self.totp_code),
            ("Recovery code", self.recovery_code),
            ("New primary password", self.new_password),
            ("Confirm new password", self.confirm_password),
        ):
            field.setEchoMode(QLineEdit.EchoMode.Password)
            form.addRow(label, field)

        self.show_passwords = StudioCheckBox("Show passwords")
        self.show_passwords.toggled.connect(self._show_passwords)
        layout.addWidget(self.show_passwords)
        self.feedback = QLabel()
        self.feedback.setObjectName("feedback")
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.reset_button = create_button(
            "Reset Primary Password", "primaryButton", height=None, clicked=self._submit
        )
        self.confirm_password.returnPressed.connect(self._submit)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(self.reset_button)
        cancel = create_button("Cancel", "secondaryButton", height=None, clicked=self.reject)
        actions.addWidget(cancel)
        layout.addLayout(actions)
        layout.addStretch()

    def _show_passwords(self, visible):
        mode = QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
        for field in (self.new_password, self.confirm_password):
            field.setEchoMode(mode)

    def _submit(self):
        username = self.username.text().strip()
        totp = self.totp_code.text().strip()
        code = self.recovery_code.text().strip()
        if not username or not _is_totp_code(totp):
            self.feedback.setText("Enter your username and a six-digit authenticator code.")
            return
        if not normalize_recovery_code(code):
            self.feedback.setText("Enter a complete recovery code.")
            return
        if self.new_password.text() != self.confirm_password.text():
            self.feedback.setText("The new passwords do not match.")
            return

        try:
            ok = self.database.recover_password(
                username, totp_code=totp, recovery_code=code, new_password=self.new_password.text()
            )
        except ValidationError as error:
            self.feedback.setText(str(error))
            return
        except DatabaseError:
            self.feedback.setText("Recovery could not be completed. Try again later.")
            return

        if ok:
            self.accept()
        else:
            self.totp_code.clear()
            self.recovery_code.clear()
            self.feedback.setText(
                "Recovery was not verified. Check your details or try again later."
            )

    def done(self, result):
        for field in (self.totp_code, self.recovery_code, self.new_password, self.confirm_password):
            field.clear()
        super().done(result)


class AuthenticationWindow(QWidget):
    def __init__(self, database, on_authenticated):
        super().__init__()
        self.database = database
        self.on_authenticated = on_authenticated
        self._capture_result = None

        self.setWindowTitle("Face Attribute Studio — Access")
        fit_window(self, 570, 555)
        self.setMinimumSize(440, 360)
        self._build_ui()
        self.setObjectName("authenticationWindow")
        ensure_theme()

        if not self.database.has_users():
            self.tabs.setCurrentWidget(self.registration_tab)
            self.notice_label.setText("Create your first local account to get started.")

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_capture_protection)

    def _apply_capture_protection(self):
        self._capture_result = protect_window(self)
        self._update_screen_protection_status(self._capture_result)

    def _update_screen_protection_status(self, result=None):
        show_protection(self.screen_protection_checkbox, self.security_label, result)

    def _toggle_screen_protection(self, checked):
        result = set_protection_enabled(bool(checked))
        self._capture_result = result
        self._update_screen_protection_status(result)

        if not result.success:
            QMessageBox.warning(self, "Screen protection", result.message)

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        container = QVBoxLayout(body)
        container.setContentsMargins(24, 22, 24, 18)
        center = QWidget()
        center.setMaximumWidth(600)
        container.addStretch()
        container.addWidget(center)
        container.addStretch()
        center.setMinimumWidth(370)
        root = QVBoxLayout(center)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        header = QHBoxLayout()
        header.addWidget(ui_label("Face Attribute Studio", "header"), 1)
        self.appearance_button = QPushButton("Appearance")
        self.appearance_button.clicked.connect(lambda: open_appearance_dialog(self))
        header.addWidget(self.appearance_button)
        root.addLayout(header)
        self.notice_label = ui_label("", "subtitle")
        root.addWidget(self.notice_label)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.login_tab = QWidget()
        self.registration_tab = QWidget()
        self.tabs.addTab(self.login_tab, "Sign in")
        self.tabs.addTab(self.registration_tab, "Register")
        root.addWidget(self.tabs)
        self._build_login_tab()
        self._build_registration_tab()

        def size_page(index):
            self.notice_label.setText(
                "Create a local account on this computer."
                if index
                else "Sign in to access your local workspace."
            )
            for page in (self.login_tab, self.registration_tab):
                policy = (
                    QSizePolicy.Policy.Preferred
                    if page is self.tabs.currentWidget()
                    else QSizePolicy.Policy.Ignored
                )
                page.setSizePolicy(QSizePolicy.Policy.Expanding, policy)
                page.updateGeometry()
            self.tabs.setFixedHeight(
                self.tabs.currentWidget().sizeHint().height()
                + self.tabs.tabBar().sizeHint().height()
                + 12
            )
            if not self.isMaximized():
                fit_window(self, 570, 695 if index else 466)
            scroll.verticalScrollBar().setValue(0)

        self.tabs.currentChanged.connect(size_page)
        size_page(0)
        self.security_label = QLabel()
        setup_protection(self, self.security_label)
        privacy = QFrame()
        privacy.setObjectName("card")
        privacy_layout = QVBoxLayout(privacy)
        privacy_layout.setContentsMargins(14, 8, 14, 12)
        privacy_layout.setSpacing(3)
        privacy_layout.addWidget(self.screen_protection_checkbox)
        privacy_layout.addWidget(self.security_label)
        root.addWidget(privacy)

    def _build_login_tab(self):
        layout = QVBoxLayout(self.login_tab)
        layout.setContentsMargins(14, 20, 14, 14)
        layout.setSpacing(14)

        form = QFormLayout()
        form.setSpacing(12)

        self.login_username = QLineEdit()
        self.login_username.setPlaceholderText("Username")

        self.login_password = QLineEdit()
        self.login_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.login_password.setPlaceholderText("Primary password")
        self.login_password.returnPressed.connect(self._login)

        form.addRow("Username", self.login_username)
        form.addRow("Password", self.login_password)

        login_button = create_button("Sign in", "primaryButton", height=None, clicked=self._login)

        layout.addLayout(form)
        sign_in = QHBoxLayout()
        sign_in.addWidget(login_button)
        sign_in.addStretch()
        self.forgot_password_button = create_button(
            "Forgot Password?", "secondaryButton", height=None, clicked=self._forgot_password
        )
        sign_in.addWidget(self.forgot_password_button)
        layout.addLayout(sign_in)
        layout.addStretch()

    def _build_registration_tab(self):
        layout = QVBoxLayout(self.registration_tab)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self.first_name = QLineEdit()
        self.last_name = QLineEdit()
        self.register_username = QLineEdit()
        self.email = QLineEdit()
        self.register_password = QLineEdit()
        self.repeat_password = QLineEdit()

        for field in (self.register_password, self.repeat_password):
            field.setEchoMode(QLineEdit.EchoMode.Password)

        self.first_name.setPlaceholderText("First name")
        self.last_name.setPlaceholderText("Last name")
        self.register_username.setPlaceholderText("3–20 characters")
        self.email.setPlaceholderText("name@example.com")
        self.register_password.setPlaceholderText("At least 8 characters")
        self.repeat_password.setPlaceholderText("Repeat primary password")
        form.addRow("First name", self.first_name)
        form.addRow("Last name", self.last_name)
        form.addRow("Username", self.register_username)
        form.addRow("Email", self.email)
        form.addRow("Password", self.register_password)
        form.addRow("Repeat password", self.repeat_password)
        explanation = QLabel(
            "Local accounts are approved automatically. Set up an authenticator and recovery codes in Account Settings after signing in."
        )
        explanation.setObjectName("hint")
        explanation.setWordWrap(True)

        register_button = create_button(
            "Create local account", "primaryButton", height=None, clicked=self._register
        )

        layout.addLayout(form)
        layout.addWidget(explanation)
        layout.addWidget(register_button, 0, Qt.AlignmentFlag.AlignRight)

    def _forgot_password(self):
        self.login_password.clear()
        dialog = PasswordRecoveryDialog(self.database, self.login_username.text().strip(), self)
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.tabs.setCurrentWidget(self.login_tab)
                self.login_username.setText(dialog.username.text().strip())
                self.notice_label.setText(
                    "Password reset. Sign in with your new password and a fresh "
                    "authenticator code. Wait for the next code if necessary."
                )
                self.login_password.setFocus()
        finally:
            dialog.deleteLater()

    def _login(self):
        username = self.login_username.text().strip()
        password = self.login_password.text()

        if not username or not password:
            QMessageBox.warning(self, "Missing details", "Enter the username and primary password.")
            return

        self.login_password.clear()

        try:
            try:
                user = self.database.authenticate(username, password)

            except TOTPRequired as challenge:
                dialog = TOTPLoginDialog(parent=self)

                if challenge.authenticator_only:
                    dialog.recovery_mode.hide()
                    dialog.recovery_mode.setEnabled(False)

                try:
                    result = dialog.exec()

                    if result != QDialog.DialogCode.Accepted:
                        return

                    using_recovery = dialog.recovery_mode.isChecked()

                    remember_device = dialog.remember_device.isChecked() and not using_recovery

                    if using_recovery:
                        user = self.database.authenticate(
                            username, password, recovery_code=dialog.code
                        )

                    else:
                        user = self.database.authenticate(
                            username,
                            password,
                            totp_code=dialog.code,
                            remember_device=remember_device,
                        )

                finally:
                    dialog.code = None
                    dialog.deleteLater()

                if not user:
                    QMessageBox.warning(
                        self,
                        "Verification failed",
                        "The verification code was rejected.\n\n"
                        "It may be incorrect, expired, "
                        "previously used, or verification "
                        "may be temporarily locked.",
                    )
                    return

                if using_recovery:
                    try:
                        remaining = self.database.recovery_codes_remaining(user["id"])

                        recovery_message = (
                            "Recovery code accepted.\n\n"
                            f"Unused codes remaining: {remaining}.\n"
                            "Existing device trust has been revoked."
                        )

                    except DatabaseError:
                        recovery_message = (
                            "Recovery code accepted. Existing device trust has been revoked."
                        )

                    QMessageBox.information(self, "Recovery login successful", recovery_message)

                if remember_device:
                    try:
                        expires = self.database.device_trust_expires(user["id"])
                    except DatabaseError:
                        expires = None

                    if expires is None:
                        QMessageBox.warning(
                            self,
                            "Device not remembered",
                            "Login succeeded, but device trust could not be saved.",
                        )

            if not user:
                QMessageBox.warning(
                    self,
                    "Sign in failed",
                    "Check the username and password. If attempts are temporarily limited, wait five minutes.",
                )
                return

        except DatabaseError:
            QMessageBox.critical(
                self, "Authentication error", "Authentication could not be completed."
            )
            return

        finally:
            del password

        self._open_authenticated(user)

    def _register(self):
        password = self.register_password.text()

        if password != self.repeat_password.text():
            QMessageBox.warning(
                self, "Passwords do not match", "The primary passwords are different."
            )
            return

        try:
            user = self.database.create_user(
                first_name=self.first_name.text(),
                last_name=self.last_name.text(),
                username=self.register_username.text(),
                email=self.email.text(),
                password=password,
            )

            authenticated = self.database.authenticate(user["username"], password)

        except (ValidationError, DuplicateUserError) as error:
            QMessageBox.warning(self, "Registration failed", str(error))
            return

        except DatabaseError as error:
            QMessageBox.critical(self, "Database error", str(error))
            return

        finally:
            del password

        if authenticated is None:
            QMessageBox.warning(self, "Sign in failed", "Account created. Please sign in again.")
            return

        self._open_authenticated(authenticated)

    def _open_authenticated(self, user):
        try:
            self.on_authenticated(user)
        except Exception as error:
            logging.getLogger(__name__).exception("Opening the main window failed")
            QMessageBox.critical(self, "Application error", str(error))
            return
        for field in (self.login_password, self.register_password, self.repeat_password):
            field.clear()
        self.close()


if __name__ == "__main__":
    start_application()
