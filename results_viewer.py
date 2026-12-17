from __future__ import annotations

import json
import math
import re
from math import isfinite
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from reporting import (
    AI_SECTIONS,
    build_interpretation_facts,
    format_video_time,
    interpretation_from_facts,
    quality_report_rows,
    temporal_appearance_rows,
    temporal_report_rows,
)
from security import decrypt_report_payload, is_encrypted_report, protect_window
from ui_theme import (
    StudioCheckBox,
    configure_table,
    create_card,
    ensure_theme,
    fit_window,
    readable,
    tokens,
)
from ui_theme import label as ui_label

ATTRIBUTE_CODES = {
    1: ("Age", "age", None),
    2: ("Gender", "gender", "gender_confidence"),
    3: ("Dominant emotion", "emotion", "emotion_confidence"),
    4: ("Glasses", "glasses", "glasses_confidence"),
    5: ("Eye color", "eye_color", "eye_color_confidence"),
    6: ("Hair color", "hair_color", "hair_color_confidence"),
    7: ("Hair length", "hair_length", "hair_length_confidence"),
    8: ("Facial hair", "facial_hair", "facial_hair_confidence"),
    9: ("Face shape", "face_shape", "face_shape_confidence"),
    10: ("Eye shape", "eye_shape", "eye_shape_confidence"),
    11: ("Eye tilt", "eye_tilt", "eye_tilt_confidence"),
    12: ("Nose proportions", "nose_shape", "nose_shape_confidence"),
    13: ("Nose width", "nose_width", "nose_width_confidence"),
    14: ("Nose length", "nose_length", "nose_length_confidence"),
    15: ("Landmark image quality", "landmark_quality", "landmark_quality_confidence"),
}


ALL_FACE_COLUMNS = [
    ("Face ID", "id"),
    ("Age", "age"),
    ("Gender", "gender"),
    ("Emotion", "emotion"),
    ("Glasses", "glasses"),
    ("Hair color", "hair_color"),
    ("Hair length", "hair_length"),
    ("Facial hair", "facial_hair"),
    ("Face shape", "face_shape"),
    ("Eye shape", "eye_shape"),
    ("Eye tilt", "eye_tilt"),
    ("Eye color", "eye_color"),
    ("Nose proportions", "nose_shape"),
    ("Nose width", "nose_width"),
    ("Nose length", "nose_length"),
    ("Landmark quality", "landmark_quality"),
]


MISSING_VALUES = {"", "Unknown", "Uncertain", "Not visible", "Variable/mixed", None}


def _normalise_report_path(report_path) -> Path:
    path = Path(report_path)

    if path.suffix.lower() == ".json":
        text_path = path.with_suffix(".txt")
        return text_path if text_path.exists() else path

    return path


def _parse_table_rows(section: str):
    rows = []

    for line in section.splitlines():
        stripped = line.strip()

        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue

        cells = [cell.strip() for cell in stripped.strip("|").split("|")]

        if not cells or cells[0] in {"Attribute", "ID", "Metric", "Field"}:
            continue

        rows.append(cells)

    return rows


def _parse_current_text_report(report_path: Path, text: str) -> dict[str, Any]:
    metadata = {"name": "", "directory": "", "full_path": ""}

    for label, key in (("Video name", "name"), ("Video directory", "directory")):
        match = re.search(rf"(?m)^{re.escape(label)}\s*:\s*(.+)$", text)
        if match:
            metadata[key] = match.group(1).strip()

    if metadata["name"] and metadata["directory"]:
        metadata["full_path"] = str(Path(metadata["directory"]) / metadata["name"])

    generated_match = re.search(r"(?m)^Generated\s*:\s*(.+)$", text)
    mode_match = re.search(r"(?m)^Analysis mode\s*:\s*(.+)$", text)

    people = []
    face_matches = list(re.finditer(r"(?m)^FACE\s+(\d+)\s*$", text))

    if not face_matches:
        face_matches = list(re.finditer(r"(?m)^PERSON\s+(\d+)\s*$", text))

    attribute_to_key = {
        "Age": "age",
        "Gender": "gender",
        "Emotion": "emotion",
        "Dominant emotion": "emotion",
        "Glasses": "glasses",
        "Hair color": "hair_color",
        "Hair length": "hair_length",
        "Facial hair": "facial_hair",
        "Face shape": "face_shape",
        "Eye shape": "eye_shape",
        "Eye tilt": "eye_tilt",
        "Eye color": "eye_color",
        "Nose proportions": "nose_shape",
        "Nose shape/proportions": "nose_shape",
        "Nose width": "nose_width",
        "Nose length": "nose_length",
        "Landmark image quality": "landmark_quality",
    }

    for index, match in enumerate(face_matches):
        start = match.end()
        end = face_matches[index + 1].start() if index + 1 < len(face_matches) else len(text)
        section = text[start:end]
        person = {"id": int(match.group(1))}

        for row in _parse_table_rows(section):
            if len(row) < 2:
                continue

            key = attribute_to_key.get(row[0])
            if key is None:
                continue

            value = row[1]
            if key == "age":
                try:
                    value = int(float(value))
                except (ValueError, OverflowError):
                    pass

            person[key] = value

            if len(row) >= 3:
                confidence_text = row[2].rstrip("%")
                try:
                    person[f"{key}_confidence"] = float(confidence_text) / 100.0
                except (ValueError, OverflowError):
                    pass

        people.append(person)

    return {
        "schema_version": 0,
        "generated": (generated_match.group(1).strip() if generated_match else ""),
        "video": metadata,
        "analysis_mode": (mode_match.group(1).strip() if mode_match else "Unknown"),
        "analysis_strategy": "Loaded from text report",
        "summary": {"people_identified": len(people)},
        "people": people,
        "text_report": str(report_path),
    }


def _validate_report_data(data):
    if not isinstance(data, dict):
        raise ValueError("Report data must be an object.")
    if not isinstance(data.get("people", []), list):
        raise ValueError("Report people must be a list.")
    for field in ("video", "summary"):
        if not isinstance(data.get(field, {}), dict):
            raise ValueError(f"Report {field} must be an object.")
    genders = data.get("summary", {}).get("gender_distribution", {})
    if not isinstance(genders, dict):
        raise ValueError("Invalid gender distribution.")
    seen = set()
    for person in data.get("people", []):
        if not isinstance(person, dict):
            raise ValueError("Each person must be an object.")
        identifier = person.get("id")
        if (
            not isinstance(identifier, int)
            or isinstance(identifier, bool)
            or identifier <= 0
            or identifier in seen
        ):
            raise ValueError("Person IDs must be unique positive integers.")
        seen.add(identifier)
        for _, key, confidence_key in ATTRIBUTE_CODES.values():
            value = person.get(key)
            if value is not None and (
                not isinstance(value, (str, int, float)) or isinstance(value, bool)
            ):
                raise ValueError(f"Invalid {key} value for person {identifier}.")
            if isinstance(value, float) and not isfinite(value):
                person[key] = "Unknown"
            confidence = person.get(confidence_key) if confidence_key else None
            if confidence is not None:
                if (
                    not isinstance(confidence, (int, float))
                    or not isfinite(confidence)
                    or not 0 <= confidence <= 1
                ):
                    raise ValueError(f"Invalid {key} confidence for person {identifier}.")
    return data


def load_report_data(report_path, *, require_encrypted=False) -> tuple[Path, dict[str, Any], str]:
    path = _normalise_report_path(report_path)
    if not path.is_file():
        raise FileNotFoundError(f"Report was not found: {path}")
    if require_encrypted or is_encrypted_report(path):
        data, text = decrypt_report_payload(path)
    else:
        text = path.read_text(encoding="utf-8-sig") if path.suffix.lower() == ".txt" else ""
        sidecar = path.with_suffix(".json")
        if sidecar.is_symlink() or sidecar.is_junction():
            raise ValueError("Linked report metadata is not supported.")
        if sidecar.is_file():
            data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        else:
            if not re.search(r"(?m)^(FACE ATTRIBUTE RESULTS|FACE \d+|PERSON \d+)", text):
                raise ValueError("This file is not a recognized Face Attribute Studio report.")
            data = _parse_current_text_report(path, text)
    return path, _validate_report_data(data), text


class _SortableItem(QTableWidgetItem):
    def __lt__(self, other):
        return ResultsViewer._sort_key(self.text()) < ResultsViewer._sort_key(other.text())


class ConfidenceDelegate(QStyledItemDelegate):
    """The printed percentage remains the accessible source of truth."""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        fraction = index.data(Qt.ItemDataRole.UserRole)
        if fraction is None:
            return
        painter.save()
        rect = option.rect.adjusted(10, option.rect.height() - 6, -10, -3)
        palette = option.palette
        surface = palette.base().color().name()
        painter.fillRect(rect, QColor(readable(surface, "#58645f", 1.9)))
        rect.setWidth(round(rect.width() * fraction))
        painter.fillRect(rect, QColor(readable(surface, ensure_theme()["primary"], 3)))
        painter.restore()


class ReportTabs(QTabWidget):
    def hasHeightForWidth(self):
        # Tables and text panes scroll independently; a hidden page must
        # not force its preferred document height on the entire window.
        return False


def _tab_layout(page, *, spacing=None):
    layout = QVBoxLayout(page)
    layout.setContentsMargins(12, 16, 12, 12)
    if spacing is not None:
        layout.setSpacing(spacing)
    return layout


def _fill_measurements(table, rows):
    table.setSortingEnabled(False)
    table.clearContents()
    table.setRowCount(len(rows))
    for index, row in enumerate(rows):
        for column, value in enumerate(row):
            table.setItem(
                index, column, QTableWidgetItem("Unknown" if value is None else str(value))
            )
    table.resizeRowsToContents()


class ResultsViewer(QWidget):
    def __init__(self, report_path, parent=None, *, export_callback=None, require_encrypted=False):
        super().__init__(parent)

        self.export_callback = export_callback

        self.report_path, self.data, self.report_text = load_report_data(
            report_path, require_encrypted=require_encrypted
        )
        self.people = self.data.get("people", [])
        self.selected_attribute_code = None
        self._capture_protection_result = None

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(f"Analysis Results — {self.report_path.name}")
        fit_window(self, 1220, 820)
        self.setMinimumSize(730, 385)

        self._build_ui()
        self.setObjectName("resultsViewer")
        ensure_theme()
        self._populate_overview()
        self._populate_all_faces()
        self._populate_code_table()
        self.code_table.selectRow(0)
        self.text_view.setPlainText(
            self.report_text or "No text report was found. Structured results are still available."
        )

    def _request_export(self):
        if self.export_callback is not None:
            self.export_callback(self)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_capture_protection)

    def _apply_capture_protection(self):
        self._update_screen_protection_status(protect_window(self))

    def _update_screen_protection_status(self, result):
        self._capture_protection_result = result
        suffix = "" if result.success else " [capture protection unavailable]"
        self.setWindowTitle(f"Analysis Results — {self.report_path.name}{suffix}")

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 14)
        root.setSpacing(8)

        title = QLabel("Analysis Results")
        title.setObjectName("header")

        video = self.data.get("video", {})
        video_name = str(video.get("name") or "Unknown video")
        subtitle = ui_label(video_name, "subtitle")
        subtitle.setWordWrap(False)
        subtitle.setToolTip(video_name + "\n" + str(video.get("directory") or "Unknown directory"))
        subtitle.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        subtitle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header_row = QHBoxLayout()

        header_row.addWidget(title)
        header_row.addSpacing(12)
        header_row.addWidget(subtitle, 1)

        self.export_button = QPushButton("Export Report")

        self.export_button.setObjectName("primaryButton")

        self.export_button.setMinimumHeight(34)

        self.export_button.setEnabled(self.export_callback is not None)

        self.export_button.clicked.connect(self._request_export)

        if self.export_callback is None:
            self.export_button.setToolTip("An authenticated session is required to export reports.")

        header_row.addWidget(self.export_button)

        root.addLayout(header_row)

        self.tabs = ReportTabs()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabBar().setExpanding(False)
        root.addWidget(self.tabs, 1)

        self.overview_tab = QWidget()
        self.faces_tab = QWidget()
        self.sort_tab = QWidget()
        self.text_tab = QWidget()

        self.tabs.addTab(self.overview_tab, "Overview")
        self.tabs.addTab(self.faces_tab, "Faces")
        self.tabs.addTab(self.sort_tab, "Attributes")
        self.tabs.addTab(self.text_tab, "Original report")

        self._build_overview_tab()
        self._build_faces_tab()
        self._build_sort_tab()
        self._build_text_tab()
        self._build_quality_tab()
        self._build_timeline_tab()
        self._build_interpretation_tab()

    def _build_overview_tab(self):
        layout = _tab_layout(self.overview_tab)

        self.metrics = []
        strip = QHBoxLayout()
        strip.setSpacing(12)
        for caption in ("FACE TRACKS", "AVG. ESTIMATED AGE", "VIDEO FRAMES", "FRAME RATE"):
            card, box = create_card(caption)
            box.itemAt(0).widget().setObjectName("eyebrow")
            number = ui_label("Unavailable", "stat")
            box.addWidget(number)
            strip.addWidget(card, 1)
            self.metrics.append(number)
        layout.addLayout(strip)
        layout.addSpacing(8)
        layout.addWidget(ui_label("Report details", "cardTitle"))
        self.overview_table = QTableWidget(0, 2)
        self.overview_table.setHorizontalHeaderLabels(["Field", "Value"])
        configure_table(self.overview_table)
        self.overview_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.overview_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )

        layout.addWidget(self.overview_table)
        layout.addWidget(
            ui_label(
                "Face tracks describe this video only. Estimated attributes and model confidence are not verified identity or accuracy."
            )
        )

    def _build_faces_tab(self):
        layout = _tab_layout(self.faces_tab, spacing=10)

        filter_row = QHBoxLayout()
        filter_label = QLabel("Filter faces:")
        self.face_filter = QLineEdit()
        self.face_filter.setPlaceholderText(
            "Type a Face ID or attribute value, for example Brown or Glasses"
        )
        self.face_filter.textChanged.connect(self._filter_all_faces)
        clear_button = QPushButton("Clear")
        clear_button.setObjectName("secondaryButton")
        clear_button.clicked.connect(self.face_filter.clear)

        filter_row.addWidget(filter_label)
        filter_row.addWidget(self.face_filter, 1)
        filter_row.addWidget(clear_button)
        layout.addLayout(filter_row)

        self.faces_table = QTableWidget(0, len(ALL_FACE_COLUMNS))
        self.faces_table.setHorizontalHeaderLabels([title for title, _ in ALL_FACE_COLUMNS])
        configure_table(self.faces_table)
        self.faces_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.faces_table.horizontalHeader().setStretchLastSection(True)
        self.faces_table.setSortingEnabled(True)

        layout.addWidget(self.faces_table, 1)

    def _build_sort_tab(self):
        layout = _tab_layout(self.sort_tab, spacing=12)

        help_label = QLabel(
            "Select an attribute to compare faces. Confidence measures model certainty, not verified accuracy."
        )
        help_label.setWordWrap(True)
        layout.addWidget(help_label)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        code_card = QFrame()
        code_card.setObjectName("card")
        code_layout = QVBoxLayout(code_card)
        code_layout.setContentsMargins(14, 14, 14, 14)
        code_title = QLabel("Attribute codes")
        code_title.setObjectName("cardTitle")
        code_layout.addWidget(code_title)

        self.code_table = QTableWidget(0, 2)
        self.code_table.setHorizontalHeaderLabels(["Number", "Attribute"])
        configure_table(self.code_table)
        self.code_table.setToolTip("Click an attribute row to display its results.")
        self.code_table.setCursor(Qt.CursorShape.PointingHandCursor)
        self.code_table.currentCellChanged.connect(self._attribute_row_clicked)
        self.code_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.code_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        code_layout.addWidget(self.code_table, 1)

        results_card = QFrame()
        results_card.setObjectName("card")
        results_layout = QVBoxLayout(results_card)
        results_layout.setContentsMargins(14, 14, 14, 14)
        results_layout.setSpacing(10)

        sorting_controls = QHBoxLayout()

        self.sort_direction = QComboBox()
        self.sort_direction.addItem("Ascending", False)
        self.sort_direction.addItem("Descending", True)
        self.sort_direction.currentIndexChanged.connect(self._refresh_selected_attribute)

        self.confidence_sort_checkbox = StudioCheckBox("Sort by confidence")
        self.confidence_sort_checkbox.setToolTip(
            "Rank rows by confidence instead of the attribute value."
        )
        self.confidence_sort_checkbox.stateChanged.connect(self._refresh_selected_attribute)

        sorting_controls.addWidget(self.sort_direction)
        sorting_controls.addWidget(self.confidence_sort_checkbox)
        sorting_controls.addStretch()

        results_layout.addLayout(sorting_controls)

        self.sort_title = QLabel("Click an attribute on the left")
        self.sort_title.setObjectName("resultTitle")
        results_layout.addWidget(self.sort_title)

        self.sorted_table = QTableWidget(0, 3)
        self.sorted_table.setHorizontalHeaderLabels(["Face ID", "Attribute result", "Confidence"])
        configure_table(self.sorted_table)
        self.sorted_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.sorted_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.sorted_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents
        )
        self.sorted_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.Interactive
        )
        self.sorted_table.setColumnWidth(2, 155)
        self.sorted_table.setItemDelegateForColumn(2, ConfidenceDelegate(self.sorted_table))
        self.sort_title.setWordWrap(True)
        results_layout.addWidget(self.sorted_table, 1)

        splitter.addWidget(code_card)
        splitter.addWidget(results_card)
        splitter.setSizes([300, 850])
        splitter.setStretchFactor(1, 1)

        layout.addWidget(splitter, 1)

    def _build_interpretation_tab(self):
        self.interpretation_tab = QWidget()

        self.tabs.insertTab(
            self.tabs.indexOf(self.text_tab), self.interpretation_tab, "Interpretation"
        )

        layout = QVBoxLayout(self.interpretation_tab)

        layout.setContentsMargins(12, 12, 12, 12)

        layout.setSpacing(8)

        layout.addWidget(ui_label("Local interpretation", "cardTitle"))
        self.interpretation_selection = None
        self._ai_service = None
        self._ai_custom_status = False

        self._ai_facts = build_interpretation_facts(self.data)

        controls = QHBoxLayout()

        self.ai_generate_button = QPushButton("Generate AI Summary")

        self.ai_generate_button.setObjectName("primaryButton")

        self.ai_generate_button.setEnabled(False)

        self.ai_generate_button.clicked.connect(self._generate_ai_summary)

        self.ai_cancel_button = QPushButton("Cancel")

        self.ai_cancel_button.setEnabled(False)

        self.ai_cancel_button.clicked.connect(self._cancel_ai_summary)

        controls.addWidget(self.ai_generate_button)

        controls.addWidget(self.ai_cancel_button)

        controls.addStretch()
        model_label = ui_label("Qwen3 4B   /   On this device")
        model_label.setWordWrap(False)
        controls.addWidget(model_label)
        layout.addLayout(controls)

        self.ai_status = QLabel("Built-in interpretation available.")

        self.ai_status.setWordWrap(True)
        self.ai_status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.ai_status)

        self.interpretation_view = QScrollArea()
        self.interpretation_view.setWidgetResizable(True)
        layout.addWidget(self.interpretation_view, 1)
        self._refresh_interpretation()

    def _refresh_interpretation(self):
        report = interpretation_from_facts(self._ai_facts, self.interpretation_selection)
        content = QWidget()
        stack = QVBoxLayout(content)
        stack.setContentsMargins(0, 6, 10, 8)
        stack.setSpacing(12)
        generated = bool(report["sections"])
        stack.addWidget(
            ui_label(
                "AI-generated commentary" if generated else "Built-in interpretation", "cardTitle"
            )
        )
        stack.addWidget(
            ui_label(
                "Commentary is separate from original measurements. Numerical and reference checks do not verify meaning."
                if generated
                else "Rule-based evidence from this report. No generated commentary is displayed."
            )
        )
        for key, title in AI_SECTIONS.items():
            section = report["sections"].get(key)
            if not section:
                continue
            card, box = create_card(title)
            body = ui_label(section["text"], "body")
            body.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            box.addWidget(body)
            box.addWidget(ui_label("Evidence  " + "  ".join(f"[{i + 1}]" for i in section["ids"])))
            stack.addWidget(card)
        facts = report["details"]
        self.evidence_toggle = QPushButton()
        self.evidence_toggle.setCheckable(True)
        self.evidence_toggle.setChecked(not generated)
        stack.addWidget(self.evidence_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        evidence = QLabel(content)
        evidence.setTextFormat(Qt.TextFormat.PlainText)
        evidence.setWordWrap(True)
        evidence.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        evidence.setText("\n\n".join(f"[{i}]   {fact}" for i, fact in enumerate(facts, 1)))
        stack.addWidget(evidence)
        evidence.setVisible(not generated)
        self.evidence_toggle.toggled.connect(evidence.setVisible)

        def update_toggle(visible):
            self.evidence_toggle.setText(
                ("Hide" if visible else "Show") + f" supporting evidence   ({len(facts)})"
            )

        self.evidence_toggle.toggled.connect(update_toggle)
        update_toggle(not generated)
        card, box = create_card("Interpretation limits")
        for note in report["limitations"]:
            box.addWidget(ui_label(note))
        stack.addWidget(card)
        stack.addStretch()
        self.interpretation_view.setWidget(content)

    def attach_ai_service(self, service):
        """Called only by the authenticated report-opening path."""
        if self._ai_service is service:
            self._ai_service_changed()
            return
        if self._ai_service is not None:
            self._detach_ai_service()
        self._ai_service = service
        self._ai_custom_status = False
        if service is not None:
            service.state_changed.connect(self._ai_service_changed)
            service.status_changed.connect(self._ai_update_status)
            service.progress.connect(self._ai_progress)
            service.completed.connect(self._ai_completed)
            self._ai_update_status(service.status)
        self._ai_service_changed()

    def _ai_service_changed(self):
        service = self._ai_service
        self.ai_generate_button.setEnabled(
            service is not None
            and self.export_callback is not None
            and not service.closed
            and not service.busy
            and not service.analysis_running
        )
        self.ai_cancel_button.setEnabled(service is not None and service.active_for(self))

    def _ai_update_status(self, message):
        if not self._ai_custom_status:
            self.ai_status.setText(message)

    def _ai_progress(self, owner, message):
        if owner is self:
            self.ai_status.setText(message)

    def _ai_completed(self, owner, selection, message):
        if owner is not self or self._ai_service is None or self._ai_service.closed:
            return
        self._ai_custom_status = True
        self.interpretation_selection = selection
        self._refresh_interpretation()
        self.ai_status.setText(message)
        self._ai_service_changed()

    def _generate_ai_summary(self):
        service = self._ai_service
        if (
            service is None
            or service.closed
            or service.busy
            or service.analysis_running
            or self.export_callback is None
        ):
            return
        self._ai_custom_status = True
        self.interpretation_selection = None
        self._refresh_interpretation()
        service.request_summary(self, self._ai_facts)
        self._ai_service_changed()

    def _cancel_ai_summary(self):
        if self._ai_service is not None:
            self._ai_service.cancel(self)

    def _detach_ai_service(self):
        service = getattr(self, "_ai_service", None)
        if service is None:
            return
        service.cancel(self)
        for signal, slot in (
            (service.state_changed, self._ai_service_changed),
            (service.status_changed, self._ai_update_status),
            (service.progress, self._ai_progress),
            (service.completed, self._ai_completed),
        ):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._ai_service = None

    def closeEvent(self, event):
        self._detach_ai_service()
        super().closeEvent(event)

    def _build_timeline_tab(self):
        """Create the temporal analysis interface."""

        self.timeline_tab = QWidget()

        self.tabs.insertTab(self.tabs.indexOf(self.text_tab), self.timeline_tab, "Timeline")

        layout = _tab_layout(self.timeline_tab, spacing=12)

        heading = QLabel("Temporal face analysis")
        heading.setObjectName("cardTitle")
        layout.addWidget(heading)
        layout.setSpacing(7)

        explanation = QLabel(
            "Bars show sampled detections. Gaps mean no detection, not necessarily absence."
        )

        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Select face:"))

        self.timeline_scope_combo = QComboBox()
        self.timeline_scope_combo.addItem("All faces", -1)

        for index, person in enumerate(self.people):
            self.timeline_scope_combo.addItem(f"Face {person.get('id', index + 1)}", index)

        self.timeline_scope_combo.setMinimumWidth(210)
        controls.addWidget(self.timeline_scope_combo)
        controls.addStretch()

        layout.addLayout(controls)

        self.timeline_scene = QGraphicsScene(self)

        self.timeline_view = QGraphicsView(self.timeline_scene)

        self.timeline_view.setMinimumHeight(90)

        self.timeline_view.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

        layout.addWidget(self.timeline_view, 5)

        self.timeline_table = QTableWidget(0, 3)

        self.timeline_table.setHorizontalHeaderLabels(["Face", "Measurement", "Value"])

        configure_table(self.timeline_table)

        header = self.timeline_table.horizontalHeader()

        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)

        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)

        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self.timeline_table, 4)

        self._chart_timer = QTimer(self)
        self._chart_timer.setSingleShot(True)
        self._chart_timer.timeout.connect(self._populate_timeline)
        self.tabs.currentChanged.connect(self.refresh_chart_theme)
        self.timeline_scope_combo.currentIndexChanged.connect(self._populate_timeline)

        self._populate_timeline()

    def refresh_chart_theme(self, *_):
        if hasattr(self, "_chart_timer") and self.tabs.currentWidget() is self.timeline_tab:
            self._chart_timer.start(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_chart_theme()

    def _populate_timeline(self, *_args):
        """Refresh temporal results for the selected scope."""

        selected = self.timeline_scope_combo.currentData()

        if selected == -1:
            people = self.people

        elif isinstance(selected, int) and 0 <= selected < len(self.people):
            people = [self.people[selected]]

        else:
            people = []

        rows = []

        for person in people:
            face_id = person.get("id", "Unknown")

            temporal = person.get("temporal_analysis")

            for measurement, value in temporal_report_rows(temporal):
                rows.append((face_id, measurement, value))

            for number, start, last_seen, end, duration in temporal_appearance_rows(temporal):
                rows.append(
                    (face_id, f"Appearance {number}", f"{start} — {end} | Duration: {duration}")
                )

        if not rows:
            rows.append(("—", "Temporal analysis", "No reported faces"))

        _fill_measurements(self.timeline_table, rows)

        self._draw_timeline(people)

    def _draw_timeline(self, people):
        """Draw detected appearance periods on a shared time axis."""

        scene = self.timeline_scene
        scene.clear()

        c = tokens(ensure_theme())
        scene.setBackgroundBrush(QBrush(QColor(c["field"])))

        def valid_seconds(value):
            return (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
            )

        durations = []

        # Preserve the same video time axis when
        # switching between individual faces.
        for person in self.people:
            temporal = person.get("temporal_analysis")

            if not isinstance(temporal, dict):
                continue

            duration = temporal.get("video_duration_seconds")

            if valid_seconds(duration) and duration > 0:
                durations.append(duration)

        video_duration = max(durations, default=0.0)

        valid_people = [
            person
            for person in people
            if isinstance(person.get("temporal_analysis"), dict) and person["temporal_analysis"]
        ]

        if video_duration <= 0 or not valid_people:
            text = scene.addText("No temporal timeline is available.")

            text.setDefaultTextColor(QColor(c["text"]))

            text.setPos(10, 10)
            scene.setSceneRect(0, 0, 760, 150)
            return

        left_margin = 100
        top_margin = 45
        timeline_width = max(480, self.timeline_view.viewport().width() - 160)
        row_height = 42

        total_height = top_margin + len(valid_people) * row_height + 15

        scene.setSceneRect(0, 0, left_margin + timeline_width + 40, total_height)

        grid_pen = QPen(QColor(c["edge"]))
        no_pen = QPen(Qt.PenStyle.NoPen)

        # Draw time-axis divisions.
        for index in range(6):
            fraction = index / 5
            timestamp = fraction * video_duration

            x = left_margin + fraction * timeline_width

            scene.addLine(x, 32, x, total_height - 10, grid_pen)

            label = scene.addText(format_video_time(timestamp))

            label.setDefaultTextColor(QColor(c["hint"]))

            label.setPos(x - label.boundingRect().width() / 2, 5)

        colours = (c["accent"], "#59cbbc", "#93c5a6")

        for index, person in enumerate(valid_people):
            temporal = person["temporal_analysis"]

            y = top_margin + index * row_height

            label = scene.addText(f"Face {person.get('id', index + 1)}")

            label.setDefaultTextColor(QColor(c["text"]))

            label.setPos(5, y - 2)

            # Background representing the entire video.
            scene.addRect(left_margin, y, timeline_width, 24, no_pen, QBrush(QColor(c["row"])))

            appearances = temporal.get("appearances", [])

            if not isinstance(appearances, list):
                continue

            colour = QColor(readable(c["row"], colours[index % len(colours)], 3))

            for appearance in appearances:
                if not isinstance(appearance, dict):
                    continue

                start = appearance.get("start_seconds")
                end = appearance.get("end_seconds")

                if not (valid_seconds(start) and valid_seconds(end)):
                    continue

                start = min(start, video_duration)
                end = min(end, video_duration)

                if end <= start:
                    continue

                x = left_margin + start / video_duration * timeline_width

                width = (end - start) / video_duration * timeline_width

                bar = scene.addRect(x, y, width, 24, no_pen, QBrush(colour))

                bar.setToolTip(
                    f"Face {person.get('id', index + 1)}\n"
                    f"Start: {format_video_time(start)}\n"
                    f"End: {format_video_time(end)}\n"
                    f"Duration: "
                    f"{format_video_time(end - start)}"
                )

    def _build_quality_tab(self):
        """Create the face quality assessment interface."""

        self.quality_tab = QWidget()

        # Insert before the existing Report Text tab.
        text_index = self.tabs.indexOf(self.text_tab)

        self.tabs.insertTab(text_index, self.quality_tab, "Quality")

        layout = _tab_layout(self.quality_tab, spacing=12)

        heading = QLabel("Face quality assessment")
        heading.setObjectName("cardTitle")
        layout.addWidget(heading)

        explanation = QLabel(
            "Quality statistics include evaluated candidates "
            "before quality-based rejection and selection. "
            "Quality scores describe image suitability, "
            "not model prediction accuracy."
        )

        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Quality assessment scope:"))

        self.quality_scope_combo = QComboBox()

        self.quality_scope_combo.addItem("Entire analysis", -1)

        for index, person in enumerate(self.people):
            self.quality_scope_combo.addItem(f"Face {person.get('id', index + 1)}", index)

        self.quality_scope_combo.setMinimumWidth(210)
        controls.addWidget(self.quality_scope_combo)
        controls.addStretch()

        layout.addLayout(controls)

        self.quality_summary = ui_label("", "cardTitle")
        layout.addWidget(self.quality_summary)
        self.quality_table = QTableWidget(0, 2)

        self.quality_table.setHorizontalHeaderLabels(["Measurement", "Value"])

        configure_table(self.quality_table)

        self.quality_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )

        self.quality_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )

        layout.addWidget(self.quality_table, 1)

        self.quality_scope_combo.currentIndexChanged.connect(self._populate_quality_table)

        self._populate_quality_table()

    def _populate_quality_table(self, *_args):
        """Display analysis-wide or individual quality results."""

        selected = self.quality_scope_combo.currentData()

        if selected == -1:
            summary = self.data.get("summary", {})

            if not isinstance(summary, dict):
                summary = {}

            statistics = summary.get("quality_statistics")

        elif isinstance(selected, int) and 0 <= selected < len(self.people):
            statistics = self.people[selected].get("quality_statistics")

        else:
            statistics = None

        rows = quality_report_rows(statistics)
        score = statistics.get("average_quality") if isinstance(statistics, dict) else None
        if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= 1:
            rows = [
                row for row in rows if row[0] not in ("Average quality score", "Quality category")
            ]
            self.quality_summary.setText(
                f"Mean quality   {score:.1%}     /     {statistics.get('category') or 'Uncategorized'}"
            )
        else:
            self.quality_summary.setText("Mean quality unavailable")

        _fill_measurements(self.quality_table, rows)

    def _build_text_tab(self):
        layout = _tab_layout(self.text_tab)

        self.text_view = QTextEdit()
        self.text_view.setReadOnly(True)
        self.text_view.setObjectName("reportText")
        self.text_view.setFont(QFont("Cascadia Mono", 10))
        layout.addWidget(self.text_view)

    @staticmethod
    def _display_value(value):
        if value is None or value == "":
            return "Unknown"

        if isinstance(value, float):
            return f"{value:.1f}"

        return str(value)

    @classmethod
    def _confidence_text(cls, person, confidence_key):
        confidence = cls._confidence_sort_key(person, confidence_key)
        return "—" if confidence is None else f"{confidence * 100:.1f}%"

    def _populate_overview(self):
        summary = self.data.get("summary", {})
        video = self.data.get("video", {})
        gender_distribution = summary.get("gender_distribution", {})

        gender_text = (
            ", ".join(f"{key}: {value}" for key, value in gender_distribution.items())
            if gender_distribution
            else "No reliable verdicts"
        )

        def measurement(key, precision):
            value = summary.get(key)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ):
                return f"{value:.{precision}f}"
            return "—"

        values = (
            str(len(self.people)),
            measurement("average_estimated_age", 1),
            measurement("frames_in_video", 0),
            measurement("video_fps", 2),
        )
        for widget, value in zip(self.metrics, values, strict=True):
            widget.setText(value)
        rows = [
            ("Generated", self.data.get("generated", "Unknown")),
            ("Video directory", video.get("directory", "Unknown")),
            ("Analysis mode", self.data.get("analysis_mode", "Unknown")),
            ("Gender distribution", gender_text),
            ("Report file", self.report_path.name),
        ]
        self.overview_table.setRowCount(len(rows))

        for row_index, (field, value) in enumerate(rows):
            self.overview_table.setItem(row_index, 0, QTableWidgetItem(str(field)))
            item = QTableWidgetItem(self._display_value(value))
            item.setToolTip(item.text())
            self.overview_table.setItem(row_index, 1, item)

    def _populate_all_faces(self):
        self.faces_table.setSortingEnabled(False)
        self.faces_table.setRowCount(len(self.people))

        for row_index, person in enumerate(self.people):
            for column_index, (_title, key) in enumerate(ALL_FACE_COLUMNS):
                value = self._display_value(person.get(key, "Unknown"))
                item = _SortableItem(value)

                if key in {"id", "age"}:
                    numeric_value = person.get(key)
                    if isinstance(numeric_value, (int, float)):
                        item.setData(Qt.ItemDataRole.UserRole, float(numeric_value))

                self.faces_table.setItem(row_index, column_index, item)

        self.faces_table.setSortingEnabled(True)
        self.faces_table.resizeRowsToContents()

    def _populate_code_table(self):
        self.code_table.setRowCount(len(ATTRIBUTE_CODES))

        for row_index, (code, (title, _key, _confidence)) in enumerate(ATTRIBUTE_CODES.items()):
            self.code_table.setItem(row_index, 0, QTableWidgetItem(str(code)))
            self.code_table.setItem(row_index, 1, QTableWidgetItem(title))

    def _filter_all_faces(self, query):
        needle = query.strip().casefold()
        table = self.faces_table
        columns = range(table.columnCount())
        for row in range(table.rowCount()):
            # Read the current visual order; sorting can move faces between rows.
            visible = not needle or any(
                needle in table.item(row, column).text().casefold() for column in columns
            )
            table.setRowHidden(row, not visible)

    @staticmethod
    def _sort_key(value):
        if value is None or isinstance(value, str) and value in MISSING_VALUES:
            return (1, 0, "")
        try:
            numeric = float(value)
            if isfinite(numeric):
                return (0, 0, numeric)
            return (1, 0, "")
        except (TypeError, ValueError):
            return (0, 1, str(value).casefold())

    def _attribute_row_clicked(self, row, _column, *_):
        code_item = self.code_table.item(row, 0)

        if code_item is None:
            return

        try:
            code = int(code_item.text())
        except ValueError:
            return

        self.selected_attribute_code = code
        self.show_attribute(code)

    def _refresh_selected_attribute(self, *_args):
        if self.selected_attribute_code is not None:
            self.show_attribute(self.selected_attribute_code)

    @staticmethod
    def _confidence_sort_key(person, confidence_key):
        value = person.get(confidence_key) if confidence_key else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
            return None
        return float(value)

    def _ordered_people(self, key, confidence_key, *, descending, sort_by_confidence):
        sort_by_confidence = sort_by_confidence and confidence_key is not None
        available = []
        missing = []

        for person in self.people:
            if sort_by_confidence:
                sort_value = self._confidence_sort_key(person, confidence_key)
            else:
                raw_value = person.get(key, "Unknown")
                sort_key = self._sort_key(raw_value)
                sort_value = None if sort_key[0] == 1 else sort_key[1:]

            if sort_value is None:
                missing.append(person)
            else:
                available.append((sort_value, person))

        available.sort(key=lambda item: item[0], reverse=descending)

        return [person for _value, person in available] + missing

    def show_attribute(self, code):
        attribute = ATTRIBUTE_CODES.get(code)

        if attribute is None:
            return

        title, key, confidence_key = attribute
        descending = bool(self.sort_direction.currentData())
        sort_by_confidence = self.confidence_sort_checkbox.isChecked()

        sorted_people = self._ordered_people(
            key, confidence_key, descending=descending, sort_by_confidence=sort_by_confidence
        )

        if sort_by_confidence and confidence_key:
            sort_description = f"{title.lower()} confidence"
        elif sort_by_confidence:
            sort_description = f"{title.lower()} value (confidence is not available)"
        else:
            sort_description = title.lower()

        self.sort_title.setText(f"Sorting every face by {sort_description}")
        self.sorted_table.setHorizontalHeaderLabels(["Face ID", title, "Confidence"])
        self.sorted_table.setRowCount(len(sorted_people))

        for row_index, person in enumerate(sorted_people):
            self.sorted_table.setItem(
                row_index, 0, QTableWidgetItem(str(person.get("id", "Unknown")))
            )
            self.sorted_table.setItem(
                row_index, 1, QTableWidgetItem(self._display_value(person.get(key, "Unknown")))
            )
            self.sorted_table.setItem(
                row_index, 2, QTableWidgetItem(self._confidence_text(person, confidence_key))
            )

            score = person.get(confidence_key)
            if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 < score <= 1:
                self.sorted_table.item(row_index, 2).setData(Qt.ItemDataRole.UserRole, score)
        self.sorted_table.resizeRowsToContents()
