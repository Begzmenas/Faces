from __future__ import annotations

import json
import re

from PyQt6.QtCore import QPointF, QRectF, QSettings, QSize, Qt
from PyQt6.QtGui import QColor, QPainter, QPalette, QPen, QStandardItemModel
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyleOptionButton,
    QTableView,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from security import is_protection_enabled, protect_window

DEFAULT_THEME = {
    "background": "#0b0d0c",
    "panel": "#191e1b",
    "input": "#121614",
    "primary": "#22c55e",
    "secondary": "#242e28",
}

THEME_LABELS = {
    "background": "Window background",
    "panel": "Panels and cards",
    "input": "Inputs and tables",
    "primary": "Primary buttons",
    "secondary": "Secondary buttons",
}

THEME_SETTINGS_KEY = "appearance/theme_v2"
LEGACY_DEFAULT = dict(
    background="#0b1120", panel="#151f32", input="#0d1525", primary="#2563eb", secondary="#1e293b"
)


def theme_settings():
    return QSettings("FaceAttributeStudio", "Appearance")


def normalize_theme(values):
    result = DEFAULT_THEME.copy()

    if not isinstance(values, dict):
        return result

    for key in DEFAULT_THEME:
        value = values.get(key)

        if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            result[key] = value.lower()

    return result


def load_theme(settings=None):
    if settings is None:
        settings = theme_settings()

    try:
        stored = settings.value(THEME_SETTINGS_KEY, "")
        if not stored:
            legacy = normalize_theme(json.loads(settings.value("appearance/theme_v1", "{}")))
            return DEFAULT_THEME.copy() if legacy == LEGACY_DEFAULT else legacy

        return normalize_theme(json.loads(stored))

    except (ValueError, TypeError):
        return DEFAULT_THEME.copy()


def save_theme(theme, settings=None):
    if settings is None:
        settings = theme_settings()

    settings.setValue(THEME_SETTINGS_KEY, json.dumps(normalize_theme(theme)))

    settings.sync()

    if settings.status() != QSettings.Status.NoError:
        raise OSError("Appearance settings could not be saved.")


def luminance(value):
    colour = QColor(value)

    channels = (colour.redF(), colour.greenF(), colour.blueF())

    def linear(channel):
        if channel <= 0.04045:
            return channel / 12.92

        return ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = map(linear, channels)

    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def foreground(background):
    """Choose readable black or white text."""

    brightness = luminance(background)

    white_contrast = 1.05 / (brightness + 0.05)

    black_contrast = (brightness + 0.05) / 0.05

    return "#ffffff" if white_contrast >= black_contrast else "#000000"


def mix_colours(first, second, amount):
    a = QColor(first)
    b = QColor(second)

    channels = [
        round(x * (1 - amount) + y * amount)
        for x, y in zip((a.red(), a.green(), a.blue()), (b.red(), b.green(), b.blue()))
    ]

    return QColor(*channels).name()


def contrast(a, b):
    low, high = sorted((luminance(a), luminance(b)))
    return (high + 0.05) / (low + 0.05)


def readable(surface, preferred, minimum=4.5):
    """Preserve the hue where possible, including on custom light palettes."""
    target = foreground(surface)
    for step in range(21):
        colour = mix_colours(preferred, target, step / 20)
        if contrast(colour, surface) >= minimum:
            return colour
    return target


def tokens(theme):
    bg, panel, field, accent, button = (theme[k] for k in DEFAULT_THEME)
    return dict(
        bg=bg,
        panel=panel,
        field=field,
        accent=accent,
        button=button,
        ink=readable(bg, "#f1f5f2"),
        copy=readable(panel, "#f1f5f2"),
        muted=readable(bg, "#a1ada5"),
        note=readable(panel, "#a1ada5"),
        text=readable(field, "#f1f5f2"),
        hint=readable(field, "#a1ada5"),
        border=readable(panel, "#343d37", 1.5),
        edge=readable(field, "#66776e", 3.4),
        active=readable(bg, accent),
        signal=readable(panel, accent),
        focus=readable(field, accent, 3.5),
        selected=readable(field, mix_colours(field, accent, 0.52), 3.25),
        row=mix_colours(field, panel, 0.6)
        if contrast(mix_colours(field, panel, 0.6), readable(field, "#f1f5f2")) >= 4.5
        else field,
    )


class StudioCheckBox(QCheckBox):
    """Native input semantics, high contrast marks at any device scale."""

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(rect).adjusted(0.8, 0.8, -0.8, -0.8)
        fill = (
            QColor(ensure_theme()["primary"]) if self.isChecked() else self.palette().base().color()
        )
        painter.setBrush(fill)
        painter.setPen(QPen(self.palette().windowText().color(), 1.4))
        painter.drawRoundedRect(r, 3, 3)
        if self.isChecked():
            painter.setPen(QPen(QColor(foreground(fill.name())), 2))
            painter.drawPolyline(
                [
                    QPointF(r.left() + x * r.width(), r.top() + y * r.height())
                    for x, y in ((0.17, 0.48), (0.42, 0.74), (0.83, 0.25))
                ]
            )


class ProtectionSwitch(QCheckBox):
    """Retain native keyboard, accessibility and checked-state semantics."""

    def sizeHint(self):
        return QSize(
            self.fontMetrics().horizontalAdvance("Screen capture protection: Off") + 66, 34
        )

    def minimumSizeHint(self):
        return self.sizeHint()

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = self.palette().windowText().color()
        on = self.isChecked()
        track = QColor(ensure_theme()["primary"]) if on else self.palette().base().color()
        y = self.height() / 2
        p.setPen(QPen(ink, 1.3))
        p.setBrush(track)
        p.drawRoundedRect(QRectF(5, y - 10, 38, 20), 10, 10)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(foreground(track.name())))
        p.drawEllipse(QPointF(33 if on else 15, y), 7, 7)
        p.setPen(ink)
        p.drawText(
            self.rect().adjusted(52, 0, -2, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )
        if self.hasFocus() or self.underMouse():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ink, 2 if self.hasFocus() else 1))
            p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 6, 6)


def setup_protection(window, status):
    control = ProtectionSwitch()
    control.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    control.setToolTip(
        "On requests Windows capture exclusion. Off allows screen sharing. Not every capture method is blocked."
    )
    window.screen_protection_checkbox = control
    control.toggled.connect(window._toggle_screen_protection)
    status.setObjectName("hint")
    status.setWordWrap(True)
    show_protection(control, status, None)


def show_protection(control, status, result):
    on = is_protection_enabled()
    previous = control.blockSignals(True)
    control.setChecked(on)
    control.setText("Screen capture protection: " + ("On" if on else "Off"))
    control.blockSignals(previous)
    if result is None:
        text = "Checking Windows protection..."
    elif not result.success:
        text = "Windows could not apply the requested setting."
    elif on:
        text = "Windows applied protection for supported capture methods."
    else:
        text = "Windows allows screen sharing and capture."
    status.setText(text)
    status.setToolTip(result.message if result else "")
    control.setAccessibleDescription(text)
    set_status_tone(status, "warning" if result and not result.success else "neutral")


def fit_window(window, w, h):
    area = window.screen().availableGeometry()
    window.resize(min(w, area.width() - 32), min(h, area.height() - 56))


def label(text, role="hint"):
    item = QLabel(text)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setObjectName(role)
    item.setWordWrap(True)
    return item


def build_stylesheet(theme):
    c = tokens(normalize_theme(theme))
    bg, panel, field, accent, button = (c[k] for k in ("bg", "panel", "field", "accent", "button"))
    style = """
    QWidget {font-family:"Segoe UI";font-size:14px;color:@ink;selection-background-color:@selected;selection-color:@chosen}
    QWidget:window, QWidget#workspacePage, QTabWidget::pane, QScrollArea {background:@bg;}
    QScrollArea,QTabWidget::pane {border:none;}
    QLabel,QCheckBox,QRadioButton {background:transparent;}
    QFrame#card {background:@panel;border:1px solid @border;border-radius:10px;}
    QFrame#card QLabel,QFrame#card QCheckBox {color:@copy;}
    QLabel#header {font-size:23px;font-weight:650;}
    QLabel#cardTitle,QLabel#resultTitle {font-size:16px;font-weight:600;}
    QLabel#hint,QLabel#subtitle,QLabel#accountLabel {color:@muted;font-size:13px;}
    QFrame#card QLabel#hint {color:@note;}
    QLabel#eyebrow,QFrame#card QLabel#eyebrow {color:@signal;font-size:12px;font-weight:700;letter-spacing:1px;}
    QFrame#card QLabel#stat {font-size:26px;font-weight:600;}
    QLabel#notice {color:@active;font-size:13px;}
    QLabel#feedback {color:@error;font-weight:600;}
    QLabel#warning {background:#302717;color:#ffd78a;padding:10px;border-radius:6px;border:1px solid #956c26;}
    QLineEdit,QComboBox,QSpinBox,QTextEdit,QPlainTextEdit,QAbstractItemView,QGraphicsView {
        background:@field;color:@text;border:1px solid @edge;border-radius:6px;
        selection-background-color:@selected;selection-color:@chosen;alternate-background-color:@row;}
    QLineEdit,QComboBox,QSpinBox {padding:5px 10px;min-height:22px;placeholder-text-color:@hint;}
    QLineEdit:read-only {color:@hint;}
    QLineEdit#otpEntry {font-size:24px;font-weight:600;letter-spacing:8px;}
    QLineEdit#recoveryEntry {font-family:"Consolas";font-size:14px;}
    QComboBox {padding-right:26px;}
    QComboBox QAbstractItemView {background:@field;color:@text;outline:none;padding:4px;}
    QComboBox QAbstractItemView::item {min-height:30px;}
    QPushButton {background:@button;color:@btnText;border:1px solid @buttonEdge;border-radius:6px;
        padding:5px 14px;min-height:22px;font-weight:600;}
    QPushButton:hover {background:@hover;color:@hoverText;border-color:@btnText;}
    QPushButton:pressed,QPushButton:checked {background:@selected;color:@chosen;}
    QPushButton#primaryButton {background:@accent;color:@actionText;border:1px solid @accent;}
    QPushButton#primaryButton:hover {background:@bright;color:@brightText;border-color:@bright;}
    QPushButton#primaryButton:pressed {background:@pressed;color:@pressedText;}
    QPushButton#dangerButton:enabled {background:#432325;color:#ffc4c4;border-color:#c87171;}
    QPushButton#dangerButton:hover:enabled {background:#682c30;}
    QPushButton:disabled,QPushButton#primaryButton:disabled,QLineEdit:disabled,QComboBox:disabled {
        background:@field;color:@disabled;border:1px dashed @border;}
    QCheckBox,QRadioButton {spacing:8px;min-height:24px;padding:2px;border:1px solid transparent;border-radius:4px;}
    StudioCheckBox::indicator {width:18px;height:18px;border:none;background:transparent;}
    QCheckBox:disabled,QFrame#card QCheckBox:disabled {color:@disabled;}
    QCheckBox:hover:enabled,QRadioButton:hover:enabled {border-color:@edge;}
    QTabBar::tab {padding:9px 14px;border:0;border-bottom:3px solid transparent;color:@muted;font-weight:600;}
    QTabBar::tab:hover {background:@panel;color:@copy;}
    QTabBar::tab:selected {color:@active;border-bottom:3px solid @active;}
    QTabBar::tab:selected:focus {background:@selected;color:@chosen;}
    QTabWidget::pane {border:none;}
    QTableView {gridline-color:@border;outline:none;border:1px solid @border;}
    QTableView::item {padding:6px 9px;border:none;border-bottom:1px solid @border;}
    QTableView::item:hover {background:@roll;color:@rollText;}
    QTableView::item:selected,QTableView::item:selected:!active {background:@selected;color:@chosen;}
    QHeaderView::section {background:@button;color:@btnText;font-size:13px;font-weight:600;
        padding:8px 10px;border:0;border-right:1px solid @border;}
    QTableCornerButton::section {background:@button;border:none;}
    QProgressBar {background:@field;border:1px solid @edge;border-radius:5px;min-height:9px;max-height:10px;}
    QProgressBar::chunk {background:@focus;border-radius:4px;}
    QScrollBar {background:@field;border:none;margin:0;}
    QScrollBar:vertical {width:14px;} QScrollBar:horizontal {height:14px;}
    QScrollBar::handle {background:@edge;border:3px solid @field;border-radius:6px;min-height:22px;min-width:22px;}
    QScrollBar::handle:hover {background:@hint;}
    QScrollBar::add-line,QScrollBar::sub-line {width:0;height:0;}
    QScrollBar::add-page,QScrollBar::sub-page {background:transparent;}
    QSplitter::handle {background:@bg;} QSplitter::handle:hover {background:@border;} QLabel#fileLabel {font-size:15px;font-weight:600;}
    QToolTip {color:@text;background:@field;border:1px solid @edge;padding:6px;}
    QTextEdit,QPlainTextEdit {padding:8px;}
    QTextEdit#output,QTextEdit#reportText,QPlainTextEdit#codes {font-family:"Consolas";font-size:14px;}
    QLineEdit:focus,QComboBox:focus,QAbstractItemView:focus,QTextEdit:focus,QPlainTextEdit:focus {
        border:2px solid @focus;}
    QPushButton:focus,QPushButton#primaryButton:focus,QCheckBox:focus,QRadioButton:focus {
        border:2px solid @active;}
    QPushButton#primaryButton:focus {border:2px solid @actionText;}
    """
    c.update(
        error=readable(bg, "#ff9494"),
        hover=mix_colours(button, foreground(button), 0.12),
        bright=mix_colours(accent, "#ffffff", 0.16),
        pressed=mix_colours(accent, "#000000", 0.15),
        roll=mix_colours(field, accent, 0.13),
        buttonEdge=readable(button, "#728178", 3),
        disabled=readable(field, "#88978e", 3.5),
    )
    for k, target in (
        ("chosen", "selected"),
        ("actionText", "accent"),
        ("btnText", "button"),
        ("hoverText", "hover"),
        ("brightText", "bright"),
        ("pressedText", "pressed"),
        ("rollText", "roll"),
    ):
        c[k] = foreground(c[target])
    return re.sub(r"@(\w+)", lambda match: c[match[1]], style)


def apply_theme(theme):
    app = QApplication.instance()

    if app is None:
        return

    theme = normalize_theme(theme)

    palette = QPalette()

    roles = {
        QPalette.ColorRole.Window: theme["background"],
        QPalette.ColorRole.WindowText: foreground(theme["background"]),
        QPalette.ColorRole.Base: theme["input"],
        QPalette.ColorRole.AlternateBase: theme["panel"],
        QPalette.ColorRole.Text: foreground(theme["input"]),
        QPalette.ColorRole.Button: theme["secondary"],
        QPalette.ColorRole.ButtonText: foreground(theme["secondary"]),
        QPalette.ColorRole.Highlight: theme["primary"],
        QPalette.ColorRole.HighlightedText: foreground(theme["primary"]),
        QPalette.ColorRole.ToolTipBase: theme["input"],
        QPalette.ColorRole.ToolTipText: foreground(theme["input"]),
        QPalette.ColorRole.PlaceholderText: mix_colours(
            foreground(theme["input"]), theme["input"], 0.30
        ),
    }

    for role, value in roles.items():
        palette.setColor(role, QColor(value))

    app.setPalette(palette)

    app.setStyleSheet(build_stylesheet(theme))

    app._fas_theme = theme.copy()
    for window in app.topLevelWidgets():
        update = getattr(window, "refresh_chart_theme", None)
        if update:
            update()


def ensure_theme():
    app = QApplication.instance()

    if app is None:
        return DEFAULT_THEME.copy()

    if not hasattr(app, "_fas_theme"):
        app.setStyle("Fusion")
        apply_theme(load_theme())

    return app._fas_theme.copy()


def style_factor_input(field, *, recovery=False):
    field.setObjectName("recoveryEntry" if recovery else "otpEntry")
    field.style().unpolish(field)
    field.style().polish(field)
    field.update()


def set_status_tone(widget, tone="neutral"):
    colours = {
        "success": ("#14532d", "#dcfce7"),
        "warning": ("#78350f", "#fef3c7"),
        "danger": ("#7f1d1d", "#fee2e2"),
    }

    if tone not in colours:
        widget.setStyleSheet("")
        return

    background, text = colours[tone]

    widget.setStyleSheet(
        f"background-color: {background};color: {text};border-radius: 4px;padding: 5px;"
    )


class AppearanceDialog(QDialog):
    def __init__(self, parent=None, settings=None):
        super().__init__(parent)

        self.settings = settings if settings is not None else theme_settings()

        self.original_theme = ensure_theme()
        self.selected_theme = self.original_theme.copy()

        self.colour_buttons = {}

        self.setWindowTitle("Appearance")
        fit_window(self, 560, 540)
        self.setMinimumSize(360, 300)
        self.setSizeGripEnabled(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll, 1)

        content = QWidget()
        content.setObjectName("workspacePage")

        scroll.setWidget(content)

        layout = QVBoxLayout(content)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(10)

        heading = QLabel("Customize appearance")
        heading.setObjectName("header")
        layout.addWidget(heading)

        description = QLabel(
            "Choose your own colours. Changes are "
            "previewed immediately. Text colours "
            "adjust automatically."
        )

        description.setWordWrap(True)
        layout.addWidget(description)

        form = wrapping_form(expand=True)

        for key, label in THEME_LABELS.items():
            button = QPushButton()
            button.setMinimumHeight(30)

            button.clicked.connect(lambda checked=False, name=key: self._choose_colour(name))

            self.colour_buttons[key] = button
            form.addRow(label + ":", button)

        layout.addLayout(form)

        preview = QFrame()
        preview.setObjectName("card")

        preview_layout = QVBoxLayout(preview)

        preview_layout.addWidget(QLabel("Control preview"))

        preview_input = QLineEdit()
        preview_input.setPlaceholderText("Example input field")

        preview_layout.addWidget(preview_input)

        example_row = QHBoxLayout()

        primary_button = QPushButton("Primary")
        primary_button.setObjectName("primaryButton")

        secondary_button = QPushButton("Secondary")
        secondary_button.setObjectName("secondaryButton")

        example_row.addWidget(primary_button)
        example_row.addWidget(secondary_button)

        preview_layout.addLayout(example_row)
        layout.addWidget(preview)
        layout.addStretch()

        footer = QHBoxLayout()
        footer.setContentsMargins(14, 8, 14, 12)

        reset = QPushButton("Restore defaults")
        reset.clicked.connect(self._reset)

        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)

        save = QPushButton("Save theme")
        save.setObjectName("primaryButton")
        save.clicked.connect(self._save)

        footer.addWidget(reset)
        footer.addStretch()
        footer.addWidget(cancel)
        footer.addWidget(save)

        outer.addLayout(footer)

        self._refresh_colour_buttons()

    def showEvent(self, event):
        super().showEvent(event)
        protect_window(self)

    def _refresh_colour_buttons(self):
        for key, button in self.colour_buttons.items():
            value = self.selected_theme[key]

            button.setText(
                f"{value.upper()}     /     {contrast(value, foreground(value)):.1f}:1 text"
            )

            button.setStyleSheet(
                f"QPushButton {{background-color: {value};"
                f"color: {foreground(value)};"
                f"border: 1px solid {readable(value, '#808080', 3)};"
                "border-radius: 5px;}"
                f"QPushButton:focus {{border:2px solid {foreground(value)};}}"
            )

    def _choose_colour(self, key):
        selected = QColorDialog.getColor(QColor(self.selected_theme[key]), self, THEME_LABELS[key])

        if not selected.isValid():
            return

        self.selected_theme[key] = selected.name()

        apply_theme(self.selected_theme)
        self._refresh_colour_buttons()

    def _reset(self):
        self.selected_theme = DEFAULT_THEME.copy()

        apply_theme(self.selected_theme)
        self._refresh_colour_buttons()

    def _save(self):
        try:
            save_theme(self.selected_theme, self.settings)

        except OSError as error:
            QMessageBox.warning(self, "Appearance settings", str(error))
            return

        self.accept()

    def done(self, result):
        if result != QDialog.DialogCode.Accepted:
            apply_theme(self.original_theme)

        super().done(result)


def open_appearance_dialog(parent=None):
    dialog = AppearanceDialog(parent)

    try:
        dialog.exec()

    finally:
        dialog.deleteLater()


def create_card(title):
    frame = QFrame()
    frame.setObjectName("card")

    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 14, 18, 15)
    layout.setSpacing(8)

    heading = QLabel(title)
    heading.setObjectName("cardTitle")
    layout.addWidget(heading)

    return frame, layout


def create_workspace():
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)

    content = QWidget()
    content.setObjectName("workspacePage")

    scroll.setWidget(content)

    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 14, 0, 4)
    layout.setSpacing(14)

    return scroll, layout


def wrapping_form(parent=None, *, expand=False):
    form = QFormLayout(parent)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    if expand:
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return form


def create_button(text, style="secondaryButton", *, height=30, clicked=None):
    button = QPushButton(text)
    if style:
        button.setObjectName(style)
    if height is not None:
        button.setMinimumHeight(height)
    if clicked is not None:
        button.clicked.connect(clicked)
    return button


def sync_report_selection(window):
    row = window.report_combo.currentIndex()

    if row < 0:
        window.report_table.clearSelection()
        return

    index = window.report_model.index(row, 0)

    if index.isValid():
        window.report_table.setCurrentIndex(index)
        window.report_table.selectRow(row)


def configure_table(table):
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    table.verticalHeader().setMinimumSectionSize(34)
    table.verticalHeader().setDefaultSectionSize(36)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    table.horizontalHeader().setMinimumSectionSize(80)
    table.horizontalHeader().setHighlightSections(False)
    table.horizontalHeader().setDefaultAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )


def build_main_workspace(window):
    """Two task pages, with persistent session controls and local service status."""
    window.setObjectName("faceGui")
    window.setWindowTitle("Face Attribute Studio")
    fit_window(window, 1180, 800)
    window.setMinimumSize(710, 385)
    root = QVBoxLayout(window)
    root.setContentsMargins(22, 16, 22, 10)
    root.setSpacing(9)
    header = QHBoxLayout()
    header.setSpacing(9)
    header.addWidget(label("Face Attribute Studio", "header"))
    header.addStretch()
    username = window.current_user.get("username") or "Local user"
    window.account_label = label(username, "accountLabel")
    window.account_label.setWordWrap(False)
    window.account_label.setToolTip(username)
    window.account_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
    window.account_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    header.addWidget(window.account_label, 1)
    window.account_button = create_button("Account Settings")
    window.appearance_button = create_button("Appearance")
    window.logout_button = create_button("Log out")
    for action in (window.account_button, window.appearance_button, window.logout_button):
        header.addWidget(action)
    root.addLayout(header)

    window.workspace_tabs = QTabWidget()
    window.workspace_tabs.setDocumentMode(True)
    window.workspace_tabs.tabBar().setDrawBase(False)
    root.addWidget(window.workspace_tabs, 1)
    _build_analysis_page(window)
    _build_history_page(window)
    window.workspace_tabs.setCurrentIndex(0)

    footer = QHBoxLayout()
    window.screen_protection_status = label("")
    setup_protection(window, window.screen_protection_status)
    footer.addWidget(window.screen_protection_checkbox)
    footer.addWidget(window.screen_protection_status, 1)
    window.ai_status_label = label("Local AI: not connected")
    window.ai_status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    footer.addWidget(window.ai_status_label, 1)
    root.addLayout(footer)
    # Connect existing application functionality.

    window.appearance_button.clicked.connect(lambda: open_appearance_dialog(window))
    window.account_button.clicked.connect(window.open_account_settings)
    window.logout_button.clicked.connect(window.request_logout)


def _build_analysis_page(window):
    analysis_page, analysis_layout = create_workspace()
    window.analysis_page = analysis_page
    window.workspace_tabs.addTab(analysis_page, "Video Analysis")

    setup = QHBoxLayout()
    setup.setSpacing(14)
    source, source_layout = create_card("Video source")
    source_layout.setSpacing(10)
    window.video_label = label("No video selected", "fileLabel")
    window.video_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    window.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    window.video_meta = label("MP4, AVI, MOV, MKV or WMV")
    window.select_button = create_button("Choose video")
    file_row = QHBoxLayout()
    file_info = QVBoxLayout()
    file_info.setSpacing(3)
    file_info.addWidget(window.video_label)
    file_info.addWidget(window.video_meta)
    file_row.addLayout(file_info, 1)
    file_row.addWidget(window.select_button)
    source_layout.addLayout(file_row)
    source_layout.addWidget(label("Tracking mode"))
    window.mode_combo = QComboBox()
    window.mode_combo.setAccessibleName("Tracking mode")
    window.mode_combo.addItem("Single person  /  Largest visible face", True)
    window.mode_combo.addItem("Multiple people  /  Merge tracks", False)
    window.mode_combo.setCurrentIndex(1)
    source_layout.addWidget(window.mode_combo)
    setup.addWidget(source, 11)

    run, run_layout = create_card("Analysis progress")
    meter = QHBoxLayout()
    window.status_label = label("Ready", "fileLabel")
    window.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    meter.addWidget(window.status_label, 1)
    percentage = label("0%", "stat")
    percentage.setWordWrap(False)
    meter.addWidget(percentage)
    run_layout.addStretch()
    run_layout.addLayout(meter)
    window.progress = QProgressBar()
    window.progress.setAccessibleName("Video analysis progress")
    window.progress.setTextVisible(False)
    window.progress.valueChanged.connect(lambda value: percentage.setText(f"{value}%"))
    window.progress.setValue(0)
    run_layout.addWidget(window.progress)
    run_layout.addStretch()
    window.analyze_button = create_button("Start analysis", "primaryButton")
    window.cancel_button = create_button("Cancel", "dangerButton")
    window.cancel_button.setAccessibleName("Cancel analysis")
    window.cancel_button.setEnabled(False)
    actions = QHBoxLayout()
    actions.addWidget(window.analyze_button)
    actions.addWidget(window.cancel_button)
    actions.addStretch()
    run_layout.addLayout(actions)
    setup.addWidget(run, 9)
    analysis_layout.addLayout(setup)

    lower = QSplitter(Qt.Orientation.Vertical)
    lower.setChildrenCollapsible(False)
    lower.setHandleWidth(12)
    quick, quick_layout = create_card("Report quick access")
    jump = create_button("View history")
    jump.clicked.connect(lambda: window.workspace_tabs.setCurrentIndex(1))
    row = QHBoxLayout()
    row.addWidget(quick_layout.takeAt(0).widget())
    row.addStretch()
    row.addWidget(jump)
    quick_layout.addLayout(row)
    window.quick_table = QTableView()
    window.quick_table.setAccessibleName("Reports in the current history view")
    configure_table(window.quick_table)
    window.quick_table.setMinimumHeight(78)
    window.quick_table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    window.quick_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
    window.quick_empty = label("No reports yet. Completed analyses appear here.")
    quick_layout.addWidget(window.quick_table, 1)
    quick_layout.addWidget(window.quick_empty, 1)
    lower.addWidget(quick)
    log, log_layout = create_card("Analysis log")
    window.output = QTextEdit()
    window.output.setReadOnly(True)
    window.output.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
    window.output.setAccessibleName("Analysis log")
    window.output.setObjectName("output")
    window.output.setMinimumHeight(60)
    window.output.setPlaceholderText("Processing messages will appear here.")
    log_layout.addWidget(window.output, 1)
    lower.addWidget(log)
    lower.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
    lower.setMinimumHeight(285)
    lower.setSizes([285, 165])
    analysis_layout.addWidget(lower, 1)

    window.select_button.clicked.connect(window.select_video)
    window.analyze_button.clicked.connect(window.run_analysis)
    window.cancel_button.clicked.connect(window.cancel_analysis)


def _build_history_page(window):
    """Attach the history model to both the full table and the quick view."""
    history_page, history_layout = create_workspace()
    window.history_page = history_page
    window.workspace_tabs.addTab(history_page, "Report History")
    search_row = QHBoxLayout()
    window.report_search = QLineEdit()
    window.report_search.setPlaceholderText("Search by filename, video or date")
    window.report_search.setAccessibleName("Search owned reports")
    window.report_search.setClearButtonEnabled(True)
    window.search_reports_button = create_button("Search", "primaryButton")
    window.clear_report_search_button = create_button("Reset")
    window.history_button = create_button("Extended Search")
    window.refresh_button = create_button("Refresh")
    search_row.addWidget(window.report_search, 1)
    for button in (
        window.search_reports_button,
        window.clear_report_search_button,
        window.refresh_button,
        window.history_button,
    ):
        search_row.addWidget(button)
    history_layout.addLayout(search_row)
    # Report list.

    reports_card, reports_layout = create_card("Your reports")
    window.report_count = label("0 reports")
    reports_layout.addWidget(window.report_count)
    window.report_model = QStandardItemModel(0, 4, window)
    window.report_model.setHorizontalHeaderLabels(
        ["Report file", "Video source", "Generated", "Storage"]
    )
    window.report_table = QTableView()
    configure_table(window.report_table)
    window.report_table.setAccessibleName("Report history")
    for table in (window.report_table, window.quick_table):
        table.setModel(window.report_model)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
    window.quick_table.hideColumn(0)
    window.quick_table.setToolTip("Double-click or press Enter to open a report.")
    window.report_table.horizontalHeader().setSortIndicator(2, Qt.SortOrder.DescendingOrder)
    window.report_table.setSortingEnabled(True)
    window.report_table.setAccessibleDescription(
        "Sort using a column heading. Press Enter to open the selected report."
    )
    window.report_table.setMinimumHeight(120)
    reports_layout.addWidget(window.report_table, 1)
    window.empty_history = label(
        "No reports yet. Run an analysis to create your first encrypted report."
    )
    reports_layout.addWidget(window.empty_history, 1)

    def open_quick(index):
        if window.worker is None and index.isValid():
            window.open_results_window(
                window.report_model.item(index.row()).data(Qt.ItemDataRole.UserRole)
            )

    window.quick_table.activated.connect(open_quick)

    # Retain the existing selection interface for
    # compatibility with the report-opening logic.
    # Both controls share the same underlying model.

    window.report_combo = QComboBox(window)

    window.report_combo.setModel(window.report_model)

    window.report_combo.setModelColumn(0)
    window.report_combo.hide()

    def select_report(current, previous):
        if current.isValid():
            window.report_combo.setCurrentIndex(current.row())

    window.report_table.selectionModel().currentChanged.connect(select_report)

    window.report_combo.currentIndexChanged.connect(lambda *_: sync_report_selection(window))

    window.preview_button = create_button("View Selected Results", "primaryButton")

    reports_layout.addWidget(window.preview_button, 0, Qt.AlignmentFlag.AlignRight)

    history_layout.addWidget(reports_card, 1)

    window.report_table.activated.connect(
        lambda *_: window.preview_selected_report() if window.preview_button.isEnabled() else None
    )

    window.refresh_button.clicked.connect(lambda: window.refresh_reports())
    window.search_reports_button.clicked.connect(lambda: window.refresh_reports())
    window.report_search.returnPressed.connect(lambda: window.refresh_reports())
    window.clear_report_search_button.clicked.connect(window.clear_report_search)
    window.history_button.clicked.connect(window.open_history_search)
    window.preview_button.clicked.connect(window.preview_selected_report)
