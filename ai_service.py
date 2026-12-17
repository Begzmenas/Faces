"""Session-owned local Ollama client for Face Attribute Studio.

This module never downloads a model or launches a shell. Only a fixed local
HTTP endpoint is used. A running external Ollama server is not terminated.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from PyQt6.QtCore import (
    QByteArray,
    QObject,
    QProcess,
    QProcessEnvironment,
    QTimer,
    QUrl,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest

from reporting import (
    AI_MODEL,
    AI_RETRY_SUFFIX,
    AIContextError,
    build_ollama_request,
    parse_ollama_selection,
)

API_ROOT = "http://127.0.0.1:11434"
# Qt can retry loopback connections for about four seconds on Windows.
# Allow an explicit refusal to arrive; a timeout alone must never start a second server.
HEALTH_TIMEOUT_MS = 6000
STARTUP_TIMEOUT_SECONDS = 30
GENERATION_TIMEOUT_MS = 180000
MAX_RESPONSE_BYTES = 131072


def find_ollama_executable():
    """Use standard Windows installer paths, not a project-local executable."""
    candidates = (
        ("LOCALAPPDATA", ("Programs", "Ollama", "ollama.exe")),
        ("ProgramFiles", ("Ollama", "ollama.exe")),
        ("ProgramFiles(x86)", ("Ollama", "ollama.exe")),
    )
    for key, parts in candidates:
        base = os.environ.get(key)
        if not base:
            continue
        path = Path(base).joinpath(*parts)
        if path.is_absolute() and path.is_file():
            return str(path)
    return None


def _request(path, timeout_ms):
    request = QNetworkRequest(QUrl(API_ROOT + path))
    request.setAttribute(
        QNetworkRequest.Attribute.RedirectPolicyAttribute,
        QNetworkRequest.RedirectPolicy.ManualRedirectPolicy.value,
    )
    request.setTransferTimeout(timeout_ms)
    return request


def _http_status(reply):
    return reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)


def _read_response(reply):
    if reply.bytesAvailable() > MAX_RESPONSE_BYTES:
        raise ValueError("Local AI response exceeded the size limit.")
    return bytes(reply.readAll())


class LocalAIService(QObject):
    """One instance per authenticated main window; all I/O uses Qt events."""

    status_changed = pyqtSignal(str)
    state_changed = pyqtSignal()
    progress = pyqtSignal(object, str)
    completed = pyqtSignal(object, object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.status = "Local AI: not checked"
        self.ready = False
        self.closed = False
        self.analysis_running = False
        self._owner = None
        self._facts = None
        self._request_payload = None
        self._attempt = 0
        self._probe_reply = None
        self._generation_reply = None
        self._startup_deadline = None
        self._owned_process = None

        self._network = QNetworkAccessManager(self)
        self._network.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._probe)
        self._job_timer = QTimer(self)
        self._job_timer.setSingleShot(True)
        self._job_timer.timeout.connect(self._generation_timeout)

    @property
    def busy(self):
        # A cancelled POST may still be finishing on the local server.
        return self._owner is not None or self._generation_reply is not None

    def active_for(self, owner):
        return self._owner is owner and owner is not None

    def _set_status(self, message):
        self.status = message
        self.status_changed.emit(message)
        self.state_changed.emit()

    def _progress(self, message):
        self._set_status(message)
        if self._owner is not None:
            self.progress.emit(self._owner, message)

    def set_analysis_running(self, running):
        self.analysis_running = bool(running)
        self.state_changed.emit()

    def prepare(self):
        """Check readiness without loading a language model into memory."""
        if (
            self.closed
            or self._probe_reply is not None
            or self._generation_reply is not None
            or self._retry_timer.isActive()
        ):
            return
        self._probe()

    def _probe(self):
        if self.closed or self._probe_reply is not None or self._generation_reply is not None:
            return
        self.ready = False
        self._progress("Local AI: checking availability...")
        reply = self._network.get(_request("/api/tags", HEALTH_TIMEOUT_MS))
        self._probe_reply = reply
        reply.setReadBufferSize(MAX_RESPONSE_BYTES + 1)
        reply.readyRead.connect(lambda r=reply: self._check_size(r))
        reply.finished.connect(lambda r=reply: self._probe_finished(r))

    def _check_size(self, reply):
        if reply.bytesAvailable() <= MAX_RESPONSE_BYTES:
            return
        if reply is self._probe_reply:
            self._probe_reply = None
            reply.abort()
            reply.deleteLater()
            self._unavailable("Local AI availability response is too large.")
        elif reply is self._generation_reply:
            self._generation_reply = None
            reply.abort()
            reply.deleteLater()
            self._finish_job(None, "AI response exceeded the size limit.")

    def _probe_finished(self, reply):
        if reply is not self._probe_reply:
            return
        self._probe_reply = None
        try:
            if self.closed:
                return
            error = reply.error()
            status = _http_status(reply)
            # A cold, app-started server may accept a socket before /api/tags responds.
            # Only a refusal can start a process; timeouts may only continue an existing wait.
            startup_timeout = (
                error == QNetworkReply.NetworkError.TimeoutError
                and status is None
                and self._startup_deadline is not None
                and self._owned_process is not None
            )
            if startup_timeout or error == QNetworkReply.NetworkError.ConnectionRefusedError:
                self._handle_connection_refused()
                return
            if error != QNetworkReply.NetworkError.NoError or status != 200:
                if status is not None:
                    message = f"Local AI availability check failed (HTTP {status})."
                else:
                    message = "Local AI availability check failed or timed out."
                self._unavailable(message)
                return
            try:
                payload = json.loads(_read_response(reply))
                models = payload.get("models") if isinstance(payload, dict) else None
                if not isinstance(models, list):
                    raise ValueError("Invalid model listing.")
            except (ValueError, TypeError, RecursionError):
                self._unavailable("Local AI returned an invalid model listing.")
                return
            self._startup_deadline = None
            self._retry_timer.stop()
            available = any(
                isinstance(model, dict)
                and (model.get("name") == AI_MODEL or model.get("model") == AI_MODEL)
                for model in models
            )
            if not available:
                self._unavailable(
                    "Local AI model is not installed. "
                    "The required Qwen3 model must be installed before AI reporting can run."
                )
                return
            self.ready = True
            if self._owner is not None:
                self._start_generation()
            else:
                self._set_status("Local AI: ready (loads on demand)")
        finally:
            reply.deleteLater()

    def _handle_connection_refused(self):
        if self._startup_deadline is not None:
            if time.monotonic() < self._startup_deadline:
                self._retry_timer.start(400)
                return
            self._unavailable("Local AI server did not start or is unreachable.")
            return
        # Never spawn a second server while our existing child is running.
        process = self._owned_process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            self._startup_deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
            self._retry_timer.start(400)
            return
        executable = find_ollama_executable()
        if executable is None:
            self._unavailable(
                "Ollama is not running and its standard Windows installation "
                "was not found. Install Ollama for Windows to enable AI reporting."
            )
            return
        if process is not None:
            process.deleteLater()
        process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("OLLAMA_HOST", "127.0.0.1:11434")
        environment.insert("OLLAMA_NO_CLOUD", "1")
        environment.insert("OLLAMA_KEEP_ALIVE", "0")
        environment.insert("OLLAMA_NUM_PARALLEL", "1")
        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(str(Path(executable).parent))
        process.setStandardOutputFile(QProcess.nullDevice())
        process.setStandardErrorFile(QProcess.nullDevice())
        self._owned_process = process
        self._startup_deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
        self._progress("Local AI: starting the Ollama service...")
        process.start(executable, ["serve"])
        self._retry_timer.start(400)

    def _unavailable(self, message):
        self.ready = False
        self._startup_deadline = None
        self._retry_timer.stop()
        if self._owner is not None:
            self._finish_job(None, message)
        else:
            self._set_status(message)

    def request_summary(self, owner, facts):
        """Accept only one request per session; recheck the service each time."""
        if self.closed or owner is None:
            return False
        if self.analysis_running:
            self.completed.emit(
                owner, None, "Finish video analysis before generating an AI summary."
            )
            return False
        if self.busy:
            self.completed.emit(owner, None, "Another AI request is still in progress.")
            return False
        try:
            facts = list(facts)
            # Validate the context budget before any request containing data.
            payload = build_ollama_request(facts)
        except AIContextError:
            self.completed.emit(
                owner,
                None,
                "Report evidence exceeds the local AI context budget. "
                "No measurements were dropped. Built-in interpretation retained.",
            )
            return False
        except (ValueError, TypeError, RecursionError):
            self.completed.emit(
                owner, None, "Invalid report evidence. Built-in interpretation retained."
            )
            return False
        self._owner = owner
        self._facts = facts
        self._request_payload = payload
        self._attempt = 0
        self._job_timer.start(GENERATION_TIMEOUT_MS)
        self._progress("Local AI: preparing generation...")
        self.prepare()
        return True

    def _start_generation(self, retry_reason=None):
        if self.closed or self._owner is None:
            return
        if self.analysis_running:
            self._finish_job(None, "Video analysis is running. Built-in interpretation retained.")
            return
        try:
            # Only top-level fields change on retry. Keep the validated prompt intact.
            payload = self._request_payload.copy()
            # The installed Qwen variant advertises thinking capability. Avoid
            # spending the output budget on reasoning instead of report prose.
            payload["think"] = False
            payload["stream"] = False
            payload["keep_alive"] = 0
            if self._attempt:
                payload["prompt"] += AI_RETRY_SUFFIX
            body = QByteArray(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        except (ValueError, TypeError, RecursionError):
            self._finish_job(None, "AI request exceeds the supported context budget or is invalid.")
            return
        request = _request("/api/generate", GENERATION_TIMEOUT_MS)
        request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        reply = self._network.post(request, body)
        self._generation_reply = reply
        reply.setReadBufferSize(MAX_RESPONSE_BYTES + 1)
        reply.readyRead.connect(lambda r=reply: self._check_size(r))
        reply.finished.connect(lambda r=reply: self._generation_finished(r))
        if self._attempt:
            self._progress(f"Local AI: {retry_reason} Retrying once with shorter commentary...")
        else:
            self._progress("Local AI: generating report commentary...")

    def _generation_finished(self, reply):
        if reply is not self._generation_reply:
            return
        self._generation_reply = None
        try:
            if self.closed:
                return
            if self._owner is None:
                # Cancelled viewer: never parse, retain, or display its result.
                self._finish_job(None, "AI generation cancelled.")
                return
            error = reply.error()
            status = _http_status(reply)
            if error != QNetworkReply.NetworkError.NoError or status != 200:
                if status == 404:
                    self.ready = False
                    message = "The required local AI model or API endpoint was not found."
                elif status is not None:
                    message = f"Local AI generation failed (HTTP {status})."
                elif error == QNetworkReply.NetworkError.TimeoutError:
                    message = "Local AI generation timed out."
                else:
                    self.ready = False
                    message = "Connection to the local AI service was lost."
                self._finish_job(None, message)
                return
            try:
                selection = parse_ollama_selection(_read_response(reply), self._facts)
            except (ValueError, TypeError, RecursionError) as error:
                # JSONDecodeError messages describe syntax/position, not the
                # JSON document. Other parser errors are fixed application text.
                if isinstance(error, json.JSONDecodeError):
                    reason = "invalid structured JSON"
                elif isinstance(error, RecursionError):
                    reason = "excessively nested response"
                elif isinstance(error, UnicodeError):
                    reason = "invalid text encoding"
                elif isinstance(error, TypeError):
                    reason = "invalid response structure"
                else:
                    reason = str(error)
                if self._attempt == 0:
                    self._attempt = 1
                    self._start_generation(reason)
                    return
                self._finish_job(None, f"AI response rejected after retry: {reason}")
                return
            self._finish_job(
                selection,
                "AI summary generated. Evidence references and numerical "
                "values checked; review commentary against the original report.",
            )
        finally:
            reply.deleteLater()

    def _finish_job(self, selection, message):
        owner = self._owner
        self._owner = None
        self._facts = None
        self._request_payload = None
        self._attempt = 0
        self._job_timer.stop()
        if selection is None and not message.endswith("retained."):
            message += " Built-in interpretation retained."
        self._set_status("Local AI: ready (loads on demand)" if self.ready else message)
        if owner is not None:
            self.completed.emit(owner, selection, message)

    def cancel(self, owner):
        if not self.active_for(owner):
            return
        self._owner = None
        self._facts = None
        self._request_payload = None
        self._attempt = 0
        if self._generation_reply is not None:
            # Keep draining this single request (without using its output) so
            # video analysis and other viewers cannot immediately compete with it.
            self._set_status("Local AI: cancelled; waiting for current request to finish...")
            self.completed.emit(
                owner,
                None,
                "AI generation cancelled. Local model may still be finishing. "
                "Built-in interpretation retained.",
            )
        else:
            self._job_timer.stop()
            self.state_changed.emit()
            self.completed.emit(
                owner, None, "AI generation cancelled. Built-in interpretation retained."
            )

    def _generation_timeout(self):
        reply = self._generation_reply
        self._generation_reply = None
        if reply is not None:
            reply.abort()
            reply.deleteLater()
        self._finish_job(None, "Local AI generation timed out.")

    @pyqtSlot()
    def shutdown(self):
        """Invalidate the session and stop only the server we started."""
        if self.closed:
            return
        self.closed = True
        self.ready = False
        self._owner = None
        self._facts = None
        self._request_payload = None
        self._job_timer.stop()
        self._retry_timer.stop()
        self._startup_deadline = None
        for attribute in ("_probe_reply", "_generation_reply"):
            reply = getattr(self, attribute)
            setattr(self, attribute, None)
            if reply is not None:
                reply.abort()
                reply.deleteLater()
        self._set_status("Local AI: session closed")
        process = self._owned_process
        self._owned_process = None
        if process is not None:
            if process.state() != QProcess.ProcessState.NotRunning:
                process.terminate()
                if not process.waitForFinished(600):
                    process.kill()
                    process.waitForFinished(1000)
            process.deleteLater()
