"""Local AI lifecycle tests using synthetic data and a loopback mock HTTP API.

No real Ollama model is loaded, no installer is run, and no existing report or
account is opened. Run with the project's Windows virtual environment.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from PyQt6.QtCore import QProcess
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

import ai_service
import reporting

APP = QApplication.instance() or QApplication([])
FACTS = ["The analysis contains 1 reported face track(s)."]


def valid_response(text="The available measurements should be interpreted cautiously."):
    sections = {key: {"text": text, "ids": [0]} for key in reporting.AI_SECTIONS}
    return {
        "model": reporting.AI_MODEL,
        "done": True,
        "done_reason": "stop",
        "response": json.dumps(sections),
    }


class MockAPI(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.models = [{"name": reporting.AI_MODEL}]
        self.tags_status = 200
        self.tags_count = 0
        self.requests = []
        self.responses = []
        self.release = threading.Event()
        self.release.set()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, status, value):
        body = json.dumps(value).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        if self.path != "/api/tags":
            self.send_json(404, {})
            return
        self.server.tags_count += 1
        self.send_json(self.server.tags_status, {"models": self.server.models})

    def do_POST(self):
        if self.path != "/api/generate":
            self.send_json(404, {})
            return
        length = int(self.headers.get("Content-Length", "0"))
        self.server.requests.append(json.loads(self.rfile.read(length)))
        self.server.release.wait(5)
        response = self.server.responses.pop(0) if self.server.responses else valid_response()
        self.send_json(200, response)


class LocalAIServiceTests(unittest.TestCase):
    def setUp(self):
        self.server = MockAPI()
        self.server_thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.server_thread.start()
        port = self.server.server_address[1]
        self.endpoint_patch = patch.object(ai_service, "API_ROOT", f"http://127.0.0.1:{port}")
        self.endpoint_patch.start()
        # The tests must never start a real local Ollama process.
        self.find_patch = patch.object(ai_service, "find_ollama_executable", return_value=None)
        self.find = self.find_patch.start()
        self.service = ai_service.LocalAIService()
        self.owner = object()
        self.results = []
        self.service.completed.connect(
            lambda owner, result, message: self.results.append((owner, result, message))
        )

    def tearDown(self):
        self.service.shutdown()
        self.server.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join(2)
        self.service.deleteLater()
        QTest.qWait(20)
        self.find_patch.stop()
        self.endpoint_patch.stop()

    def wait_for(self, condition, seconds=4):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if condition():
                return
            QTest.qWait(10)
        self.assertTrue(condition(), f"Timed out; service status: {self.service.status}")

    def test_ai_prepare_reuses_existing_server_without_loading_model(self):
        self.service.prepare()
        self.wait_for(lambda: self.service.ready)
        self.assertEqual(self.server.tags_count, 1)
        self.assertEqual(self.server.requests, [])
        self.assertIsNone(self.service._owned_process)
        self.find.assert_not_called()
        self.assertFalse(self.service.busy)

    def test_ai_generation_is_single_flight_and_unloads_model(self):
        self.server.release.clear()
        self.assertTrue(self.service.request_summary(self.owner, FACTS))
        self.wait_for(lambda: len(self.server.requests) == 1)
        other = object()
        self.assertFalse(self.service.request_summary(other, FACTS))
        self.assertIs(self.results[0][0], other)
        self.assertIsNone(self.results[0][1])
        self.server.release.set()
        self.wait_for(lambda: not self.service.busy)
        owner, selection, message = self.results[-1]
        self.assertIs(owner, self.owner)
        self.assertIsNotNone(selection)
        payload = self.server.requests[0]
        self.assertEqual(payload["model"], reporting.AI_MODEL)
        self.assertEqual(payload["keep_alive"], 0)
        self.assertFalse(payload["think"])
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["num_ctx"], 4096)
        self.assertIn("summary generated", message)
        self.assertEqual(len(self.server.requests), 1)

    def test_clipped_paragraph_at_schema_limit_triggers_retry(self):
        # Ollama may close the JSON string at the limit and still report done_reason=stop.
        clipped = "Evidence is limited. ".ljust(1200, "a")
        complete = clipped[:-1] + "."
        self.server.responses = [valid_response(clipped), valid_response(complete)]
        self.service.request_summary(self.owner, FACTS)
        self.wait_for(lambda: not self.service.busy)
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(len(self.results), 1)
        self.assertEqual(self.results[0][1]["sections"]["findings"]["text"], complete)

    def test_ai_retries_invalid_response_once(self):
        self.server.responses = [
            valid_response("There are 99999 confirmed individuals in this report."),
            valid_response(),
        ]
        self.service.request_summary(self.owner, FACTS)
        self.wait_for(lambda: not self.service.busy)
        self.assertEqual(len(self.server.requests), 2)
        self.assertIn("RETRY:", self.server.requests[1]["prompt"])
        self.assertIsNotNone(self.results[-1][1])
        self.assertEqual(len(self.results), 1)

    def test_retry_reuses_validated_request_and_drops_session_payload(self):
        self.server.responses = [valid_response("Unsupported number 98765."), valid_response()]
        with patch.object(
            ai_service, "build_ollama_request", wraps=reporting.build_ollama_request
        ) as build:
            self.assertTrue(self.service.request_summary(self.owner, FACTS))
            self.wait_for(lambda: not self.service.busy)
        build.assert_called_once()
        first, retry = self.server.requests
        self.assertNotIn("RETRY:", first["prompt"])
        self.assertTrue(retry["prompt"].startswith(first["prompt"]))
        self.assertEqual(retry["format"], first["format"])
        self.assertIsNotNone(self.results[-1][1])
        self.assertIsNone(self.service._request_payload)

    def test_ai_rejected_response_retains_fallback(self):
        self.server.responses = [
            valid_response("There are 99999 confirmed individuals in this report."),
            valid_response("There are 99999 confirmed individuals in this report."),
        ]
        self.service.request_summary(self.owner, FACTS)
        self.wait_for(lambda: not self.service.busy)
        self.assertEqual(len(self.server.requests), 2)
        self.assertIsNone(self.results[-1][1])
        self.assertIn("unsupported numerical values", self.results[-1][2])
        self.assertIn("Built-in interpretation retained", self.results[-1][2])

    def test_interrupted_tracks_supply_gap_evidence_without_assuming_absence(self):
        people = [{"id": n, "temporal_analysis": {"appearance_count": n}} for n in (1, 2, 3)]
        facts = reporting.build_interpretation_facts({"people": people})
        timings = [fact for fact in facts if "appearance period" in fact]
        self.assertEqual(len(timings), 3)
        self.assertNotIn("interrupted", timings[0])
        for fact in timings[1:]:
            self.assertIn("detection was interrupted", fact)

    def test_large_report_keeps_every_reference_and_reserves_retry_space(self):
        facts = [f"Face {i}: observed at the beginning of the recording." for i in range(1, 361)]
        medium = reporting.build_ollama_request(facts[:150])
        self.assertEqual(medium["options"]["num_ctx"], 8192)
        valid = valid_response()
        sections = json.loads(valid["response"])
        sections["temporal"]["ids"] = [len(facts) - 1]
        valid["response"] = json.dumps(sections)
        self.server.responses = [dict(valid, done_reason="length"), valid]
        self.assertTrue(self.service.request_summary(self.owner, facts))
        self.wait_for(lambda: not self.service.busy)
        first, retry = self.server.requests
        self.assertEqual(first["options"]["num_ctx"], 16384)
        self.assertEqual(first["options"], retry["options"])
        self.assertLessEqual(len(retry["prompt"].encode()), reporting.AI_MAX_PROMPT_BYTES)
        supplied = json.loads(first["prompt"].split("REPORT EVIDENCE:\n", 1)[1])
        self.assertEqual(supplied, [[i, text] for i, text in enumerate(facts)])
        selection = self.results[-1][1]
        self.assertEqual(selection["fingerprint"], reporting.interpretation_fingerprint(facts))
        self.assertEqual(selection["sections"]["temporal"]["ids"], [len(facts) - 1])

    def test_oversized_utf8_report_and_malformed_evidence_never_reach_server(self):
        for facts, reason in ((["Ž" * 1500] * 10, "context budget"), ([""], "Invalid report")):
            with self.subTest(reason=reason):
                self.assertFalse(self.service.request_summary(self.owner, facts))
                self.assertIn(reason, self.results[-1][2])
                self.assertIsNone(self.results[-1][1])
                self.assertIsNone(self.service._request_payload)
                self.assertFalse(self.service.busy)
        self.assertEqual(self.server.tags_count, 0)
        self.assertFalse(self.server.requests)

    def test_ai_missing_model_never_generates_or_downloads(self):
        self.server.models = []
        self.service.request_summary(self.owner, FACTS)
        self.wait_for(lambda: not self.service.busy)
        self.assertIsNone(self.results[-1][1])
        self.assertIn("model is not installed", self.results[-1][2])
        self.assertEqual(self.server.requests, [])
        self.find.assert_not_called()

    def test_ai_blocked_during_video_analysis(self):
        self.service.set_analysis_running(True)
        self.assertFalse(self.service.request_summary(self.owner, FACTS))
        self.assertIsNone(self.results[-1][1])
        self.assertIn("Finish video analysis", self.results[-1][2])
        self.assertFalse(self.service.busy)
        self.assertEqual(self.server.requests, [])
        self.assertEqual(self.server.tags_count, 0)

    def test_ai_cancel_discards_result_and_drains_inflight_request(self):
        self.server.release.clear()
        self.service.request_summary(self.owner, FACTS)
        self.wait_for(lambda: len(self.server.requests) == 1)
        self.service.cancel(self.owner)
        self.assertTrue(self.service.busy)
        self.assertFalse(self.service.active_for(self.owner))
        self.assertIsNone(self.results[-1][1])
        self.assertIn("cancelled", self.results[-1][2])
        self.server.release.set()
        self.wait_for(lambda: not self.service.busy)
        self.assertEqual(len(self.results), 1)
        self.assertEqual(len(self.server.requests), 1)

    def test_ai_shutdown_discards_pending_request(self):
        self.server.release.clear()
        self.service.request_summary(self.owner, FACTS)
        self.wait_for(lambda: len(self.server.requests) == 1)
        self.service.shutdown()
        self.assertTrue(self.service.closed)
        self.assertFalse(self.service.busy)
        self.assertIsNone(self.service._facts)
        self.server.release.set()
        QTest.qWait(100)
        self.assertEqual(self.results, [])
        self.assertFalse(self.service.request_summary(self.owner, FACTS))
        self.find.assert_not_called()

    def test_timeout_returns_fallback_once_and_rejects_late_reply(self):
        self.server.release.clear()
        self.assertTrue(self.service.request_summary(self.owner, FACTS))
        self.wait_for(lambda: len(self.server.requests) == 1)
        self.service._job_timer.start(20)
        self.wait_for(lambda: len(self.results) == 1)
        self.assertIn("timed out", self.results[0][2])
        self.assertIsNone(self.results[0][1])
        self.assertIsNone(self.service._request_payload)
        self.server.release.set()
        QTest.qWait(100)
        self.assertEqual(len(self.results), 1)

    def test_local_network_policy_and_no_redirect_follow(self):
        from PyQt6.QtNetwork import QNetworkProxy, QNetworkRequest

        request = ai_service._request("/api/tags", 1000)
        self.assertEqual(request.url().host(), "127.0.0.1")
        self.assertEqual(
            request.attribute(QNetworkRequest.Attribute.RedirectPolicyAttribute),
            QNetworkRequest.RedirectPolicy.ManualRedirectPolicy.value,
        )
        self.assertEqual(self.service._network.proxy().type(), QNetworkProxy.ProxyType.NoProxy)

        def redirect(handler):
            handler.server.tags_count += 1
            handler.send_response(302)
            handler.send_header("Location", "/do-not-follow")
            handler.end_headers()

        with patch.object(Handler, "do_GET", redirect):
            self.service.request_summary(self.owner, FACTS)
            self.wait_for(lambda: not self.service.busy)
        self.assertEqual(self.server.tags_count, 1)
        self.assertFalse(self.server.requests)
        self.assertIsNone(self.results[-1][1])

    def test_main_window_logout_during_generation_drops_stale_result(self):
        import gui

        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(gui, "REPORT_DIRECTORY", Path(directory)))
        main = gui.FaceGUI()
        main.ai_service = self.service
        self.server.release.clear()
        try:
            self.service.request_summary(self.owner, FACTS)
            self.wait_for(lambda: len(self.server.requests) == 1)
            self.assertTrue(main.close())
            self.assertTrue(self.service.closed)
            self.server.release.set()
            QTest.qWait(100)
            self.assertEqual(self.results, [])
            self.assertIsNone(self.service._request_payload)
        finally:
            main.deleteLater()

    def test_slow_availability_probe_does_not_start_a_second_server(self):
        original = Handler.do_GET

        def delayed(handler):
            time.sleep(2.8)
            original(handler)

        with patch.object(Handler, "do_GET", delayed):
            self.service.prepare()
            self.wait_for(lambda: self.service.ready, seconds=7)
        self.find.assert_not_called()
        self.assertEqual(self.server.tags_count, 1)
        self.assertEqual(self.server.requests, [])

    def test_probe_timeout_retries_only_within_owned_startup(self):
        def timeout():
            reply = Mock()
            reply.error.return_value = ai_service.QNetworkReply.NetworkError.TimeoutError
            reply.attribute.return_value = None
            self.service._probe_reply = reply
            self.service._probe_finished(reply)
            reply.deleteLater.assert_called_once()

        timeout()
        self.assertFalse(self.service._retry_timer.isActive())
        self.find.assert_not_called()

        process = Mock()
        process.state.return_value = QProcess.ProcessState.Running
        self.service._owned_process = process
        self.service._startup_deadline = time.monotonic() + 10
        timeout()
        self.assertTrue(self.service._retry_timer.isActive())
        self.wait_for(lambda: self.service.ready)
        self.assertIsNone(self.service._startup_deadline)
        self.assertEqual(self.server.tags_count, 1)

        self.service._startup_deadline = time.monotonic() - 1
        timeout()
        self.assertFalse(self.service.ready)
        self.assertFalse(self.service._retry_timer.isActive())
        self.assertIsNone(self.service._startup_deadline)
        self.find.assert_not_called()
        process.start.assert_not_called()

    def test_ai_http_failure_is_distinct_from_invalid_output(self):
        self.server.tags_status = 503
        self.service.request_summary(self.owner, FACTS)
        self.wait_for(lambda: not self.service.busy)
        self.assertIn("HTTP 503", self.results[-1][2])
        self.assertEqual(self.server.requests, [])
        self.find.assert_not_called()

    def test_ai_refused_connection_starts_only_standard_installed_server(self):
        executable = r"C:\Users\Test\AppData\Local\Programs\Ollama\ollama.exe"
        with patch.object(ai_service, "find_ollama_executable", return_value=executable):
            with patch.object(ai_service, "QProcess") as process_class:
                process = process_class.return_value
                self.service._handle_connection_refused()
                process.start.assert_called_once_with(executable, ["serve"])
                environment = process.setProcessEnvironment.call_args.args[0]
                self.assertEqual(environment.value("OLLAMA_HOST"), "127.0.0.1:11434")
                self.assertEqual(environment.value("OLLAMA_NO_CLOUD"), "1")
                self.assertEqual(environment.value("OLLAMA_KEEP_ALIVE"), "0")
                self.assertEqual(environment.value("OLLAMA_NUM_PARALLEL"), "1")
        self.assertIs(self.service._owned_process, process)
        self.assertTrue(self.service._retry_timer.isActive())
        process.state.return_value = QProcess.ProcessState.NotRunning
        self.service.shutdown()

    def test_ai_uninstalled_runtime_is_nonfatal(self):
        self.service._handle_connection_refused()
        self.assertIn("standard Windows installation was not found", self.service.status)
        self.assertIsNone(self.service._owned_process)
        self.assertFalse(self.service.ready)
        self.assertFalse(self.service.busy)

    def test_ai_shutdown_stops_only_owned_process(self):
        process = Mock()
        process.state.return_value = QProcess.ProcessState.Running
        process.waitForFinished.return_value = True
        self.service._owned_process = process
        self.service.shutdown()
        process.terminate.assert_called_once()
        process.kill.assert_not_called()
        process.deleteLater.assert_called_once()
        self.service.shutdown()
        process.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
