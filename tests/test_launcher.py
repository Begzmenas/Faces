"""Disposable bootstrap regressions: no real installation, account, model or service."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import Launcher as boot
import setup_models as models


class Installation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "Žalias bandymas"
        state = root / ".studio"
        state.mkdir(parents=True)
        for name in boot.REQUIRED:
            (root / name).write_text("{}")
        self.root = root
        self.state = state
        self.enterContext(
            patch.multiple(
                boot,
                ROOT=root,
                STATE=state,
                ENV=state / "env",
                PY=state / "env/Scripts/python.exe",
                MANIFEST=state / "installed.json",
            )
        )
        self.ask = Mock(return_value=True)
        self.status = Mock()

    def test_setup_lock_released_after_exception(self):
        with self.assertRaises(ValueError):
            with boot.acquire():
                with self.assertRaises(boot.SetupError):
                    boot.acquire()
                raise ValueError()
        with boot.acquire():
            pass

    def test_model_setup_can_resolve_tensorflow_runtime_in_fresh_process(self):
        # GUI tests previously imported Qt in the test runner, hiding missing DLLs.
        script = """
import ctypes, sys, setup_models
def probe():
    if 'PyQt6' not in sys.modules:
        raise RuntimeError('Qt runtime not initialized in model setup')
    for dll in ('msvcp140.dll', 'msvcp140_1.dll'):
        ctypes.WinDLL(dll)
setup_models.setup_landmarks = probe
setup_models.main()
"""
        result = subprocess.run(
            [sys.executable, "-B", "-E", "-s", "-c", script, "--only", "landmarks"],
            cwd=Path(models.__file__).parent,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Model setup completed.", result.stdout)

    def test_missing_source_precedes_environment_changes(self):
        (self.root / "security.py").unlink()
        with self.assertRaisesRegex(boot.SetupError, "security.py"):
            boot.core(self.ask, self.status)
        self.ask.assert_not_called()
        self.assertFalse(boot.ENV.exists())

    def test_python_missing_consent_refused(self):
        with (
            patch.object(boot, "candidates", return_value=[]),
            patch.object(boot, "installer") as installer,
        ):
            with self.assertRaises(boot.Declined):
                boot.find_python(lambda _: False, self.status)
            installer.assert_not_called()

    def test_windows_downloader_streams_only_over_https(self):
        target = self.root / "download.exe"
        child = MagicMock()
        child.__enter__.return_value = child
        child.stdout = io.BytesIO(b"x" * (1024 * 1024 + 1))
        child.wait.return_value = 0
        with patch.object(boot.subprocess, "Popen", return_value=child) as start:
            boot.download_installer(boot.PY_URL, target, boot.PY_PUBLISHER, self.status)
        args = start.call_args.args[0]
        self.assertEqual(args[0], Path(os.environ["SystemRoot"]) / "System32/curl.exe")
        self.assertEqual(args[1], "--disable")
        for flag in ("--proto", "--proto-redir"):
            self.assertEqual(args[args.index(flag) + 1], "=https")
        self.assertIn("--fail", args)
        self.assertNotIn("--insecure", args)
        self.assertIn(boot.PY_URL, args)
        self.assertEqual(target.read_bytes(), child.stdout.getvalue())

    def test_failed_installer_download_discards_partial_file_and_never_executes(self):
        for code, reason in [(60, "certificate"), (6, "DNS"), (28, "timed out"), (22, "HTTP")]:
            with (
                self.subTest(code=code),
                patch.object(boot.subprocess, "Popen") as start,
                patch.object(boot.subprocess, "run") as run,
            ):
                child = start.return_value.__enter__.return_value
                child.stdout = io.BytesIO(b"partial")
                child.wait.return_value = code
                with self.assertRaisesRegex(boot.SetupError, reason):
                    boot.installer(boot.PY_URL, boot.PY_PUBLISHER, [], self.status, boot.PY_SHA)
                run.assert_not_called()
                self.assertFalse(start.call_args.kwargs["cwd"].exists())

    def test_installer_rejects_bad_hash_or_wrong_signer_before_execution(self):
        def fake_download(url, path, publisher, status):
            path.write_bytes(b"fixture")

        with (
            patch.object(boot, "download_installer", fake_download),
            patch.object(boot.subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(boot.SetupError, "SHA-256"):
                boot.installer(boot.PY_URL, boot.PY_PUBLISHER, [], self.status, boot.PY_SHA)
            run.assert_not_called()
            run.return_value = Mock(returncode=0, stdout=b"Unexpected publisher")
            with self.assertRaisesRegex(boot.SetupError, "publisher"):
                boot.installer(
                    boot.PY_URL,
                    boot.PY_PUBLISHER,
                    [],
                    self.status,
                    hashlib.sha256(b"fixture").hexdigest(),
                )
            run.assert_called_once()

    def test_download_probe_verifies_publisher_without_installing(self):
        def fake_download(url, path, publisher, status):
            path.write_bytes(b"fixture")

        with (
            patch.object(boot, "download_installer", fake_download),
            patch.object(boot.subprocess, "run") as run,
        ):
            run.return_value = Mock(returncode=0, stdout=boot.PY_PUBLISHER.encode())
            boot.installer(
                boot.PY_URL,
                boot.PY_PUBLISHER,
                [],
                self.status,
                hashlib.sha256(b"fixture").hexdigest(),
                verify_only=True,
            )
            run.assert_called_once()
            self.assertIn("Get-AuthenticodeSignature", run.call_args.args[0][-1])
            self.assertFalse(Path(run.call_args.kwargs["env"]["FAS_INSTALLER"]).exists())

    def test_unrelated_environment_not_rebuilt(self):
        boot.ENV.mkdir()
        (boot.ENV / "keep").write_text("unchanged")
        with self.assertRaises(boot.SetupError):
            boot.prepare_env(self.ask, self.status)
        self.assertEqual((boot.ENV / "keep").read_text(), "unchanged")

    def test_interruption_resume_move_and_repair(self):
        db = self.root / "face_studio.db"
        db.write_bytes(b"sentinel")
        make = self.enterContext(patch.object(boot, "prepare_env"))
        process = self.enterContext(patch.object(boot, "progress_process"))
        self.enterContext(patch.object(boot, "run", return_value=Mock(returncode=0)))
        self.enterContext(patch.object(boot, "compatible", return_value=True))
        packages = self.enterContext(patch.object(boot, "packages_ok", return_value=True))
        self.enterContext(patch.object(boot, "assets", return_value={"model": 1}))
        self.enterContext(
            patch.object(boot.shutil, "disk_usage", return_value=Mock(free=12 * 1024**3))
        )
        process.side_effect = [None, boot.SetupError("offline")]
        with self.assertRaises(boot.SetupError):
            boot.core(self.ask, self.status)
        self.assertFalse(boot.MANIFEST.exists())
        process.side_effect = None
        self.assertTrue(boot.core(self.ask, self.status))
        self.assertFalse(boot.core(self.ask, self.status))
        self.assertEqual(make.call_count, 1)
        self.assertEqual(process.call_count, 3)
        old = boot.read_state(boot.MANIFEST)
        old["root"] = "former location"
        boot.MANIFEST.write_text(json.dumps(old))
        self.assertTrue(boot.core(self.ask, self.status))
        packages.side_effect = [False, True]
        self.assertTrue(boot.core(self.ask, self.status))
        packages.side_effect = None
        (self.root / "windows.lock").write_text("changed")
        self.assertTrue(boot.core(self.ask, self.status))
        self.assertEqual(make.call_count, 4)
        self.assertEqual(db.read_bytes(), b"sentinel")

    def test_tampered_asset_is_not_published_or_loaded(self):
        dest = self.root / "test.onnx"
        dest.write_bytes(b"old")
        response = Mock(status_code=200, headers={"Content-Length": "3"})
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.iter_content.return_value = [b"bad"]
        self.enterContext(
            patch.dict(models.ASSETS, {dest.name: [3, hashlib.sha256(b"new").hexdigest()]})
        )
        self.enterContext(patch.object(models.requests, "get", return_value=response))
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            models.download_with_resume("https://example.test/a", dest, minimum_size=1, attempts=1)
        self.assertEqual(dest.read_bytes(), b"old")
        self.assertFalse(dest.with_suffix(".onnx.part").exists())
        response.iter_content.return_value = [b"new"]
        models.download_asset("https://example.test/a", dest, minimum_size=1)
        self.assertEqual(dest.read_bytes(), b"new")

    def test_inherited_environment_not_used(self):
        with patch.dict(
            os.environ,
            {
                "PIP_TARGET": "other",
                "PYTHONPATH": "other",
                "VIRTUAL_ENV": "other",
                "OLLAMA_HOST": "nonlocal",
                "DEEPFACE_HOME": "other",
            },
        ):
            env = boot.environment()
        self.assertFalse({"PIP_TARGET", "PYTHONPATH", "VIRTUAL_ENV"} & env.keys())
        self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11434")
        self.assertEqual(env["DEEPFACE_HOME"], str(self.state))

    def test_existing_service_missing_model_rechecked(self):
        api = self.enterContext(
            patch.object(
                boot,
                "local_api",
                side_effect=[{"models": []}, None, {"models": [{"name": boot.MODEL}]}],
            )
        )
        with patch.object(boot.subprocess, "Popen") as process:
            boot.prepare_ai(self.ask, self.status)
            process.assert_not_called()
        self.assertEqual(
            [x.args[0] for x in api.call_args_list], ["/api/tags", "/api/pull", "/api/tags"]
        )

    def test_missing_ollama_does_not_install_without_consent(self):
        with (
            patch.object(boot, "local_api", side_effect=ConnectionRefusedError),
            patch.object(boot, "ollama_path", return_value=None),
            patch.object(boot, "installer") as installer,
        ):
            with self.assertRaises(boot.Declined):
                boot.prepare_ai(lambda _: False, self.status)
            installer.assert_not_called()
