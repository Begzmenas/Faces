"""Small, self-contained Windows bootstrap. Never import the application here."""

import ctypes
import hashlib
import http.client
import json
import msvcrt
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import winreg
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
STATE = ROOT / ".studio"
ENV = STATE / "env"
PY = ENV / "Scripts/python.exe"
GUI = ROOT / "gui.py"
MANIFEST = STATE / "installed.json"
LOCK = ROOT / "windows.lock"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"
TITLE = "Face Attribute Studio"
REQUIRED = (
    "gui.py",
    "ai_service.py",
    "analysis.py",
    "database.py",
    "reporting.py",
    "results_viewer.py",
    "security.py",
    "ui_theme.py",
    "vision_models.py",
    "setup_models.py",
    "models.json",
    "database_schema.sql",
    "requirements.txt",
    "requirements-security.txt",
    "windows.lock",
)
PY_URL = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
PY_SHA = "67b5635e80ea51072b87941312d00ec8927c4db9ba18938f7ad2d27b328b95fb"
PY_PUBLISHER = "Python Software Foundation"
NO_WINDOW = subprocess.CREATE_NO_WINDOW


class SetupError(Exception):
    """Only raise with messages safe to display and log."""


class Declined(Exception):
    pass


def environment():
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(
            ("PYTHON", "PIP_", "VIRTUAL_ENV", "TCL_", "TK_", "_PYI_", "QT_PLUGIN", "QT_QPA")
        )
    }
    env.update(
        PIP_CONFIG_FILE=os.devnull,
        DEEPFACE_HOME=str(STATE),
        HF_HUB_OFFLINE="1",
        OLLAMA_HOST="127.0.0.1:11434",
        OLLAMA_NO_CLOUD="1",
        OLLAMA_KEEP_ALIVE="0",
        OLLAMA_NUM_PARALLEL="1",
    )
    return env


def run(args, timeout=30):
    return subprocess.run(
        args,
        cwd=ROOT,
        env=environment(),
        creationflags=NO_WINDOW,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    )


def compatible(executable, prefix=None):
    if not executable.is_file() or not executable.with_name("pythonw.exe").is_file():
        return False
    check = """
import sys, struct, venv, ensurepip, platform, pathlib, site
p = pathlib.Path(sys.prefix).resolve()
target = sys.argv[1]
ok = (sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8
      and platform.machine().upper() == 'AMD64' and sys.implementation.name == 'cpython')
if target:
    import pip
    ok = ok and p == pathlib.Path(target).resolve() and sys.prefix != sys.base_prefix
    ok = ok and pathlib.Path(pip.__file__).resolve().is_relative_to(p)
    ok = ok and all(pathlib.Path(s).resolve().is_relative_to(p) for s in site.getsitepackages())
else:
    ok = ok and sys.prefix == sys.base_prefix
sys.exit(0 if ok else 1)
"""
    try:
        return run([executable, "-I", "-B", "-c", check, str(prefix or "")], 15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def candidates():
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, r"SOFTWARE\Python\PythonCore\3.12\InstallPath") as key:
                path = Path(winreg.QueryValue(key, None)) / "python.exe"
                if path.is_absolute():
                    yield path
        except OSError:
            pass
    yield Path(os.environ["LOCALAPPDATA"]) / "Programs/Python/Python312/python.exe"
    yield Path(os.environ["ProgramFiles"]) / "Python312/python.exe"


def download_installer(url, path, publisher, status):
    # Windows' curl uses Schannel, including on-demand Windows root discovery.
    # Use only the system binary; ignore user curl configuration and restrict every hop.
    curl = Path(os.environ["SystemRoot"]) / "System32/curl.exe"
    if not curl.is_file():
        raise SetupError("Windows curl.exe is missing. Check Windows Update and retry.")
    status(f"Connecting to {publisher} for the installer…")
    command = [
        curl,
        "--disable",
        "--silent",
        "--fail",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--max-redirs",
        "8",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1",
        "--speed-time",
        "60",
        "--max-time",
        "3600",
        "--url",
        url,
    ]
    with (
        path.open("xb") as out,
        subprocess.Popen(
            command,
            cwd=path.parent,
            env=environment(),
            creationflags=NO_WINDOW,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as child,
    ):
        while chunk := child.stdout.read(1024 * 1024):
            out.write(chunk)
            status(f"Downloading {publisher}: {out.tell() // 1048576} MiB")
        code = child.wait()
    if code:
        reason = {
            1: "Unsupported protocol or insecure redirect.",
            5: "Cannot resolve the network proxy.",
            6: "Cannot resolve the download host. Check DNS.",
            7: "Cannot connect to the server. Check your network.",
            18: "Incomplete download. Please retry.",
            22: "The server returned an HTTP error. Retry later.",
            28: "Download timed out. Check your connection and retry.",
            35: "Windows TLS connection failed. Check the system clock and network.",
            47: "Too many redirects. Check the network.",
            60: "Windows cannot verify the server certificate. Check the clock and Windows Update.",
        }.get(code, "Check the connection and retry.")
        raise SetupError(f"{publisher} download failed (curl {code}). {reason}")


def installer(url, publisher, args, status, sha=None, *, verify_only=False):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "setup.exe"
        download_installer(url, path, publisher, status)
        status(f"Verifying {publisher} installer…")
        if sha:
            with path.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != sha:
                    raise SetupError("Python installer SHA-256 mismatch.")
        # Pass the path as data, never interpolate file names into PowerShell.
        powershell = (
            Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        )
        script = (
            "$s=Get-AuthenticodeSignature -LiteralPath $env:FAS_INSTALLER;"
            "if($s.Status -ne 'Valid'){exit 1};"
            "$s.SignerCertificate.GetNameInfo('SimpleName',$false)"
        )
        result = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
            env={**environment(), "FAS_INSTALLER": str(path)},
            cwd=td,
            creationflags=NO_WINDOW,
            capture_output=True,
            timeout=120,
        )
        if result.returncode or result.stdout.strip() != publisher.encode():
            raise SetupError(
                "Windows could not verify the installer publisher. Check connectivity and system time."
            )
        if verify_only:
            return
        status(f"Installing {publisher} software…")
        result = subprocess.run([path, *args], cwd=td, env=environment(), creationflags=NO_WINDOW)
        if result.returncode:
            raise SetupError(
                "External installation cancelled or failed. Check Windows installer messages."
            )


def find_python(ask, status):
    for path in dict.fromkeys(candidates()):
        if compatible(path):
            return path
    if not ask(
        "Install Python 3.12.10 x64 for this Windows user from python.org (27 MB)? No PATH change."
    ):
        raise Declined
    installer(
        PY_URL,
        PY_PUBLISHER,
        [
            "/quiet",
            "InstallAllUsers=0",
            "PrependPath=0",
            "Include_launcher=0",
            "Include_test=0",
            "Include_pip=1",
            "AssociateFiles=0",
            "Shortcuts=0",
        ],
        status,
        PY_SHA,
    )
    for path in dict.fromkeys(candidates()):
        if compatible(path):
            return path
    raise SetupError("Python 3.12 x64 with venv and pip was not detected after installation.")


def fingerprint(names):
    digest = hashlib.sha256()
    for name in names:
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def read_state(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def assets():
    result = {}
    for name, (size, _) in json.loads((ROOT / "models.json").read_bytes()).items():
        folder = ROOT / "models"
        if name.endswith(".h5"):
            folder = STATE / ".deepface/weights"
        elif name.endswith((".json", ".safetensors")):
            folder /= "face_obstruction_image_detection"
        try:
            stat = (folder / name).stat()
        except FileNotFoundError:
            return None
        if stat.st_size != size:
            return None
        result[name] = stat.st_mtime_ns
    return result


def packages_ok():
    # Compare every pinned distribution, without importing the inference stacks.
    probe = """
import sys, importlib.metadata as m, importlib.util as u
from pathlib import Path
for line in Path('windows.lock').read_text().splitlines():
    name, version = line.split()[0].split('==')
    if m.version(name)!=version:
        sys.exit(1)
for name in 'PyQt6 cryptography pyotp qrcode cv2 numpy mediapipe tensorflow tf_keras torch torchvision transformers safetensors PIL deepface requests'.split():
    if u.find_spec(name) is None:
        sys.exit(1)
"""
    return run([PY, "-I", "-B", "-c", probe]).returncode == 0


def prepare_env(ask, status):
    marker = STATE / "environment.owner"
    if ENV.exists() and (not marker.is_file() or marker.read_text() != "Face Attribute Studio v1"):
        raise SetupError("Unrecognized .studio/env. Extract to a new empty directory.")
    python = find_python(ask, status)
    if ENV.exists():
        ENV.rename(STATE / f"retired-{time.time_ns()}")
    status("Creating a private Python environment…")
    marker.write_text("Face Attribute Studio v1")
    if run([python, "-I", "-m", "venv", ENV], 600).returncode or not compatible(PY, ENV):
        raise SetupError("Environment creation failed. Check Python 3.12 and folder permissions.")


def progress_process(args, status, kind):
    with subprocess.Popen(
        args,
        creationflags=NO_WINDOW,
        cwd=ROOT,
        env=environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    ) as child:
        for raw in child.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("Collecting "):
                status("Preparing " + line.split("==")[0][11:60])
            elif line.startswith("Installing collected"):
                status("Installing verified wheels. This can take several minutes…")
            elif kind == "Model validation" and line.startswith(
                ("SETTING UP: ", "Downloading ", "Finished: ")
            ):
                status("Checking vision models: " + line.split(": ")[-1].split("\\")[-1][:60])
        if child.wait():
            raise SetupError(
                kind
                + " failed. Check internet, free space and Windows runtime libraries. Retry from a short writable path."
            )


def core(ask, status, repair=False):
    for name in REQUIRED:
        if not (ROOT / name).is_file():
            raise SetupError(f"Missing {name}. Extract the entire archive and retry.")
    old = read_state(MANIFEST)
    checkpoint = STATE / "runtime.json"
    saved = old or read_state(checkpoint)
    dependencies = fingerprint(["windows.lock", "requirements.txt", "requirements-security.txt"])
    models = fingerprint(["models.json", "setup_models.py", "vision_models.py"])
    app = fingerprint(REQUIRED)
    location = str(ROOT)
    runtime = saved.get("root") == location and compatible(PY, ENV)
    install = (
        repair or not runtime or saved.get("dependencies") != dependencies or not packages_ok()
    )
    stamps = assets()
    vision = install or not stamps or old.get("assets") != stamps or old.get("models") != models
    if not vision and app == old.get("app"):
        return False
    if install or vision:
        if shutil.disk_usage(ROOT).free < (8 if install else 2) * 1024**3:
            raise SetupError("Free at least 8 GiB for setup or 2 GiB for model verification.")
        if not ask(
            "Prepare or repair the private environment and verified vision models? Up to 2.4 GB of downloads from PyPI and model providers. This may take several minutes."
        ):
            raise Declined
    MANIFEST.unlink(missing_ok=True)
    if install:
        checkpoint.unlink(missing_ok=True)
        prepare_env(ask, status)
        status("Preparing verified Windows packages…")
        progress_process(
            [
                PY,
                "-I",
                "-u",
                "-X",
                "utf8",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "install",
                "--require-hashes",
                "--only-binary=:all:",
                "--no-deps",
                "--no-compile",
                "--prefix",
                "\\\\?\\" + str(ENV),
                "-r",
                LOCK,
            ],
            status,
            "Package installation",
        )
    status("Verifying Python packages and startup imports…")
    if not packages_ok() or run([PY, "-I", "-m", "pip", "check"], 120).returncode:
        raise SetupError("Dependency check failed. Choose Repair to rebuild the private runtime.")
    checkpoint.write_text(json.dumps(dict(root=location, dependencies=dependencies)))
    if run(
        [
            PY,
            "-E",
            "-s",
            "-c",
            "import gui, ai_service, results_viewer, vision_models, setup_models, security, database",
        ],
        180,
    ).returncode:
        raise SetupError(
            "Application import failed. Check Microsoft Visual C++ x64 runtime and use Repair."
        )
    if vision:
        progress_process(
            [PY, "-E", "-s", "-u", "-X", "utf8", "setup_models.py"], status, "Model validation"
        )
    stamps = assets()
    if not stamps:
        raise SetupError("Model files are incomplete.")
    temp = MANIFEST.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            dict(root=location, dependencies=dependencies, models=models, assets=stamps, app=app)
        )
    )
    temp.replace(MANIFEST)
    return True


def ollama_path():
    for key, sub in (
        ("LOCALAPPDATA", "Programs/Ollama"),
        ("ProgramFiles", "Ollama"),
        ("ProgramFiles(x86)", "Ollama"),
    ):
        if base := os.getenv(key):
            exe = Path(base) / sub / "ollama.exe"
            if exe.is_absolute() and exe.is_file():
                return exe
    return None


def local_api(path, status=None):
    # Direct loopback only. No proxy lookup or redirect handler.
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=120 if status else 5)
    try:
        if status:
            conn.request(
                "POST",
                path,
                json.dumps({"model": MODEL, "stream": True}),
                {"Content-Type": "application/json"},
            )
        else:
            conn.request("GET", path)
        with conn.getresponse() as response:
            if response.status != 200:
                raise SetupError("Ollama rejected the request.")
            if not status:
                return json.loads(response.read(2**20))
            for line in response:
                event = json.loads(line)
                if event.get("status") == "success":
                    return
                if event.get("error"):
                    break
                total = event.get("total", 0)
                if total:
                    status(f"Preparing Qwen3: {100 * event.get('completed', 0) // total}%")
            raise SetupError("Qwen3 download incomplete.")
    finally:
        conn.close()


def prepare_ai(ask, status):
    owned = None
    status("Checking local Ollama…")
    try:
        try:
            tags = local_api("/api/tags")
        except ConnectionRefusedError:
            exe = ollama_path()
            if not exe:
                if not ask(
                    "Install signed Ollama for Windows from ollama.com for this user? Ollama may start a background service."
                ):
                    raise Declined
                installer("https://ollama.com/download/OllamaSetup.exe", "Ollama Inc.", [], status)
                exe = ollama_path()
            if not exe:
                raise SetupError("Ollama not installed.")
            try:
                tags = local_api("/api/tags")
            except ConnectionRefusedError:
                owned = subprocess.Popen(
                    [exe, "serve"],
                    cwd=exe.parent,
                    env=environment(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=NO_WINDOW,
                )
                for _ in range(60):
                    time.sleep(0.5)
                    try:
                        tags = local_api("/api/tags")
                        break
                    except ConnectionRefusedError:
                        continue
                else:
                    raise SetupError("Ollama startup timed out.")

        def installed(data):
            return any(
                entry.get("name", "").casefold() == MODEL.casefold() for entry in data["models"]
            )

        if not installed(tags):
            if not ask("Download local Qwen3 4B Instruct (about 2.5 GB) using Ollama?"):
                raise Declined
            status("Requesting Qwen3 from the local Ollama service…")
            local_api("/api/pull", status)
            if not installed(local_api("/api/tags")):
                raise SetupError("Qwen3 was not found after download.")
        status("Local Qwen3 available.")
    finally:
        if owned and owned.poll() is None:
            owned.terminate()
            owned.wait(timeout=10)


def acquire():
    if STATE.is_symlink() or STATE.is_junction() or ENV.is_symlink() or ENV.is_junction():
        raise SetupError("Use an installation without environment links.")
    STATE.mkdir(exist_ok=True)
    file = (STATE / "setup.lock").open("a+b")
    try:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        file.close()
        raise SetupError("This copy is already running. Close it before restarting.") from None
    return file


class Wizard:
    def __init__(self, window):
        self.window = window
        self.events = queue.Queue()
        self.answer = threading.Event()
        self.busy = False
        self.result = 1
        self.mode = "start"
        self.timer = None
        self.verify_download = sys.argv[1:] == ["--verify-python-download"]
        self.automated = self.verify_download or sys.argv[1:] in (
            ["--prepare-core"],
            ["--check-ai"],
        )
        window.title(TITLE + " · Setup")
        window.configure(bg="#101512", padx=28, pady=24)
        window.protocol("WM_DELETE_WINDOW", self.close)
        tk.Label(
            window, text=TITLE, bg="#101512", fg="#f1f5f2", font=("Segoe UI", 18, "bold")
        ).pack(anchor="w")
        self.caption = tk.Label(
            window,
            text="Ready to start",
            bg="#101512",
            fg="#c7d9cc",
            justify="left",
            font=("Segoe UI", 10),
            wraplength=460,
            height=3,
        )
        self.caption.pack(anchor="w")
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("Horizontal.TProgressbar", background="#22c55e", troughcolor="#26342b")
        self.bar = ttk.Progressbar(window, length=460, mode="indeterminate")
        self.bar.pack(fill="x", pady=(4, 18))
        self.buttons = []
        for label, mode in [
            ("Start", "start"),
            ("Repair", "repair"),
            ("Local AI setup", "ai"),
            ("Close", "exit"),
        ]:
            button = tk.Button(
                window,
                text=label,
                command=lambda m=mode: self.begin(m),
                bd=0,
                padx=12,
                pady=7,
                bg="#22c55e" if mode == "start" else "#27372d",
                fg="#08110b" if mode == "start" else "white",
                font=("Segoe UI", 10, "bold"),
                activebackground="#84e5a5",
            )
            button.pack(side="left", padx=(0, 8))
            self.buttons.append(button)
        window.after(70, self.drain)
        self.timer = window.after(
            2000 if MANIFEST.exists() and not self.automated else 100, self.begin
        )

    def close(self):
        if self.busy:
            messagebox.showinfo(
                TITLE, "Please let the current step finish before closing.", parent=self.window
            )
        else:
            self.window.destroy()

    def begin(self, mode="start"):
        if self.timer:
            self.window.after_cancel(self.timer)
            self.timer = None
        if mode == "exit":
            self.close()
            return
        if self.busy:
            return
        self.busy = True
        self.mode = mode
        self.bar.start()
        for button in self.buttons:
            button.configure(state="disabled")
        threading.Thread(target=self.worker, daemon=False).start()

    def ask(self, text):
        if self.automated:
            return text.startswith("Prepare or repair")
        self.answer.clear()
        self.events.put(("ask", text))
        self.answer.wait()
        return self.accepted

    def status(self, text):
        self.events.put(("status", text))
        if STATE.is_dir():
            with (STATE / "setup.log").open("a", encoding="utf-8") as log:
                log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")

    def worker(self):
        try:
            with acquire():
                if self.verify_download:
                    installer(PY_URL, PY_PUBLISHER, [], self.status, PY_SHA, verify_only=True)
                    self.status(
                        "Python installer SHA-256 and publisher verified. Nothing installed."
                    )
                    self.events.put(("done", 0))
                    return
                self.status("Checking installation and Windows compatibility…")
                first = not MANIFEST.exists()
                core(self.ask, self.status, self.mode == "repair")
                self.status("Core installation verified.")
                if (
                    self.mode == "ai"
                    or sys.argv[1:] == ["--check-ai"]
                    or (
                        first
                        and not self.automated
                        and self.ask(
                            "Prepare optional local AI? You can also choose Local AI setup on a later launch."
                        )
                    )
                ):
                    try:
                        prepare_ai(self.ask, self.status)
                    except Declined:
                        if self.automated:
                            raise
                    except Exception as error:
                        detail = (
                            str(error) if isinstance(error, SetupError) else type(error).__name__
                        )
                        self.status("Optional AI unavailable: " + detail)
                        if self.automated:
                            raise
                        self.events.put(
                            (
                                "info",
                                f"AI setup incomplete: {detail}\nBuilt-in interpretation remains available. Choose Local AI setup next time to retry.",
                            )
                        )
                if not self.automated:
                    self.status("Starting Face Attribute Studio…")
                    with subprocess.Popen(
                        [PY.with_name("pythonw.exe"), "-E", "-s", GUI],
                        cwd=ROOT,
                        env=environment(),
                        creationflags=NO_WINDOW,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    ) as app:
                        self.events.put(("hide", ""))
                        if app.wait():
                            raise SetupError(
                                "Application exited unexpectedly. Check the extraction or choose Repair."
                            )
            self.events.put(("done", 0))
        except Declined:
            self.events.put(("done", 2))
        except Exception as error:
            reason = (
                str(error)
                if isinstance(error, SetupError)
                else (
                    f"{type(error).__name__}: check write permissions, network, free space and installation path."
                )
            )
            if not isinstance(error, SetupError) or not str(error).startswith("This copy"):
                try:
                    self.status(reason)
                except OSError:
                    pass
            self.events.put(("error", reason))

    def drain(self):
        while not self.events.empty():
            kind, value = self.events.get()
            if kind == "status":
                self.caption.configure(text=value)
            elif kind == "ask":
                self.accepted = messagebox.askyesno(TITLE, value, parent=self.window)
                self.answer.set()
            elif kind == "info":
                messagebox.showinfo(TITLE, value, parent=self.window)
            elif kind == "hide":
                self.window.withdraw()
            elif kind == "error" and not self.automated:
                self.window.deiconify()
                self.bar.stop()
                self.caption.configure(text=value)
                self.busy = False
                for button in self.buttons:
                    button.configure(state="normal")
                self.buttons[0].configure(text="Retry")
            else:
                self.result = value if kind == "done" else 1
                self.window.destroy()
                return
        self.window.after(70, self.drain)


def main():
    window = tk.Tk()
    if getattr(sys, "frozen", False):
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    wizard = Wizard(window)
    window.mainloop()
    return wizard.result


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        ctypes.windll.user32.MessageBoxW(
            None,
            "Setup could not start. Extract the full ZIP to a writable Windows folder.",
            TITLE,
            0x10,
        )
        sys.exit(1)
