# Face Attribute Studio

Face Attribute Studio is a Windows desktop application for analysing visible attributes in local videos. It tracks appearances **within one video**; it does not identify a person by name. Facial attributes, confidence values, quality scores, and AI commentary are model estimates, not ground truth.

## Install on Windows

1. Select **Code > Download ZIP** on the main branch of [Begzmenas/Faces](https://github.com/Begzmenas/Faces). This 219-test version includes the Windows launcher. The GitHub-generated ZIP differs from the separately checksummed academic distribution.
2. Use **Extract All** into a short, writable folder in your own Windows profile. Do not run inside the ZIP, a shared directory, Program Files or a synced/network folder. Keep the files together.
3. Double-click **FaceAttributeStudio.exe**. Setup starts automatically. Approve core setup. If necessary, approve the separate installation of official per-user Python 3.12.10 x64. No terminal, manual environment activation or administrator access is normally needed.
4. Wait for package installation and model checks. Large downloads and first model initialization can take several minutes. You can decline optional local AI and still use the built-in interpretation.
5. Register a local account or sign in. For subsequent starts just double-click the same EXE.

**Supported target:** Windows 11 x64 (Intel/AMD), 64-bit CPython 3.12, tested with 3.12.10. Use a modern AVX-capable processor, SSD and preferably 16 GB RAM or more. A GPU is optional. Model setup loads PyQt6 first to make its MSVC libraries available. If a native DLL is still missing, check the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). This unsigned academic build may trigger SmartScreen. Verify the source and compare the ZIP's SHA-256 with the release checksum using a trusted checksum utility. If blocked or uncertain, consult your administrator. Do not disable Windows security protections.

**Network and storage:** initial setup needs internet access to PyPI, GitHub, Google Storage and Hugging Face, plus python.org or Ollama if requested. Measured on the development PC: 794 MB of wheels, about 2.87 GB for the fresh environment before full caching and 1.524 GB for nine vision files. Allow at least 8 GiB free for core setup, more for pip caches, repairs, reports and media. Optional AI adds about 2.5 GB of model data plus Ollama itself (3.61 GB installed here); reserve another 8 GiB. Normal analysis, reports and authentication work offline after setup. A preinstalled local model can generate commentary offline.

### Repair and private data

- In the updated launcher, Python and optional Ollama installers are fetched by the built-in Windows curl (HTTPS only), then checked for the expected publisher. Python also has a pinned SHA-256. For certificate errors, check the Windows clock, Windows Update and network access, then choose **Retry**. Do not disable certificate checks. See `.studio/setup.log` for the failed step.

- On subsequent launches, within the first two seconds choose **Repair** to rebuild the application environment and verify models, or **Local AI setup** to retry optional installation. A single copy can run only once at a time. If setup fails, check your connection, available disk space and write permissions, then choose **Retry**. Extract missing program files from the original trusted ZIP. If a provider changes a pinned file, request an updated release rather than bypassing verification.
- The launcher creates `.studio/env`, installation state, a stage-only `.studio/setup.log` and private DeepFace weights in `.studio/.deepface/weights`. Other vision files live in `models/`. Old environments are retained as `.studio/retired-*` on rebuild; remove only known obsolete environments after verifying the new installation. Cached packages may remain in the Windows user pip cache.
- Startup creates or opens `face_studio.db` beside the program. Keep the database, sidecars, `face_studio.db.trusted/` and `reports/` private and together. Exports are separate. Close the program before backing up or moving the folder. Moving the installation triggers environment reconstruction, **not** migration of protected Windows credentials. Moving encrypted data to another computer or user may make it inaccessible. Repair does not restore lost data.
- The signed Ollama Windows installer, when requested, manages its own user installation, background service and model store. The app uses only the loopback API. App-managed servers request local-only mode and no persistent model loading; independently running servers retain their own settings. The optional download uses Ollama's registry, not a cloud inference provider. Review independently managed server and host access separately.
- Local registrations are approved automatically. History searches use owned report metadata. Extended Search reads owned encrypted reports in memory; face constraints must match the same reported face. Legacy plaintext reports can still be viewed when registered as such but are not eligible for extended search or secure export.

## What runs where

| Component | Responsibility |
| --- | --- |
| `Launcher.py`, `Launch.spec` | Standalone graphical bootstrap, verified setup, private runtime and process supervision |
| `gui.py`, `ui_theme.py` | Authentication, account settings, analysis/search workers, report ownership and export checks, shared Qt appearance |
| `analysis.py`, `vision_models.py` | Local video capture, detection, landmarks, tracking, within-video identity merging, confidence aggregation, quality and temporal measurements; lazy model reuse |
| `reporting.py`, `results_viewer.py` | Encrypted report generation, legacy report reading, evidence-based interpretation, display and authorized export formatting |
| `database.py`, `database_schema.sql` | SQLite schema, transactional migrations, accounts, authorization, report ownership and audit records |
| `security.py` | Windows DPAPI, report encryption, account factor helpers and capture protection |
| `ai_service.py` | Session-owned asynchronous Ollama requests, cancellation, bounded retry and response validation |
| `setup_models.py` | Download and validate local inference assets; `--only` accepts `yunet`, `landmarks`, `glasses`, `identity` or `attributes` |

The application itself never pulls models for AI generation. The launcher can prepare `qwen3:4b-instruct-2507-q4_K_M` using Ollama; only the selected evidence is used by the local service at 127.0.0.1:11434. Video frames are not sent to it. See [Third-party notices and model sources](THIRD_PARTY.md).

### Maintenance boundaries

- Extended Search validates filters once per worker run, then applies the same matcher to each authorized report. The matcher retains criteria, not decrypted reports. Report ownership and encryption checks still run per file.
- Settings check the account and unlock token first, then verify the current credential stamp inside the database transaction. Activity and incident inserts use the caller’s connection so audit failure rolls back the operation.
- Attribute estimation runs after capture and optional identity merging. The Windows DPAPI bindings are shared, not the input or output buffers. No decrypted report cache is kept across viewers.

## Desktop interface and design rationale

The working surface is charcoal black, with raised dark-green neutrals and a green primary action. The application uses native PyQt6 widgets; the appearance palette, reusable controls and contrast calculations are in `ui_theme.py`. The two main tasks use tabs rather than a permanent sidebar, leaving width for video names and report columns. The Windows session and protection state remain visible across both tasks.

- **Video Analysis:** choose a file and tracking mode on the left. Start, cancel and follow the percentage on the right. Drag the divider above the analysis log to adjust its height. Report quick access shares the current account's history model, including its search and sort order. Activate a row with Enter or a double-click.
- **Report History:** filter by report or video name or generation date. Reset clears the text filter. Use Extended Search for combined face attributes and measurements. Its scrollable filter groups leave the result table and cancellation accessible.
- **Analysis Results:** the Overview summarizes measurements from the report. Faces shows the wide table. Select an attribute code with the mouse or arrow keys to compare estimates. The bar is the reported model confidence, not measured accuracy. The Quality and Timeline pages retain measurement tables. A gap represents a missed observation, not confirmed absence. Original report retains the source text.
- **Interpretation:** rule-based evidence is visible before generation and after fallback. Generated sections carry numbered references into the expandable evidence list. References start at one in the UI and correspond to the same underlying facts used in export. Verify the prose yourself.
- **Local AI limits:** Qwen3 uses a 4,096, 8,192 or 16,384 token context depending on report size. Larger requests may need more memory. The app allows up to 30,000 UTF-8 bytes for the prompt including instructions and retry space (8,192 bytes per evidence statement). If the complete evidence does not fit, the app keeps the built-in interpretation rather than silently dropping tracks. A rejected response is retried once; a successful validation checks numbers and references, not the meaning of the text.
- **Protection and access:** the switch reports the requested On/Off state. Read the separate Windows result before sharing the screen. The keyboard Space key toggles a focused switch. Exporting still requires the password, a fresh authenticator code and explicit acceptance of plaintext storage.
- **Appearance:** changing a swatch previews the theme; the ratios shown describe swatch text, not every possible control pairing. Cancel restores the prior appearance. Restore defaults previews black and green; Save theme persists it. The original factory palette maps to the new default, while customized older palettes are read without rewriting the older settings. New saves use appearance/theme_v2. Intended for application colours, not the native file chooser or Windows title bar.

### Design references and implementation choices

| Reference | Application |
| --- | --- |
| [Fluent 2 colour](https://fluent2.microsoft.design/color) and [Windows typography](https://learn.microsoft.com/en-us/windows/apps/design/signature-experiences/typography) | Neutral surface levels, Segoe UI hierarchy, short headings, consistent action emphasis. |
| [Microsoft Power BI dashboard design](https://learn.microsoft.com/en-us/power-bi/create-reports/service-dashboards-design-tips) | Lead with the task and key values. Keep detailed diagnostic tables available without turning every number into a card. |
| [Windows toggles](https://learn.microsoft.com/en-us/windows/apps/develop/ui/controls/toggles) and [password boxes](https://learn.microsoft.com/en-us/windows/apps/develop/ui/controls/password-box) | Immediate requested state, separate operating-system feedback, explicit labels and deliberate reveal controls. |
| [WCAG 2.2 text contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) and [non-text contrast](https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html) | Practical targets of 4.5:1 for normal text and 3:1 for meaningful control boundaries. Selection, status and confidence retain textual or positional cues. Not a formal conformance claim. |
| [Qt layout management](https://doc.qt.io/qt-6/layout.html), [high DPI](https://doc.qt.io/qt-6/highdpi.html) and [Qt style sheets](https://doc.qt.io/qt-6/stylesheet-reference.html) | Device-independent layouts, scrollable content, standard control semantics, scalable custom indicators and shared pseudo-state styling. |

Default theme contrast (relative luminance): text on background 17.72:1; muted text on panels 7.27:1; black on the primary action 9.22:1; selected-row text 5.46:1; selected fill against the input background 3.35:1; input edge against panel 3.56:1. Very unusual custom combinations still warrant visual inspection.

## Accounts, reports and private files

- Save recovery codes privately when setting up the authenticator. Offline forgotten-password recovery requires both a fresh authenticator code and an unused recovery code.
- A trusted device can simplify ordinary login, not sensitive account changes or report export. Authorized exports (TXT, CSV, JSON, HTML) are **plaintext copies**. Store them accordingly.
- Normal viewing decrypts reports in memory. Report keys are protected by Windows DPAPI: moving an encrypted file to another Windows account or machine is not a supported way to share it.
- Do not distribute `face_studio.db`, its SQLite sidecars, `face_studio.db.trusted/`, reports, exports, videos, model weights, the virtual environment, or `.audit/` with a source release.

## Security boundaries

- Five failed primary-password checks temporarily block password verification for that account for five minutes. Login, settings unlock, password changes and export share the counter. The separate authenticator/recovery limit is three failures for five minutes. These counters persist in SQLite. Recovery still requires both factors.
- Startup runs the schema and migrations in `DatabaseManager.initialize` transactionally, including creation of the password-attempt table when missing. `database_schema.sql` is a reference for new databases, not an upgrade script. A password change, authenticator change or withdrawn approval invalidates the signed-in session. The main window rechecks about every three seconds; closing may wait for a modal dialog or worker cancellation.
- Application accounts separate ordinary in-app access. They are **not** separate Windows identities. A person controlling the same Windows account, local files or running process is outside this boundary. Windows DPAPI normally binds decryption to Windows credentials on the same machine, not to the app username. Do not share a Windows login when you need independent security boundaries.
- Display affinity is best effort for supported Windows capture methods. It does not prevent photography or every screen recorder. Exports are intentionally unencrypted: choose a new file in a private local folder, not a link, junction, network share or application directory.
- Attribute filters match reported measurements; they do not establish identity. Local AI commentary is separate from original measurements. Check evidence yourself: reference and numeric checks do not prove meaning, completeness or accuracy. The service assumes the process listening on the local Ollama port is trusted.

Windows references: [CryptProtectData](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata) and [SetWindowDisplayAffinity](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity).

## Developer setup and verification

For a separate development environment (not the launcher-managed runtime), from a clean checkout with Python 3.12 x64 and Tcl/Tk:

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes --no-deps -r windows.lock
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe setup_models.py
.\venv\Scripts\python.exe gui.py
```

Source mode uses the default DeepFace home unless DEEPFACE_HOME is set. Use the same setting during setup and analysis. requirements.txt describes direct dependencies; windows.lock fixes the full wheel set. Both OpenCV packages share cv2 and must match. Do not update TensorFlow, tf-keras or model packages independently without repeating inference acceptance.

### Tests

From the project directory, using the existing virtual environment:

```powershell
.\venv\Scripts\python.exe -V
.\venv\Scripts\python.exe -c "from pathlib import Path; [compile(p.read_bytes(), str(p), 'exec') for d in (Path('.'), Path('tests')) for p in d.glob('*.py')]"
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe tests\gui_smoke.py
.\venv\Scripts\python.exe -m pip check
```

Run without Python optimization flags (`-O`, `-OO`). Discovery includes 196 original cases and nine bootstrap regressions. The separate smoke scripts are not included in that count. Use a fresh process for each repeat. Leave `FAS_TEST_ROOT` unset for normal discovery.

The suite uses disposable data. Local AI service tests use a loopback test server, not real inference. The Windows GUI smoke uses temporary accounts and a database, drives Extended Search through to the viewer and waits for automatic session expiry. Screenshots are written under `.audit/gui-smoke/` relative to the working directory.

After model setup, run real offline inference on a designated test image that contains one clearly visible face:

```powershell
.\venv\Scripts\python.exe tests\model_smoke.py --image "C:\path\to\test-face.jpg"
```

By default, the generated videos and encrypted reports are temporary. To retain them, pass `--output` with a **new** directory; existing directories are rejected. The smoke checks single, coexisting, fragmented and blank video scenarios, confidence ranges, quality counts, temporal measurements, cancellation and encrypted report readback. It is not a model accuracy benchmark.

For a separate real AI check, use a disposable account and a synthetic report. Request commentary in the viewer and distinguish a validated AI result from the built-in fallback. Check model unloading and verify that logout stops only a service started by the app. No model download is part of these tests.


### Rebuild the windowed launcher

To test a rebuilt launcher on a clean Windows PC without installing anything, run `.\FaceAttributeStudio.exe --verify-python-download` from PowerShell in a writable test directory and wait for the window to close. This downloads the official Python installer (~27 MB), checks its hash and Windows signature, and discards it. Check the last line of `.studio/setup.log`. This does not test package installation or application startup.

```powershell
py -3.12 -m venv .build-env
.\.build-env\Scripts\python.exe -m pip install -r requirements-build.txt
.\.build-env\Scripts\python.exe -m PyInstaller --clean --noconfirm Launch.spec
```

Copy dist/FaceAttributeStudio.exe beside gui.py. Test only in a sanitized extraction. The developer switch `--prepare-core` explicitly requests isolated core downloads and verification without launching the GUI. It declines system software installation. `--check-ai` additionally checks existing local AI without authorizing a missing software/model download. Exit 0 means success, 1 means error, 2 means declined. Neither switch signs into the application.

Design references: [Python Windows installer](https://docs.python.org/3.12/using/windows.html), [nonportable virtual environments](https://docs.python.org/3.12/library/venv.html), [Windows subprocesses](https://docs.python.org/3.12/library/subprocess.html), [PyInstaller external programs](https://pyinstaller.org/en/stable/common-issues-and-pitfalls.html), [pip hash checking](https://pip.pypa.io/en/stable/topics/secure-installs/), [Ollama Windows](https://docs.ollama.com/windows), [local mode](https://docs.ollama.com/faq), [model pull](https://docs.ollama.com/api/pull), [GitHub source archives](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives) and [release assets](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository).
