from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import weakref
from ctypes import wintypes
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import pyotp
from cryptography.fernet import Fernet, InvalidToken

MAGIC = "FAS-ENCRYPTED-REPORT-V1"
APPLICATION_ENTROPY = b"FaceAttributeStudio.ReportKey.V1"
CRYPTPROTECT_UI_FORBIDDEN = 0x01


class ReportCryptoError(Exception):
    """Raised when an encrypted report cannot be read or written."""


class ReportAccessError(ReportCryptoError):
    """Raised when Windows cannot unlock this report for the current user."""


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _blob_from_bytes(data: bytes):
    raw = bytes(data)
    buffer = ctypes.create_string_buffer(raw, len(raw))
    blob = _DataBlob(len(raw), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    return blob, buffer


def _require_windows():
    if os.name != "nt":
        raise ReportAccessError("Automatic report encryption requires Windows DPAPI.")


@cache
def _dpapi_functions():
    """Bind the Windows API once. Only function pointers are shared between calls."""
    _require_windows()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    blob = ctypes.POINTER(_DataBlob)
    protect = crypt32.CryptProtectData
    unprotect = crypt32.CryptUnprotectData
    # The description is an input string for protection, an optional output for unprotection.
    common = [blob, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, blob]
    protect.argtypes = [blob, wintypes.LPCWSTR, *common]
    unprotect.argtypes = [blob, ctypes.POINTER(wintypes.LPWSTR), *common]
    protect.restype = unprotect.restype = wintypes.BOOL
    free = kernel32.LocalFree
    free.argtypes = [wintypes.HLOCAL]
    free.restype = wintypes.HLOCAL
    return protect, unprotect, free


def _dpapi(data: bytes, *, decrypt: bool) -> bytes:
    protect, unprotect, free = _dpapi_functions()
    operation = unprotect if decrypt else protect
    # Keep both backing buffers alive until the native call returns.
    source, source_buffer = _blob_from_bytes(data)
    entropy, entropy_buffer = _blob_from_bytes(APPLICATION_ENTROPY)
    output = _DataBlob()
    success = operation(
        ctypes.byref(source),
        None if decrypt else "Face Attribute Studio report key",
        ctypes.byref(entropy),
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(output),
    )
    del source_buffer, entropy_buffer
    if not success:
        message = (
            "This report cannot be unlocked by the current Windows user on this computer"
            if decrypt
            else "Windows could not protect the report encryption key"
        )
        raise ReportAccessError(f"{message} (Win32 {ctypes.get_last_error()}).")
    try:
        return ctypes.string_at(output.pbData, output.cbData)
    finally:
        free(ctypes.cast(output.pbData, wintypes.HLOCAL))


def _protect_key(key: bytes) -> bytes:
    return _dpapi(key, decrypt=False)


def _unprotect_key(protected_key: bytes) -> bytes:
    return _dpapi(protected_key, decrypt=True)


TOTP_ISSUER = "Face Attribute Studio"
TOTP_DIGITS = 6
TOTP_INTERVAL = 30
TOTP_VALID_WINDOW = 1

TOTP_SECRET_PREFIX = b"FAS-TOTP-V1:"

RECOVERY_CODE_COUNT = 8


def generate_recovery_codes():
    """Generate eight independent 128-bit recovery codes."""

    codes = []

    while len(codes) < RECOVERY_CODE_COUNT:
        raw = secrets.token_hex(16).upper()

        formatted = "-".join(raw[index : index + 8] for index in range(0, 32, 8))

        if formatted not in codes:
            codes.append(formatted)

    return codes


def normalize_recovery_code(code):
    """Validate and normalize a recovery code."""

    if not isinstance(code, str):
        return None

    code = code.strip().upper()

    if not re.fullmatch(
        r"(?:[0-9A-F]{32}|"
        r"[0-9A-F]{8}(?:-[0-9A-F]{8}){3})",
        code,
    ):
        return None

    return code.replace("-", "")


def hash_recovery_code(user_id, code):
    """Generate an account-bound recovery code hash."""

    normalized = normalize_recovery_code(code)

    if normalized is None:
        return None

    payload = (f"FAS-RECOVERY-V1:{user_id}:{normalized}").encode("ascii")

    return hashlib.sha256(payload).digest()


def generate_totp_secret():
    """Generate a cryptographically random 160-bit secret."""

    return pyotp.random_base32()


def validate_totp_secret(secret):
    if not isinstance(secret, str) or not re.fullmatch(r"[A-Z2-7]{32}", secret):
        raise ValueError("Invalid TOTP secret.")

    return secret


def totp_provisioning_uri(secret, username):
    secret = validate_totp_secret(secret)

    return pyotp.TOTP(secret, digits=TOTP_DIGITS, interval=TOTP_INTERVAL).provisioning_uri(
        name=username, issuer_name=TOTP_ISSUER
    )


def totp_matching_step(secret, code, timestamp=None):
    """Return the matching time interval or None."""

    secret = validate_totp_secret(secret)

    if not isinstance(code, str) or not re.fullmatch(r"[0-9]{6}", code):
        return None

    authenticator = pyotp.TOTP(secret, digits=TOTP_DIGITS, interval=TOTP_INTERVAL)

    try:
        return authenticator.verify_and_get_timecode(
            code, for_time=timestamp, valid_window=TOTP_VALID_WINDOW
        )

    except pyotp.OTPVerificationError:
        return None


def protect_device_token(user_id, token):
    """Encrypt a trusted-device token using Windows DPAPI."""

    if not isinstance(token, bytes) or len(token) != 32:
        raise ValueError("Invalid device token.")

    prefix = f"FAS-DEVICE-V1:{user_id}:".encode("ascii")

    return _protect_key(prefix + token)


def unprotect_device_token(user_id, protected_token):
    """Decrypt a token and verify its account binding."""

    prefix = f"FAS-DEVICE-V1:{user_id}:".encode("ascii")

    payload = _unprotect_key(bytes(protected_token))

    if not payload.startswith(prefix):
        raise ReportAccessError("Device token belongs to another account.")

    token = payload[len(prefix) :]

    if len(token) != 32:
        raise ValueError("Invalid device token.")

    return token


def protect_totp_secret(user_id, secret):
    """Protect an account-bound secret using Windows DPAPI."""

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("Invalid account identifier.")

    secret = validate_totp_secret(secret)

    payload = TOTP_SECRET_PREFIX + str(user_id).encode("ascii") + b":" + secret.encode("ascii")

    return _protect_key(payload)


def unprotect_totp_secret(user_id, protected_secret):
    """Decrypt and verify the account binding."""

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("Invalid account identifier.")

    expected_prefix = TOTP_SECRET_PREFIX + str(user_id).encode("ascii") + b":"

    payload = _unprotect_key(bytes(protected_secret))

    if not payload.startswith(expected_prefix):
        raise ReportAccessError("TOTP credential does not belong to this account.")

    secret = payload[len(expected_prefix) :].decode("ascii")

    return validate_totp_secret(secret)


def is_encrypted_report(path) -> bool:
    report_path = Path(path)

    try:
        with report_path.open("r", encoding="ascii", errors="ignore") as source:
            return source.readline(len(MAGIC) + 32).strip() == MAGIC
    except OSError:
        return False


def _serialize_encrypted_file(protected_key: bytes, encrypted_payload: bytes) -> str:
    document = {
        "version": 1,
        "protected_key": base64.b64encode(protected_key).decode("ascii"),
        "payload": encrypted_payload.decode("ascii"),
    }

    return MAGIC + "\n" + json.dumps(document, ensure_ascii=True, separators=(",", ":")) + "\n"


def _parse_encrypted_file(encrypted_text: str) -> tuple[bytes, bytes]:
    lines = encrypted_text.splitlines()
    if not lines or lines[0].strip() != MAGIC:
        raise ReportCryptoError("This is not an encrypted Face Attribute Studio report.")
    try:
        document = json.loads("\n".join(lines[1:]))
        if not isinstance(document, dict) or document.get("version") != 1:
            raise ValueError("Unsupported envelope version")
        if not isinstance(document.get("protected_key"), str) or not isinstance(
            document.get("payload"), str
        ):
            raise ValueError("Invalid key or payload type")
        protected_key = base64.b64decode(document["protected_key"], validate=True)
        encrypted_payload = document["payload"].encode("ascii")
        if not protected_key or not encrypted_payload:
            raise ValueError("Empty key or payload")
    except (ValueError, TypeError, UnicodeError) as error:
        raise ReportCryptoError("The encrypted report structure is invalid.") from error
    return protected_key, encrypted_payload


def encrypt_report_payload(
    report_text: str, report_data: dict[str, Any], destination, *, create_only=False
) -> str:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "format": "face-attribute-report",
        "version": 1,
        "text": str(report_text),
        "data": report_data,
    }
    plaintext = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    report_key = Fernet.generate_key()
    protected_key = _protect_key(report_key)
    encrypted_payload = Fernet(report_key).encrypt(plaintext)

    encrypted_text = _serialize_encrypted_file(protected_key, encrypted_payload)

    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="ascii",
            newline="\n",
            dir=destination.parent,
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(encrypted_text)  # Only ciphertext ever reaches this temporary file.
            output.flush()
            os.fsync(output.fileno())
        if not create_only:
            temporary.replace(destination)
        elif os.name == "nt":
            # On Windows rename publishes the completed file but refuses to replace.
            temporary.rename(destination)
        else:
            # POSIX rename would replace; link atomically requires a new name.
            os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return str(destination)


def decrypt_report_payload(source) -> tuple[dict[str, Any], str]:
    try:
        encrypted_text = Path(source).read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise ReportCryptoError(f"Could not read encrypted report: {error}") from error
    protected_key, encrypted_payload = _parse_encrypted_file(encrypted_text)
    report_key = _unprotect_key(protected_key)
    try:
        plaintext = Fernet(report_key).decrypt(encrypted_payload)
    except (InvalidToken, ValueError) as error:
        raise ReportCryptoError("The encrypted report is damaged or has been modified.") from error
    try:
        payload = json.loads(plaintext.decode("utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("format") != "face-attribute-report"
            or payload.get("version") != 1
        ):
            raise ValueError("Unsupported payload format or version")
        data, text = payload.get("data"), payload.get("text")
        if not isinstance(data, dict) or not isinstance(text, str):
            raise ValueError("Invalid structured data or text")
    except (ValueError, UnicodeError) as error:
        raise ReportCryptoError("The decrypted report payload is invalid.") from error
    return data, text


def encrypt_text_file(source, destination=None) -> str:
    source = Path(source)
    destination = (
        Path(destination)
        if destination
        else source.with_name(source.stem + "_encrypted" + source.suffix)
    )

    report_text = source.read_text(encoding="utf-8")
    return encrypt_report_payload(
        report_text,
        {"schema_version": 1, "source_name": source.name, "people": [], "summary": {}},
        destination,
    )


def decrypt_text_file(source, destination=None):
    _data, report_text = decrypt_report_payload(source)

    if destination is None:
        return report_text

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report_text, encoding="utf-8")
    return str(destination)


def _main():
    parser = argparse.ArgumentParser(
        description=(
            "Encrypt or decrypt Face Attribute Studio TXT reports "
            "without a password. Windows DPAPI unlocks reports for "
            "the same Windows user automatically."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    encrypt_parser = subparsers.add_parser("encrypt")
    encrypt_parser.add_argument("source")
    encrypt_parser.add_argument("destination", nargs="?")

    decrypt_parser = subparsers.add_parser("decrypt")
    decrypt_parser.add_argument("source")
    decrypt_parser.add_argument("destination", nargs="?")

    arguments = parser.parse_args()

    if arguments.command == "encrypt":
        result = encrypt_text_file(arguments.source, arguments.destination)
        print(f"Encrypted TXT report: {result}")
        return

    result = decrypt_text_file(arguments.source, arguments.destination)

    if arguments.destination:
        print(f"Decrypted TXT report: {result}")
    else:
        print(result)


WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011


@dataclass(frozen=True)
class ProtectionResult:
    success: bool
    mode: str
    message: str
    error_code: int = 0


# Protection is enabled whenever the application starts. The current state is
# shared by every registered top-level window in this Python process.
_protection_enabled = True
_registered_windows: list[weakref.ReferenceType[Any]] = []
_registered_window_ids: set[int] = set()


def is_protection_enabled() -> bool:
    """Return the capture-protection state selected for the application."""
    return _protection_enabled


def _forget_window(window_id: int) -> None:
    _registered_window_ids.discard(window_id)


def _register_window(widget) -> None:
    """Remember a Qt top-level window so later state changes reach it."""
    window_id = id(widget)

    if window_id in _registered_window_ids:
        return

    try:
        window_reference = weakref.ref(
            widget, lambda _reference, saved_id=window_id: _forget_window(saved_id)
        )
    except TypeError:
        return

    _registered_window_ids.add(window_id)
    _registered_windows.append(window_reference)

    # A PyQt wrapper can remain alive briefly after the underlying C++ widget
    # has been deleted. Removing it when QObject.destroyed fires prevents a
    # stale result from making a later application-wide toggle look like it
    # failed.
    try:
        widget.destroyed.connect(lambda _object=None, saved_id=window_id: _forget_window(saved_id))
    except Exception:
        pass


def _live_registered_windows():
    global _registered_windows

    live_references = []
    live_widgets = []

    for window_reference in _registered_windows:
        widget = window_reference()

        if widget is None:
            continue

        if id(widget) not in _registered_window_ids:
            continue

        live_references.append(window_reference)
        live_widgets.append(widget)

    _registered_windows = live_references
    return live_widgets


def _get_user32():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    user32.SetWindowDisplayAffinity.restype = ctypes.c_int
    return user32


def _window_handle(widget) -> int:
    return int(widget.winId())


def _enable_window_protection(widget) -> ProtectionResult:
    """
    Apply Windows display-affinity capture protection to one top-level window.

    Windows 10 version 2004 and newer support WDA_EXCLUDEFROMCAPTURE.
    Older compatible systems may fall back to WDA_MONITOR.
    """
    if os.name != "nt":
        return ProtectionResult(
            False, "unsupported", "Screen-capture protection is available only on Windows."
        )

    try:
        window_handle = _window_handle(widget)
    except Exception as error:
        return ProtectionResult(
            False, "failed", f"Could not obtain the native window handle: {error}"
        )

    try:
        user32 = _get_user32()
        ctypes.set_last_error(0)

        if user32.SetWindowDisplayAffinity(ctypes.c_void_p(window_handle), WDA_EXCLUDEFROMCAPTURE):
            return ProtectionResult(True, "exclude", "Protected with WDA_EXCLUDEFROMCAPTURE.")

        first_error = ctypes.get_last_error()
        ctypes.set_last_error(0)

        if user32.SetWindowDisplayAffinity(ctypes.c_void_p(window_handle), WDA_MONITOR):
            return ProtectionResult(
                True,
                "monitor",
                (
                    "Protected with the WDA_MONITOR fallback. "
                    "Some capture tools may display a black window."
                ),
            )

        final_error = ctypes.get_last_error() or first_error
        return ProtectionResult(
            False,
            "failed",
            (f"Windows rejected display-affinity protection. Win32 error: {final_error}."),
            final_error,
        )

    except Exception as error:
        return ProtectionResult(
            False, "failed", f"Could not enable Windows capture protection: {error}"
        )


def remove_window_protection(widget) -> ProtectionResult:
    """Apply WDA_NONE to one Qt top-level window."""
    if os.name != "nt":
        return ProtectionResult(
            False, "unsupported", "Screen-capture protection is available only on Windows."
        )

    try:
        user32 = _get_user32()
        ctypes.set_last_error(0)
        success = bool(
            user32.SetWindowDisplayAffinity(ctypes.c_void_p(_window_handle(widget)), WDA_NONE)
        )
        error_code = 0 if success else ctypes.get_last_error()
        return ProtectionResult(
            success,
            "none" if success else "failed",
            (
                "Capture protection removed."
                if success
                else (f"Could not remove capture protection. Win32 error: {error_code}.")
            ),
            error_code,
        )
    except Exception as error:
        return ProtectionResult(False, "failed", f"Could not remove capture protection: {error}")


def protect_window(widget) -> ProtectionResult:
    """
    Register a top-level Qt window and apply the current application setting.

    The name is kept for compatibility with the existing GUI modules. When the
    user has disabled protection, this function registers the new window and
    applies WDA_NONE instead of enabling display affinity.
    """
    _register_window(widget)

    if _protection_enabled:
        return _enable_window_protection(widget)

    return remove_window_protection(widget)


def set_protection_enabled(enabled: bool) -> ProtectionResult:
    """
    Change the shared setting and apply it to every registered open window.

    New windows inherit this setting the next time protect_window(window) is
    called from their showEvent handler.
    """
    global _protection_enabled
    _protection_enabled = bool(enabled)

    results = []

    for widget in _live_registered_windows():
        result = (
            _enable_window_protection(widget)
            if _protection_enabled
            else remove_window_protection(widget)
        )
        results.append(result)
        updater = getattr(widget, "_update_screen_protection_status", None)
        if callable(updater):
            try:
                updater(result)
            except (RuntimeError, AttributeError):
                logging.getLogger(__name__).warning(
                    "Updating window protection status failed", exc_info=True
                )

    if not results:
        return ProtectionResult(
            True,
            "enabled" if _protection_enabled else "none",
            (
                "Screen-capture protection enabled."
                if _protection_enabled
                else "Screen-capture protection disabled."
            ),
        )

    failed = [result for result in results if not result.success]

    if failed:
        first_failure = failed[0]
        return ProtectionResult(
            False,
            "failed",
            (
                f"The setting changed, but {len(failed)} of "
                f"{len(results)} registered windows could not be updated. "
                f"{first_failure.message}"
            ),
            first_failure.error_code,
        )

    if not _protection_enabled:
        return ProtectionResult(
            True, "none", f"Capture protection removed from {len(results)} window(s)."
        )

    used_monitor_fallback = any(result.mode == "monitor" for result in results)
    return ProtectionResult(
        True,
        "monitor" if used_monitor_fallback else "exclude",
        (
            f"Capture protection enabled for {len(results)} window(s)."
            + (
                " At least one window used the WDA_MONITOR fallback."
                if used_monitor_fallback
                else ""
            )
        ),
    )


def install_window_protection(application):
    """Also register Qt dialogs, not just the three main application windows."""
    from PyQt6.QtCore import QEvent, QObject
    from PyQt6.QtWidgets import QWidget

    class WindowProtectionFilter(QObject):
        def eventFilter(self, watched, event):
            if (
                event.type() == QEvent.Type.Show
                and isinstance(watched, QWidget)
                and watched.isWindow()
            ):
                result = protect_window(watched)
                if not result.success:
                    logging.getLogger(__name__).warning("Capture protection: %s", result.message)
            return False

    window_filter = WindowProtectionFilter(application)
    application.installEventFilter(window_filter)
    application._fas_protection_filter = window_filter
    return window_filter


if __name__ == "__main__":
    _main()
