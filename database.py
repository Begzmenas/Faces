from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time as unix_time

from security import (
    ReportCryptoError,
    generate_recovery_codes,
    hash_recovery_code,
    protect_device_token,
    protect_totp_secret,
    totp_matching_step,
    unprotect_device_token,
    unprotect_totp_secret,
)

PBKDF2_ITERATIONS = 310_000
SALT_BYTES = 16
PASSWORD_MAX_ATTEMPTS = 5
PASSWORD_LOCKOUT_SECONDS = 300
TOTP_MAX_ATTEMPTS = 3
TOTP_LOCKOUT_SECONDS = 300
TRUSTED_DEVICE_SECONDS = 30 * 24 * 60 * 60


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    first_name TEXT NOT NULL CHECK(length(first_name) BETWEEN 1 AND 50),
    last_name TEXT NOT NULL CHECK(length(last_name) BETWEEN 1 AND 50),
    username TEXT NOT NULL UNIQUE COLLATE NOCASE
        CHECK(length(username) BETWEEN 3 AND 20),
    email TEXT NOT NULL UNIQUE COLLATE NOCASE
        CHECK(length(email) <= 254),
    password_hash BLOB NOT NULL,
    password_salt BLOB NOT NULL,
    is_approved INTEGER NOT NULL DEFAULT 1 CHECK(is_approved IN (0, 1)),
    created_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS password_attempts (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    failures INTEGER NOT NULL CHECK(failures >= 0),
    locked_until INTEGER NOT NULL CHECK(locked_until >= 0)
);

CREATE TABLE IF NOT EXISTS activity_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    event_type TEXT NOT NULL,
    event_time TEXT NOT NULL,
    details TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    incident_code TEXT NOT NULL,
    incident_time TEXT NOT NULL,
    details TEXT,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS user_totp (
    user_id INTEGER PRIMARY KEY,
    protected_secret BLOB NOT NULL,
    last_time_step INTEGER NOT NULL DEFAULT -1
        CHECK(last_time_step >= -1),
    failed_attempts INTEGER NOT NULL DEFAULT 0
        CHECK(failed_attempts >= 0),
    locked_until INTEGER NOT NULL DEFAULT 0
        CHECK(locked_until >= 0),
    enabled_at TEXT NOT NULL,
    require_totp_login INTEGER NOT NULL DEFAULT 0 CHECK(require_totp_login IN (0, 1)),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS trusted_devices (
    user_id INTEGER PRIMARY KEY,
    token_hash BLOB NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL
        CHECK(expires_at > created_at),
    FOREIGN KEY(user_id)
        REFERENCES user_totp(user_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS recovery_codes (
    user_id INTEGER NOT NULL,
    code_hash BLOB NOT NULL,
    created_at TEXT NOT NULL,
    used_at TEXT DEFAULT NULL,
    PRIMARY KEY (user_id, code_hash),
    FOREIGN KEY(user_id)
        REFERENCES user_totp(user_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    file_name TEXT NOT NULL UNIQUE,
    video_source TEXT,
    generated_at TEXT NOT NULL,
    person_count INTEGER NOT NULL DEFAULT 0,
    encrypted INTEGER NOT NULL DEFAULT 1 CHECK(encrypted IN (0, 1)),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_activity_user_time
    ON activity_logs(user_id, event_time);

CREATE INDEX IF NOT EXISTS idx_incidents_user_time
    ON incidents(user_id, incident_time);

CREATE INDEX IF NOT EXISTS idx_reports_user_time
    ON reports(user_id, generated_at);
"""


class DatabaseError(Exception):
    pass


class ReportOwnershipError(DatabaseError):
    """The filename is already registered to a different owner."""


class DuplicateUserError(DatabaseError):
    pass


class ValidationError(DatabaseError):
    pass


class TOTPRequired(DatabaseError):
    """The password is correct, but a second login factor is required."""

    def __init__(self, message, *, authenticator_only=False):
        super().__init__(message)
        self.authenticator_only = authenticator_only


class DatabaseManager:
    def __init__(self, database_path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @staticmethod
    def _timestamp():
        return datetime.now().isoformat(sep=" ", timespec="seconds")

    # Use the caller's transaction: a failed log insert must roll back its operation.
    def _insert_activity(self, connection, user_id, event, details, *, at=None):
        connection.execute(
            "INSERT INTO activity_logs (user_id, event_type, event_time, details) "
            "VALUES (?, ?, ?, ?)",
            (user_id, event, self._timestamp() if at is None else at, details),
        )

    def _insert_incident(self, connection, user_id, code, details):
        connection.execute(
            "INSERT INTO incidents (user_id, incident_code, incident_time, details) "
            "VALUES (?, ?, ?, ?)",
            (user_id, code, self._timestamp(), details),
        )

    @staticmethod
    def _delete_device_trust(connection, user_id):
        return connection.execute(
            "DELETE FROM trusted_devices WHERE user_id = ?", (user_id,)
        ).rowcount

    @contextmanager
    def _connect(self):
        # sqlite3.Connection's context manager commits but does not close it.
        connection = None
        try:
            connection = sqlite3.connect(self.database_path, timeout=15)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        except sqlite3.Error as error:
            raise DatabaseError(f"Database operation failed: {error}") from error
        finally:
            if connection is not None:
                connection.close()

    def initialize(self):
        with self._connect() as connection:
            connection.execute("PRAGMA secure_delete = ON")

            # executescript would commit an existing transaction. Start it
            # inside the script so schema setup and both drops roll back together.
            connection.executescript("BEGIN IMMEDIATE;\n" + SCHEMA_SQL)

            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(users)").fetchall()
            }

            if "secondary_password_hash" in columns:
                connection.execute(
                    """
                    ALTER TABLE users
                    DROP COLUMN secondary_password_hash
                    """
                )

            if "secondary_password_salt" in columns:
                connection.execute(
                    """
                    ALTER TABLE users
                    DROP COLUMN secondary_password_salt
                    """
                )

            # Existing accounts keep their ordinary login policy until a reset.
            if "require_totp_login" not in {
                row["name"] for row in connection.execute("PRAGMA table_info(user_totp)")
            }:
                connection.execute(
                    "ALTER TABLE user_totp ADD COLUMN require_totp_login "
                    "INTEGER NOT NULL DEFAULT 0 CHECK(require_totp_login IN (0, 1))"
                )

            violations = connection.execute("PRAGMA foreign_key_check").fetchall()

            if violations:
                raise DatabaseError("Database integrity check failed during initialization.")

    def has_users(self) -> bool:
        with self._connect() as connection:
            row = connection.execute("SELECT EXISTS(SELECT 1 FROM users) AS present").fetchone()
        return bool(row["present"])

    @staticmethod
    def _validate_name(value, label):
        value = str(value).strip()

        if not 1 <= len(value) <= 50:
            raise ValidationError(f"{label} must contain between 1 and 50 characters.")

        return value

    @staticmethod
    def _validate_username(value):
        value = str(value).strip()

        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,20}", value):
            raise ValidationError(
                "Username must contain 3–20 letters, numbers, dots, underscores or hyphens."
            )

        return value

    @staticmethod
    def _validate_email(value):
        value = str(value).strip()

        if len(value) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValidationError("Enter a valid email address.")

        return value

    @staticmethod
    def _validate_password(value, label):
        if not isinstance(value, str) or not value.strip():
            raise ValidationError(f"{label} must contain non-whitespace characters.")

        if len(value) < 8:
            raise ValidationError(f"{label} must contain at least 8 characters.")

        if len(value) > 100:
            raise ValidationError(f"{label} cannot exceed 100 characters.")

        return value

    @staticmethod
    def _hash_password(password, salt=None):
        salt = bytes(salt) if salt is not None else os.urandom(SALT_BYTES)
        digest = hashlib.pbkdf2_hmac(
            "sha256", str(password).encode("utf-8"), salt, PBKDF2_ITERATIONS
        )
        return salt, digest

    @classmethod
    def _password_matches(cls, password, salt, expected_hash):
        _salt, calculated = cls._hash_password(password, salt)
        return hmac.compare_digest(calculated, bytes(expected_hash))

    def create_user(self, *, first_name, last_name, username, email, password):
        first_name = self._validate_name(first_name, "First name")

        last_name = self._validate_name(last_name, "Last name")

        username = self._validate_username(username)

        email = self._validate_email(email)

        password = self._validate_password(password, "Password")

        password_salt, password_hash = self._hash_password(password)

        created_at = self._timestamp()

        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO users (
                        first_name,
                        last_name,
                        username,
                        email,
                        password_hash,
                        password_salt,
                        is_approved,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        first_name,
                        last_name,
                        username,
                        email,
                        sqlite3.Binary(password_hash),
                        sqlite3.Binary(password_salt),
                        created_at,
                    ),
                )

                user_id = cursor.lastrowid

                self._insert_activity(
                    connection,
                    user_id,
                    "REGISTER",
                    "Local account created and automatically approved.",
                    at=created_at,
                )

        except (DatabaseError, sqlite3.Error) as error:
            original = error.__cause__ if isinstance(error, DatabaseError) else error

            if isinstance(original, sqlite3.IntegrityError):
                message = str(original).lower()

                if "users.username" in message:
                    raise DuplicateUserError("That username is already registered.") from error

                if "users.email" in message:
                    raise DuplicateUserError("That email address is already registered.") from error

            raise DatabaseError("Could not create the user.") from error

        return self.get_user_by_id(user_id)

    def get_user_by_id(self, user_id):
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT
                    id,
                    first_name,
                    last_name,
                    username,
                    email,
                    is_approved,
                    created_at,
                    last_login_at
                FROM users
                WHERE id = ?
                """,
                (int(user_id),),
            ).fetchone()

        return dict(row) if row else None

    def get_user_by_username(self, username, *, include_credentials=False):
        columns = """
            id,
            first_name,
            last_name,
            username,
            email,
            is_approved,
            created_at,
            last_login_at
        """

        if include_credentials:
            columns += """,
                password_hash,
                password_salt
            """

        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT {columns}
                FROM users
                WHERE username = ? COLLATE NOCASE
                """,
                (str(username).strip(),),
            ).fetchone()

        return dict(row) if row else None

    def _check_primary(self, connection, user_id, password, row):
        """Share a persistent limit across primary-password prompts under BEGIN IMMEDIATE."""
        attempt = connection.execute(
            "SELECT failures, locked_until FROM password_attempts WHERE user_id = ?", (user_id,)
        ).fetchone()
        now = int(unix_time())
        if attempt and attempt["locked_until"] > now:
            return False
        if self._password_matches(password, row["password_salt"], row["password_hash"]):
            if attempt:
                connection.execute("DELETE FROM password_attempts WHERE user_id = ?", (user_id,))
            return True

        failures = (attempt["failures"] if attempt else 0) + 1
        locked_until = 0
        if failures >= PASSWORD_MAX_ATTEMPTS:
            failures, locked_until = 0, now + PASSWORD_LOCKOUT_SECONDS
        connection.execute(
            "INSERT INTO password_attempts VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET failures=excluded.failures, "
            "locked_until=excluded.locked_until",
            (user_id, failures, locked_until),
        )
        return False

    @staticmethod
    def _session_stamp(connection, user_id):
        row = connection.execute(
            "SELECT u.password_hash, t.protected_secret FROM users u "
            "LEFT JOIN user_totp t ON t.user_id=u.id "
            "WHERE u.id=? AND u.is_approved=1 AND COALESCE(t.require_totp_login,0)=0",
            (user_id,),
        ).fetchone()
        if row is None:
            return None
        return hashlib.sha256(row["password_hash"] + (row["protected_secret"] or b"")).digest()

    def _profile_grant(self, user_id, unlock_token):
        """Check token ownership. The caller must still check freshness inside its transaction."""
        grant = getattr(self, "_profile_unlock", None)
        if (
            not isinstance(user_id, int)
            or isinstance(user_id, bool)
            or user_id <= 0
            or not isinstance(unlock_token, str)
            or not grant
            or grant[0] != unlock_token
            or grant[1] != user_id
        ):
            return None
        return grant

    def _profile_current(self, connection, user_id, authorization):
        # The stamp query also requires an approved account with no pending reset login.
        stamp = self._session_stamp(connection, user_id)
        return stamp is not None and hmac.compare_digest(stamp, authorization[2])

    def session_is_current(self, user_id):
        session = getattr(self, "_login_session", None)
        if not session or session[0] != user_id:
            return False
        with self._connect() as connection:
            current = self._session_stamp(connection, user_id)
        return current is not None and hmac.compare_digest(current, session[1])

    def end_session(self):
        self._login_session = None
        self._profile_unlock = None

    def authenticate(
        self, username, password, *, totp_code=None, remember_device=False, recovery_code=None
    ):
        if (
            not isinstance(username, str)
            or not isinstance(password, str)
            or not password
            or len(password) > 100
        ):
            return None

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            row = connection.execute(
                """
                SELECT *
                FROM users
                WHERE username = ? COLLATE NOCASE
                """,
                (username.strip(),),
            ).fetchone()

            if not row or not row["is_approved"]:
                return None

            user_id = row["id"]

            if not self._check_primary(connection, user_id, password, row):
                self._insert_incident(
                    connection, user_id, "INC-AUTH-01", "Incorrect primary password."
                )

                return None

            factor = connection.execute(
                "SELECT require_totp_login FROM user_totp WHERE user_id = ?", (user_id,)
            ).fetchone()
            totp_enabled = factor is not None
            fresh_login_required = totp_enabled and factor["require_totp_login"]

            details = "Successful password login."

            if recovery_code is not None:
                if (
                    not totp_enabled
                    or fresh_login_required
                    or totp_code is not None
                    or remember_device
                ):
                    return None

                if not self._verify_recovery_code_in_transaction(
                    connection, user_id, recovery_code
                ):
                    return None

                self._delete_device_trust(connection, user_id)

                details = (
                    "Successful password and recovery-code login. Existing device trust revoked."
                )

            elif totp_enabled:
                if totp_code is None:
                    expires = self._trusted_device_expiry(connection, user_id)

                    if fresh_login_required or expires is None:
                        raise TOTPRequired(
                            "Two-factor authentication is required.",
                            authenticator_only=bool(fresh_login_required),
                        )

                    details = "Successful password and trusted-device login."

                else:
                    if not self._verify_totp_in_transaction(connection, user_id, totp_code):
                        return None

                    details = "Successful password and TOTP login."

                    if fresh_login_required:
                        connection.execute(
                            "UPDATE user_totp SET require_totp_login = 0 WHERE user_id = ?",
                            (user_id,),
                        )

                    if remember_device is True:
                        self._remember_device_in_transaction(connection, user_id)

            login_time = self._timestamp()

            connection.execute(
                """
                UPDATE users
                SET last_login_at = ?
                WHERE id = ?
                """,
                (login_time, user_id),
            )

            self._insert_activity(connection, user_id, "LOGIN", details, at=login_time)

            public_fields = (
                "id",
                "first_name",
                "last_name",
                "username",
                "email",
                "is_approved",
                "created_at",
            )

            user = {key: row[key] for key in public_fields}

            user["last_login_at"] = login_time

            stamp = self._session_stamp(connection, user_id)

        self._login_session = (user_id, stamp)
        return user

    def recovery_codes_remaining(self, user_id):
        """Return the number of unused recovery codes."""

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            return 0

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*)
                FROM recovery_codes
                WHERE user_id = ?
                  AND used_at IS NULL
                """,
                (user_id,),
            ).fetchone()

        return int(row[0])

    @staticmethod
    def _replace_recovery_codes(connection, user_id, created_at):
        """Rotate codes within the caller's already-authorized transaction."""
        codes = generate_recovery_codes()
        connection.execute("DELETE FROM recovery_codes WHERE user_id = ?", (user_id,))
        connection.executemany(
            "INSERT INTO recovery_codes (user_id, code_hash, created_at) VALUES (?, ?, ?)",
            ((user_id, hash_recovery_code(user_id, code), created_at) for code in codes),
        )
        return codes

    def regenerate_recovery_codes(self, user_id, totp_code, unlock_token):
        """
        Generate replacement recovery codes after
        password authorization and TOTP verification.
        """

        authorization = self._profile_grant(user_id, unlock_token)
        if authorization is None:
            return None

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            if not self._profile_current(connection, user_id, authorization):
                return None

            if not self._verify_totp_in_transaction(connection, user_id, totp_code):
                return None

            created_at = self._timestamp()
            codes = self._replace_recovery_codes(connection, user_id, created_at)

            self._insert_activity(
                connection,
                user_id,
                "RECOVERY_CODES_GENERATED",
                "New recovery codes generated. Previous codes invalidated.",
                at=created_at,
            )

            return codes

    def _device_token_path(self, user_id):
        directory = self.database_path.with_name(self.database_path.name + ".trusted")

        return directory / f"user_{user_id}.bin"

    def _write_device_token(self, user_id, token):
        path = self._device_token_path(user_id)

        protected = protect_device_token(user_id, token)

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = None

        try:
            with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(protected)
                temporary.flush()
                os.fsync(temporary.fileno())

            os.replace(temporary_path, path)

        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _read_device_token(self, user_id):
        try:
            path = self._device_token_path(user_id)

            with path.open("rb") as source:
                protected = source.read(16385)

            if not protected or len(protected) > 16384:
                return None

            return unprotect_device_token(user_id, protected)

        except (OSError, ValueError, ReportCryptoError):
            return None

    @staticmethod
    def _device_token_hash(token, password_hash, protected_secret):
        return hashlib.sha256(
            b"FAS-TRUST-V1:" + token + bytes(password_hash) + bytes(protected_secret)
        ).digest()

    def _remember_device_in_transaction(self, connection, user_id):
        row = connection.execute(
            """
            SELECT u.password_hash,
                   t.protected_secret
            FROM users AS u
            JOIN user_totp AS t
                ON u.id = t.user_id
            WHERE u.id = ?
              AND u.is_approved = 1
            """,
            (user_id,),
        ).fetchone()

        if row is None:
            return False

        token = secrets.token_bytes(32)

        try:
            self._write_device_token(user_id, token)

        except (OSError, ValueError, ReportCryptoError):
            return False

        token_hash = self._device_token_hash(token, row["password_hash"], row["protected_secret"])

        now = int(unix_time())
        expires = now + TRUSTED_DEVICE_SECONDS

        connection.execute(
            """
            INSERT INTO trusted_devices (
                user_id,
                token_hash,
                created_at,
                expires_at
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                token_hash = excluded.token_hash,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at
            """,
            (user_id, sqlite3.Binary(token_hash), now, expires),
        )

        self._insert_activity(
            connection, user_id, "DEVICE_TRUST_GRANTED", "Device trusted for 30 days."
        )

        return True

    def _trusted_device_expiry(self, connection, user_id):
        row = connection.execute(
            """
            SELECT d.token_hash,
                   d.expires_at,
                   u.password_hash,
                   t.protected_secret
            FROM trusted_devices AS d
            JOIN users AS u
                ON d.user_id = u.id
            JOIN user_totp AS t
                ON d.user_id = t.user_id
            WHERE d.user_id = ?
              AND u.is_approved = 1
            """,
            (user_id,),
        ).fetchone()

        if row is None:
            return None

        if row["expires_at"] <= int(unix_time()):
            return None

        token = self._read_device_token(user_id)

        if token is None:
            return None

        expected_hash = self._device_token_hash(
            token, row["password_hash"], row["protected_secret"]
        )

        if not hmac.compare_digest(expected_hash, bytes(row["token_hash"])):
            return None

        return row["expires_at"]

    def device_trust_expires(self, user_id):
        """Return the expiration of valid device trust."""

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            return None

        with self._connect() as connection:
            return self._trusted_device_expiry(connection, user_id)

    def revoke_device_trust(self, user_id, unlock_token):
        authorization = self._profile_grant(user_id, unlock_token)
        if authorization is None:
            return False

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            if not self._profile_current(connection, user_id, authorization):
                return False

            deleted = self._delete_device_trust(connection, user_id)

            if deleted:
                self._insert_activity(
                    connection,
                    user_id,
                    "DEVICE_TRUST_REVOKED",
                    "Trusted device authorization revoked.",
                )

            return True

    def replace_totp(
        self, user_id, new_secret, new_code, unlock_token, *, old_totp_code=None, recovery_code=None
    ):
        """Replace an authenticator after verifying both credentials."""

        authorization = self._profile_grant(user_id, unlock_token)
        if authorization is None:
            return None

        # Exactly one existing second factor is required.
        if (old_totp_code is None) == (recovery_code is None):
            return None

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            user = connection.execute(
                """
                SELECT u.password_hash,
                       u.is_approved
                FROM users AS u
                JOIN user_totp AS t
                    ON u.id = t.user_id
                WHERE u.id = ?
                """,
                (user_id,),
            ).fetchone()

            if (
                not user
                or not user["is_approved"]
                or not self._profile_current(connection, user_id, authorization)
            ):
                return None

            # Validate the new authenticator before
            # consuming any existing credential.
            try:
                new_step = totp_matching_step(new_secret, new_code, timestamp=int(unix_time()))

                if new_step is None:
                    return None

                protected = protect_totp_secret(user_id, new_secret)

            except ValueError:
                return None

            except ReportCryptoError as error:
                raise DatabaseError("Could not protect the new authenticator.") from error

            # Verify the existing second factor.
            if old_totp_code is not None:
                verified = self._verify_totp_in_transaction(connection, user_id, old_totp_code)

            else:
                verified = self._verify_recovery_code_in_transaction(
                    connection, user_id, recovery_code
                )

            if not verified:
                return None

            replaced_at = self._timestamp()

            # Replace the existing authenticator atomically.
            connection.execute(
                """
                UPDATE user_totp
                SET protected_secret = ?,
                    last_time_step = ?,
                    failed_attempts = 0,
                    locked_until = 0,
                    enabled_at = ?
                WHERE user_id = ?
                """,
                (sqlite3.Binary(protected), new_step, replaced_at, user_id),
            )

            # Invalidate previous trusted-device authorization.
            self._delete_device_trust(connection, user_id)

            codes = self._replace_recovery_codes(connection, user_id, replaced_at)

            self._insert_activity(
                connection,
                user_id,
                "TOTP_REPLACED",
                "Authenticator replaced. Recovery codes regenerated. Device trust revoked.",
                at=replaced_at,
            )

        self.revoke_profile_unlock(unlock_token)

        return codes

    def enable_totp(self, user_id, secret, code, unlock_token):
        """Enable TOTP after authorized setup confirmation."""

        authorization = self._profile_grant(user_id, unlock_token)
        if authorization is None:
            return False

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            if not self._profile_current(connection, user_id, authorization):
                return False

            existing = connection.execute(
                """
                SELECT 1 FROM user_totp
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

            if existing:
                return False

            try:
                step = totp_matching_step(secret, code, timestamp=int(unix_time()))

                if step is None:
                    return False

                protected = protect_totp_secret(user_id, secret)

            except ValueError:
                return False

            except ReportCryptoError as error:
                raise DatabaseError("Could not protect the TOTP credential.") from error

            connection.execute(
                """
                INSERT INTO user_totp (
                    user_id,
                    protected_secret,
                    last_time_step,
                    enabled_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (user_id, sqlite3.Binary(protected), step, self._timestamp()),
            )

            self._insert_activity(
                connection, user_id, "TOTP_ENABLED", "Authenticator enrollment confirmed."
            )

            stamp = self._session_stamp(connection, user_id)

        # The enrolling settings dialog may continue to generate recovery codes.
        self._profile_unlock = (unlock_token, user_id, stamp)
        return True

    def is_totp_enabled(self, user_id):
        """Return whether an account has a TOTP credential."""

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            return False

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM user_totp
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()

        return row is not None

    def verify_totp(self, user_id, code):
        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            return False

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            return self._verify_totp_in_transaction(connection, user_id, code)

    def _verify_recovery_code_in_transaction(self, connection, user_id, code):
        now = int(unix_time())

        row = connection.execute(
            """
            SELECT
                t.failed_attempts,
                t.locked_until,
                u.is_approved
            FROM user_totp AS t
            JOIN users AS u ON u.id = t.user_id
            WHERE t.user_id = ?
            """,
            (user_id,),
        ).fetchone()

        if not row or not row["is_approved"]:
            return False

        if row["locked_until"] > now:
            return False

        code_hash = hash_recovery_code(user_id, code)

        if code_hash is not None:
            consumed = connection.execute(
                """
                UPDATE recovery_codes
                SET used_at = ?
                WHERE user_id = ?
                  AND code_hash = ?
                  AND used_at IS NULL
                """,
                (self._timestamp(), user_id, code_hash),
            )

            if consumed.rowcount == 1:
                connection.execute(
                    """
                    UPDATE user_totp
                    SET failed_attempts = 0,
                        locked_until = 0
                    WHERE user_id = ?
                    """,
                    (user_id,),
                )

                return True

        self._record_factor_failure(
            connection,
            user_id,
            row["failed_attempts"],
            now,
            "Invalid or previously used recovery code.",
        )

        return False

    def _record_factor_failure(self, connection, user_id, failed_attempts, now, details):
        failures = failed_attempts + 1
        locked_until = 0

        if failures >= TOTP_MAX_ATTEMPTS:
            locked_until = now + TOTP_LOCKOUT_SECONDS
            failures = 0

        connection.execute(
            """
            UPDATE user_totp
            SET failed_attempts = ?,
                locked_until = ?
            WHERE user_id = ?
            """,
            (failures, locked_until, user_id),
        )

        self._insert_incident(connection, user_id, "INC-AUTH-05", details)

    def _verify_totp_in_transaction(self, connection, user_id, code):
        now = int(unix_time())

        row = connection.execute(
            """
            SELECT
                t.protected_secret,
                t.last_time_step,
                t.failed_attempts,
                t.locked_until,
                u.is_approved
            FROM user_totp AS t
            JOIN users AS u ON u.id = t.user_id
            WHERE t.user_id = ?
            """,
            (user_id,),
        ).fetchone()

        if not row or not row["is_approved"]:
            return False

        if row["locked_until"] > now:
            return False

        try:
            secret = unprotect_totp_secret(user_id, row["protected_secret"])

            step = totp_matching_step(secret, code, timestamp=now)

        except (ReportCryptoError, ValueError) as error:
            raise DatabaseError("The TOTP credential could not be verified.") from error

        if step is None or step <= row["last_time_step"]:
            self._record_factor_failure(
                connection,
                user_id,
                row["failed_attempts"],
                now,
                "Invalid or previously used TOTP code.",
            )

            return False

        updated = connection.execute(
            """
            UPDATE user_totp
            SET last_time_step = ?,
                failed_attempts = 0,
                locked_until = 0
            WHERE user_id = ?
            AND last_time_step < ?
            """,
            (step, user_id, step),
        )

        return updated.rowcount == 1

    def unlock_profile(self, user_id, password):
        """Authorize one account settings session."""

        self._profile_unlock = None

        if (
            not isinstance(user_id, int)
            or isinstance(user_id, bool)
            or user_id <= 0
            or not isinstance(password, str)
            or not password
            or len(password) > 100
        ):
            return None

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT password_hash,
                       password_salt,
                       is_approved
                FROM users
                WHERE id = ? AND NOT EXISTS (SELECT 1 FROM user_totp WHERE user_id=users.id AND require_totp_login=1)
                """,
                (user_id,),
            ).fetchone()

            if not row or not row["is_approved"]:
                return None

            if not self._check_primary(connection, user_id, password, row):
                self._insert_incident(
                    connection, user_id, "INC-AUTH-04", "Incorrect account settings password."
                )

                return None

            stamp = self._session_stamp(connection, user_id)

        token = secrets.token_urlsafe(32)
        self._profile_unlock = (token, user_id, stamp)

        return token

    def revoke_profile_unlock(self, token):
        authorization = getattr(self, "_profile_unlock", None)

        if authorization and authorization[0] == token:
            self._profile_unlock = None

    def change_email(self, user_id, new_email, totp_code, unlock_token):
        authorization = self._profile_grant(user_id, unlock_token)
        if authorization is None or not isinstance(new_email, str):
            return None

        new_email = self._validate_email(new_email)

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            user = connection.execute(
                """
                SELECT email, is_approved
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()

            if (
                not user
                or not user["is_approved"]
                or not self._profile_current(connection, user_id, authorization)
            ):
                return None

            if new_email.casefold() == user["email"].casefold():
                raise ValidationError("The new email must differ from the existing email.")

            duplicate = connection.execute(
                """
                SELECT 1
                FROM users
                WHERE email = ? COLLATE NOCASE
                  AND id != ?
                """,
                (new_email, user_id),
            ).fetchone()

            if duplicate:
                raise DuplicateUserError("That email address is already registered.")

            if not self._verify_totp_in_transaction(connection, user_id, totp_code):
                return None

            connection.execute(
                """
                UPDATE users
                SET email = ?
                WHERE id = ?
                """,
                (new_email, user_id),
            )

            self._delete_device_trust(connection, user_id)

            self._insert_activity(
                connection,
                user_id,
                "EMAIL_CHANGED",
                "Email changed after TOTP verification. Device trust revoked.",
            )

            return new_email

    def update_profile(self, user_id, *, first_name, last_name, username, unlock_token):
        """Update profile using an authorized settings session."""

        authorization = self._profile_grant(user_id, unlock_token)
        if authorization is None:
            return None

        first_name = self._validate_name(first_name, "First name")

        last_name = self._validate_name(last_name, "Last name")

        username = self._validate_username(username)

        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")

                if not self._profile_current(connection, user_id, authorization):
                    self.revoke_profile_unlock(unlock_token)
                    return None

                connection.execute(
                    """
                    UPDATE users
                    SET first_name = ?,
                        last_name = ?,
                        username = ?
                    WHERE id = ?
                    """,
                    (first_name, last_name, username, user_id),
                )

                self._insert_activity(
                    connection, user_id, "PROFILE_UPDATED", "Account information updated."
                )

                updated = connection.execute(
                    """
                    SELECT
                        id,
                        first_name,
                        last_name,
                        username,
                        email,
                        is_approved,
                        created_at,
                        last_login_at
                    FROM users
                    WHERE id = ?
                    """,
                    (user_id,),
                ).fetchone()

                return dict(updated)

        except (DatabaseError, sqlite3.IntegrityError) as error:
            original = error.__cause__ if isinstance(error, DatabaseError) else error

            if isinstance(original, sqlite3.IntegrityError):
                if "users.username" in str(original).lower():
                    raise DuplicateUserError("That username is already registered.") from error

            raise DatabaseError("Could not update account information.") from error

        except sqlite3.Error as error:
            raise DatabaseError("Could not update account information.") from error

    def recover_password(self, username, *, totp_code, recovery_code, new_password):
        """Offline reset. An enrolled account must prove both factors together."""
        if not isinstance(new_password, str):
            raise ValidationError("Enter a new primary password.")
        self._validate_password(new_password, "New password")
        if not isinstance(username, str) or not username.strip():
            return False

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT u.id, u.password_hash, u.password_salt, t.failed_attempts, t.locked_until "
                "FROM users u JOIN user_totp t ON t.user_id = u.id "
                "WHERE u.username = ? COLLATE NOCASE AND u.is_approved = 1",
                (username.strip(),),
            ).fetchone()
            now = int(unix_time())
            if row is None or row["locked_until"] > now:
                return False
            user_id = row["id"]

            # Both existing verifiers are stateful. Stage them together so a
            # half-valid pair neither uses a code nor resets the shared counter.
            connection.execute("SAVEPOINT recovery_pair")
            verified = self._verify_totp_in_transaction(connection, user_id, totp_code) and (
                self._verify_recovery_code_in_transaction(connection, user_id, recovery_code)
            )
            if not verified:
                connection.execute("ROLLBACK TO recovery_pair")
            connection.execute("RELEASE recovery_pair")
            if not verified:
                self._record_factor_failure(
                    connection,
                    user_id,
                    row["failed_attempts"],
                    now,
                    "Password recovery verification failed.",
                )
                return False

            if self._password_matches(new_password, row["password_salt"], row["password_hash"]):
                raise ValidationError("Choose a password different from the current password.")
            salt, digest = self._hash_password(new_password)
            connection.execute(
                "UPDATE users SET password_hash = ?, password_salt = ? WHERE id = ?",
                (digest, salt, user_id),
            )
            connection.execute("DELETE FROM password_attempts WHERE user_id = ?", (user_id,))
            self._delete_device_trust(connection, user_id)
            connection.execute(
                "UPDATE user_totp SET require_totp_login = 1 WHERE user_id = ?", (user_id,)
            )
            self._insert_activity(
                connection,
                user_id,
                "PASSWORD_RECOVERED",
                "Primary password reset; device trust revoked.",
            )

        # Unlocks on other manager instances are bound to the old password hash.
        authorization = getattr(self, "_profile_unlock", None)
        if authorization and authorization[1] == user_id:
            self.revoke_profile_unlock(authorization[0])
        return True

    def change_password(self, user_id, current_password, new_password, *, totp_code=None) -> bool:
        """Change the primary password after verifying the current one."""

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            return False

        if (
            not isinstance(current_password, str)
            or not current_password
            or len(current_password) > 100
        ):
            return False

        if not isinstance(new_password, str):
            raise ValidationError("Invalid new password.")

        new_password = self._validate_password(new_password, "New password")

        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")

                row = connection.execute(
                    """
                    SELECT
                        password_hash,
                        password_salt,
                        is_approved
                    FROM users
                    WHERE id = ?
                    """,
                    (user_id,),
                ).fetchone()

                if not row or not row["is_approved"]:
                    return False

                if not self._check_primary(connection, user_id, current_password, row):
                    self._insert_incident(
                        connection,
                        user_id,
                        "INC-AUTH-03",
                        "Incorrect current password during password change.",
                    )

                    return False

                if new_password == current_password:
                    raise ValidationError("The new password must differ from the current password.")

                factor = connection.execute(
                    """
                    SELECT require_totp_login
                    FROM user_totp
                    WHERE user_id = ?
                    """,
                    (user_id,),
                ).fetchone()

                if factor and factor["require_totp_login"]:
                    return False
                if factor:
                    if not self._verify_totp_in_transaction(connection, user_id, totp_code):
                        return False

                salt, password_hash = self._hash_password(new_password)

                connection.execute(
                    """
                    UPDATE users
                    SET password_hash = ?,
                        password_salt = ?
                    WHERE id = ?
                    """,
                    (sqlite3.Binary(password_hash), sqlite3.Binary(salt), user_id),
                )

                self._delete_device_trust(connection, user_id)
                self._insert_activity(
                    connection, user_id, "PASSWORD_CHANGED", "Primary password changed."
                )

                return True

        except sqlite3.Error as error:
            raise DatabaseError("Could not change the password.") from error

    def record_activity(self, user_id, event_type, details=None):
        with self._connect() as connection:
            self._insert_activity(connection, user_id, str(event_type), details)

    def record_incident(self, user_id, incident_code, details=None):
        with self._connect() as connection:
            self._insert_incident(connection, user_id, str(incident_code), details)

    def record_report(self, *, user_id, file_name, video_source, person_count, encrypted=True):
        with self._connect() as connection:
            # Generated filenames are ASCII. Reject case aliases as well: on
            # Windows a second spelling could reference the same physical file.
            filename = str(file_name)
            registered = connection.execute(
                """
                INSERT INTO reports (
                    user_id,
                    file_name,
                    video_source,
                    generated_at,
                    person_count,
                    encrypted
                )
                SELECT ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM reports
                    WHERE file_name = ? COLLATE NOCASE AND file_name <> ? COLLATE BINARY
                )
                ON CONFLICT(file_name) DO UPDATE SET
                    video_source=excluded.video_source,
                    generated_at=excluded.generated_at, person_count=excluded.person_count,
                    encrypted=excluded.encrypted
                WHERE reports.user_id IS excluded.user_id
                """,
                (
                    user_id,
                    filename,
                    str(video_source),
                    self._timestamp(),
                    int(person_count),
                    1 if encrypted else 0,
                    filename,
                    filename,
                ),
            )

            if registered.rowcount != 1:
                raise ReportOwnershipError(
                    "This report filename conflicts with an existing registration."
                )
            self._insert_activity(
                connection,
                user_id,
                "REPORT_GENERATED",
                f"Created {file_name}; identified people: {int(person_count)}.",
            )

    def authorize_report_export(self, user_id, file_name, password, totp_code):
        """Verify fresh credentials for one owned encrypted report."""
        return self._authorize_exports(user_id, (file_name,), password, totp_code, batch=False)

    def authorize_report_batch(self, user_id, file_names, password, totp_code):
        """One transaction for a fixed set of reports, not a reusable session grant."""
        return self._authorize_exports(user_id, file_names, password, totp_code, batch=True)

    def _authorize_exports(self, user_id, file_names, password, totp_code, *, batch):
        if (
            not isinstance(user_id, int)
            or isinstance(user_id, bool)
            or user_id <= 0
            or not isinstance(file_names, tuple)
            or not 1 <= len(file_names) <= 35
            or not all(isinstance(name, str) and name for name in file_names)
            or len(set(file_names)) != len(file_names)
            or not isinstance(password, str)
            or not password
            or len(password) > 100
        ):
            return False

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            if batch:
                session = getattr(self, "_login_session", None)
                stamp = self._session_stamp(connection, user_id)
                if (
                    not session
                    or session[0] != user_id
                    or stamp is None
                    or not hmac.compare_digest(stamp, session[1])
                ):
                    return False

            row = connection.execute(
                """
                SELECT
                    u.password_hash,
                    u.password_salt,
                    t.require_totp_login
                FROM users AS u
                JOIN user_totp AS t
                    ON t.user_id = u.id
                WHERE u.id = ?
                  AND u.is_approved = 1
                """,
                (user_id,),
            ).fetchone()

            if not row:
                return False

            # Password recovery requires a fresh login
            # before sensitive operations are permitted.
            if row["require_totp_login"]:
                return False

            placeholders = ",".join("?" for _ in file_names)
            reports = connection.execute(
                f"SELECT id, file_name FROM reports WHERE user_id = ? AND encrypted = 1 "
                f"AND file_name IN ({placeholders})",
                (user_id, *file_names),
            ).fetchall()
            if {r["file_name"] for r in reports} != set(file_names):
                return False

            if not self._check_primary(connection, user_id, password, row):
                self._insert_incident(
                    connection,
                    user_id,
                    "INC-EXPR-03",
                    "Incorrect primary password during report export authorization.",
                )

                return False

            if not self._verify_totp_in_transaction(connection, user_id, totp_code):
                return False

            for report in reports:
                self._insert_activity(
                    connection,
                    user_id,
                    "REPORT_EXPORT_AUTHORIZED",
                    f"Export authorized for report ID {report['id']}.",
                )

            return True

    def list_owned_reports(self, user_id, query=""):
        """Return reports belonging to the specified account."""

        if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
            return []

        query = str(query or "").strip().casefold()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    id,
                    user_id,
                    file_name,
                    video_source,
                    generated_at,
                    person_count,
                    encrypted
                FROM reports
                WHERE user_id = ? AND EXISTS (SELECT 1 FROM users WHERE id=reports.user_id AND is_approved=1)
                ORDER BY generated_at DESC, id DESC
                """,
                (user_id,),
            )
            return [
                dict(row)
                for row in rows
                if not query
                or any(
                    query in str(row[field] or "").casefold()
                    for field in ("file_name", "video_source", "generated_at")
                )
            ]

    def owned_report_info(self, user_id, file_name):
        """Check whether an account owns a particular report."""

        if (
            not isinstance(user_id, int)
            or isinstance(user_id, bool)
            or user_id <= 0
            or not isinstance(file_name, str)
            or not file_name
        ):
            return None

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT encrypted
                FROM reports
                WHERE user_id = ? AND EXISTS (SELECT 1 FROM users WHERE id=reports.user_id AND is_approved=1)
                  AND file_name = ?
                LIMIT 1
                """,
                (user_id, file_name),
            ).fetchone()

        return dict(row) if row is not None else None

    def owns_report(self, user_id, file_name):
        return self.owned_report_info(user_id, file_name) is not None
