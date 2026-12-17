-- Fresh database reference. DatabaseManager.initialize applies upgrades to existing files.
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
