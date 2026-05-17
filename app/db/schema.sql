-- TABLE 1: predictions
CREATE TABLE IF NOT EXISTS predictions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp          TEXT    NOT NULL,
    tenure             INTEGER NOT NULL,
    monthly_charges    REAL    NOT NULL,
    total_charges      REAL    NOT NULL,
    contract           INTEGER NOT NULL,
    internet_service   INTEGER NOT NULL,
    payment_method     INTEGER NOT NULL,
    raw_prediction     INTEGER NOT NULL,
    confidence         REAL    NOT NULL,
    confidence_level   TEXT    NOT NULL,
    final_prediction   TEXT    NOT NULL,
    drift_detected     INTEGER NOT NULL DEFAULT 0
);

-- TABLE 2: drift_events
CREATE TABLE IF NOT EXISTS drift_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT NOT NULL,
    feature    TEXT NOT NULL,
    metric     TEXT NOT NULL,
    value      REAL NOT NULL,
    threshold  REAL NOT NULL,
    request_id INTEGER
);

-- TABLE 3: contract_failures
CREATE TABLE IF NOT EXISTS contract_failures (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp      TEXT NOT NULL,
    field          TEXT NOT NULL,
    invalid_value  TEXT NOT NULL,
    error_message  TEXT NOT NULL
);

-- TABLE 4: health_log
CREATE TABLE IF NOT EXISTS health_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp      TEXT NOT NULL,
    health_score   INTEGER NOT NULL,
    failures       INTEGER NOT NULL,
    drift_events   INTEGER NOT NULL,
    low_confidence INTEGER NOT NULL,
    status         TEXT NOT NULL
)
