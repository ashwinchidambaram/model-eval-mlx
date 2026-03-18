-- 001_initial.sql  --  Full schema for ollama-model-eval v0.1
-- Applied automatically by the migration runner on first startup.

CREATE TABLE IF NOT EXISTS schema_version (
    version  INTEGER NOT NULL,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS hardware_profiles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    data        JSON    NOT NULL,
    detected_at TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    model                TEXT    NOT NULL,
    model_digest         TEXT,
    suite                TEXT,
    config               JSON,
    status               TEXT    NOT NULL DEFAULT 'pending',
    current_prompt_index  INTEGER NOT NULL DEFAULT 0,
    total_prompts        INTEGER NOT NULL DEFAULT 0,
    created_at           TEXT    NOT NULL DEFAULT (datetime('now')),
    started_at           TEXT,
    completed_at         TEXT,
    error                TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               INTEGER NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
    prompt_id            TEXT,
    prompt_text          TEXT,
    category             TEXT,
    response             TEXT,
    eval_count           INTEGER,
    eval_duration        INTEGER,
    prompt_eval_count    INTEGER,
    prompt_eval_duration INTEGER,
    load_duration        INTEGER,
    total_duration       INTEGER,
    tokens_per_sec       REAL,
    ttft                 REAL,
    system_snapshot      JSON,
    timeout_flag         BOOLEAN NOT NULL DEFAULT 0,
    refusal_flag         BOOLEAN NOT NULL DEFAULT 0,
    created_at           TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS quality_scores (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id         INTEGER NOT NULL REFERENCES benchmark_results(id) ON DELETE CASCADE,
    method            TEXT,
    score             REAL,
    ci_lower          REAL,
    ci_upper          REAL,
    expected          TEXT,
    actual            TEXT,
    contamination_risk TEXT,
    judge_model       TEXT,
    judge_response    TEXT
);

CREATE TABLE IF NOT EXISTS run_scores (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            INTEGER NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
    category          TEXT,
    score             REAL,
    ci_lower          REAL,
    ci_upper          REAL,
    pass_rate         REAL,
    sample_count      INTEGER,
    coverage          REAL,
    performance_score REAL,
    overall_score     REAL
);

CREATE TABLE IF NOT EXISTS test_suites (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    description TEXT,
    config      JSON,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    updated_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS test_prompts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    suite_id        INTEGER NOT NULL REFERENCES test_suites(id) ON DELETE CASCADE,
    prompt_id       TEXT,
    category        TEXT,
    subcategory     TEXT,
    difficulty      TEXT,
    type            TEXT    NOT NULL DEFAULT 'single',
    prompt          TEXT    NOT NULL,
    expected_answer TEXT,
    scoring_method  TEXT,
    config          JSON,
    sort_order      INTEGER NOT NULL DEFAULT 0
);

-- Indices for common query patterns
CREATE INDEX IF NOT EXISTS idx_benchmark_results_run_id ON benchmark_results(run_id);
CREATE INDEX IF NOT EXISTS idx_quality_scores_result_id ON quality_scores(result_id);
CREATE INDEX IF NOT EXISTS idx_run_scores_run_id        ON run_scores(run_id);
CREATE INDEX IF NOT EXISTS idx_test_prompts_suite_id    ON test_prompts(suite_id);
CREATE INDEX IF NOT EXISTS idx_benchmark_runs_status    ON benchmark_runs(status);
CREATE INDEX IF NOT EXISTS idx_benchmark_runs_model     ON benchmark_runs(model);

-- Record this migration
INSERT INTO schema_version (version) VALUES (1);
