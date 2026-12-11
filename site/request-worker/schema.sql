-- Schema for the inference-autoresearch-requests D1 database. Safe to run again (IF NOT EXISTS everywhere).
--   local:  npx wrangler d1 execute inference-autoresearch-requests --local  --file schema.sql
--   remote: npx wrangler d1 execute inference-autoresearch-requests --remote --file schema.sql

-- One row per accepted vote. A vote is one (visitor, config) pair; the visitor is a salted hash of the client
-- address (IPv6 by /64), never the address itself. Times are Unix milliseconds, UTC.
CREATE TABLE IF NOT EXISTS votes (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at  INTEGER NOT NULL,
  ip_hash     TEXT    NOT NULL,
  model       TEXT    NOT NULL,  -- as the visitor typed it
  model_key   TEXT    NOT NULL,  -- lower-cased model, the grouping key
  gpu         TEXT    NOT NULL CHECK (gpu IN ('H100', 'H200', 'B300')),
  gpu_count   INTEGER NOT NULL CHECK (gpu_count IN (1, 2, 4, 8)),
  traffic     TEXT    NOT NULL CHECK (traffic IN ('short', 'agentic', 'other')),
  note        TEXT,              -- owner-only (admin route); never in the public top list
  weights_gb  REAL,              -- from Hugging Face safetensors metadata; NULL when unknown
  fits        INTEGER,           -- 1 fits, NULL unknown (configs that do not fit are refused, not stored)
  UNIQUE (ip_hash, model_key, gpu, gpu_count, traffic)
);
CREATE INDEX IF NOT EXISTS votes_by_config  ON votes (model_key, gpu, gpu_count, traffic);
CREATE INDEX IF NOT EXISTS votes_by_ip_time ON votes (ip_hash, created_at);
CREATE INDEX IF NOT EXISTS votes_by_time    ON votes (created_at);

-- Hugging Face lookups, cached so each model is fetched at most once a day (a miss is re-checked after an hour).
CREATE TABLE IF NOT EXISTS models (
  model_key     TEXT    PRIMARY KEY,  -- lower-cased model id
  found         INTEGER NOT NULL,     -- 1 public repo, 0 not found / private
  weights_bytes INTEGER,              -- NULL when the repo has no safetensors metadata
  checked_at    INTEGER NOT NULL      -- Unix ms
);

-- Live scrubbed orchestrator-to-subagent tree snapshots pushed every 60 s by the owner workstation.
CREATE TABLE IF NOT EXISTS live_trees (
  run_id      TEXT    PRIMARY KEY,
  updated_at  INTEGER NOT NULL,
  payload     TEXT    NOT NULL
);
