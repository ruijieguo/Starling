-- Cursor survives scheduler recreation; bucket identities include consolidated
-- rows so op_compress cannot shift the remaining candidates toward old rows.
ALTER TABLE replay_scheduler_state ADD COLUMN sample_cursor INTEGER NOT NULL DEFAULT 0;
