"""SQLite store. Videos are never stored: only links/paths, derived skeletons and numbers."""
import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "movement.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS athletes (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    height_m REAL, reach_m REAL, weight_kg REAL,
    stance TEXT,                       -- orthodox | southpaw
    style_tags TEXT,                   -- JSON list, e.g. ["peekaboo"]
    is_me INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,              -- URL or local path (video itself is not kept)
    t_start REAL, t_end REAL,          -- segment within the source, seconds
    fps REAL, width INTEGER, height INTEGER, n_frames INTEGER,
    license TEXT, notes TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS shots (    -- continuous camera shots after cut detection
    id INTEGER PRIMARY KEY,
    clip_id INTEGER REFERENCES clips(id),
    frame_start INTEGER, frame_end INTEGER,
    time_base TEXT DEFAULT 'unknown',  -- realtime | slowmo | unknown
    slowmo_factor REAL,
    time_base_confirmed_by TEXT        -- auto | user | claude
);
CREATE TABLE IF NOT EXISTS tracks (   -- one person within a clip
    id INTEGER PRIMARY KEY,
    clip_id INTEGER REFERENCES clips(id),
    tracker_id INTEGER,
    role TEXT,                         -- athlete | opponent | ignore
    athlete_id INTEGER REFERENCES athletes(id),
    skeleton_file TEXT,                -- .npz with 2D + 3D keypoints per frame
    mean_conf REAL
);
CREATE TABLE IF NOT EXISTS events (   -- atomic actions: one punch, slip, step...
    id INTEGER PRIMARY KEY,
    track_id INTEGER REFERENCES tracks(id),
    kind TEXT,                         -- punch | defense | footwork
    label TEXT,                        -- jab | cross | lead_hook | ... (see movements/boxing/actions.yaml)
    token TEXT,                        -- boxing number system: 1..6, plus S (slip), R (roll) ...
    hand TEXT,                         -- lead | rear
    target TEXT,                       -- head | body | unknown
    frame_start INTEGER, frame_peak INTEGER, frame_end INTEGER,
    t_start REAL, t_peak REAL, t_end REAL,
    descriptor TEXT,                   -- JSON: body-relative features used by the classifier
    confidence REAL,
    label_source TEXT DEFAULT 'rules', -- rules | knn | claude | user
    quality_flags TEXT                 -- JSON list
);
CREATE TABLE IF NOT EXISTS parameters (  -- one value per event per metric
    event_id INTEGER REFERENCES events(id),
    name TEXT, value REAL, unit TEXT, err REAL,
    PRIMARY KEY (event_id, name)
);
CREATE TABLE IF NOT EXISTS sequences (  -- combinations found in the token stream
    id INTEGER PRIMARY KEY,
    track_id INTEGER REFERENCES tracks(id),
    tokens TEXT,                       -- e.g. "1-2-3"
    event_ids TEXT,                    -- JSON list
    gaps_ms TEXT,                      -- JSON list
    t_start REAL, t_end REAL
);
CREATE TABLE IF NOT EXISTS interactions (  -- opponent action -> athlete reaction
    id INTEGER PRIMARY KEY,
    action_event_id INTEGER REFERENCES events(id),
    reaction_event_id INTEGER REFERENCES events(id),
    latency_ms REAL, distance_reach REAL
);
"""


def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def insert(con, table, **row):
    row = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()}
    cols = ",".join(row)
    q = ",".join("?" * len(row))
    cur = con.execute(f"INSERT INTO {table} ({cols}) VALUES ({q})", list(row.values()))
    return cur.lastrowid
