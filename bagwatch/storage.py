"""Persistent event records and archived uploads for a local installation."""
import os
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(
    os.environ.get("BAGWATCH_DATA", ROOT / "data")
).expanduser().resolve()

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    recording TEXT,
    captured_at TEXT NOT NULL,
    offset_seconds REAL,
    label TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    person_id INTEGER,
    confidence REAL NOT NULL,
    alert INTEGER NOT NULL,
    snapshot BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS events_date ON events(captured_at);
"""


class Store:
    def __init__(self, directory=DATA):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        self.recordings = self.directory / "recordings"
        self.recordings.mkdir(exist_ok=True)

        self.db = self.directory / "events.sqlite3"

        with closing(self.connect()) as conn, conn:
            conn.executescript(SCHEMA)

    def connect(self):
        conn = sqlite3.connect(self.db, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, rows):
        with closing(self.connect()) as conn, conn:
            conn.executemany(
                """
                INSERT INTO events (source, recording, captured_at, offset_seconds,
                                    label, track_id, person_id, confidence, alert, snapshot)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def gallery(
        self,
        start,
        end,
        labels=None,
        person_number=None,
        alerts=False,
        page=0,
        size=12,
    ):
        where = [
            "captured_at >= ?",
            "captured_at < ?",
        ]

        params = [start, end]

        if labels is not None:
            if not labels:
                return []

            where.append(
                "label IN (" + ", ".join("?" for _ in labels) + ")"
            )
            params.extend(labels)

        if person_number is not None:
            where.append(
                """
                CASE
                    WHEN label IN ('person', 'person_face')
                    THEN track_id
                    ELSE person_id
                END = ?
                """
            )
            params.append(person_number)

        if labels is None or "person_face" in labels or "person" in labels:
            where.append(
                """
                (
                    label NOT IN ('person', 'person_face')
                    OR id = (
                        SELECT e2.id
                        FROM events e2
                        WHERE e2.label = events.label
                            AND e2.track_id = events.track_id
                            AND e2.captured_at >= ?
                            AND e2.captured_at < ?
                        ORDER BY e2.captured_at ASC, e2.id ASC
                        LIMIT 1
                    )
                )
                """
            )
            params.extend([start, end])

        if alerts:
            where.append("alert = 1")

        with closing(self.connect()) as conn:
            return conn.execute(
                "SELECT * FROM events WHERE "
                + " AND ".join(where)
                + " ORDER BY captured_at DESC, id DESC LIMIT ? OFFSET ?",
                (*params, size, page * size),
            ).fetchall()

    def person_events(self, start, end, person_number, label):
        with closing(self.connect()) as conn:
            return conn.execute(
                """
                SELECT *
                FROM events
                WHERE label = ?
                    AND track_id = ?
                    AND captured_at >= ?
                    AND captured_at < ?
                ORDER BY captured_at ASC, id ASC
                """,
                (label, person_number, start, end),
            ).fetchall()

    def person_numbers(
        self,
        start,
        end,
        labels=None,
        alerts=False,
    ):
        where = [
            "captured_at >= ?",
            "captured_at < ?",
        ]

        params = [start, end]

        if labels is not None:
            if not labels:
                return []

            where.append(
                "label IN (" + ", ".join("?" for _ in labels) + ")"
            )
            params.extend(labels)

        if alerts:
            where.append("alert = 1")

        expression = """
            CASE
                WHEN label IN ('person', 'person_face')
                THEN track_id
                ELSE person_id
            END
        """

        with closing(self.connect()) as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT {expression} AS person_number
                FROM events
                WHERE {" AND ".join(where)}
                    AND {expression} IS NOT NULL
                ORDER BY person_number
                """,
                params,
            ).fetchall()

        return [row["person_number"] for row in rows]

    def get(self, event_id):
        with closing(self.connect()) as conn:
            return conn.execute(
                "SELECT * FROM events WHERE id = ?",
                (event_id,),
            ).fetchone()