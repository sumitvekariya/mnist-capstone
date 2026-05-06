import os
from datetime import datetime, timezone

import psycopg2


def _get_db_config():
    """
    Reads PostgreSQL connection settings from environment variables.
    """
    return {
        "host": os.getenv("PGHOST", "localhost"),
        "port": int(os.getenv("PGPORT", "5432")),
        "dbname": os.getenv("PGDATABASE", "mnist"),
        "user": os.getenv("PGUSER", "postgres"),
        "password": os.getenv("PGPASSWORD", ""),
        "connect_timeout": int(os.getenv("PGCONNECT_TIMEOUT", "5")),
    }


def get_connection():
    """
    Returns a PostgreSQL connection and ensures schema exists.
    """
    conn = psycopg2.connect(**_get_db_config())
    conn.autocommit = True
    ensure_schema(conn)
    return conn


def ensure_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id SERIAL PRIMARY KEY,
                timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                predicted_digit INTEGER NOT NULL,
                true_label INTEGER NOT NULL
            );
            """
        )


def log_prediction(predicted_digit: int, true_label: int) -> datetime:
    """
    Logs a single prediction row and returns the timestamp stored in DB.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO predictions (predicted_digit, true_label)
                VALUES (%s, %s)
                RETURNING timestamp;
                """,
                (int(predicted_digit), int(true_label)),
            )
            ts = cur.fetchone()[0]
            return ts
    finally:
        conn.close()

