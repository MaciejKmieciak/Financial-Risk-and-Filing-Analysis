import os
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:localdevpassword@localhost:5432/credit_risk",
)


def get_connection() -> psycopg.Connection:
    return psycopg.connect(DATABASE_URL)


def check_db_health() -> bool:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone() is not None


def save_predictions_batch(
    records: list[dict[str, Any]],
    model_version: str,
) -> list[tuple[int, int]]:
    saved_ids: list[tuple[int, int]] = []
    with get_connection() as conn:
        with conn.cursor() as cur:
            for item in records:
                cur.execute(
                    """
                    INSERT INTO credit_applications (external_id, raw_features)
                    VALUES (%s, %s)
                    RETURNING id
                    """,
                    (item["external_id"], Jsonb(item["raw_features"])),
                )
                application_id = cur.fetchone()[0]

                cur.execute(
                    """
                    INSERT INTO model_predictions (
                        application_id,
                        model_version,
                        default_probability,
                        predicted_label
                    )
                    VALUES (%s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        application_id,
                        model_version,
                        item["default_probability"],
                        item["predicted_label"],
                    ),
                )
                prediction_id = cur.fetchone()[0]
                saved_ids.append((application_id, prediction_id))
    return saved_ids