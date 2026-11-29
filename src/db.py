import os
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:localdevpassword@localhost:5432/credit_risk",
)


def get_connection() -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL)
    register_vector(conn)
    return conn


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

def replace_document_chunks(
    document_name: str,
    chunks: list[dict[str, Any]],
) -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM policy_chunks WHERE document_name = %s",
                (document_name,),
            )
            for chunk in chunks:
                cur.execute(
                    """
                    INSERT INTO policy_chunks (
                        document_name,
                        page_number,
                        chunk_text,
                        embedding
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (
                        document_name,
                        chunk["page_number"],
                        chunk["chunk_text"],
                        Vector(chunk["embedding"]),
                    ),
                )
    return len(chunks)


def search_policy_chunks(
    query_embedding: list[float],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    query_vec = Vector(query_embedding)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    document_name,
                    page_number,
                    chunk_text,
                    1 - (embedding <=> %s) AS similarity
                FROM policy_chunks
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vec, query_vec, top_k),
            )
            rows = cur.fetchall()

    return [
        {
            "id": row[0],
            "document_name": row[1],
            "page_number": row[2],
            "chunk_text": row[3],
            "similarity": round(float(row[4]), 4),
        }
        for row in rows
    ]