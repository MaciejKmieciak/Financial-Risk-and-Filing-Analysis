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


def get_application_with_prediction(application_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    a.id,
                    a.external_id,
                    a.raw_features,
                    p.id,
                    p.model_version,
                    p.default_probability,
                    p.predicted_label
                FROM credit_applications a
                JOIN model_predictions p ON p.application_id = a.id
                WHERE a.id = %s
                ORDER BY p.created_at DESC, p.id DESC
                LIMIT 1
                """,
                (application_id,),
            )
            row = cur.fetchone()

    if row is None:
        return None

    return {
        "application_id": row[0],
        "external_id": row[1],
        "raw_features": row[2],
        "prediction_id": row[3],
        "model_version": row[4],
        "default_probability": float(row[5]),
        "predicted_label": int(row[6]),
    }


def get_portfolio_summary() -> dict[str, Any]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH latest_predictions AS (
                    SELECT DISTINCT ON (application_id)
                        default_probability
                    FROM model_predictions
                    ORDER BY application_id, created_at DESC, id DESC
                )
                SELECT
                    COUNT(*) AS total_scored,
                    COALESCE(AVG(default_probability), 0.0) AS avg_pd,
                    COALESCE(
                        AVG(CASE WHEN default_probability > 0.50 THEN 1.0 ELSE 0.0 END),
                        0.0
                    ) AS high_risk_share
                FROM latest_predictions
                """
            )
            row = cur.fetchone()

    return {
        "total_scored": int(row[0]),
        "avg_default_probability": round(float(row[1]), 4),
        "high_risk_share": round(float(row[2]), 4),
    }


def save_audit_log(
    application_id: int,
    prediction_id: int,
    llm_model: str,
    decision: str,
    reasoning: dict[str, Any],
    cited_chunk_ids: list[int],
    validation_passed: bool,
    latency_ms: int,
) -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO audit_logs (
                    application_id,
                    prediction_id,
                    llm_model,
                    decision,
                    reasoning,
                    cited_chunk_ids,
                    validation_passed,
                    latency_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    application_id,
                    prediction_id,
                    llm_model,
                    decision,
                    Jsonb(reasoning),
                    cited_chunk_ids,
                    validation_passed,
                    latency_ms,
                ),
            )
            return int(cur.fetchone()[0])


def ensure_eval_table() -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS eval_results (
                    id SERIAL PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    case_type TEXT NOT NULL,
                    llm_model TEXT NOT NULL,
                    application_id INT REFERENCES credit_applications(id),
                    prediction_id INT REFERENCES model_predictions(id),
                    audit_log_id INT REFERENCES audit_logs(id),
                    expected_decision TEXT NOT NULL,
                    actual_decision TEXT,
                    decision_correct BOOLEAN NOT NULL,
                    schema_valid BOOLEAN NOT NULL,
                    citation_grounded BOOLEAN NOT NULL,
                    hallucination_detected BOOLEAN NOT NULL,
                    policy_hierarchy_followed BOOLEAN NOT NULL,
                    validation_passed BOOLEAN NOT NULL,
                    latency_ms INT NOT NULL,
                    prompt_tokens INT NOT NULL,
                    completion_tokens INT NOT NULL,
                    error_message TEXT,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
                """
            )


def save_eval_result(record: dict[str, Any]) -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO eval_results (
                    run_id,
                    case_id,
                    case_type,
                    llm_model,
                    application_id,
                    prediction_id,
                    audit_log_id,
                    expected_decision,
                    actual_decision,
                    decision_correct,
                    schema_valid,
                    citation_grounded,
                    hallucination_detected,
                    policy_hierarchy_followed,
                    validation_passed,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    error_message
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s, %s, %s, %s
                )
                RETURNING id
                """,
                (
                    record["run_id"],
                    record["case_id"],
                    record["case_type"],
                    record["llm_model"],
                    record["application_id"],
                    record["prediction_id"],
                    record["audit_log_id"],
                    record["expected_decision"],
                    record["actual_decision"],
                    record["decision_correct"],
                    record["schema_valid"],
                    record["citation_grounded"],
                    record["hallucination_detected"],
                    record["policy_hierarchy_followed"],
                    record["validation_passed"],
                    record["latency_ms"],
                    record["prompt_tokens"],
                    record["completion_tokens"],
                    record["error_message"],
                ),
            )
            return int(cur.fetchone()[0])