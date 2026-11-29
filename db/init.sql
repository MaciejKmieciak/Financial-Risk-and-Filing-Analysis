CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE credit_applications (
    id SERIAL PRIMARY KEY,
    external_id TEXT,
    raw_features JSONB NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE model_predictions (
    id SERIAL PRIMARY KEY,
    application_id INT NOT NULL REFERENCES credit_applications(id),
    model_version TEXT NOT NULL,
    default_probability DOUBLE PRECISION NOT NULL,
    predicted_label INT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE policy_chunks (
    id SERIAL PRIMARY KEY,
    document_name TEXT NOT NULL,
    page_number INT,
    chunk_text TEXT NOT NULL,
    embedding VECTOR(1536) NOT NULL
);

CREATE TABLE audit_logs (
    id SERIAL PRIMARY KEY,
    application_id INT NOT NULL REFERENCES credit_applications(id),
    prediction_id INT NOT NULL REFERENCES model_predictions(id),
    llm_model TEXT NOT NULL,
    decision TEXT NOT NULL,
    reasoning JSONB NOT NULL,
    cited_chunk_ids INT[],
    validation_passed BOOLEAN NOT NULL,
    latency_ms INT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);