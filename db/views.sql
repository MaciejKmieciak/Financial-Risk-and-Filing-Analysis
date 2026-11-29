CREATE OR REPLACE VIEW vw_portfolio_underwriting AS
WITH latest_predictions AS (
    SELECT DISTINCT ON (application_id)
        id AS prediction_id,
        application_id,
        model_version,
        default_probability,
        predicted_label,
        created_at AS predicted_at
    FROM model_predictions
    ORDER BY application_id, created_at DESC, id DESC
),
latest_audits AS (
    SELECT DISTINCT ON (application_id)
        id AS audit_log_id,
        application_id,
        llm_model,
        decision AS llm_decision,
        validation_passed,
        latency_ms,
        COALESCE((reasoning -> 'token_usage' ->> 'prompt_tokens')::INT, 0) AS prompt_tokens,
        COALESCE((reasoning -> 'token_usage' ->> 'completion_tokens')::INT, 0) AS completion_tokens,
        created_at AS audited_at
    FROM audit_logs
    ORDER BY application_id, created_at DESC, id DESC
)
SELECT
    a.id AS application_id,
    a.external_id,
    CASE
        WHEN p.model_version = 'eval_boundary_v1' THEN 'eval_boundary'
        WHEN a.external_id LIKE 'eval_%' THEN 'eval_e2e'
        WHEN a.external_id LIKE 'portfolio_sample_%' THEN 'portfolio_sample'
        ELSE 'api_live'
    END AS record_source,
    (a.raw_features ->> 'person_age')::INT AS person_age,
    (a.raw_features ->> 'person_income')::DOUBLE PRECISION AS person_income,
    NULLIF(a.raw_features ->> 'person_emp_length', '')::DOUBLE PRECISION AS person_emp_length,
    (a.raw_features ->> 'loan_amnt')::DOUBLE PRECISION AS loan_amnt,
    NULLIF(a.raw_features ->> 'loan_int_rate', '')::DOUBLE PRECISION AS loan_int_rate,
    (a.raw_features ->> 'loan_percent_income')::DOUBLE PRECISION AS loan_percent_income,
    (a.raw_features ->> 'cb_person_cred_hist_length')::INT AS cb_person_cred_hist_length,
    a.raw_features ->> 'person_home_ownership' AS person_home_ownership,
    a.raw_features ->> 'loan_intent' AS loan_intent,
    a.raw_features ->> 'loan_grade' AS loan_grade,
    a.raw_features ->> 'cb_person_default_on_file' AS cb_person_default_on_file,
    p.prediction_id,
    p.model_version,
    p.default_probability,
    p.predicted_label,
    CASE
        WHEN p.default_probability > 0.50 THEN 'High (>0.50)'
        WHEN p.default_probability >= 0.20 THEN 'Medium (0.20-0.50)'
        ELSE 'Low (<0.20)'
    END AS pd_risk_band,
    CASE
        WHEN p.default_probability > 0.50
            OR (
                a.raw_features ->> 'cb_person_default_on_file' = 'Y'
                AND (a.raw_features ->> 'loan_percent_income')::DOUBLE PRECISION > 0.35
            )
            OR (a.raw_features ->> 'person_age')::INT < 18
        THEN 'Automatic Decline'
        WHEN p.default_probability >= 0.20
            OR (a.raw_features ->> 'loan_grade') IN ('E', 'F', 'G')
            OR (a.raw_features ->> 'loan_percent_income')::DOUBLE PRECISION >= 0.30
        THEN 'Manual Underwriting Review'
        ELSE 'Automatic Approval'
    END AS policy_expected_decision,
    la.audit_log_id,
    la.llm_model,
    la.llm_decision,
    la.validation_passed,
    la.latency_ms,
    la.prompt_tokens,
    la.completion_tokens,
    a.created_at
FROM credit_applications a
JOIN latest_predictions p ON p.application_id = a.id
LEFT JOIN latest_audits la ON la.application_id = a.id;

CREATE OR REPLACE VIEW vw_llm_eval_details AS
SELECT
    e.id AS eval_id,
    e.run_id,
    e.case_id,
    e.case_type,
    e.llm_model,
    e.application_id,
    p.default_probability,
    a.raw_features ->> 'loan_grade' AS loan_grade,
    (a.raw_features ->> 'loan_percent_income')::DOUBLE PRECISION AS loan_percent_income,
    a.raw_features ->> 'cb_person_default_on_file' AS cb_person_default_on_file,
    e.expected_decision,
    e.actual_decision,
    e.decision_correct,
    e.schema_valid,
    e.citation_grounded,
    e.hallucination_detected,
    e.policy_hierarchy_followed,
    e.validation_passed,
    e.latency_ms,
    e.prompt_tokens,
    e.completion_tokens,
    e.prompt_tokens + e.completion_tokens AS total_tokens,
    e.error_message,
    e.created_at
FROM eval_results e
LEFT JOIN credit_applications a ON a.id = e.application_id
LEFT JOIN model_predictions p ON p.id = e.prediction_id;

CREATE OR REPLACE VIEW vw_llm_eval_summary AS
SELECT
    run_id,
    llm_model,
    case_type,
    COUNT(*) AS cases_evaluated,
    ROUND(AVG(CASE WHEN decision_correct THEN 1.0 ELSE 0.0 END), 4) AS decision_accuracy,
    ROUND(AVG(CASE WHEN schema_valid THEN 1.0 ELSE 0.0 END), 4) AS schema_validity_rate,
    ROUND(AVG(CASE WHEN citation_grounded THEN 1.0 ELSE 0.0 END), 4) AS citation_grounding_rate,
    ROUND(AVG(CASE WHEN hallucination_detected THEN 1.0 ELSE 0.0 END), 4) AS hallucination_rate,
    ROUND(AVG(CASE WHEN validation_passed THEN 1.0 ELSE 0.0 END), 4) AS validation_pass_rate,
    ROUND(AVG(latency_ms)::NUMERIC, 1) AS avg_latency_ms,
    SUM(prompt_tokens) AS total_prompt_tokens,
    SUM(completion_tokens) AS total_completion_tokens,
    SUM(prompt_tokens + completion_tokens) AS total_tokens
FROM eval_results
GROUP BY run_id, llm_model, case_type;