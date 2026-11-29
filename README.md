This repository implements a retail credit risk scoring and policy-grounded multi-agent underwriting platform for unsecured consumer loans. The architecture enforces strict separation between quantitative risk estimation and policy interpretation. A tabular PyTorch multilayer perceptron estimates the probability of default from structured applicant features, while a three-agent workflow backed by PostgreSQL with pgvector retrieves internal credit policy and European Banking Authority guidelines, generates structured JSON underwriting decisions with verbatim citations, verifies grounding and policy hierarchy compliance, and persists complete audit trails to SQL.

The scoring model is trained on the Kaggle Credit Risk Dataset containing roughly 32,000 unsecured consumer loan applications using a stratified 70/15/15 split across training, validation, and test sets. Preprocessing relies on a scikit-learn ColumnTransformer, and the PyTorch network defined as CreditRiskMLP is trained with BCEWithLogitsLoss weighted for class imbalance. On the held-out test set, the scikit-learn Logistic Regression baseline achieves a ROC-AUC of 0.8572 and a PR-AUC of 0.6994, whereas the PyTorch CreditRiskMLP version mlp_v1 achieves a best validation ROC-AUC of 0.9190, a test ROC-AUC of 0.9079, and a test PR-AUC of 0.8418, representing a gain of 0.0507 in test ROC-AUC and 0.1424 in test PR-AUC over the linear baseline.

Operational loan applications, model predictions, policy embeddings, audit logs, and evaluation records are stored in a single PostgreSQL 16 database with the pgvector extension so relational records and vector search remain unified for SQL joins and reporting. Policy ingestion parses the Meridian Retail Bank S.A. Internal Retail Credit Risk Policy version 2.1 and the EBA/GL/2020/06 final report on loan origination and monitoring into overlapping text chunks, generates embeddings with gemini-embedding-001 truncated to 1536 dimensions through Google AI Studio via the OpenAI-compatible client, and applies L2 normalization with numpy prior to cosine similarity indexing. A FastAPI service loads the PyTorch checkpoint and fitted preprocessor at startup, validates incoming payloads with Pydantic, and exposes health, single scoring, batch scoring, and end-to-end underwriting assessment endpoints at GET /health, POST /predict, POST /predict/batch, and POST /assess.

Underwriting orchestration runs in pure Python across three sequential agents without external agent framework overhead. QuantitativeRiskAgent queries PostgreSQL for the applicant record, latest model probability of default, and aggregate portfolio metrics, then derives structured risk signals. PolicyUnderwritingAgent queries pgvector for the most relevant policy passages and calls the language model in JSON mode to produce a Pydantic-validated decision containing triggered rules, adverse risk signals, an audit summary, and verbatim citations. AuditVerifierAgent then executes two-tier verification consisting of deterministic Python checks that confirm every cited chunk identifier belongs to the retrieved context and every quote matches a whitespace-normalized and case-normalized substring of that chunk, followed by an independent language model audit verifier that checks policy precedence and factual grounding before writing the final record to the audit_logs table.

Decision logic operationalizes Paragraphs 7 through 12 of the internal credit risk policy in strict descending order of risk severity across three mutually exclusive outcomes. Under Paragraph 8, Automatic Decline takes absolute precedence whenever the model probability of default strictly exceeds 0.50, whenever the applicant has a prior historical default on the credit bureau file together with a loan-to-income proportion strictly exceeding 0.35, or whenever the applicant is under 18 years of age. Where no Paragraph 8 condition applies, Paragraph 9 mandates Manual Underwriting Review whenever the probability of default is from 0.20 to 0.50 inclusive, whenever the internal credit risk grade is E, F, or G, or whenever the loan-to-income proportion is at least 0.30. Under Paragraph 10, Automatic Approval applies only when the probability of default is strictly below 0.20, the loan-to-income proportion is strictly below 0.30, the internal credit risk grade is A, B, C, or D, and no higher-priority rule triggers. Pursuant to Paragraphs 11 and 12, supplemental adverse risk signals including a prior default when loan-to-income does not exceed 0.35, a credit bureau history shorter than 3 years, an employment tenure shorter than 1 year, or an unreported employment duration are recorded for reviewer transparency without overriding binding decision thresholds.

Automated evaluation in src/eval.py benchmarks the multi-agent pipeline across 18 test cases composed of 8 live end-to-end applications scored by mlp_v1 and 10 controlled boundary cases pinning exact probability of default and loan-to-income thresholds at 0.20, 0.30, 0.35, and 0.50 along with Grade E escalation and Paragraph 11 non-override scenarios. Evaluated on gemini-3.8-flash, the pipeline reached 100.0 percent decision accuracy across all 18 cases, 100.0 percent JSON schema validity, 100.0 percent deterministic citation grounding, 0.0 percent hallucination rate, and 100.0 percent full audit verification pass rate. Per-case outcomes, latency in milliseconds, token counts, and projected paid-tier costs are persisted to the eval_results table and exported to reports/eval_report.md and reports/eval_summary.json.

For business intelligence reporting, db/views.sql defines three flat SQL views named vw_portfolio_underwriting, vw_llm_eval_details, and vw_llm_eval_summary that extract applicant features and token usage from JSONB columns. The script src/export_bi.py seeds 200 PyTorch-scored sample loans from the Kaggle dataset, applies the reporting views in PostgreSQL, and exports the views together with model_metrics.csv into reports/bi_exports. These datasets drive the two-page Power BI Desktop workbook in reports/credit_risk_dashboard.pbix, which uses DAX measures for total applications, average probability of default, auto decline share, PD-weighted exposure, decision accuracy, citation grounding rate, hallucination rate, average latency in milliseconds, and total tokens. The first page summarizes portfolio risk and machine learning benchmarks, and the second page presents the multi-agent audit trail and evaluation metrics.

![Portfolio and ML Risk Dashboard](reports/screenshots/page1_portfolio_ml.png)

![LLM Audit and Evaluation Dashboard](reports/screenshots/page2_llm_eval.png)

The repository is organized across the following modules and supporting files,

- src/model.py and src/train.py defining the PyTorch CreditRiskMLP architecture, stratified data split, preprocessing pipeline, and model training workflow;
- src/db.py providing psycopg3 and pgvector database helpers for applications, predictions, policy chunks, audit logs, and evaluation records;
- src/api.py implementing the FastAPI inference and underwriting service with startup checkpoint loading and Pydantic request validation;
- src/rag.py handling PDF text extraction, overlapping chunking, normalized 1536-dimensional Gemini embeddings, and semantic search;
- src/agents.py implementing QuantitativeRiskAgent, PolicyUnderwritingAgent, and AuditVerifierAgent together with a command-line interface;
- src/eval.py running the 18-case end-to-end and boundary evaluation suite and writing summary reports;
- src/export_bi.py seeding portfolio sample scores, applying SQL views from db/views.sql, and exporting CSV datasets to reports/bi_exports;
- db/init.sql and db/views.sql containing core PostgreSQL plus pgvector table definitions and flat reporting views;
- artifacts/ storing the trained model.pt checkpoint, fitted preprocessor.joblib transformer, and metrics.json benchmark results;
- docs/ storing the internal retail credit risk policy PDF and the EBA/GL/2020/06 regulatory report;
- reports/ storing the Power BI workbook credit_risk_dashboard.pbix, dashboard screenshots, evaluation reports, and BI CSV exports;
- container configuration files Dockerfile, .dockerignore, and docker-compose.yml deploying the CPU-only FastAPI service alongside PostgreSQL 16 with pgvector;
- tests/test_underwriting.py, tests/test_api.py, and .github/workflows/ci.yml running 18 offline unit tests via pytest and GitHub Actions CI.

To run the containerized stack locally, create a gitignored .env file in the repository root with your Google AI Studio credentials and model configuration.

```env
GEMINI_API_KEY=your_google_ai_studio_api_key
LLM_MODEL=gemini-3.8-flash
EMBEDDING_MODEL=gemini-embedding-001
```

Start PostgreSQL with pgvector and the FastAPI service using Docker Compose, verify that both containers report a running or healthy status, and check the health endpoint or open http://localhost:8000/docs for interactive OpenAPI documentation.

```bash
docker compose up --build -d
docker compose ps
curl http://localhost:8000/health
```

To execute policy ingestion, multi-agent underwriting, automated evaluation, and BI dataset exports from a local Python virtual environment, install requirements.txt and run the module entry points below.

```bash
python -m venv .venv
pip install -r requirements.txt
python -m src.rag --ingest
python -m src.agents --application-id 1
python -m src.eval
python -m src.export_bi
```

A new loan application can be scored and audited in a single HTTP request through POST /assess.

```bash
curl -X POST "http://localhost:8000/assess" \
  -H "Content-Type: application/json" \
  -d '{
    "external_id": "demo_loan_001",
    "person_age": 34,
    "person_income": 72000,
    "person_emp_length": 6,
    "loan_amnt": 12000,
    "loan_int_rate": 10.2,
    "loan_percent_income": 0.17,
    "cb_person_cred_hist_length": 8,
    "person_home_ownership": "MORTGAGE",
    "loan_intent": "HOMEIMPROVEMENT",
    "loan_grade": "B",
    "cb_person_default_on_file": "N"
  }'
```

Automated testing runs completely offline without requiring a live PostgreSQL instance or API credentials via python -m pytest -v. The 18 unit tests in tests/test_underwriting.py and tests/test_api.py verify PyTorch inference determinism, text chunking, L2 vector normalization, deterministic citation hallucination detection, all Paragraph 7 through 12 policy boundary conditions, and FastAPI Pydantic validation contracts. GitHub Actions executes this suite automatically on every push and pull request according to .github/workflows/ci.yml.