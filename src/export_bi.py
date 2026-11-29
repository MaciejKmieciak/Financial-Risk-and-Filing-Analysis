import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from src.api import CreditApplicationInput, InferenceEngine
from src.db import ensure_eval_table, get_connection, save_predictions_batch

ALLOWED_VIEWS = (
    "vw_portfolio_underwriting",
    "vw_llm_eval_details",
    "vw_llm_eval_summary",
)


def seed_portfolio_sample(target_count: int, dataset_path: Path) -> int:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM credit_applications WHERE external_id LIKE 'portfolio_sample_%'"
            )
            existing = int(cur.fetchone()[0])

    if existing >= target_count:
        print(f"Portfolio already contains {existing} sample rows; skipping seeding.")
        return 0

    needed = target_count - existing
    df = pd.read_csv(dataset_path)
    df = df[
        df["person_age"].between(18, 100)
        & (df["person_income"] > 0)
        & (df["loan_amnt"] > 0)
        & df["loan_percent_income"].between(0, 1)
        & df["cb_person_cred_hist_length"].between(0, 100)
        & (df["person_emp_length"].isna() | df["person_emp_length"].between(0, 60))
        & (df["loan_int_rate"].isna() | df["loan_int_rate"].between(0, 100))
    ]
    sample_df = df.sample(n=min(needed, len(df)), random_state=42).reset_index(drop=True)

    items: list[CreditApplicationInput] = []
    for idx, row in sample_df.iterrows():
        emp_len = None if pd.isna(row["person_emp_length"]) else float(row["person_emp_length"])
        int_rate = None if pd.isna(row["loan_int_rate"]) else float(row["loan_int_rate"])
        items.append(
            CreditApplicationInput(
                external_id=f"portfolio_sample_{existing + idx + 1:04d}",
                person_age=int(row["person_age"]),
                person_income=float(row["person_income"]),
                person_emp_length=emp_len,
                loan_amnt=float(row["loan_amnt"]),
                loan_int_rate=int_rate,
                loan_percent_income=float(row["loan_percent_income"]),
                cb_person_cred_hist_length=int(row["cb_person_cred_hist_length"]),
                person_home_ownership=str(row["person_home_ownership"]),
                loan_intent=str(row["loan_intent"]),
                loan_grade=str(row["loan_grade"]),
                cb_person_default_on_file=str(row["cb_person_default_on_file"]),
            )
        )

    engine = InferenceEngine(Path("artifacts"))
    probs = engine.predict_probabilities(items)
    records = [
        {
            "external_id": item.external_id,
            "raw_features": item.model_dump(exclude={"external_id"}),
            "default_probability": round(prob, 6),
            "predicted_label": int(prob >= 0.50),
        }
        for item, prob in zip(items, probs)
    ]
    save_predictions_batch(records, engine.model_version)
    print(f"Seeded {len(records)} PyTorch-scored sample applications into PostgreSQL.")
    return len(records)


def apply_sql_views(views_path: Path) -> None:
    sql_text = views_path.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]
    with get_connection() as conn:
        with conn.cursor() as cur:
            for statement in statements:
                cur.execute(statement)
    print(f"Applied {len(statements)} SQL views from {views_path}.")


def export_views_to_csv(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        with conn.cursor() as cur:
            for view_name in ALLOWED_VIEWS:
                cur.execute(f"SELECT * FROM {view_name}")
                columns = [desc[0] for desc in cur.description]
                rows = cur.fetchall()
                csv_path = output_dir / f"{view_name}.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(columns)
                    writer.writerows(rows)
                print(f"Exported {len(rows)} rows to {csv_path}")


def export_model_metrics(metrics_path: Path, output_dir: Path) -> None:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = [
        {
            "model_name": "Logistic Regression Baseline",
            "test_roc_auc": metrics["baseline_logistic_regression"]["test_roc_auc"],
            "test_pr_auc": metrics["baseline_logistic_regression"]["test_pr_auc"],
        },
        {
            "model_name": "PyTorch MLP (mlp_v1)",
            "test_roc_auc": metrics["pytorch_mlp"]["test_roc_auc"],
            "test_pr_auc": metrics["pytorch_mlp"]["test_pr_auc"],
        },
    ]
    csv_path = output_dir / "model_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model_name", "test_roc_auc", "test_pr_auc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported model benchmark metrics to {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create SQL reporting views and export BI datasets")
    parser.add_argument(
        "--seed-portfolio",
        type=int,
        default=200,
        help="Ensure at least this many PyTorch-scored sample loans exist for BI charts",
    )
    args = parser.parse_args()

    ensure_eval_table()
    if args.seed_portfolio > 0:
        seed_portfolio_sample(args.seed_portfolio, Path("data/credit_risk_dataset.csv"))
    apply_sql_views(Path("db/views.sql"))
    output_dir = Path("reports/bi_exports")
    export_views_to_csv(output_dir)
    export_model_metrics(Path("artifacts/metrics.json"), output_dir)


if __name__ == "__main__":
    main()