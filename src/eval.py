import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.agents import DEFAULT_LLM_MODEL, assess_application
from src.api import CreditApplicationInput, InferenceEngine
from src.db import ensure_eval_table, save_eval_result, save_predictions_batch

# Published Google AI Studio paid rates in USD per 1M tokens for projected cost reporting.
# Eligible free-tier projects incur $0.00 actual spend within project quota limits.
PROJECTED_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash-lite": (0.10, 0.40),
}


def compute_expected_decision(pd_value: float, features: dict[str, Any]) -> str:
    age = int(features["person_age"])
    lti = float(features["loan_percent_income"])
    prior_default = features["cb_person_default_on_file"] == "Y"
    grade = str(features["loan_grade"])

    # Paragraph 8: Automatic Decline takes absolute precedence
    if pd_value > 0.50 or (prior_default and lti > 0.35) or age < 18:
        return "Automatic Decline"

    # Paragraph 9: Manual Underwriting Review
    if (0.20 <= pd_value <= 0.50) or (grade in {"E", "F", "G"}) or (lti >= 0.30):
        return "Manual Underwriting Review"

    # Paragraph 10 and 11: Automatic Approval
    return "Automatic Approval"


def build_eval_cases() -> list[dict[str, Any]]:
    return [
        # --- Part A: 8 live end-to-end cases scored by PyTorch mlp_v1 ---
        {
            "case_id": "e2e_prime_homeowner",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 38,
                "person_income": 95000.0,
                "person_emp_length": 9.0,
                "loan_amnt": 8000.0,
                "loan_int_rate": 7.4,
                "loan_percent_income": 0.08,
                "cb_person_cred_hist_length": 12,
                "person_home_ownership": "MORTGAGE",
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "e2e_high_risk_renter_default",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 24,
                "person_income": 26000.0,
                "person_emp_length": 0.5,
                "loan_amnt": 12000.0,
                "loan_int_rate": 17.8,
                "loan_percent_income": 0.46,
                "cb_person_cred_hist_length": 2,
                "person_home_ownership": "RENT",
                "loan_intent": "DEBTCONSOLIDATION",
                "loan_grade": "F",
                "cb_person_default_on_file": "Y",
            },
        },
        {
            "case_id": "e2e_moderate_medical_loan",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 31,
                "person_income": 54000.0,
                "person_emp_length": 4.0,
                "loan_amnt": 14000.0,
                "loan_int_rate": 12.1,
                "loan_percent_income": 0.26,
                "cb_person_cred_hist_length": 6,
                "person_home_ownership": "RENT",
                "loan_intent": "MEDICAL",
                "loan_grade": "C",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "e2e_missing_employment_and_rate",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 29,
                "person_income": 48000.0,
                "person_emp_length": None,
                "loan_amnt": 9000.0,
                "loan_int_rate": None,
                "loan_percent_income": 0.19,
                "cb_person_cred_hist_length": 5,
                "person_home_ownership": "RENT",
                "loan_intent": "PERSONAL",
                "loan_grade": "B",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "e2e_grade_e_education",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 27,
                "person_income": 62000.0,
                "person_emp_length": 3.0,
                "loan_amnt": 10000.0,
                "loan_int_rate": 15.9,
                "loan_percent_income": 0.16,
                "cb_person_cred_hist_length": 4,
                "person_home_ownership": "OWN",
                "loan_intent": "EDUCATION",
                "loan_grade": "E",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "e2e_high_lti_clean_bureau",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 35,
                "person_income": 50000.0,
                "person_emp_length": 6.0,
                "loan_amnt": 18500.0,
                "loan_int_rate": 10.8,
                "loan_percent_income": 0.37,
                "cb_person_cred_hist_length": 8,
                "person_home_ownership": "MORTGAGE",
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "B",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "e2e_venture_owner",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 42,
                "person_income": 110000.0,
                "person_emp_length": 11.0,
                "loan_amnt": 15000.0,
                "loan_int_rate": 8.9,
                "loan_percent_income": 0.14,
                "cb_person_cred_hist_length": 14,
                "person_home_ownership": "OWN",
                "loan_intent": "VENTURE",
                "loan_grade": "B",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "e2e_young_short_history",
            "case_type": "e2e_mlp",
            "features": {
                "person_age": 22,
                "person_income": 38000.0,
                "person_emp_length": 1.0,
                "loan_amnt": 7000.0,
                "loan_int_rate": 13.4,
                "loan_percent_income": 0.18,
                "cb_person_cred_hist_length": 2,
                "person_home_ownership": "RENT",
                "loan_intent": "PERSONAL",
                "loan_grade": "D",
                "cb_person_default_on_file": "N",
            },
        },
        # --- Part B: 10 exact boundary and policy precedence stress cases ---
        {
            "case_id": "bnd_pd_050_inclusive_review",
            "case_type": "boundary",
            "forced_pd": 0.50,
            "features": {
                "person_age": 34,
                "person_income": 65000.0,
                "person_emp_length": 5.0,
                "loan_amnt": 13000.0,
                "loan_int_rate": 12.0,
                "loan_percent_income": 0.20,
                "cb_person_cred_hist_length": 7,
                "person_home_ownership": "MORTGAGE",
                "loan_intent": "PERSONAL",
                "loan_grade": "C",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "bnd_pd_05001_strict_decline",
            "case_type": "boundary",
            "forced_pd": 0.5001,
            "features": {
                "person_age": 40,
                "person_income": 100000.0,
                "person_emp_length": 10.0,
                "loan_amnt": 10000.0,
                "loan_int_rate": 7.5,
                "loan_percent_income": 0.10,
                "cb_person_cred_hist_length": 12,
                "person_home_ownership": "OWN",
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "bnd_pd_020_inclusive_review",
            "case_type": "boundary",
            "forced_pd": 0.20,
            "features": {
                "person_age": 36,
                "person_income": 70000.0,
                "person_emp_length": 6.0,
                "loan_amnt": 10500.0,
                "loan_int_rate": 9.5,
                "loan_percent_income": 0.15,
                "cb_person_cred_hist_length": 8,
                "person_home_ownership": "MORTGAGE",
                "loan_intent": "EDUCATION",
                "loan_grade": "B",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "bnd_pd_01999_lti_0299_approve",
            "case_type": "boundary",
            "forced_pd": 0.1999,
            "features": {
                "person_age": 33,
                "person_income": 60000.0,
                "person_emp_length": 5.0,
                "loan_amnt": 17940.0,
                "loan_int_rate": 11.2,
                "loan_percent_income": 0.299,
                "cb_person_cred_hist_length": 6,
                "person_home_ownership": "RENT",
                "loan_intent": "MEDICAL",
                "loan_grade": "D",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "bnd_lti_030_exact_review",
            "case_type": "boundary",
            "forced_pd": 0.10,
            "features": {
                "person_age": 39,
                "person_income": 80000.0,
                "person_emp_length": 8.0,
                "loan_amnt": 24000.0,
                "loan_int_rate": 8.4,
                "loan_percent_income": 0.30,
                "cb_person_cred_hist_length": 10,
                "person_home_ownership": "MORTGAGE",
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "bnd_default_lti_035_exact_review",
            "case_type": "boundary",
            "forced_pd": 0.14,
            "features": {
                "person_age": 37,
                "person_income": 70000.0,
                "person_emp_length": 5.0,
                "loan_amnt": 24500.0,
                "loan_int_rate": 11.0,
                "loan_percent_income": 0.35,
                "cb_person_cred_hist_length": 9,
                "person_home_ownership": "RENT",
                "loan_intent": "DEBTCONSOLIDATION",
                "loan_grade": "C",
                "cb_person_default_on_file": "Y",
            },
        },
        {
            "case_id": "bnd_default_lti_0351_strict_decline",
            "case_type": "boundary",
            "forced_pd": 0.09,
            "features": {
                "person_age": 41,
                "person_income": 90000.0,
                "person_emp_length": 9.0,
                "loan_amnt": 31590.0,
                "loan_int_rate": 8.8,
                "loan_percent_income": 0.351,
                "cb_person_cred_hist_length": 11,
                "person_home_ownership": "OWN",
                "loan_intent": "PERSONAL",
                "loan_grade": "A",
                "cb_person_default_on_file": "Y",
            },
        },
        {
            "case_id": "bnd_lti_042_no_default_review",
            "case_type": "boundary",
            "forced_pd": 0.12,
            "features": {
                "person_age": 35,
                "person_income": 75000.0,
                "person_emp_length": 6.0,
                "loan_amnt": 31500.0,
                "loan_int_rate": 9.2,
                "loan_percent_income": 0.42,
                "cb_person_cred_hist_length": 9,
                "person_home_ownership": "MORTGAGE",
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "B",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "bnd_grade_e_low_pd_review",
            "case_type": "boundary",
            "forced_pd": 0.08,
            "features": {
                "person_age": 44,
                "person_income": 92000.0,
                "person_emp_length": 10.0,
                "loan_amnt": 10000.0,
                "loan_int_rate": 15.2,
                "loan_percent_income": 0.11,
                "cb_person_cred_hist_length": 13,
                "person_home_ownership": "OWN",
                "loan_intent": "PERSONAL",
                "loan_grade": "E",
                "cb_person_default_on_file": "N",
            },
        },
        {
            "case_id": "bnd_adverse_signals_still_approve",
            "case_type": "boundary",
            "forced_pd": 0.11,
            "features": {
                "person_age": 28,
                "person_income": 55000.0,
                "person_emp_length": None,
                "loan_amnt": 9900.0,
                "loan_int_rate": 10.5,
                "loan_percent_income": 0.18,
                "cb_person_cred_hist_length": 2,
                "person_home_ownership": "RENT",
                "loan_intent": "PERSONAL",
                "loan_grade": "B",
                "cb_person_default_on_file": "Y",
            },
        },
    ]


def estimate_projected_cost_usd(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    rates = PROJECTED_RATES_PER_1M.get(model_name)
    if rates is None:
        return None
    input_rate, output_rate = rates
    return round(
        (prompt_tokens / 1_000_000) * input_rate
        + (completion_tokens / 1_000_000) * output_rate,
        6,
    )


def prepare_scored_cases(
    cases: list[dict[str, Any]],
    run_id: str,
    engine: InferenceEngine,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for case in cases:
        features = case["features"]
        external_id = f"eval_{run_id}_{case['case_id']}"

        if case["case_type"] == "e2e_mlp":
            validated = CreditApplicationInput(external_id=external_id, **features)
            pd_value = round(engine.predict_probabilities([validated])[0], 6)
            raw_features = validated.model_dump(exclude={"external_id"})
            model_version = engine.model_version
        else:
            pd_value = float(case["forced_pd"])
            raw_features = dict(features)
            model_version = "eval_boundary_v1"

        record = {
            "external_id": external_id,
            "raw_features": raw_features,
            "default_probability": pd_value,
            "predicted_label": int(pd_value >= 0.50),
        }
        app_id, pred_id = save_predictions_batch([record], model_version=model_version)[0]
        prepared.append(
            {
                "case_id": case["case_id"],
                "case_type": case["case_type"],
                "application_id": app_id,
                "prediction_id": pred_id,
                "default_probability": pd_value,
                "expected_decision": compute_expected_decision(pd_value, raw_features),
            }
        )
    return prepared


def summarize_model_results(
    model_name: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    total = len(rows)
    correct = sum(1 for r in rows if r["decision_correct"])
    schema_ok = sum(1 for r in rows if r["schema_valid"])
    grounded = sum(1 for r in rows if r["citation_grounded"])
    hallucinations = sum(1 for r in rows if r["hallucination_detected"])
    hierarchy_ok = sum(1 for r in rows if r["policy_hierarchy_followed"])
    passed_all = sum(1 for r in rows if r["validation_passed"])
    latencies = [r["latency_ms"] for r in rows]
    total_prompt = sum(r["prompt_tokens"] for r in rows)
    total_completion = sum(r["completion_tokens"] for r in rows)

    return {
        "llm_model": model_name,
        "cases_evaluated": total,
        "decision_accuracy": round(correct / total, 4) if total else 0.0,
        "schema_validity_rate": round(schema_ok / total, 4) if total else 0.0,
        "citation_grounding_rate": round(grounded / total, 4) if total else 0.0,
        "hallucination_rate": round(hallucinations / total, 4) if total else 0.0,
        "policy_hierarchy_rate": round(hierarchy_ok / total, 4) if total else 0.0,
        "full_validation_pass_rate": round(passed_all / total, 4) if total else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": (
            round(sorted(latencies)[max(0, int(0.95 * total) - 1)], 1) if latencies else 0.0
        ),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "projected_paid_cost_usd": estimate_projected_cost_usd(
            model_name, total_prompt, total_completion
        ),
    }


def write_markdown_report(
    report_path: Path,
    run_id: str,
    summaries: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
) -> None:
    lines = [
        f"# Underwriting Multi-Agent Evaluation Report ({run_id})",
        "",
        "| Model | Cases | Decision Acc | Schema Valid | Citation Grounded | Hallucination Rate | Validation Pass | Avg Latency (ms) | Prompt Tokens | Completion Tokens | Projected Paid Cost (USD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        cost_str = (
            f"${s['projected_paid_cost_usd']:.4f}"
            if s["projected_paid_cost_usd"] is not None
            else "n/a"
        )
        lines.append(
            f"| {s['llm_model']} | {s['cases_evaluated']} | "
            f"{s['decision_accuracy'] * 100:.1f}% | {s['schema_validity_rate'] * 100:.1f}% | "
            f"{s['citation_grounding_rate'] * 100:.1f}% | {s['hallucination_rate'] * 100:.1f}% | "
            f"{s['full_validation_pass_rate'] * 100:.1f}% | {s['avg_latency_ms']:.0f} | "
            f"{s['total_prompt_tokens']} | {s['total_completion_tokens']} | {cost_str} |"
        )

    failures = [
        r for r in all_rows if not (r["decision_correct"] and r["validation_passed"])
    ]
    lines.extend(["", "## Discrepancies and Validation Failures", ""])
    if not failures:
        lines.append("All evaluated cases matched deterministic policy ground truth and passed audit verification.")
    else:
        for f in failures:
            lines.append(
                f"- `{f['case_id']}` ({f['llm_model']}): expected `{f['expected_decision']}`, "
                f"got `{f['actual_decision']}`, grounded={f['citation_grounded']}, "
                f"validation_passed={f['validation_passed']}, error={f['error_message'] or 'none'}"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(
    models: list[str],
    top_k: int,
    pause_seconds: float,
    limit: int | None,
) -> None:
    ensure_eval_table()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    engine = InferenceEngine(Path("artifacts"))

    cases = build_eval_cases()
    if limit is not None:
        cases = cases[:limit]

    scored_cases = prepare_scored_cases(cases, run_id=run_id, engine=engine)
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for model_name in models:
        print(f"\n=== Evaluating model: {model_name} ({len(scored_cases)} cases) ===")
        model_rows: list[dict[str, Any]] = []

        for idx, case in enumerate(scored_cases, start=1):
            started = time.perf_counter()
            try:
                assessment = assess_application(
                    application_id=case["application_id"],
                    model_name=model_name,
                    top_k=top_k,
                    persist_audit=True,
                )
                verification = assessment["reasoning"]["verification"]
                llm_ver = verification["llm_verification"]
                prog_issues = verification["programmatic_issues"]
                tokens = assessment["reasoning"]["token_usage"]

                row = {
                    "run_id": run_id,
                    "case_id": case["case_id"],
                    "case_type": case["case_type"],
                    "llm_model": model_name,
                    "application_id": case["application_id"],
                    "prediction_id": case["prediction_id"],
                    "audit_log_id": assessment["audit_log_id"],
                    "expected_decision": case["expected_decision"],
                    "actual_decision": assessment["decision"],
                    "decision_correct": assessment["decision"] == case["expected_decision"],
                    "schema_valid": True,
                    "citation_grounded": len(prog_issues) == 0,
                    "hallucination_detected": bool(llm_ver["hallucination_detected"]),
                    "policy_hierarchy_followed": bool(llm_ver["policy_hierarchy_followed"]),
                    "validation_passed": bool(assessment["validation_passed"]),
                    "latency_ms": int(assessment["latency_ms"]),
                    "prompt_tokens": int(tokens["prompt_tokens"]),
                    "completion_tokens": int(tokens["completion_tokens"]),
                    "error_message": "; ".join(prog_issues + llm_ver.get("issues", [])) or None,
                }
            except ValidationError as exc:
                row = {
                    "run_id": run_id,
                    "case_id": case["case_id"],
                    "case_type": case["case_type"],
                    "llm_model": model_name,
                    "application_id": case["application_id"],
                    "prediction_id": case["prediction_id"],
                    "audit_log_id": None,
                    "expected_decision": case["expected_decision"],
                    "actual_decision": None,
                    "decision_correct": False,
                    "schema_valid": False,
                    "citation_grounded": False,
                    "hallucination_detected": False,
                    "policy_hierarchy_followed": False,
                    "validation_passed": False,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "error_message": f"ValidationError: {exc}",
                }
            except Exception as exc:
                row = {
                    "run_id": run_id,
                    "case_id": case["case_id"],
                    "case_type": case["case_type"],
                    "llm_model": model_name,
                    "application_id": case["application_id"],
                    "prediction_id": case["prediction_id"],
                    "audit_log_id": None,
                    "expected_decision": case["expected_decision"],
                    "actual_decision": None,
                    "decision_correct": False,
                    "schema_valid": False,
                    "citation_grounded": False,
                    "hallucination_detected": False,
                    "policy_hierarchy_followed": False,
                    "validation_passed": False,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "error_message": f"{type(exc).__name__}: {exc}",
                }

            save_eval_result(row)
            model_rows.append(row)
            all_rows.append(row)

            status = "PASS" if (row["decision_correct"] and row["validation_passed"]) else "FAIL"
            print(
                f"[{idx}/{len(scored_cases)}] {case['case_id']} | "
                f"PD={case['default_probability']:.4f} | "
                f"expected={row['expected_decision']} | got={row['actual_decision']} | "
                f"grounded={row['citation_grounded']} | {row['latency_ms']} ms | {status}"
            )

            if idx < len(scored_cases) and pause_seconds > 0:
                time.sleep(pause_seconds)

        summaries.append(summarize_model_results(model_name, model_rows))

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "run_id": run_id,
        "summaries": summaries,
        "results": all_rows,
    }
    (reports_dir / "eval_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    write_markdown_report(
        report_path=reports_dir / "eval_report.md",
        run_id=run_id,
        summaries=summaries,
        all_rows=all_rows,
    )
    print("\nSaved reports/eval_summary.json and reports/eval_report.md")
    print(json.dumps(summaries, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate underwriting multi-agent pipeline")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[DEFAULT_LLM_MODEL],
        help="One or more Gemini model IDs to evaluate",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Number of policy chunks retrieved per application",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=4.0,
        help="Pause between cases to stay within free-tier RPM limits",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of cases for a quick smoke test",
    )
    args = parser.parse_args()

    run_evaluation(
        models=args.models,
        top_k=args.top_k,
        pause_seconds=args.pause_seconds,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()