import argparse
import json
import os
import time
from typing import Any, Literal, TypeVar

from dotenv import load_dotenv
from openai import AuthenticationError, NotFoundError, OpenAI, RateLimitError
from pydantic import BaseModel, Field

from src.db import (
    get_application_with_prediction,
    get_portfolio_summary,
    save_audit_log,
)
from src.rag import get_gemini_client, retrieve_relevant_chunks

load_dotenv()

DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
TModel = TypeVar("TModel", bound=BaseModel)


class PolicyCitation(BaseModel):
    chunk_id: int
    document_name: str
    page_number: int | None = None
    quote: str = Field(min_length=10)


class UnderwritingDecision(BaseModel):
    decision: Literal[
        "Automatic Decline",
        "Manual Underwriting Review",
        "Automatic Approval",
    ]
    triggered_rules: list[str] = Field(min_length=1)
    adverse_risk_signals: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=20)
    citations: list[PolicyCitation] = Field(min_length=1)


class VerificationResult(BaseModel):
    passed: bool
    hallucination_detected: bool
    policy_hierarchy_followed: bool
    issues: list[str] = Field(default_factory=list)


def strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def call_gemini_json(
    client: OpenAI,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    schema: type[TModel],
) -> tuple[TModel, dict[str, int]]:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content or ""
            parsed = schema.model_validate_json(strip_json_fences(content))
            usage = {
                "prompt_tokens": int(getattr(response.usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(response.usage, "completion_tokens", 0) or 0),
            }
            return parsed, usage
        except RateLimitError as exc:
            last_error = exc
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
        except (NotFoundError, AuthenticationError):
            raise
        except Exception as exc:
            last_error = exc
            if attempt == 3:
                raise
            time.sleep(1.0)
    raise RuntimeError(f"LLM call failed after retries: {last_error}")


class QuantitativeRiskAgent:
    def analyze(self, application_id: int) -> dict[str, Any]:
        record = get_application_with_prediction(application_id)
        if record is None:
            raise ValueError(f"Application with id={application_id} was not found")

        portfolio = get_portfolio_summary()
        features = record["raw_features"]
        pd_value = record["default_probability"]
        lti = float(features.get("loan_percent_income", 0.0))
        prior_default = features.get("cb_person_default_on_file") == "Y"
        emp_length = features.get("person_emp_length")
        cred_hist = features.get("cb_person_cred_hist_length", 0)
        age = features.get("person_age", 0)
        grade = features.get("loan_grade", "")

        signals: list[str] = []
        if pd_value > 0.50:
            signals.append("Model PD strictly exceeds 0.50")
        elif pd_value >= 0.20:
            signals.append("Model PD is between 0.20 and 0.50 inclusive")
        if prior_default:
            signals.append("Prior historical default recorded on credit bureau file")
        if lti > 0.35:
            signals.append("Loan-to-income proportion strictly exceeds 0.35")
        elif lti >= 0.30:
            signals.append("Loan-to-income proportion is at or above 0.30")
        if grade in {"E", "F", "G"}:
            signals.append(f"High-risk internal credit grade {grade}")
        if age < 18:
            signals.append("Applicant is under 18 years of age")
        if emp_length is None:
            signals.append("Unreported employment duration")
        elif float(emp_length) < 1.0:
            signals.append("Employment tenure shorter than 1 year")
        if int(cred_hist) < 3:
            signals.append("Credit bureau history shorter than 3 years")

        return {
            "application_id": record["application_id"],
            "prediction_id": record["prediction_id"],
            "external_id": record["external_id"],
            "model_version": record["model_version"],
            "default_probability": pd_value,
            "predicted_label": record["predicted_label"],
            "raw_features": features,
            "derived_signals": signals,
            "portfolio_context": portfolio,
        }


class PolicyUnderwritingAgent:
    def __init__(self, client: OpenAI, model_name: str) -> None:
        self.client = client
        self.model_name = model_name

    def build_retrieval_query(self, quant_summary: dict[str, Any]) -> str:
        signals_text = "; ".join(quant_summary["derived_signals"]) or "standard low risk profile"
        return (
            "Unsecured consumer loan credit decision rules hierarchy Automatic Decline "
            "Manual Underwriting Review Automatic Approval thresholds for probability of default "
            "loan-to-income proportion credit grade prior default adverse risk signals. "
            f"Applicant profile signals: {signals_text}"
        )

    def decide(
        self,
        quant_summary: dict[str, Any],
        top_k: int = 6,
    ) -> tuple[UnderwritingDecision, list[dict[str, Any]], dict[str, int]]:
        query = self.build_retrieval_query(quant_summary)
        chunks = retrieve_relevant_chunks(query=query, top_k=top_k)
        if not chunks:
            raise RuntimeError("No policy chunks retrieved from pgvector")

        formatted_chunks = "\n\n".join(
            (
                f"[chunk_id={c['id']} | document={c['document_name']} | "
                f"page={c['page_number']} | similarity={c['similarity']}]\n"
                f"{c['chunk_text']}"
            )
            for c in chunks
        )

        system_prompt = (
            "You are a senior retail credit risk underwriter. "
            "Evaluate the loan application strictly using the provided quantitative summary "
            "and the retrieved policy chunks. Never invent policy thresholds or chunk IDs. "
            "Every citation quote must be copied verbatim as an exact substring from the cited chunk. "
            "Return ONLY a valid JSON object matching this exact schema:\n"
            "{\n"
            '  "decision": "Automatic Decline" | "Manual Underwriting Review" | "Automatic Approval",\n'
            '  "triggered_rules": ["string"],\n'
            '  "adverse_risk_signals": ["string"],\n'
            '  "summary": "concise audit-ready explanation referencing exact numbers and policy paragraphs",\n'
            '  "citations": [\n'
            "    {\n"
            '      "chunk_id": 123,\n'
            '      "document_name": "exact document name",\n'
            '      "page_number": 2,\n'
            '      "quote": "exact verbatim substring copied from the chunk"\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        user_prompt = (
            f"QUANTITATIVE SUMMARY:\n{json.dumps(quant_summary, indent=2)}\n\n"
            f"RETRIEVED POLICY CHUNKS:\n{formatted_chunks}"
        )

        decision, usage = call_gemini_json(
            client=self.client,
            model_name=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=UnderwritingDecision,
        )
        return decision, chunks, usage


class AuditVerifierAgent:
    def __init__(self, client: OpenAI, model_name: str) -> None:
        self.client = client
        self.model_name = model_name

    @staticmethod
    def _normalize_text(value: str) -> str:
        return " ".join(value.lower().split())

    def deterministic_check(
        self,
        decision: UnderwritingDecision,
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[str]:
        issues: list[str] = []
        chunk_map = {int(c["id"]): c for c in retrieved_chunks}

        for citation in decision.citations:
            chunk = chunk_map.get(citation.chunk_id)
            if chunk is None:
                issues.append(
                    f"Cited chunk_id={citation.chunk_id} was not in the retrieved context"
                )
                continue

            norm_quote = self._normalize_text(citation.quote)
            norm_chunk = self._normalize_text(chunk["chunk_text"])
            if norm_quote not in norm_chunk:
                issues.append(
                    f"Quote for chunk_id={citation.chunk_id} does not match retrieved text verbatim"
                )

        return issues

    def verify(
        self,
        quant_summary: dict[str, Any],
        decision: UnderwritingDecision,
        retrieved_chunks: list[dict[str, Any]],
    ) -> tuple[VerificationResult, list[str], dict[str, int]]:
        programmatic_issues = self.deterministic_check(decision, retrieved_chunks)

        formatted_chunks = "\n\n".join(
            f"[chunk_id={c['id']} | document={c['document_name']} | page={c['page_number']}]\n{c['chunk_text']}"
            for c in retrieved_chunks
        )

        system_prompt = (
            "You are an independent credit risk audit verifier. "
            "Check whether the proposed underwriting decision strictly obeys the policy precedence "
            "hierarchy in the retrieved chunks and whether every factual claim is supported by "
            "the quantitative summary and cited chunks. "
            "Return ONLY a valid JSON object matching this exact schema:\n"
            "{\n"
            '  "passed": true or false,\n'
            '  "hallucination_detected": true or false,\n'
            '  "policy_hierarchy_followed": true or false,\n'
            '  "issues": ["list of concrete issues, empty if none"]\n'
            "}"
        )

        user_prompt = (
            f"QUANTITATIVE SUMMARY:\n{json.dumps(quant_summary, indent=2)}\n\n"
            f"PROPOSED DECISION:\n{decision.model_dump_json(indent=2)}\n\n"
            f"RETRIEVED POLICY CHUNKS:\n{formatted_chunks}"
        )

        llm_verification, usage = call_gemini_json(
            client=self.client,
            model_name=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=VerificationResult,
        )
        return llm_verification, programmatic_issues, usage


def assess_application(
    application_id: int,
    model_name: str = DEFAULT_LLM_MODEL,
    top_k: int = 6,
    persist_audit: bool = True,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    client = get_gemini_client()

    quant_agent = QuantitativeRiskAgent()
    underwriting_agent = PolicyUnderwritingAgent(client=client, model_name=model_name)
    verifier_agent = AuditVerifierAgent(client=client, model_name=model_name)

    quant_summary = quant_agent.analyze(application_id)
    decision, chunks, decision_usage = underwriting_agent.decide(
        quant_summary=quant_summary,
        top_k=top_k,
    )
    llm_verification, programmatic_issues, verifier_usage = verifier_agent.verify(
        quant_summary=quant_summary,
        decision=decision,
        retrieved_chunks=chunks,
    )

    latency_ms = int((time.perf_counter() - started_at) * 1000)
    validation_passed = (
        len(programmatic_issues) == 0
        and llm_verification.passed
        and not llm_verification.hallucination_detected
        and llm_verification.policy_hierarchy_followed
    )
    cited_chunk_ids = sorted({c.chunk_id for c in decision.citations})

    reasoning_payload = {
        "underwriting_decision": decision.model_dump(),
        "verification": {
            "programmatic_issues": programmatic_issues,
            "llm_verification": llm_verification.model_dump(),
        },
        "retrieved_chunk_ids": [int(c["id"]) for c in chunks],
        "token_usage": {
            "prompt_tokens": decision_usage["prompt_tokens"] + verifier_usage["prompt_tokens"],
            "completion_tokens": (
                decision_usage["completion_tokens"] + verifier_usage["completion_tokens"]
            ),
        },
    }

    audit_log_id: int | None = None
    if persist_audit:
        audit_log_id = save_audit_log(
            application_id=quant_summary["application_id"],
            prediction_id=quant_summary["prediction_id"],
            llm_model=model_name,
            decision=decision.decision,
            reasoning=reasoning_payload,
            cited_chunk_ids=cited_chunk_ids,
            validation_passed=validation_passed,
            latency_ms=latency_ms,
        )

    return {
        "audit_log_id": audit_log_id,
        "application_id": quant_summary["application_id"],
        "prediction_id": quant_summary["prediction_id"],
        "llm_model": model_name,
        "default_probability": quant_summary["default_probability"],
        "decision": decision.decision,
        "validation_passed": validation_passed,
        "latency_ms": latency_ms,
        "cited_chunk_ids": cited_chunk_ids,
        "reasoning": reasoning_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-agent credit risk assessment")
    parser.add_argument(
        "--application-id",
        type=int,
        required=True,
        help="Application ID stored in credit_applications",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help="Gemini model name to use for underwriting and verification",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=6,
        help="Number of policy chunks to retrieve from pgvector",
    )
    args = parser.parse_args()

    result = assess_application(
        application_id=args.application_id,
        model_name=args.model,
        top_k=args.top_k,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()