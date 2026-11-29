import math

import pytest
import torch

from src.agents import (
    AuditVerifierAgent,
    PolicyCitation,
    UnderwritingDecision,
    strip_json_fences,
)
from src.eval import compute_expected_decision
from src.model import CreditRiskMLP
from src.rag import chunk_text, normalize_vector


def test_mlp_forward_shape_and_eval_determinism() -> None:
    model = CreditRiskMLP(input_dim=20)
    model.eval()
    sample = torch.randn(4, 20)
    with torch.no_grad():
        out_first = model(sample)
        out_second = model(sample)

    assert out_first.shape == (4,)
    assert torch.isfinite(out_first).all()
    assert torch.allclose(out_first, out_second)


def test_chunk_text_handles_empty_short_and_overlapping_text() -> None:
    assert chunk_text("") == []
    assert chunk_text("short policy clause", chunk_size=100, overlap=20) == [
        "short policy clause"
    ]

    long_text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(long_text, chunk_size=120, overlap=30)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)


def test_normalize_vector_unit_length_and_zero_safe() -> None:
    unit = normalize_vector([3.0, 4.0])
    assert math.isclose(math.hypot(unit[0], unit[1]), 1.0, rel_tol=1e-5)
    assert normalize_vector([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]


def test_strip_json_fences() -> None:
    fenced = '```json\n{"decision": "Automatic Approval"}\n```'
    assert strip_json_fences(fenced) == '{"decision": "Automatic Approval"}'
    assert strip_json_fences('{"ok": true}') == '{"ok": true}'


def test_deterministic_citation_check_detects_valid_and_hallucinated_quotes() -> None:
    verifier = AuditVerifierAgent(client=None, model_name="unit-test")
    retrieved = [
        {
            "id": 42,
            "document_name": "Internal Retail Credit Risk Policy - Unsecured Consumer Lending.pdf",
            "page_number": 2,
            "chunk_text": (
                "Paragraph 8. Under the highest priority rule, an application must be declined "
                "automatically if the model-estimated probability of default strictly exceeds 0.50."
            ),
        }
    ]

    valid_decision = UnderwritingDecision(
        decision="Automatic Decline",
        triggered_rules=["Paragraph 8: PD strictly exceeds 0.50"],
        adverse_risk_signals=[],
        summary="Application declined because model PD strictly exceeds the 0.50 threshold.",
        citations=[
            PolicyCitation(
                chunk_id=42,
                document_name="Internal Retail Credit Risk Policy - Unsecured Consumer Lending.pdf",
                page_number=2,
                quote="probability of default   strictly exceeds 0.50",
            )
        ],
    )
    assert verifier.deterministic_check(valid_decision, retrieved) == []

    bad_decision = UnderwritingDecision(
        decision="Automatic Decline",
        triggered_rules=["Paragraph 8"],
        adverse_risk_signals=[],
        summary="Application declined based on a fabricated policy quote and unknown chunk.",
        citations=[
            PolicyCitation(
                chunk_id=42,
                document_name="Internal Retail Credit Risk Policy - Unsecured Consumer Lending.pdf",
                page_number=2,
                quote="probability of default exceeds 0.65 automatically",
            ),
            PolicyCitation(
                chunk_id=999,
                document_name="Internal Retail Credit Risk Policy - Unsecured Consumer Lending.pdf",
                page_number=2,
                quote="strictly exceeds 0.50",
            ),
        ],
    )
    issues = verifier.deterministic_check(bad_decision, retrieved)
    assert len(issues) == 2


@pytest.mark.parametrize(
    ("pd_value", "overrides", "expected"),
    [
        (0.5001, {}, "Automatic Decline"),
        (0.50, {}, "Manual Underwriting Review"),
        (0.10, {"cb_person_default_on_file": "Y", "loan_percent_income": 0.351}, "Automatic Decline"),
        (0.10, {"cb_person_default_on_file": "Y", "loan_percent_income": 0.35}, "Manual Underwriting Review"),
        (0.05, {"person_age": 17}, "Automatic Decline"),
        (0.20, {}, "Manual Underwriting Review"),
        (0.08, {"loan_grade": "E"}, "Manual Underwriting Review"),
        (0.10, {"loan_percent_income": 0.30}, "Manual Underwriting Review"),
        (0.1999, {"loan_percent_income": 0.299, "loan_grade": "D"}, "Automatic Approval"),
        (
            0.11,
            {
                "cb_person_default_on_file": "Y",
                "loan_percent_income": 0.18,
                "person_emp_length": None,
                "cb_person_cred_hist_length": 2,
                "loan_grade": "B",
            },
            "Automatic Approval",
        ),
    ],
)
def test_policy_decision_hierarchy_boundaries(
    pd_value: float,
    overrides: dict,
    expected: str,
) -> None:
    base_features = {
        "person_age": 35,
        "person_income": 70000.0,
        "person_emp_length": 5.0,
        "loan_amnt": 10000.0,
        "loan_int_rate": 10.0,
        "loan_percent_income": 0.15,
        "cb_person_cred_hist_length": 8,
        "person_home_ownership": "MORTGAGE",
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
        "cb_person_default_on_file": "N",
    }
    base_features.update(overrides)
    assert compute_expected_decision(pd_value, base_features) == expected