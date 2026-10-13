from evalharness.adapters.ghcp_coding_agent import GHCPCodingAgentAdapter
from evalharness.adapters.ghcp_extension import GHCPExtensionAdapter
from evalharness.gate import ThresholdGate
from evalharness.mast import HeuristicMastClassifier, MastMode
from evalharness.schema import AgentStep, EvalCase, EvalRun
from evalharness.scorers import MultiAxisScorer


def _case(case_id, expected, actual, category="cat_a", steps=None):
    return EvalCase(
        case_id=case_id,
        category=category,
        input="test input",
        expected_label=expected,
        actual_label=actual,
        steps=steps or [],
    )


def test_precision_recall_perfect():
    run = EvalRun(run_id="r1", cases=[
        _case("c1", "positive", "positive"),
        _case("c2", "negative", "negative"),
    ])
    scores = MultiAxisScorer().score_all(run)
    assert scores["precision"] == 1.0
    assert scores["recall"] == 1.0
    assert scores["false_positive_count"] == 0.0


def test_false_positive_detected():
    run = EvalRun(run_id="r1", cases=[
        _case("c1", "negative", "positive"),  # false positive
        _case("c2", "positive", "positive"),  # true positive
    ])
    scores = MultiAxisScorer().score_all(run)
    assert scores["false_positive_count"] == 1.0
    assert scores["precision"] == 0.5


def test_gate_fails_on_breach(tmp_path):
    config_path = tmp_path / "gate.yaml"
    config_path.write_text("min_thresholds:\n  precision: 0.95\nmax_thresholds:\n  false_positive_count: 0\n")
    gate = ThresholdGate.from_yaml(config_path)
    result = gate.evaluate({"precision": 0.6, "false_positive_count": 2.0})
    assert result.passed is False
    assert len(result.failures) == 2


def test_gate_passes_within_thresholds(tmp_path):
    config_path = tmp_path / "gate.yaml"
    config_path.write_text("min_thresholds:\n  precision: 0.9\n")
    gate = ThresholdGate.from_yaml(config_path)
    result = gate.evaluate({"precision": 0.95})
    assert result.passed is True


def test_mast_premature_termination():
    case = _case("c1", "positive", "negative", steps=[
        AgentStep(agent_role="router", action="classify"),
    ])
    mode = HeuristicMastClassifier().classify(case)
    assert mode == MastMode.PREMATURE_TERMINATION


def test_mast_skips_correct_cases():
    case = _case("c1", "positive", "positive")
    mode = HeuristicMastClassifier().classify(case)
    assert mode == MastMode.UNCLASSIFIED


def test_ghcp_coding_agent_adapter():
    raw = [{
        "session_id": "s1",
        "issue_number": 1,
        "issue_title": "Fix bug",
        "category": "bug_fix",
        "expected_outcome": "pr_merged",
        "actual_outcome": "pr_merged",
        "latency_ms": 1000,
        "cost_usd": 0.1,
        "steps": [
            {"tool": "read_file", "path": "a.py", "summary": "read file"},
            {"tool": "github_pr_push", "summary": "pushed commit"},
        ],
        "ci_checks_passed": True,
    }]
    cases = GHCPCodingAgentAdapter().adapt(raw)
    assert len(cases) == 1
    assert cases[0].case_id == "s1"
    assert cases[0].framework == "ghcp_coding_agent"
    assert cases[0].is_correct
    assert len(cases[0].steps) == 2
    assert cases[0].steps[0].tool_calls == ["read_file"]


def test_ghcp_extension_adapter():
    raw = [{
        "turn_id": "t1",
        "agent_name": "runbook-agent",
        "category": "incident_lookup",
        "user_query": "why did it fail",
        "expected_label": "accurate",
        "actual_label": "inaccurate",
        "latency_ms": 500,
        "cost_usd": 0.01,
        "skillset_calls": [
            {"function": "search_runbooks", "arguments": {}, "result_summary": "no match"},
        ],
    }]
    cases = GHCPExtensionAdapter().adapt(raw)
    assert len(cases) == 1
    assert cases[0].case_id == "t1"
    assert cases[0].framework == "ghcp_extension"
    assert not cases[0].is_correct
    assert cases[0].steps[0].agent_role == "runbook-agent"
