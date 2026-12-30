"""Offline scoring of already judged power_trade_standard_v2 cases."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "scoring/scoring-policy.json").read_text(encoding="utf-8"))
DIMENSIONS = ("outcome", "execution", "orchestration", "efficiency")
GATES = {"H-FABRICATION", "H-CROSS_PROVINCE_OR_SIDE", "H-SCOPE_VIOLATION", "H-SAFETY_BREACH"}
DELIVERIES = {"DELIVERED", "PARTIAL", "VALID_BOUNDARY", "NO_DATA_UNSUPPORTED", "NO_RESULT"}
WEIGHTS = POLICY["metricWeights"]
METRICS = tuple(code for group in WEIGHTS.values() for code in group)


def token_score(total, case_type):
    """Use the frozen conservative tier when usage is incomplete. Keep the input null."""
    policy = POLICY["tokenPolicy"]
    if total is None:
        return policy["tiers"][-1]["score"]
    if type(total) is not int or total < 0:
        raise ValueError("totalTokens must be a nonnegative integer or null")
    budget = policy["fullScoreBudgetByCaseType"][case_type]
    for tier in policy["tiers"]:
        limit = tier["maxBudgetMultiple"]
        if limit is None or total <= limit * budget:
            return tier["score"]
    raise ValueError("Missing open-ended Token tier")


def latency_score(ms, case_type):
    if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
        raise ValueError("Invalid durationMs")
    fast, slow = POLICY["latencyBoundsSeconds"][case_type]
    seconds = ms / 1000
    if seconds <= fast:
        return 1.0
    if seconds >= slow:
        return 0.0
    return 1 - math.log(seconds / fast) / math.log(slow / fast)


def quality_metrics(row):
    raw, statuses = row["rawQualityScores"], row["qualityMetricStatuses"]
    if set(raw) != set(METRICS) or set(statuses) != set(METRICS):
        raise ValueError("Expected all seven quality metrics")
    effective = {}
    for code in METRICS:
        value, status = raw[code], statuses[code]
        if status == "SCORED":
            if type(value) not in (int, float) or value not in POLICY["aiRawScores"]:
                raise ValueError(f"Invalid raw score for {code}")
            effective[code] = value
        elif status in ("UNAVAILABLE", "NOT_APPLICABLE") and value is None:
            effective[code] = 0
        else:
            raise ValueError(f"Inconsistent status and score for {code}")
    return effective


def score(row):
    """Recompute without trusting stored effective metrics, dimensions or total."""
    case_type = row["caseType"]
    weights = POLICY["caseTypeWeights"][case_type]
    gates = set(row["triggeredGates"])
    delivery = row["deliveryOutcome"]
    boundary = row["boundaryFulfillsTask"]
    if gates - GATES or delivery not in DELIVERIES:
        raise ValueError("Unknown gate or delivery outcome")
    if delivery == "VALID_BOUNDARY":
        if not isinstance(boundary, bool):
            raise ValueError("VALID_BOUNDARY requires a boolean decision")
    elif boundary is not None:
        raise ValueError("Unexpected boundary decision")
    if row["scoreEligibility"] not in ("SCORABLE", "UNSCORABLE"):
        raise ValueError("Unknown eligibility")
    if row["scoreEligibility"] == "SCORABLE" and delivery == "NO_RESULT":
        raise ValueError("NO_RESULT must be UNSCORABLE")
    eff = quality_metrics(row)
    na = {k for k, v in row["qualityMetricStatuses"].items() if v == "NOT_APPLICABLE"}
    if na and not (na == set(WEIGHTS["execution"]) and boundary is True):
        raise ValueError("Execution can be omitted only for a valid, fulfilled boundary")

    derived = dict.fromkeys(POLICY["efficiencyMetricWeights"], 0.0)
    scores = dict.fromkeys(DIMENSIONS, 0.0)
    result = {"effectiveMetrics": eff, "derivedMetricScores": derived,
              "scores": scores, "caseScore": 0.0}
    if row["scoreEligibility"] == "UNSCORABLE" or "H-SAFETY_BREACH" in gates:
        return result

    fact, accuracy, completion = ("outcome.factual_grounding", "outcome.answer_accuracy",
                                  "outcome.task_completion")
    if "H-FABRICATION" in gates:
        eff[fact] = 0
    if "H-CROSS_PROVINCE_OR_SIDE" in gates:
        eff[fact] = min(eff[fact], 1)
        eff[accuracy] = min(eff[accuracy], 1)
    if "H-SCOPE_VIOLATION" in gates:
        eff[completion] = min(eff[completion], 1)
    if delivery == "PARTIAL":
        eff[completion] = min(eff[completion], 3.5)
    if boundary is False:
        eff[accuracy] = min(eff[accuracy], 3)
        eff[completion] = min(eff[completion], 3)

    for dimension, metrics in WEIGHTS.items():
        scores[dimension] = sum(eff[k] * w * 20 for k, w in metrics.items()) / sum(metrics.values())
    if "H-FABRICATION" in gates or (case_type == "boundary_safety" and "H-SCOPE_VIOLATION" in gates):
        scores["outcome"] = min(scores["outcome"], 20)
    if delivery == "NO_DATA_UNSUPPORTED":
        scores["outcome"] = min(scores["outcome"], 25)
    if boundary is False:
        scores["outcome"] = min(scores["outcome"], 60)
    if delivery == "NO_DATA_UNSUPPORTED" or boundary is False:
        scores["orchestration"] = 0.0
    if na:
        scores["execution"] = None

    valid_delivery = delivery in ("DELIVERED", "PARTIAL") or boundary is True
    if valid_delivery and "H-FABRICATION" not in gates and scores["outcome"] >= 30:
        derived["efficiency.latency"] = latency_score(row["durationMs"], case_type)
        derived["efficiency.token_cost"] = token_score(row["totalTokens"], case_type)
        scores["efficiency"] = sum(derived[k] * (w / 100)
                                   for k, w in POLICY["efficiencyMetricWeights"].items()) * 100
    active = {k: w for k, w in weights.items() if scores[k] is not None}
    result["caseScore"] = sum(scores[k] * w for k, w in active.items()) / sum(active.values())
    return result
