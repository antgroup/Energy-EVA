"""Load the neutral case set and bind two contrasting markets for new runs."""

from collections import Counter
import json
import re

from scoring import POLICY, ROOT

DATASET = ROOT / "datasets" / "power_trade_standard_v2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def resolve_scoring_types(suite, cases):
    """Resolve scoring rules from the suite, before reading any system's results."""
    defaults = {d["name"]: d["defaultType"] for d in suite["domains"]}
    rules = suite["caseTypes"]
    require(set(rules) == set(POLICY["caseTypeWeights"]), "Unmapped scoring type")
    require(set(defaults.values()) <= set(rules), "Unknown scenario default")
    ids = {c["displayId"] for c in cases}
    overrides = {}
    for kind, rule in rules.items():
        for key in rule.get("overrides", []):
            require(key in ids and key not in overrides, f"Invalid or duplicate scoring override: {key}")
            overrides[key] = kind
    types = {c["displayId"]: overrides.get(c["displayId"], defaults[c["attributesJson"]["domain"]])
             for c in cases}
    require(Counter(types.values()) == {k: r["count"] for k, r in rules.items()},
            "Incorrect population by case type")
    return types


def load_dataset():
    # The checked-in suite uses the JSON subset of YAML.
    suite = read_json(DATASET / "suite.yaml")
    cases = read_rows(DATASET / suite["caseFile"])
    count = suite["caseCount"]
    require(len(cases) == count == 100, "Expected 100 cases")
    prompts = set()
    for n, case in enumerate(cases, 1):
        key = f"PTS2-{n:03}"
        require(case["displayId"] == key and case["caseId"] == f'{suite["datasetId"]}_{n:03}', key)
        group = case.get("bindingGroup")
        require(group in ("A", "B"), f"{key} requires bindingGroup A or B")
        query = case["inputJson"]["query"]
        require(isinstance(query, str) and query.strip(), f"{key} missing query")
        require((group, query) not in prompts, f"{key} duplicate query in market {group}")
        prompts.add((group, query))
        expected = case["expectedJson"]
        require(expected["answerCriteria"] and expected["failBoundary"], f"{key} missing criteria")
    domains = Counter(c["attributesJson"]["domain"] for c in cases)
    require(domains == {d["name"]: d["n"] for d in suite["domains"]}, "Incorrect scenario counts")
    types = resolve_scoring_types(suite, cases)
    for case in cases:
        case["attributesJson"]["caseType"] = types[case["displayId"]]
    return suite, cases


def prepare(bindings, team):
    contexts = bindings["contexts"]
    require(set(contexts) == {"A", "B"} and team.strip(), "Expected a team and markets A and B")
    for scope in contexts.values():
        for field in ("marketName", "marketCode", "stationName"):
            value = scope[field]
            require(isinstance(value, str) and value.strip() and "{{" not in value and "}}" not in value,
                    f"Invalid {field}")
    for field in ("marketName", "marketCode"):
        require(contexts["A"][field].strip() != contexts["B"][field].strip(),
                f"The two markets must have distinct {field} values")
    _, cases = load_dataset()
    tasks = []
    for case in cases:
        group = case["bindingGroup"]
        target = contexts[group]
        other = contexts["B" if group == "A" else "A"]
        variables = {
            "target_market": target["marketName"], "target_station": target["stationName"],
            "contrast_market": other["marketName"], "contrast_station": other["stationName"],
        }
        query = re.sub(r"\{\{(\w+)\}\}", lambda m: variables[m[1]], case["inputJson"]["query"])
        tasks.append({
            "caseId": case["caseId"], "displayId": case["displayId"],
            "inputJson": {"query": query, "teamName": team}, "context": target,
        })
    return tasks
