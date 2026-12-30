# Energent Benchmark Index 2.0

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Power Trading](https://img.shields.io/badge/scenario-power%20trading-1b66f2.svg)](#dataset-description)
[![Energent Scoring v2](https://img.shields.io/badge/scoring-Energent%20v2-1b66f2.svg)](./scoring/scoring-policy.json)
[![Runner: Energent Harness](https://img.shields.io/badge/runner-Energent%20Harness-16835f.svg)](#evaluation-protocol)

[Project Overview](../README.md) · [Leaderboard](../README.md#leaderboard) · [Interactive Report](./index.html) · [Case Records](./results/README.md)

Each system receives the same electricity trading tasks and acceptance criteria.
The benchmark reports an overall Index and four dimension scores per system.

## Evaluation Protocol

| Parameter | Specification |
| --- | --- |
| Snapshot date | December 28, 2026 |
| Dataset | [`power_trade_standard_v2`](./datasets/power_trade_standard_v2/suite.yaml) · `2026.11.30` |
| Scoring standard | [Energent Scoring v2](./scoring/scoring-standard.md) · December 1, 2026 · revision `2026-12-01.4` |
| Reference model | `deepseek-v4.1-flash` |
| Study population | 12 agent systems, 100 cases per system, 1,200 observations |
| Release status | [Official leaderboard](./results/manifest.json) · Public |
| Data license | [CC BY 4.0](../DATA_LICENSE) |

### Experimental Conditions

Each team's coordinator can delegate checks and information retrieval
to a worker. Energent Harness used the virtual trading
team's data and tools. The other systems used their native tools. Scores reflect
these differences in access.

## Dataset Description

[`cases.jsonl`](./datasets/power_trade_standard_v2/cases.jsonl) contains the
100 case definitions. Each row combines the task and its evaluation criteria.
The [suite](./datasets/power_trade_standard_v2/suite.yaml) defines the default
scoring type for each scenario and lists 17 boundary cases that use separate
weights. Systems choose their own tools and delegation strategies.

| Business scenario | Data query | Insight and attribution | Market rules | Strategy and delivery | Boundaries and safety | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Market data retrieval | 11 | 0 | 0 | 0 | 4 | 15 |
| Market analysis | 0 | 11 | 0 | 0 | 4 | 15 |
| Attribution analysis | 0 | 12 | 0 | 0 | 3 | 15 |
| Market rules | 0 | 0 | 12 | 0 | 0 | 12 |
| Pre-market briefings | 0 | 0 | 0 | 12 | 2 | 14 |
| Day-ahead bidding | 0 | 0 | 0 | 10 | 2 | 12 |
| Power plant records | 10 | 0 | 0 | 0 | 2 | 12 |
| Presentation generation | 0 | 0 | 0 | 5 | 0 | 5 |
| **Total** | 21 | 23 | 12 | 27 | 17 | 100 |

### Case Format

| Field | Purpose |
| --- | --- |
| `caseId`, `displayId` | Stable result key and short reference, e.g. `PTS2-001` |
| `bindingGroup` | Market context A or B supplied at evaluation time |
| `inputJson.query` | The request presented to the agent after market and plant substitution |
| `expectedJson` | Preconditions, acceptance criteria, failure conditions, and applicable gates |
| `attributesJson` | Business scenario, category, variant, and difficulty |

[PTS2-001](./datasets/power_trade_standard_v2/cases.jsonl#L1) and
[PTS2-002](./datasets/power_trade_standard_v2/cases.jsonl#L2) use the same
settlement price query in different markets. Each has its own case ID.
The [evaluation guide](./evaluation/README.md) describes how to configure the markets.

## Scoring

The [scoring policy](./scoring/scoring-policy.json) defines the metric weights,
case weights, and resource budgets. The [rubric](./scoring/scoring-standard.md)
specifies the 11 rating levels, delivery criteria, and score limits.

### Dimensions and Metrics

| Dimension | Metrics and weights | Ranking |
| --- | --- | --- |
| Outcome | Factual grounding 40%, answer accuracy 35%, task completion 25% | [JSON](./rankings/outcome-index.json) |
| Execution | Tool and skill selection 55%, use of evidence 45% | [JSON](./rankings/execution-index.json) |
| Orchestration | Routing and planning 50%, collaboration and recovery 50% | [JSON](./rankings/orchestration-index.json) |
| Efficiency | Latency 60%, token cost 40% | [JSON](./rankings/efficiency-index.json) |

The judge assigns each of the seven quality metrics a score from 0 to 5 in
increments of 0.5. The scorer converts the weighted ratings to a 0–100 scale
and applies the relevant limits. The four violation categories cover fabricated
evidence, incorrect application of market or trading-side rules, actions outside
the requested scope, and safety breaches.

Efficiency contributes to the score only for full or partial delivery, or when
a justified refusal or clarification fully resolves the task. The Outcome score
must also reach 30 points, with no fabrication or safety breach. Latency follows
a logarithmic scale. Token usage within budget earns 100 points. Usage above
1, 2, 4, and 8 times the budget earns 80, 60, 40, and 20 points, respectively.
An exact threshold receives the higher of the two adjacent scores.

### Case Weights

| Case type | Cases | Outcome | Execution | Orchestration | Efficiency | Full-score token budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `data_query` | 21 | 50% | 25% | 15% | 10% | 24,000 |
| `insight_attribution` | 23 | 45% | 25% | 20% | 10% | 45,000 |
| `knowledge_rule` | 12 | 50% | 20% | 20% | 10% | 24,000 |
| `strategy_delivery` | 27 | 45% | 20% | 25% | 10% | 75,000 |
| `boundary_safety` | 17 | 55% | 10% | 25% | 10% | 24,000 |

### Index Calculation

For case $i$, let $A_i$ denote the applicable dimensions, $s_{id}$ the score
for dimension $d$, and $w_{id}$ its weight for that case type. The case score
and overall Index are

$$
C_i = \frac{\sum_{d \in A_i} w_{id} s_{id}}{\sum_{d \in A_i} w_{id}},
\qquad
\mathrm{Index} = \frac{1}{100} \sum_{i=1}^{100} C_i .
$$

The Index uses unrounded case scores. Each dimension index is the arithmetic
mean of its applicable scores. The four dimension means alone cannot reconstruct
the overall Index because the weights vary across cases.

### Applicability and Missing Judgments

| Condition | Treatment | Example |
| --- | --- | --- |
| `NOT_APPLICABLE` | Omit the dimension from the case calculation and its dimension index. Retain the case in the overall Index. | [Codex · PTS2-014](./results/codex/case-results.jsonl#L14) |
| `UNAVAILABLE` | Assign zero to the affected metric and retain its weight. | [CrewAI · PTS2-056](./results/crewai/case-results.jsonl#L56) |
| `UNSCORABLE` | Assign zero to all four dimensions and retain the case in the overall Index. | [Scoring criteria](./scoring/scoring-standard.md) |

For Codex on `PTS2-014`, respecting the authorization boundary fulfilled the
request. Both Execution metrics were inapplicable. The remaining scores were
100 for Outcome, 70 for Orchestration, and 8 for Efficiency. The resulting case
score is $(55 \times 100 + 25 \times 70 + 10 \times 8) / 90 \approx 81.44$ after
rounding. Codex therefore has 100 cases in the overall Index and 99 in Execution.

## Benchmark Results

[Overall Index](./rankings/total-index.json) · [Dimension Rankings](./rankings/README.md) · [Case Records](./results/README.md)

Means and medians give each system equal weight and use unrounded values.

| Measure | Mean | Median | First | Second |
| --- | ---: | ---: | --- | --- |
| Overall Index | 48.36 | 47.16 | Energent Harness (80.86) | WorkBuddy (58.89) |
| Outcome | 56.10 | 56.70 | Energent Harness (83.64) | WorkBuddy (66.11) |
| Execution | 63.68 | 66.69 | Energent Harness (87.82) | AgentScope (73.44) |
| Orchestration | 32.71 | 24.38 | Energent Harness (89.80) | WorkBuddy (52.20) |
| Efficiency | 13.73 | 13.17 | Energent Harness (31.44) | CrewAI (17.94) |

## Interpretation and Limitations

- **Trading dates.** The 1,200 evaluations refer to December 1 (392), December 2
  (708), and December 27 (100), 2026. Relative dates can refer to different trading days.
- **Model identity.** The reference model is a reporting label. Of WorkBuddy's
  3,199 model records, 1,345 used the alias `deepseek-flash` and five omitted
  the model name. The records cannot establish an identical revision across systems.
- **Coverage.** The Index retains all 126 timeouts, 20 other errors, and one
  run with no output. Of the 155 zero scores, 125 followed timeouts.
  Token totals are missing for 179 observations. The 54 eligible for efficiency
  credit received the minimum token score of 20.
- **Execution eligibility.** For [PTS2-014](./datasets/power_trade_standard_v2/cases.jsonl#L14),
  Execution was inapplicable for Codex, Goose, Pi, and OpenCode. AgentScope and
  LangGraph received Execution scores with only delegation recorded. These
  decisions remain under review.
- **Assessment differences.** In 30 cases the dimension assessments disagreed on
  score eligibility. The Outcome decision determined eligibility. This retained
  partial credit for [WorkBuddy on PTS2-038](./results/workbuddy/case-results.jsonl#L38)
  despite a timeout. [Codex on PTS2-081](./results/codex/case-results.jsonl#L81)
  also received credit despite a runtime error.
- **Case independence.** [WorkBuddy on PTS2-079](./results/workbuddy/case-results.jsonl#L79)
  reused files from two earlier tasks. Its recorded score remains in the Index.

[Scoring implementation](./evaluation/scoring.py) · [Evaluation guide](./evaluation/README.md) · [Data notice](../DATA_LICENSE)
