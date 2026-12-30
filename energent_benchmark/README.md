# Energent Benchmark: AI Agent Evaluation for the Energy and Power Sector

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Code license Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-blue.svg)](./LICENSE)
[![Power Trading](https://img.shields.io/badge/scenario-power%20trading-1b66f2.svg)](#dataset-description)
[![Runner: Energent Harness](https://img.shields.io/badge/runner-Energent%20Harness-16835f.svg)](./index_v2/README.md#evaluation-protocol)

## Updates

- **[2026-12-28]** — [**Energent Benchmark Index 2.0**](./index_v2/README.md) expanded the suite to 100 cases across eight electricity trading scenarios.
  The [leaderboard](#leaderboard) compares 12 agent systems on nine metrics across four dimensions.
- **[2026-06-30]** — [**AgentX Bench**](./agentx_bench/README.md) introduced 43 cases covering market queries, forecasting, and trading strategy.
  The [first leaderboard](./agentx_bench/frozen_results/power_trade_standard_v1/leaderboard/index.html) compared Energent Swarm with six single-agent systems.

## Overview

Energent Benchmark evaluates how AI agents apply market rules, use evidence,
and respect trading deadlines and access restrictions. The current edition
covers electricity trading workflows from market analysis to day-ahead bidding.
Each case specifies what the agent must deliver and which information it can
use at the time of the decision.

## Key Features

- **Cross-market comparisons.** Four pairs of cases use the same prompt template
  in two markets. [PTS2-001](./index_v2/datasets/power_trade_standard_v2/cases.jsonl#L1)
  and [PTS2-002](./index_v2/datasets/power_trade_standard_v2/cases.jsonl#L2) test
  whether agents select the correct settlement price series for each market.
- **Decision-time evidence.** In [PTS2-037](./index_v2/datasets/power_trade_standard_v2/cases.jsonl#L37),
  agents must explain a load forecast error using the forecast available when the
  trading decision was made and actual load at the same time resolution.
- **Operational boundaries.** Seventeen cases test constraints such as restricted
  access and missing data. In [PTS2-014](./index_v2/datasets/power_trade_standard_v2/cases.jsonl#L14),
  correctly declining to disclose another account’s data can satisfy the task.
- **Task-specific scoring.** Five [weighting schemes](./index_v2/README.md#case-weights)
  reflect different workflow demands. Orchestration accounts for 15% of a data
  query score and 25% of a strategy delivery score.
- **Reproducible rankings.** The [case records](./index_v2/results/README.md)
  include the ratings, delivery decisions, and resource measurements needed
  to recompute all 60 Index values with the [scoring code](./index_v2/evaluation/scoring.py).

## Leaderboard

**Energent Benchmark Index 2.0** · [Official Leaderboard](./index_v2/results/manifest.json) · [Interactive Report](./index_v2/index.html) · [Dimension Rankings](./index_v2/rankings/README.md) · [Case Records](./index_v2/results/README.md)

| Rank | System | [Index](./index_v2/rankings/total-index.json) | [Outcome](./index_v2/rankings/outcome-index.json) | [Execution](./index_v2/rankings/execution-index.json) | [Orchestration](./index_v2/rankings/orchestration-index.json) | [Efficiency](./index_v2/rankings/efficiency-index.json) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | [Energent Harness](./index_v2/results/energent-harness/case-results.jsonl) | **80.86** | 83.64 | 87.82 | 89.80 | 31.44 |
| 2 | [WorkBuddy](./index_v2/results/workbuddy/case-results.jsonl) | **58.89** | 66.11 | 69.19 | 52.20 | 14.94 |
| 3 | [Codex](./index_v2/results/codex/case-results.jsonl) | **51.91** | 58.16 | 60.80 | 44.50 | 17.26 |
| 4 | [CrewAI](./index_v2/results/crewai/case-results.jsonl) | **50.17** | 55.55 | 72.28 | 30.20 | 17.94 |
| 5 | [AgentScope](./index_v2/results/agentscope/case-results.jsonl) | **48.01** | 57.86 | 73.44 | 18.05 | 13.02 |
| 6 | [LangGraph](./index_v2/results/langgraph/case-results.jsonl) | **47.62** | 57.90 | 68.81 | 19.05 | 15.17 |
| 7 | [Google ADK](./index_v2/results/google-adk/case-results.jsonl) | **46.70** | 58.77 | 67.57 | 15.85 | 13.26 |
| 8 | [Hermes Agent](./index_v2/results/hermes/case-results.jsonl) | **45.73** | 53.65 | 52.76 | 38.70 | 9.99 |
| 9 | [Goose](./index_v2/results/goose/case-results.jsonl) | **45.51** | 54.03 | 65.81 | 25.00 | 9.34 |
| 10 | [Pi](./index_v2/results/pi/case-results.jsonl) | **43.50** | 52.21 | 61.80 | 23.10 | 13.09 |
| 11 | [OpenCode](./index_v2/results/opencode/case-results.jsonl) | **38.37** | 46.41 | 52.48 | 23.75 | 6.44 |
| 12 | [OpenClaw](./index_v2/results/openclaw/case-results.jsonl) | **23.09** | 28.89 | 31.39 | 12.35 | 2.94 |

## Dataset Description

[`power_trade_standard_v2`](./index_v2/datasets/power_trade_standard_v2/cases.jsonl)
(2026.11.30) contains 100 Chinese-language cases. All systems receive the same
tasks and are assessed against the same acceptance criteria.

| Scenario | Cases | Evaluation focus |
| --- | ---: | --- |
| Market data retrieval | 15 | Price, volume, source, and time coverage |
| Market analysis | 15 | Price spreads, trends, and anomalies |
| Attribution analysis | 15 | Evidence for changes in load, prices, and forecast errors |
| Market rules | 12 | Applicable rules, settlement terms, and market boundaries |
| Pre-market briefings | 14 | Supply and demand forecasts for the trading day |
| Day-ahead bidding | 12 | Bid preparation, input validation, and submission deadlines |
| Power plant records | 12 | Plant identity, reporting period, and unit conversions |
| Presentation generation | 5 | Trading reports with editable charts and tables |

## Evaluation Methodology

The [evaluation protocol](./index_v2/README.md#experimental-conditions) covers
1,200 system–case pairs. Energent Harness used the virtual trading team's data
and tools. The other systems used their native tools with aligned team roles.
[Energent Scoring v2](./index_v2/scoring/scoring-standard.md) (2026-12-01) combines
seven quality ratings with two resource measurements.

| Dimension | Metrics |
| --- | --- |
| Outcome | Factual grounding, answer accuracy, task completion |
| Execution | Tool and skill selection, use of evidence |
| Orchestration | Routing and planning, collaboration and recovery |
| Efficiency | Latency and token cost |

The [scoring policy](./index_v2/README.md#scoring) applies delivery and safety
constraints, then weights the four dimensions by case type. The overall Index
is the mean of all 100 case scores, including zeros and timeouts. Each dimension
ranking includes only applicable cases. All scores range from 0 to 100.

[Evaluation Protocol](./index_v2/README.md#evaluation-protocol) · [Scoring Implementation](./index_v2/evaluation/scoring.py) · [Limitations](./index_v2/README.md#interpretation-and-limitations)

## License and Acknowledgements

Code is licensed under [Apache 2.0](./LICENSE). The Index 2.0 dataset and
results are licensed under [CC BY 4.0](./DATA_LICENSE).
