# 逐题结果

[交互式榜单](../index.html) · [快照清单](manifest.json) · [评分规则](../scoring/scoring-standard.md)

每套 Agent 100 行，按 `PTS2-001` 至 `PTS2-100` 排列。点击名称可查看对应结果。下表中零分和 Token 缺测可能与超时或异常重合。

| Agent | 题数 | 正常结束 | 超时 | 异常或无输出 | Token 缺测 | 零分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Energent Harness](energent-harness/case-results.jsonl) | 100 | 100 | 0 | 0 | 0 | 0 |
| [WorkBuddy](workbuddy/case-results.jsonl) | 100 | 93 | 3 | 4 | 5 | 6 |
| [Codex](codex/case-results.jsonl) | 100 | 92 | 7 | 1 | 5 | 7 |
| [CrewAI](crewai/case-results.jsonl) | 100 | 98 | 2 | 0 | 3 | 3 |
| [AgentScope](agentscope/case-results.jsonl) | 100 | 100 | 0 | 0 | 1 | 0 |
| [LangGraph](langgraph/case-results.jsonl) | 100 | 100 | 0 | 0 | 0 | 0 |
| [Google ADK](google-adk/case-results.jsonl) | 100 | 100 | 0 | 0 | 0 | 0 |
| [Hermes Agent](hermes/case-results.jsonl) | 100 | 87 | 13 | 0 | 70 | 22 |
| [Goose](goose/case-results.jsonl) | 100 | 85 | 12 | 3 | 3 | 15 |
| [Pi](pi/case-results.jsonl) | 100 | 82 | 17 | 1 | 7 | 18 |
| [OpenCode](opencode/case-results.jsonl) | 100 | 71 | 25 | 4 | 20 | 29 |
| [OpenClaw](openclaw/case-results.jsonl) | 100 | 45 | 47 | 8 | 65 | 55 |
| **全部** | **1,200** | **1,053** | **126** | **21** | **179** | **155** |

## 单题字段

| 字段 | 含义 |
| --- | --- |
| `subjectId`、`caseId`、`displayId` | 方案、机器题号和展示题号 |
| `executionStatus`、`runStatus` | 各系统原始状态和统一统计分类 |
| `durationMs`、`totalTokens` | 毫秒耗时和总用量。用量不完整时为 `null` |
| `modelEvents`、`toolEvents`、`verifiedArtifacts` | 模型记录、工具事件和核验产物数量 |
| `excludedRequests` | 未计入模型调用量的请求数，单独统计 |
| `scoreEligibility`、`deliveryOutcome`、`boundaryFulfillsTask` | 是否可评、交付类型、边界答复是否满足任务 |
| `triggeredGates`、`judgeErrorDimensions` | 触发的红线与裁判异常维度 |
| `rawQualityScores`、`qualityMetricStatuses` | 七项原始分和各自状态。`SCORED` 用 0 到 5 分，`UNAVAILABLE` 与 `NOT_APPLICABLE` 以空值表示 |
| `effectiveMetrics`、`derivedMetricScores` | 计分采用的七项质量分及耗时、Token 两项归一分 |
| `scores`、`caseScore` | 四维百分制得分和单题最终分。维度不适用记为 `null` |
| `notes` | 计量缺口、超时和交付判定等补充信息 |

按 `caseId` 关联[题集](../datasets/power_trade_standard_v2/cases.jsonl)和各方案的结果。用量与事件计数受各系统的记录粒度影响。原始对话、工具参数和文件正文不随仓库分发。
