# 离线复算与运行接口

在仓库根目录使用 Python 3.10 或以上版本。`prepare` 生成请求，`run` 调用适配器，`score` 用已有裁判结果计算成绩。

## 准备新场景

在仓库根目录创建 `bindings.local.json`，填入两个不同市场的名称、代码和场站。[题集](../datasets/power_trade_standard_v2/cases.jsonl)的 `bindingGroup` 选择 A 或 B 组参数，另一组作为对照市场。该配置仅用于生成请求和执行任务，复算成绩无需配置。

```json
{
  "contexts": {
    "A": {"marketName": "甲区", "marketCode": "MARKET_A", "stationName": "示例场站甲"},
    "B": {"marketName": "乙区", "marketCode": "MARKET_B", "stationName": "示例场站乙"}
  }
}
```

```sh
mkdir -p outputs
python3 index_v2/evaluation/benchmark.py prepare \
  --bindings bindings.local.json \
  --team example-team --output outputs/requests.jsonl
```

每行包括 `caseId`、`displayId`、`inputJson` 和目标场景 `context`。程序不会向被测方案发送验收标准、红线或历史分数。

## 接入被测方案

`run` 按题调用你提供的本地可执行程序。每题使用新工作目录，通过标准输入接收一行 UTF-8 JSON，标准输出写入 `response.txt`。适配器负责会话隔离、模型和业务工具接入，并在工作目录保存原始 Trace。通过绝对路径指定程序，把 `--adapter` 及其参数放在命令末尾。

```sh
python3 index_v2/evaluation/benchmark.py run \
  --bindings bindings.local.json --team my-team --timeout 900 \
  --output outputs/my-run --adapter /absolute/path/to/adapter
```

该命令会执行全部 100 题。超时按秒指定，示例值不代表历史设置。程序记录请求、进程退出状态、耗时和标准错误，单题失败继续计入运行清单。进程成功只表示适配器正常退出。接入方需自行将运行记录转成分维度证据，完成独立评审后再调用 `score`。本仓不分发线上服务凭据、原始对话或私有执行环境。

## 计算成绩

重新生成机器可读的单题分和五张榜单时，请指定一个尚不存在的输出目录。

```sh
python3 index_v2/evaluation/benchmark.py score \
  --results index_v2/results --output outputs/recomputed
```

`--results` 读取 [manifest.json](../results/manifest.json) 和每套方案的 `<subjectId>/case-results.jsonl`。输入须已有独立裁判的七项原始指标、状态、交付判定、红线和效率观测，字段见[结果说明](../results/README.md)。合成器会重新计算 `effectiveMetrics`、`derivedMetricScores`、`scores` 和 `caseScore`。缺题、重复题、题型错配或无效分档会停止计算。
