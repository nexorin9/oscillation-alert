# 示例 1：CLI 文件分析

## 场景描述

从 JSON 文件读取作息数据并生成健康报告。

## 输入文件格式

创建 `data/my_sleep_data.json`：

```json
{
  "records": [
    {"date": "2026-03-01", "sleep_time": "23:30", "wake_time": "07:00", "activity_level": 5},
    {"date": "2026-03-02", "sleep_time": "00:00", "wake_time": "07:30", "activity_level": 4},
    {"date": "2026-03-03", "sleep_time": "22:00", "wake_time": "06:30", "activity_level": 6},
    {"date": "2026-03-04", "sleep_time": "23:15", "wake_time": "07:15", "activity_level": 5},
    {"date": "2026-03-05", "sleep_time": "23:45", "wake_time": "08:00", "activity_level": 3},
    {"date": "2026-03-06", "sleep_time": "22:30", "wake_time": "06:45", "activity_level": 5},
    {"date": "2026-03-07", "sleep_time": "23:00", "wake_time": "07:00", "activity_level": 5}
  ]
}
```

## CLI 命令

```bash
cd oscillation-alert

# 分析文件并保存报告
python cli/main.py --input data/my_sleep_data.json --output report.txt --verbose

# 或者直接在终端查看结果
python cli/main.py --input data/my_sleep_data.json --model clustering --provider anthropic --verbose
```

## 预期输出

```
============================================================
Oscillation Alert - Health Analysis Report
============================================================

【风险等级】MEDIUM
风险评分（0-10）：5.2

【健康建议报告】
根据您的作息数据分析...

============================================================
分析详情
============================================================

晨起时间波动:
  standard_deviation: 0.68
  trend_slope: -0.12

睡眠碎片化:
  awakenings_count: 2
  fragmentation_score: 4.5
```

## 使用场景

- **定期健康检查**：每周记录作息数据并分析
- **睡眠改善追踪**：对比不同阶段的风险评分变化
- **临床辅助诊断**：为医生提供量化作息指标
