# Oscillation Alert

从日常作息时间序列自动推断健康风险，建立作息特征→风险预测模型。

## 项目简介

Oscillation Alert 是一个基于时间序列分析的健康风险评估工具。它通过分析用户的睡眠-清醒周期，提取晨起波动、睡眠碎片化、昼夜节律规律性等核心特征，并使用机器学习模型预测潜在的健康风险（如压力水平、睡眠障碍风险）。

## 功能特点

- **数据收集**：支持公开学术数据集下载、模拟数据生成和 CLI 手动输入
- **特征提取**：自动计算晨起波动、睡眠碎片化、昼夜节律规律性等指标
- **风险预测**：使用线性回归和聚类方法建立作息特征→健康风险映射
- **LLM 解释**：集成 OpenAI/Anthropic API，将数据分析结果转化为可读的健康建议报告
- **Web API**：提供 REST API 接口用于 Web UI 调用

## 安装

```bash
cd oscillation-alert
pip install -r requirements.txt
```

## 快速开始（5分钟上手）

### 安装依赖

```bash
cd oscillation-alert
pip install -r requirements.txt
```

### 运行方式

#### CLI 方式（命令行）

```bash
# 1. 分析文件数据并保存报告
python cli/main.py --input data/sample.json --output report.txt

# 2. 模拟7天作息数据并分析（默认使用 linear 模型）
python cli/main.py --simulate 7

# 3. 手动输入 JSON 数据并查看详细日志
echo '{"records": [{"date": "2026-03-10", "sleep_time": "23:30", "wake_time": "07:00"}]}' | python cli/main.py --verbose

# 4. 使用聚类模型分析（需要至少3个样本）
python cli/main.py --simulate 10 --model clustering

# 5. 显示版本信息
python cli/main.py --version
```

#### Web API 方式

```bash
# 启动服务器
python web/app.py

# 访问 http://localhost:8000 查看 Web UI 界面
# 访问 http://localhost:8000/docs 查看 API 文档（Swagger）

# 使用 curl 测试 API
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"simulate_days": 7}'
```

#### Web UI 方式

1. 启动服务器：`python web/app.py`
2. 打开浏览器访问 `http://localhost:8000`
3. 在页面中选择输入方式：
   - **上传 JSON 文件**：选择本地 JSON 文件
   - **模拟数据天数**：选择 7/14/30 天生成模拟数据
   - **手动输入 JSON**：直接粘贴 JSON 数据
4. 点击"开始分析"按钮查看结果
5. 可选：在"API 配置"区域输入 API key 获取 LLM 解释报告

功能说明：
- **输入数据**：支持三种方式输入作息时间数据
- **提取特征**：自动计算晨起波动、睡眠碎片化、昼夜节律等指标
- **风险预测**：显示风险评分（0-10）和等级（低/中/高）
- **健康建议**：生成可读的健康分析报告

## 使用示例（详细）

### CLI 方式 - 场景演示

```bash
# 场景 1：分析睡眠异常数据
python cli/main.py --input test_data/simulated_data_7days.json --output report.txt --model clustering --verbose

# 场景 2：快速测试默认分析（7天模拟数据）
python cli/main.py --simulate 7 --provider anthropic

# 场景 3：批量处理多个文件
for f in data/*.json; do
  python cli/main.py --input "$f" --output "reports/$(basename $f .json).txt"
done
```

### Web API 方式 - 开发者使用

```bash
# 启动服务器（支持 CORS）
python web/app.py

# 访问 API 文档
open http://localhost:8000/docs

# 使用 Python 调用 API
import requests
response = requests.post(
    "http://localhost:8000/analyze",
    json={"simulate_days": 14, "model_type": "linear"}
)
print(response.json())
```

## 项目结构

```
oscillation-alert/
├── data_collector.py      # 数据收集模块
├── feature_extractor.py   # 特征提取模块
├── models/
│   └── risk_predictor.py  # 风险预测模型
├── interpreter.py         # LLM 解释模块
├── cli/
│   └── main.py            # CLI 命令行界面
├── web/
│   └── app.py             # Web API 应用
└── requirements.txt       # 依赖列表
```

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
