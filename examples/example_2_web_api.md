# 示例 2：Web API 调用

## 场景描述

通过 REST API 接口自动化分析作息数据，适用于批量处理或集成到其他系统。

## 启动服务器

```bash
cd oscillation-alert
python web/app.py
```

服务器将在 `http://localhost:8000` 运行。

## Python 调用示例

创建 `scripts/batch_analysis.py`：

```python
import requests
import json
from datetime import datetime

API_URL = "http://localhost:8000"

def analyze_sleep_data(simulate_days=7, model_type="linear"):
    """分析睡眠数据并返回结果"""
    payload = {
        "simulate_days": simulate_days,
        "model_type": model_type
    }

    response = requests.post(f"{API_URL}/analyze", json=payload)
    return response.json()

# 批量分析 multiple days
results = []
for days in [7, 14, 30]:
    data = analyze_sleep_data(days, model_type="linear")
    results.append({
        "days": days,
        "risk_score": data["prediction"]["risk_score"],
        "risk_level": data["prediction"]["risk_level"]
    })

# 输出结果
print(json.dumps(results, indent=2))
```

## curl 命令示例

```bash
# 1. 分析7天模拟数据（linear 模型）
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"simulate_days": 7, "model_type": "linear"}' | jq

# 2. 分析30天模拟数据（clustering 模型）
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"simulate_days": 30, "model_type": "clustering"}' | jq

# 3. 使用手动输入 JSON
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "records": [
        {"date": "2026-03-01", "sleep_time": "23:30", "wake_time": "07:00"},
        {"date": "2026-03-02", "sleep_time": "00:00", "wake_time": "07:30"}
      ]
    },
    "model_type": "linear"
  }' | jq
```

## API 文档

访问 `http://localhost:8000/docs` 查看 Swagger 文档：

### POST /analyze

**Request Body:**
```json
{
  "data": object,          // 可选，用户提供的 JSON 数据
  "simulate_days": int,    // 可选，模拟天数（如果未提供 data）
  "model_type": string     // 分析模型：linear 或 clustering
}
```

**Response:**
```json
{
  "status": "success",
  "timestamp": "2026-03-10T12:34:56.789Z",
  "features": {
    "晨起时间波动": {...},
    "睡眠碎片化": {...},
    "昼夜节律规律性": {...},
    "活动模式特征": {...}
  },
  "prediction": {
    "risk_score": 5.2,
    "risk_level": "medium",
    ...
  },
  "report": {
    "text_report": "...",
    "generated_at": "..."
  }
}
```

### GET /health

**Response:**
```json
{
  "status": "ok"
}
```

## 使用场景

- **自动化每日分析**：设置 cron job 每天生成报告
- **集成到健康 App**：作为后端服务提供给前端调用
- **批量数据处理**：分析多个用户的数据并生成汇总报告
