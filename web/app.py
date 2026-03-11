"""
Oscillation Alert - Web API Application

使用 FastAPI 构建 REST API 接口用于 Web UI 调用。

Endpoints:
- GET /health: 健康检查，返回 status: ok
- POST /analyze: 分析作息数据，返回 features + prediction + report
"""

import os
import sys
import json
from typing import Dict, Any, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel


# 添加项目根目录到 Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 获取 web 目录路径
web_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(web_dir, 'static')
os.makedirs(static_dir, exist_ok=True)

from data_collector import DataCollector, get_sample_data
from feature_extractor import extract_features
from models.risk_predictor import RiskPredictor, create_training_dataset
from interpreter import interpret_results


# FastAPI 应用
app = FastAPI(
    title="Oscillation Alert API",
    description="从日常作息时间序列自动推断健康风险，建立作息特征→风险预测模型。",
    version="1.0.0"
)

# CORS middleware 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# 请求/响应模型
class AnalysisRequest(BaseModel):
    """分析请求"""
    data: Optional[Dict[str, Any]] = None  # 用户提供的 JSON 数据
    simulate_days: Optional[int] = None   # 模拟天数（如果未提供数据）
    model_type: str = "linear"            # 分析模型：linear 或 clustering


class AnalysisResponse(BaseModel):
    """分析响应"""
    status: str
    timestamp: str
    features: Dict[str, Any]
    prediction: Dict[str, Any]
    report: Dict[str, Any]


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str


@app.get("/health")
async def health_check() -> HealthResponse:
    """
    健康检查 endpoint

    Returns:
        HealthResponse: status: ok
    """
    return HealthResponse(status="ok")


@app.post("/analyze")
async def analyze_data(request: AnalysisRequest) -> AnalysisResponse:
    """
    分析作息数据 endpoint

    Args:
        request: AnalysisRequest - 包含 data 或 simulate_days

    Returns:
        AnalysisResponse: features + prediction + report

    Raises:
        HTTPException: 400 bad request
    """
    try:
        # 数据收集
        if request.data:
            # 用户提供数据
            collector = DataCollector()
            df = collector.collect('manual', input_data=json.dumps(request.data))
            data = {'records': df.to_dict('records')}
        elif request.simulate_days:
            # 生成模拟数据
            sample = get_sample_data(days=request.simulate_days)
            data = sample
        else:
            # 默认：生成7天模拟数据
            sample = get_sample_data(days=7)
            data = sample

        # 特征提取
        features = extract_features(data)

        # 风险预测
        predictor = RiskPredictor()
        feature_list = [{
            '晨起时间波动': features['晨起时间波动'],
            '睡眠碎片化': features['睡眠碎片化'],
            '昼夜节律规律性': features['昼夜节律规律性'],
            '活动模式特征': features['活动模式特征']
        }]
        features_with_risks, risks = create_training_dataset(feature_list)

        if request.model_type == "linear":
            # 仅当有多个样本时才训练模型
            if len(features_with_risks) > 1:
                predictor.train_risk_model(features_with_risks, risks)
                prediction = predictor.predict_risk(features)
            else:
                # 单样本时直接使用默认预测
                prediction = predictor.predict_risk(features)
        else:
            # 仅当有足够样本时才训练聚类模型
            if len(feature_list) >= 3:
                predictor.train_clustering_model(feature_list, n_clusters=3)
                prediction = predictor.predict_cluster(features)
            else:
                # 少于3个样本时直接使用默认簇预测
                prediction = predictor.predict_cluster(features)
            # 将簇预测转换为风险等级
            cluster_id = prediction.get('cluster_id', 0)
            if cluster_id == 0:
                prediction['risk_level'] = 'low'
                prediction['risk_score'] = 2.0
            elif cluster_id == 1:
                prediction['risk_level'] = 'medium'
                prediction['risk_score'] = 5.0
            else:
                prediction['risk_level'] = 'high'
                prediction['risk_score'] = 8.0

        # LLM 解释（使用 fallback 模板，无 API key）
        result = interpret_results(features, prediction)

        return AnalysisResponse(
            status="success",
            timestamp=datetime.now().isoformat(),
            features=features,
            prediction=prediction,
            report=result
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Analysis failed: {str(e)}")


# 添加静态文件服务（提供 index.html）
app.mount("/static", StaticFiles(directory=web_dir), name="static")

@app.get("/")
async def root():
    """
    Root endpoint，返回 index.html
    """
    html_path = os.path.join(web_dir, 'index.html')
    if os.path.exists(html_path):
        with open(html_path, 'r', encoding='utf-8') as f:
            return HTMLResponse(content=f.read())
    return {"message": "Oscillation Alert API"}

if __name__ == '__main__':
    import uvicorn
    print("Starting Oscillation Alert Web API...")
    print("Visit http://localhost:8000 for Web UI")
    print("Visit http://localhost:8000/docs for API documentation")
    uvicorn.run(app, host="0.0.0.0", port=8000)
