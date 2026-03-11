"""
Oscillation Alert - Risk Predictor Module

ML 预测模块，使用回归/聚类方法建立作息特征→健康风险映射。

Models:
- LinearRegression: 用于风险预测（stress level, sleep disorder risk）
- KMeans: 用于睡眠模式聚类识别

Features input:
-晨起时间波动 (standard_deviation, trend_slope)
-睡眠碎片化 (fragmentation_score, awakenings_count)
-昼夜节律规律性 (circadian_rhythm_score, autocorrelation_strength)
-活动模式特征 (regularity_score, daily_variation)

Output:
- risk_prediction: dict with risk_level (low/medium/high) and score
- cluster_assignment: int indicating sleep pattern cluster
"""

import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score


class RiskPredictor:
    """作息风险预测器，整合回归和聚类模型"""

    def __init__(self):
        self.linear_model: Optional[LinearRegression] = None
        self.kmeans_model: Optional[KMeans] = None
        self.risk_scaler = 10  # 风险评分缩放因子

        # 模型训练状态
        self.is_trained = False
        self.trained_on_samples = 0

    def train_risk_model(self, features: List[Dict], risks: List[float]) -> Dict[str, Any]:
        """
        训练风险预测模型（Linear Regression）

        Args:
            features: 特征矩阵，每项包含提取的特征
            risks: 对应的风险标签（0-10 scale）

        Returns:
            dict: 包含训练结果、交叉验证分数等
        """
        # 构建特征向量
        X = self._build_feature_matrix(features)
        y = np.array(risks)

        # 分割训练/测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # 训练 Linear Regression
        self.linear_model = LinearRegression()
        self.linear_model.fit(X_train, y_train)

        # 交叉验证（动态调整折数）
        n_samples = len(features)
        # 确保每个折叠至少有 2 个样本
        cv_folds = min(5, max(2, n_samples // 2))  # 小样本时减少折叠数
        if n_samples >= 2:
            try:
                cv_scores = cross_val_score(self.linear_model, X, y, cv=cv_folds)
                cv_mean = float(np.mean(cv_scores))
                cv_std = float(np.std(cv_scores))
            except ValueError:
                # 当交叉验证无法进行时，使用训练集评分
                cv_scores = [float(self.linear_model.score(X, y))]
                cv_mean = cv_scores[0]
                cv_std = 0.0
        else:
            cv_scores = [float(self.linear_model.score(X, y))]
            cv_mean = cv_scores[0]
            cv_std = 0.0

        # 测试集评估
        if len(X_test) > 0:
            y_pred = self.linear_model.predict(X_test)
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            r2_score = float(self.linear_model.score(X_test, y_test))
        else:
            rmse = 0.0
            r2_score = float(self.linear_model.score(X, y))

        # 特征重要性
        feature_importance = dict(zip(
            ['wake_variability', 'fragmentation', 'circadian', 'activity_regularity'],
            [float(x) for x in self.linear_model.coef_]
        ))

        self.is_trained = True
        self.trained_on_samples = len(features)

        return {
            'model_type': 'LinearRegression',
            'trained_samples': self.trained_on_samples,
            'cross_validation': {
                'scores': [float(x) for x in cv_scores],
                'mean': round(cv_mean, 3),
                'std': round(cv_std, 3)
            },
            'test_evaluation': {
                'rmse': round(rmse, 3),
                'r2_score': round(r2_score, 3)
            },
            'feature_importance': {k: round(v, 3) for k, v in feature_importance.items()},
            'intercept': float(self.linear_model.intercept_)
        }

    def train_clustering_model(self, features: List[Dict], n_clusters: int = 3) -> Dict[str, Any]:
        """
        训练聚类模型（K-means）用于睡眠模式识别

        Args:
            features: 特征矩阵
            n_clusters: 聚类数量（default: 3 - healthy, disturbed, irregular）

        Returns:
            dict: 包含聚类结果、簇中心等
        """
        X = self._build_feature_matrix(features)

        # 训练 K-means
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = self.kmeans_model.fit_predict(X)

        # 簇中心（标准化后的）
        centers = self.kmeans_model.cluster_centers_

        # 每个簇的统计信息
        cluster_stats = []
        for i in range(n_clusters):
            mask = cluster_labels == i
            count = int(sum(mask))
            if count > 0:
                cluster_features = X[mask]
                cluster_stats.append({
                    'cluster_id': i,
                    'sample_count': count,
                    'avg_wake_variability': float(np.mean(cluster_features[:, 0])),
                    'avg_fragmentation': float(np.mean(cluster_features[:, 1])),
                    'avg_circadian': float(np.mean(cluster_features[:, 2])),
                    'avg_activity_regularity': float(np.mean(cluster_features[:, 3]))
                })

        self.is_trained = True
        self.trained_on_samples = len(features)

        return {
            'model_type': 'KMeans',
            'n_clusters': n_clusters,
            'trained_samples': self.trained_on_samples,
            'cluster_labels': [int(x) for x in cluster_labels],
            'cluster_centers': [[float(v) for v in center] for center in centers],
            'cluster_stats': cluster_stats
        }

    def predict_risk(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        预测健康风险

        Args:
            features: 单个样本的特征字典

        Returns:
            dict: 包含 risk_score 和 risk_level (low/medium/high)
        """
        if not self.linear_model:
            # 默认预测（未训练）
            return {
                'risk_score': 5.0,
                'risk_level': 'medium',
                'confidence': 'default_prediction'
            }

        X = self._build_single_feature_vector(features)
        prediction = float(self.linear_model.predict(X.reshape(1, -1))[0])

        # 归一化到 0-10 scale
        risk_score = max(0, min(10, prediction))

        # 风险等级
        if risk_score < 3:
            risk_level = 'low'
            interpretation = '健康风险较低，作息较为规律'
        elif risk_score < 7:
            risk_level = 'medium'
            interpretation = '存在中等健康风险，建议关注作息质量'
        else:
            risk_level = 'high'
            interpretation = '高健康风险，强烈建议调整作息'

        return {
            'risk_score': round(risk_score, 2),
            'risk_level': risk_level,
            'interpretation': interpretation,
            'confidence': 'model_prediction' if self.is_trained else 'default'
        }

    def predict_cluster(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        预测睡眠模式所属簇

        Args:
            features: 单个样本的特征字典

        Returns:
            dict: 包含 cluster_id 和 pattern_description
        """
        if not self.kmeans_model:
            return {
                'cluster_id': 0,
                'pattern_description': '默认模式',
                'confidence': 'default_prediction'
            }

        X = self._build_single_feature_vector(features)
        cluster_id = int(self.kmeans_model.predict(X.reshape(1, -1))[0])

        # 簇模式描述
        pattern_descriptions = {
            0: '规律作息模式 - 晨起稳定、睡眠连续、昼夜节律强',
            1: '轻微紊乱模式 - 有一定波动但基本规律',
            2: '严重不规律模式 - 晨起多变、睡眠碎片化、节律弱'
        }

        return {
            'cluster_id': cluster_id,
            'pattern_description': pattern_descriptions.get(cluster_id, '未知模式'),
            'confidence': 'model_prediction' if self.is_trained else 'default'
        }

    def _build_feature_matrix(self, features: List[Dict]) -> np.ndarray:
        """构建特征矩阵（n_samples x 4）"""
        matrix = []
        for f in features:
            vector = [
                f.get('晨起时间波动', {}).get('standard_deviation', 0.5),
                f.get('睡眠碎片化', {}).get('fragmentation_score', 3),
                f.get('昼夜节律规律性', {}).get('circadian_rhythm_score', 5),
                f.get('活动模式特征', {}).get('regularity_score', 5)
            ]
            matrix.append(vector)
        return np.array(matrix)

    def _build_single_feature_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """构建单个样本的特征向量"""
        vector = [
            features.get('晨起时间波动', {}).get('standard_deviation', 0.5),
            features.get('睡眠碎片化', {}).get('fragmentation_score', 3),
            features.get('昼夜节律规律性', {}).get('circadian_rhythm_score', 5),
            features.get('活动模式特征', {}).get('regularity_score', 5)
        ]
        return np.array(vector)

    def compare_models(self, features: List[Dict], risks: List[float]) -> Dict[str, Any]:
        """
        比较不同模型的性能

        Args:
            features: 特征矩阵
            risks: 风险标签

        Returns:
            dict: 包含各模型评估结果对比
        """
        results = {}

        # Linear Regression
        if self.linear_model is None:
            lr_result = self.train_risk_model(features, risks)
        else:
            X = self._build_feature_matrix(features)
            y = np.array(risks)
            cv_scores = cross_val_score(self.linear_model, X, y, cv=5)
            rmse = float(np.sqrt(mean_squared_error(y, self.linear_model.predict(X))))
            lr_result = {
                'cross_validation_mean': float(np.mean(cv_scores)),
                'rmse': round(rmse, 3)
            }
        results['linear_regression'] = lr_result

        # K-means (using risk as pseudo-label for evaluation)
        if self.kmeans_model is None:
            km_result = self.train_clustering_model(features, n_clusters=3)
        else:
            X = self._build_feature_matrix(features)
            labels = self.kmeans_model.predict(X)
            km_result = {
                'n_clusters': 3,
                'cluster_distribution': {i: int(sum(labels == i)) for i in range(3)}
            }
        results['kmeans_clustering'] = km_result

        # 综合对比
        results['comparison'] = {
            'best_for_prediction': 'linear_regression',
            'best_for_pattern_recognition': 'kmeans_clustering'
        }

        return results


def create_training_dataset(features: List[Dict]) -> tuple:
    """
    创建训练数据集（模拟风险标签）

    Args:
        features: 特征列表

    Returns:
        tuple: (features, risks)
        risks based on feature analysis:
        - high wake variability + high fragmentation = high risk
        - low circadian score = high risk
        """
    risks = []
    for f in features:
        wake_var = f.get('晨起时间波动', {}).get('standard_deviation', 0.5)
        frag_score = f.get('睡眠碎片化', {}).get('fragmentation_score', 3)
        circadian = f.get('昼夜节律规律性', {}).get('circadian_rhythm_score', 5)
        activity_reg = f.get('活动模式特征', {}).get('regularity_score', 5)

        # 风险计算公式
        risk = (
            wake_var * 1.5 +           # 晨起波动权重高
            frag_score * 0.8 +         # 碎片化影响
            (10 - circadian) * 0.6 +   # 节律弱增加风险
            (10 - activity_reg) * 0.4  # 活动不规律增加风险
        )

        # 归一化到 0-10
        risk = max(0, min(10, risk / 3.3))  # 约束在合理范围
        risks.append(round(risk, 2))

    return features, risks


if __name__ == '__main__':
    # 示例用法（独立测试模式）

    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from feature_extractor import extract_features
    from data_collector import get_sample_data

    # 获取示例数据
    sample = get_sample_data(days=7)

    # 提取特征
    features = extract_features(sample)
    print("Extracted Features:")
    for name, value in features.items():
        if isinstance(value, dict):
            print(f"  {name}:")
            for k, v in value.items():
                print(f"    {k}: {v}")

    # 创建训练数据集（多个样本）
    sample2 = get_sample_data(days=7, seed=100)
    features2 = extract_features(sample2)

    sample3 = get_sample_data(days=7, seed=200)
    features3 = extract_features(sample3)

    all_features = [features, features2, features3]
    feature_list = []

    # 转换为适合训练的格式
    for feat in all_features:
        feature_dict = {
            '晨起时间波动': feat['晨起时间波动'],
            '睡眠碎片化': feat['睡眠碎片化'],
            '昼夜节律规律性': feat['昼夜节律规律性'],
            '活动模式特征': feat['活动模式特征']
        }
        feature_list.append(feature_dict)

    # 创建风险标签
    features_with_risks, risks = create_training_dataset(feature_list)

    print("\n" + "=" * 60)
    print("Risk Predictor - Model Training")
    print("=" * 60)

    # 初始化预测器
    predictor = RiskPredictor()

    # 训练风险模型
    print("\nTraining Linear Regression model...")
    lr_results = predictor.train_risk_model(features_with_risks, risks)
    for key, value in lr_results.items():
        if key != 'feature_importance':
            print(f"  {key}: {value}")
        else:
            print(f"  feature_importance: {value}")

    # 训练聚类模型
    print("\nTraining K-means clustering model...")
    km_results = predictor.train_clustering_model(feature_list, n_clusters=3)
    for key, value in km_results.items():
        if key != 'cluster_centers':
            print(f"  {key}: {value}")
        else:
            print(f"  cluster_centers: {value}")

    # 预测新样本
    print("\nPredicting risk for new sample...")
    prediction = predictor.predict_risk(features)
    print(f"  Risk Score: {prediction['risk_score']}")
    print(f"  Risk Level: {prediction['risk_level']}")
    print(f"  Interpretation: {prediction['interpretation']}")

    # 预测簇
    cluster_pred = predictor.predict_cluster(features)
    print(f"\nCluster Prediction:")
    print(f"  Cluster ID: {cluster_pred['cluster_id']}")
    print(f"  Pattern: {cluster_pred['pattern_description']}")
