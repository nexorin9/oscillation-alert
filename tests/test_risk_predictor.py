"""
Unit tests for risk_predictor module

Tests:
- Linear regression model training and prediction
- K-means clustering model
- Risk score bounds (0-10)
- Model comparison functionality
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.risk_predictor import RiskPredictor, create_training_dataset


def test_risk_score_bounds():
    """测试风险评分在合理范围内（0-10）"""
    from feature_extractor import extract_features
    from data_collector import DataCollector

    # 使用模拟数据生成器
    collector = DataCollector()
    df = collector.collect('simulate', days=7, seed=42)
    sample = {'records': df.to_dict('records')}
    features = extract_features(sample)

    predictor = RiskPredictor()
    prediction = predictor.predict_risk(features)

    risk_score = prediction['risk_score']
    assert 0 <= risk_score <= 10, f"Risk score out of range: {risk_score}"
    assert 'risk_level' in prediction, "Missing risk_level"
    assert prediction['risk_level'] in ['low', 'medium', 'high'], f"Invalid risk_level: {prediction['risk_level']}"

    print("test_risk_score_bounds: PASSED")


def test_default_prediction():
    """测试未训练模型的默认预测"""
    predictor = RiskPredictor()

    # 创建特征数据（不训练模型）
    features = {
        '晨起时间波动': {'standard_deviation': 0.5},
        '睡眠碎片化': {'fragmentation_score': 3},
        '昼夜节律规律性': {'circadian_rhythm_score': 6},
        '活动模式特征': {'regularity_score': 7}
    }

    prediction = predictor.predict_risk(features)
    assert prediction['risk_level'] == 'medium', f"Expected medium for default, got {prediction['risk_level']}"
    assert prediction['confidence'] == 'default_prediction', "Wrong confidence value"

    print("test_default_prediction: PASSED")


def test_linear_model_training():
    """测试 Linear Regression 模型训练"""
    from feature_extractor import extract_features
    from data_collector import DataCollector

    # 创建多个样本（至少 5 个以确保交叉验证有效）
    samples = []
    collector = DataCollector()
    for seed in [42, 100, 200, 300, 400]:
        df = collector.collect('simulate', days=7, seed=seed)
        sample = {'records': df.to_dict('records')}
        features = extract_features(sample)
        samples.append(features)

    feature_list = []
    for feat in samples:
        feature_dict = {
            '晨起时间波动': feat['晨起时间波动'],
            '睡眠碎片化': feat['睡眠碎片化'],
            '昼夜节律规律性': feat['昼夜节律规律性'],
            '活动模式特征': feat['活动模式特征']
        }
        feature_list.append(feature_dict)

    # 创建风险标签
    features_with_risks, risks = create_training_dataset(feature_list)

    # 训练模型
    predictor = RiskPredictor()
    results = predictor.train_risk_model(features_with_risks, risks)

    assert 'cross_validation' in results, "Missing cross_validation"
    assert 'test_evaluation' in results, "Missing test_evaluation"
    assert 'feature_importance' in results, "Missing feature_importance"

    # 验证交叉验证分数在合理范围（或为 0）
    cv_mean = results['cross_validation']['mean']
    assert cv_mean is not None, "CV mean should not be None"
    assert -1 <= cv_mean <= 1 or cv_mean == 0, f"CV mean out of range: {cv_mean}"

    print("test_linear_model_training: PASSED")


def test_clustering_model():
    """测试 K-means 聚类模型"""
    from feature_extractor import extract_features
    from data_collector import DataCollector

    # 创建多个样本（至少 3 个）
    samples = []
    collector = DataCollector()
    for seed in [42, 100, 200, 300]:
        df = collector.collect('simulate', days=7, seed=seed)
        sample = {'records': df.to_dict('records')}
        features = extract_features(sample)
        samples.append(features)

    feature_list = []
    for feat in samples:
        feature_dict = {
            '晨起时间波动': feat['晨起时间波动'],
            '睡眠碎片化': feat['睡眠碎片化'],
            '昼夜节律规律性': feat['昼夜节律规律性'],
            '活动模式特征': feat['活动模式特征']
        }
        feature_list.append(feature_dict)

    # 训练聚类模型
    predictor = RiskPredictor()
    results = predictor.train_clustering_model(feature_list, n_clusters=3)

    assert 'cluster_labels' in results, "Missing cluster_labels"
    assert 'cluster_centers' in results, "Missing cluster_centers"
    assert len(results['cluster_labels']) == len(feature_list), "Cluster labels count mismatch"

    print("test_clustering_model: PASSED")


def test_cluster_to_risk_conversion():
    """测试簇预测转换为风险等级"""
    from feature_extractor import extract_features
    from data_collector import DataCollector

    collector = DataCollector()
    # 创建多个样本用于训练聚类模型（至少 3 个）
    samples = []
    for seed in [42, 100, 200]:
        df = collector.collect('simulate', days=7, seed=seed)
        sample = {'records': df.to_dict('records')}
        features = extract_features(sample)
        samples.append(features)

    predictor = RiskPredictor()
    # 训练聚类模型
    feature_list = []
    for feat in samples:
        feature_dict = {
            '晨起时间波动': feat['晨起时间波动'],
            '睡眠碎片化': feat['睡眠碎片化'],
            '昼夜节律规律性': feat['昼夜节律规律性'],
            '活动模式特征': feat['活动模式特征']
        }
        feature_list.append(feature_dict)
    predictor.train_clustering_model(feature_list, n_clusters=3)

    # 使用第一个样本的 features 进行预测
    features = samples[0]

    # 预测簇
    cluster_pred = predictor.predict_cluster(features)
    cluster_id = cluster_pred['cluster_id']

    assert 0 <= cluster_id <= 2, f"Cluster ID out of range: {cluster_id}"

    print("test_cluster_to_risk_conversion: PASSED")


def test_model_comparison():
    """测试模型性能对比"""
    from feature_extractor import extract_features
    from data_collector import DataCollector

    samples = []
    collector = DataCollector()
    for seed in [42, 100, 200]:
        df = collector.collect('simulate', days=7, seed=seed)
        sample = {'records': df.to_dict('records')}
        features = extract_features(sample)
        samples.append(features)

    feature_list = []
    risks = []
    for feat in samples:
        feature_dict = {
            '晨起时间波动': feat['晨起时间波动'],
            '睡眠碎片化': feat['睡眠碎片化'],
            '昼夜节律规律性': feat['昼夜节律规律性'],
            '活动模式特征': feat['活动模式特征']
        }
        feature_list.append(feature_dict)
        # 计算风险
        wake_var = feat['晨起时间波动']['standard_deviation']
        frag_score = feat['睡眠碎片化']['fragmentation_score']
        circadian = feat['昼夜节律规律性']['circadian_rhythm_score']
        activity_reg = feat['活动模式特征']['regularity_score']
        risk = wake_var * 1.5 + frag_score * 0.8 + (10 - circadian) * 0.6 + (10 - activity_reg) * 0.4
        risks.append(round(max(0, min(10, risk / 3.3)), 2))

    predictor = RiskPredictor()
    results = predictor.compare_models(feature_list, risks)

    assert 'linear_regression' in results, "Missing linear_regression"
    assert 'kmeans_clustering' in results, "Missing kmeans_clustering"
    assert 'comparison' in results, "Missing comparison"

    print("test_model_comparison: PASSED")


def test_feature_matrix_building():
    """测试特征矩阵构建"""
    predictor = RiskPredictor()

    feature_list = [
        {
            '晨起时间波动': {'standard_deviation': 0.5},
            '睡眠碎片化': {'fragmentation_score': 3},
            '昼夜节律规律性': {'circadian_rhythm_score': 6},
            '活动模式特征': {'regularity_score': 7}
        },
        {
            '晨起时间波动': {'standard_deviation': 1.2},
            '睡眠碎片化': {'fragmentation_score': 5},
            '昼夜节律规律性': {'circadian_rhythm_score': 4},
            '活动模式特征': {'regularity_score': 6}
        }
    ]

    matrix = predictor._build_feature_matrix(feature_list)
    assert matrix.shape == (2, 4), f"Wrong shape: {matrix.shape}"

    print("test_feature_matrix_building: PASSED")


def run_all_tests():
    """运行所有测试"""
    tests = [
        test_risk_score_bounds,
        test_default_prediction,
        test_linear_model_training,
        test_clustering_model,
        test_cluster_to_risk_conversion,
        test_model_comparison,
        test_feature_matrix_building
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"{test.__name__}: FAILED - {e}")
            failed += 1
        except Exception as e:
            print(f"{test.__name__}: ERROR - {e}")
            failed += 1

    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
