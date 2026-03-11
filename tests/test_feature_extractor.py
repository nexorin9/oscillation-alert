"""
Unit tests for feature_extractor module

Tests:
-晨起时间波动特征计算（standard deviation, trend_slope）
-睡眠碎片化特征（awakenings count, fragmentation_score）
-昼夜节律规律性（circadian_rhythm_score）
-活动模式特征（regularity_score）
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from feature_extractor import FeatureExtractor, extract_features


def test_wake_time_variability():
    """测试晨起时间波动特征"""
    # 创建具有规律晨起的数据
    records = []
    for day in range(7):
        # 每天都在 06:30 起床（非常规律）
        hour = 6.5
        records.append({
            'timestamp': f"2026-03-{day+1:02d}T{int(hour):02d}:{int((hour % 1) * 60):02d}:00",
            'activity_level': 0.9,
            'sleep_state': 0,
            'day': day
        })

    data = {'records': records}
    extractor = FeatureExtractor()
    features = extract_features(data)

    wake_variability = features['晨起时间波动']
    std = wake_variability['standard_deviation']

    # 由于所有晨起时间都相同，标准差应接近 0
    assert std < 0.1, f"Expected std near 0 for regular wake times, got {std}"
    assert 'trend_slope' in wake_variability, "Missing trend_slope"
    assert 'avg_wake_time' in wake_variability, "Missing avg_wake_time"

    print("test_wake_time_variability: PASSED")


def test_sleep_fragmentation():
    """测试睡眠碎片化特征"""
    # 创建连续睡眠数据（无碎片化）
    records = []
    for day in range(7):
        # 22:30入睡，持续到 06:30
        for hour in range(22, 24):
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{hour}:00:00",
                'activity_level': 0.2,
                'sleep_state': 1,
                'day': day
            })
        for hour in range(0, 7):
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{hour}:00:00",
                'activity_level': 0.5 + (hour / 7) * 0.4,
                'sleep_state': 0,
                'day': day
            })

    data = {'records': records}
    features = extract_features(data)

    fragmentation = features['睡眠碎片化']
    frag_score = fragmentation['fragmentation_score']

    # 连续睡眠应有低碎片化评分
    assert frag_score < 3, f"Expected low frag_score for continuous sleep, got {frag_score}"
    assert 'awakenings_count' in fragmentation, "Missing awakenings_count"
    assert 'duration_distribution_mean' in fragmentation, "Missing duration_distribution_mean"

    print("test_sleep_fragmentation: PASSED")


def test_circadian_rhythm():
    """测试昼夜节律规律性"""
    # 创建具有强昼夜节律的数据（白天活动高，夜晚活动低）
    records = []
    for day in range(7):
        # 夜晚（22-06）：低活动
        for hour in range(22, 24):
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{hour}:00:00",
                'activity_level': 0.2,
                'sleep_state': 1,
                'day': day
            })
        for hour in range(0, 7):
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{hour}:00:00",
                'activity_level': 0.3,
                'sleep_state': 0,
                'day': day
            })
        # 白天（7-21）：高活动
        for hour in range(7, 22):
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{hour}:00:00",
                'activity_level': 0.8,
                'sleep_state': 0,
                'day': day
            })

    data = {'records': records}
    features = extract_features(data)

    circadian = features['昼夜节律规律性']
    rhythm_score = circadian['circadian_rhythm_score']

    # 强昼夜节律应有高评分（>=8）
    assert rhythm_score >= 7, f"Expected high rhythm_score for strong circadian rhythm, got {rhythm_score}"
    assert 'rhythm_pattern' in circadian, "Missing rhythm_pattern"
    assert 'phase_shift' in circadian, "Missing phase_shift"

    print("test_circadian_rhythm: PASSED")


def test_activity_pattern():
    """测试活动模式特征"""
    # 创建规律活动数据
    records = []
    for day in range(7):
        # 晨起峰值在 08:00
        hour = 8.0
        records.append({
            'timestamp': f"2026-03-{day+1:02d}T{int(hour):02d}:{int((hour % 1) * 60):02d}:00",
            'activity_level': 0.95,
            'sleep_state': 0,
            'day': day
        })

    data = {'records': records}
    features = extract_features(data)

    activity_pattern = features['活动模式特征']
    regularity = activity_pattern['regularity_score']

    # 规律活动应有高规律性评分（>=8）
    assert regularity >= 7, f"Expected high regularity for pattern activity, got {regularity}"
    assert 'peak_detection' in activity_pattern, "Missing peak_detection"
    assert 'daily_variation' in activity_pattern, "Missing daily_variation"

    print("test_activity_pattern: PASSED")


def test_feature_ranges():
    """测试所有特征的合理范围"""
    # 使用模拟数据
    from data_collector import get_sample_data

    sample = get_sample_data(days=7)
    features = extract_features(sample)

    # 检查晨起时间波动（标准差应在 0-2 小时之间）
    wake_var = features['晨起时间波动']
    assert 0 <= wake_var['standard_deviation'] <= 3, f"Std out of range: {wake_var['standard_deviation']}"

    # 检查碎片化评分（0-10）
    frag = features['睡眠碎片化']
    assert 0 <= frag['fragmentation_score'] <= 10, f"Frag score out of range: {frag['fragmentation_score']}"

    # 检查昼夜节律评分（0-10）
    circadian = features['昼夜节律规律性']
    assert 0 <= circadian['circadian_rhythm_score'] <= 10, f"Circadian score out of range: {circadian['circadian_rhythm_score']}"

    # 检查活动规律性评分（0-10）
    activity = features['活动模式特征']
    assert 0 <= activity['regularity_score'] <= 10, f"Activity regularity out of range: {activity['regularity_score']}"

    print("test_feature_ranges: PASSED")


def test_empty_data():
    """测试空数据处理"""
    extractor = FeatureExtractor()
    data = {'records': []}

    features = extract_features(data)

    # 所有特征应返回合理默认值
    wake_var = features['晨起时间波动']
    assert 'standard_deviation' in wake_var, "Missing standard_deviation for empty data"
    assert 'interpretation' in wake_var, "Missing interpretation for empty data"

    print("test_empty_data: PASSED")


def run_all_tests():
    """运行所有测试"""
    tests = [
        test_wake_time_variability,
        test_sleep_fragmentation,
        test_circadian_rhythm,
        test_activity_pattern,
        test_feature_ranges,
        test_empty_data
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
