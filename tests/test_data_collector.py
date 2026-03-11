"""
Unit tests for data_collector module

Tests:
- file source: loading JSON/CSV files
- simulate source: generating simulated data
- manual source: parsing manual JSON input
"""

import sys
import os
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collector import DataCollector, get_sample_data


def test_file_source():
    """测试从文件加载数据"""
    # 创建临时 JSON 文件（直接数组格式）
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump([
            {"timestamp": "2026-03-01T22:00:00", "activity_level": 0.2, "sleep_state": 1},
            {"timestamp": "2026-03-01T06:00:00", "activity_level": 0.8, "sleep_state": 0}
        ], f)
        temp_file = f.name

    try:
        collector = DataCollector()
        result = collector.collect('file', file_path=temp_file)

        # data_collector.collect 返回 DataFrame
        assert len(result) == 2, f"Expected 2 records, got {len(result)}"
        assert 'timestamp' in result.columns, "Missing timestamp column"
        assert 'activity_level' in result.columns, "Missing activity_level column"
        assert 'sleep_state' in result.columns, "Missing sleep_state column"

        print("test_file_source: PASSED")
    finally:
        os.unlink(temp_file)


def test_simulate_source():
    """测试模拟数据生成"""
    collector = DataCollector()

    # 测试 3 天
    df = collector.collect('simulate', days=3, seed=42)
    assert len(df) > 0, "No records generated"
    assert 'day' in df.columns, "Missing day column"

    # 验证时间范围
    hours = [t.hour for t in df['timestamp']]
    assert min(hours) >= 0, f"Invalid hour: {min(hours)}"
    assert max(hours) < 24, f"Invalid hour: {max(hours)}"

    print("test_simulate_source: PASSED")


def test_manual_source():
    """测试手动输入 JSON"""
    collector = DataCollector()
    input_data = json.dumps({
        "records": [
            {"timestamp": "2026-03-01T22:30:00", "activity_level": 0.2, "sleep_state": 1},
            {"timestamp": "2026-03-01T06:30:00", "activity_level": 0.8, "sleep_state": 0}
        ]
    })

    df = collector.collect('manual', input_data=input_data)
    assert len(df) == 2, f"Expected 2 records, got {len(df)}"

    # 测试无效 JSON
    try:
        collector.collect('manual', input_data="not json")
        assert False, "Should raise ValueError for invalid JSON"
    except ValueError as e:
        assert "Invalid JSON" in str(e), f"Wrong error message: {e}"

    print("test_manual_source: PASSED")


def test_get_sample_data():
    """测试 get_sample_data 函数"""
    sample = get_sample_data(days=7)

    assert 'records' in sample, "Missing records key"
    assert len(sample['records']) > 0, "Empty records"
    assert sample['total_records'] == len(sample['records']), "total_records mismatch"

    # 验证记录结构
    for record in sample['records']:
        assert 'timestamp' in record, "Missing timestamp"
        assert 'activity_level' in record, "Missing activity_level"
        assert 'sleep_state' in record, "Missing sleep_state"
        assert 'day' in record, "Missing day"

    print("test_get_sample_data: PASSED")


def test_standardization():
    """测试数据标准化"""
    collector = DataCollector()

    # 测试无 day 字段的数据
    data_without_day = {
        "records": [
            {"timestamp": "2026-03-01T22:00:00", "activity_level": 0.2, "sleep_state": 1}
        ]
    }
    df = collector._standardize_dataframe(data_without_day['records'])
    assert 'day' in df.columns, "day should be auto-filled"

    # 测试无 activity_level 的数据（应自动推断）
    data_no_activity = {
        "records": [
            {"timestamp": "2026-03-01T22:00:00", "sleep_state": 1}
        ]
    }
    df = collector._standardize_dataframe(data_no_activity['records'])
    assert 'activity_level' in df.columns, "activity_level should be auto-filled"

    print("test_standardization: PASSED")


def run_all_tests():
    """运行所有测试"""
    tests = [
        test_file_source,
        test_simulate_source,
        test_manual_source,
        test_get_sample_data,
        test_standardization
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
