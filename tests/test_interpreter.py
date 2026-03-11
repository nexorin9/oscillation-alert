"""
Unit tests for interpreter module

Tests:
- LLMInterpreter initialization
- Fallback template usage (when no API key)
- Cache mechanism
- Result formatting
"""

import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interpreter import LLMInterpreter, interpret_results


def test_interpreter_initialization():
    """测试解释器初始化"""
    # 无 API key 初始化（应使用 fallback）
    interpreter = LLMInterpreter()
    assert interpreter.provider in ['openai', 'anthropic'], "Invalid provider"
    assert hasattr(interpreter, 'cache'), "Missing cache attribute"

    print("test_interpreter_initialization: PASSED")


def test_fallback_template():
    """测试 fallback 模板使用（无 API key）"""
    features = {
        '晨起时间波动': {'standard_deviation': 0.5, 'interpretation': '正常'},
        '睡眠碎片化': {'fragmentation_score': 3, 'interpretation': '轻微碎片化'},
        '昼夜节律规律性': {'circadian_rhythm_score': 7, 'interpretation': '基本规律'},
        '活动模式特征': {'regularity_score': 8, 'interpretation': '高度规律'}
    }
    prediction = {
        'risk_score': 4.5,
        'risk_level': 'medium'
    }

    interpreter = LLMInterpreter()
    result = interpreter.interpret(features, prediction)

    assert 'text_report' in result, "Missing text_report"
    assert 'risk_level' in result, "Missing risk_level"
    assert 'generated_at' in result, "Missing generated_at"

    # 应包含 fallback 模板内容
    text_report = result['text_report']
    assert '中等风险' in text_report or 'medium' in text_report.lower(), "Missing risk level in report"

    print("test_fallback_template: PASSED")


def test_low_risk_fallback():
    """测试低风险 fallback"""
    features = {
        '晨起时间波动': {'standard_deviation': 0.2, 'interpretation': '非常规律'},
        '睡眠碎片化': {'fragmentation_score': 1, 'interpretation': '良好'},
        '昼夜节律规律性': {'circadian_rhythm_score': 9, 'interpretation': '强节律'},
        '活动模式特征': {'regularity_score': 9, 'interpretation': '高度规律'}
    }
    prediction = {
        'risk_score': 2.0,
        'risk_level': 'low'
    }

    interpreter = LLMInterpreter()
    result = interpreter.interpret(features, prediction)

    text_report = result['text_report']
    assert '低风险' in text_report or 'low' in text_report.lower(), "Missing low risk label"

    print("test_low_risk_fallback: PASSED")


def test_high_risk_fallback():
    """测试高风险 fallback"""
    features = {
        '晨起时间波动': {'standard_deviation': 1.5, 'interpretation': '不规律'},
        '睡眠碎片化': {'fragmentation_score': 8, 'interpretation': '严重碎片化'},
        '昼夜节律规律性': {'circadian_rhythm_score': 3, 'interpretation': '弱节律'},
        '活动模式特征': {'regularity_score': 4, 'interpretation': '不规律'}
    }
    prediction = {
        'risk_score': 8.5,
        'risk_level': 'high'
    }

    interpreter = LLMInterpreter()
    result = interpreter.interpret(features, prediction)

    text_report = result['text_report']
    assert '高风险' in text_report or 'high' in text_report.lower(), "Missing high risk label"
    assert '医生' in text_report or 'doctor' in text_report.lower(), "Missing doctor warning"

    print("test_high_risk_fallback: PASSED")


def test_cache_mechanism():
    """测试缓存机制"""
    features = {
        '晨起时间波动': {'standard_deviation': 0.5},
        '睡眠碎片化': {'fragmentation_score': 3},
        '昼夜节律规律性': {'circadian_rhythm_score': 6},
        '活动模式特征': {'regularity_score': 7}
    }
    prediction = {
        'risk_score': 5.0,
        'risk_level': 'medium'
    }

    interpreter = LLMInterpreter()

    # 第一次调用
    result1 = interpreter.interpret(features, prediction)

    # 第二次调用（应使用缓存）
    result2 = interpreter.interpret(features, prediction)

    assert result1['text_report'] == result2['text_report'], "Cache not working - results differ"

    print("test_cache_mechanism: PASSED")


def test_result_formatting():
    """测试结果格式化"""
    features = {
        '晨起时间波动': {'standard_deviation': 0.5},
        '睡眠碎片化': {'fragmentation_score': 3},
        '昼夜节律规律性': {'circadian_rhythm_score': 6},
        '活动模式特征': {'regularity_score': 7}
    }
    prediction = {
        'risk_score': 5.0,
        'risk_level': 'medium'
    }

    interpreter = LLMInterpreter()
    result = interpreter.interpret(features, prediction)

    # 验证结果结构
    assert isinstance(result['text_report'], str), "text_report should be string"
    assert isinstance(result['risk_level'], str), "risk_level should be string"
    assert len(result['generated_at']) > 0, "generated_at should not be empty"

    print("test_result_formatting: PASSED")


def test_provider_switch():
    """测试 provider 切换"""
    # OpenAI
    interpreter_openai = LLMInterpreter(model_provider='openai')
    assert interpreter_openai.provider == 'openai', "Wrong provider"

    # Anthropic
    interpreter_anthropic = LLMInterpreter(model_provider='anthropic')
    assert interpreter_anthropic.provider == 'anthropic', "Wrong provider"

    print("test_provider_switch: PASSED")


def test_interpret_results_function():
    """测试 interpret_results 快速函数"""
    features = {
        '晨起时间波动': {'standard_deviation': 0.5},
        '睡眠碎片化': {'fragmentation_score': 3},
        '昼夜节律规律性': {'circadian_rhythm_score': 6},
        '活动模式特征': {'regularity_score': 7}
    }
    prediction = {
        'risk_score': 5.0,
        'risk_level': 'medium'
    }

    result = interpret_results(features, prediction)
    assert 'text_report' in result, "Missing text_report"
    assert 'risk_level' in result, "Missing risk_level"

    print("test_interpret_results_function: PASSED")


def run_all_tests():
    """运行所有测试"""
    tests = [
        test_interpreter_initialization,
        test_fallback_template,
        test_low_risk_fallback,
        test_high_risk_fallback,
        test_cache_mechanism,
        test_result_formatting,
        test_provider_switch,
        test_interpret_results_function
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
