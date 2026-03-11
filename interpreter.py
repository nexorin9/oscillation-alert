"""
Oscillation Alert - LLM Interpreter Module

集成 OpenAI/Anthropic API，将数据分析结果转化为可读的健康建议报告。

Features:
- Structure: 特征数据 -> 健康解释文本（含风险等级说明）
- Cache: 缓存机制避免重复 API 调用
- Output: JSON + text report、风险等级标注（low/medium/high）
- Error handling: API failure fallback（使用预定义模板）
"""

import os
import json
import hashlib
from typing import Dict, Any, Optional
from datetime import datetime


try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


class InterpretCache:
    """缓存解释结果，避免重复 API 调用"""

    def __init__(self, cache_dir: str = None):
        if cache_dir is None:
            cache_dir = os.path.join(os.path.dirname(__file__), 'cache')
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _get_cache_key(self, features: Dict[str, Any], model_type: str) -> str:
        """生成缓存键（基于特征哈希）"""
        content = json.dumps(features, sort_keys=True) + model_type
        return hashlib.md5(content.encode()).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """获取缓存结果"""
        cache_file = os.path.join(self.cache_dir, f'{key}.json')
        if os.path.exists(cache_file):
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    def set(self, key: str, result: Dict[str, Any]) -> None:
        """保存缓存结果"""
        cache_file = os.path.join(self.cache_dir, f'{key}.json')
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


class LLMInterpreter:
    """LLM 解释器，将数据分析结果转化为健康建议"""

    def __init__(self, api_key: str = None, model_provider: str = 'openai'):
        """
        初始化解释器

        Args:
            api_key: API 密钥（可从环境变量读取）
            model_provider: 模型提供商 ('openai' 或 'anthropic')
        """
        self.provider = model_provider.lower()
        self.api_key = api_key or os.environ.get('LLM_API_KEY')

        # 缓存
        self.cache = InterpretCache()

        # 预定义模板（API failure fallback）
        self.fallback_templates = {
            'low': """【低风险】您的作息较为规律，生物钟健康。
建议：继续保持当前作息习惯，注意保持充足的睡眠时间。
""",
            'medium': """【中等风险】您的作息有一定波动，可能存在轻微不规律。
建议：
1. 尝试固定每天的入睡和起床时间
2. 减少睡前使用电子设备的时间
3. 保证卧室环境安静、黑暗
""",
            'high': """【高风险】您的作息存在明显问题，健康风险较高。
建议：
1. 立即调整作息时间，建立规律的睡眠周期
2. 避免熬夜，尽量在22:00-23:00入睡
3. 早晨固定时间起床（6:00-7:00）
4. 如问题持续，请咨询专业医生
"""
        }

    def _build_prompt(self, features: Dict[str, Any], prediction: Dict[str, Any]) -> str:
        """
        构建 prompt template：结构化特征数据 → 健康解释文本

        Args:
            features: 提取的特征字典
            prediction: 风险预测结果

        Returns:
            str: 完整的 prompt 文本
        """
        risk_level = prediction.get('risk_level', 'unknown')
        risk_score = prediction.get('risk_score', 0)

        # 格式化特征数据
        wake_variability = features.get('晨起时间波动', {})
        fragmentation = features.get('睡眠碎片化', {})
        circadian = features.get('昼夜节律规律性', {})
        activity_pattern = features.get('活动模式特征', {})

        prompt = f"""请根据以下作息数据分析结果，生成一份专业的健康建议报告。

【风险等级】
风险级别：{risk_level.upper()}
风险评分（0-10）：{risk_score}
{"高" if risk_score >= 7 else "中等" if risk_score >= 3 else "低"}健康风险

【晨起时间波动特征】
标准差（小时）：{wake_variability.get('standard_deviation', 0)}
趋势斜率：{wake_variability.get('trend_slope', 0)}
平均晨起时间：{wake_variability.get('avg_wake_time', 6.5)}点
最大变化量：{wake_variability.get('max_variation', 0)}小时
解释：{wake_variability.get('interpretation', '数据不足')}

【睡眠碎片化特征】
夜间醒来次数：{fragmentation.get('awakenings_count', 0)}
清醒时长平均值：{fragmentation.get('duration_distribution_mean', 0)}小时
碎片化评分（0-10）：{fragmentation.get('fragmentation_score', 0)}
解释：{fragmentation.get('interpretation', '数据不足')}

【昼夜节律规律性特征】
节律评分（0-10）：{circadian.get('circadian_rhythm_score', 0)}
节律模式：{circadian.get('rhythm_pattern', '数据不足')}
相位偏移：{circadian.get('phase_shift', 0)}小时
解释：{circadian.get('interpretation', '数据不足')}

【活动模式特征】
规律性评分（0-10）：{activity_pattern.get('regularity_score', 0)}
晨起峰值时间：{activity_pattern.get('peak_detection', [])}
日间变化幅度：{activity_pattern.get('daily_variation', 0)}

请生成一份中文健康建议报告，包含：
1. 风险等级说明（简明扼要）
2. 具体问题分析（基于特征数据）
3. 可操作的改进建议
4. 如果风险高，提醒咨询专业医生

要求：语言简洁专业，避免医学术语，适合普通读者理解。"""

        return prompt

    def _parse_llm_response(self, response: str, risk_level: str) -> Dict[str, Any]:
        """
        解析 LLM 响应，生成结构化输出

        Args:
            response: LLM 返回的文本
            risk_level: 风险等级（low/medium/high）

        Returns:
            dict: 结构化结果（JSON + text report）
        """
        return {
            'text_report': response.strip(),
            'risk_level': risk_level,
            'generated_at': datetime.now().isoformat()
        }

    def interpret(self, features: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        解释数据分析结果

        Args:
            features: 提取的特征字典
            prediction: 风险预测结果（含 risk_score 和 risk_level）

        Returns:
            dict: 包含 text_report、risk_level、generated_at
        """
        # 检查缓存
        cache_key = self.cache._get_cache_key(features, self.provider)
        cached_result = self.cache.get(cache_key)
        if cached_result is not None:
            return cached_result

        # API 调用
        try:
            if self.provider == 'openai' and OPENAI_AVAILABLE:
                result = self._interpret_openai(features, prediction)
            elif self.provider == 'anthropic' and ANTHROPIC_AVAILABLE:
                result = self._interpret_anthropic(features, prediction)
            else:
                # 使用 fallback 模板
                result = self._interpret_fallback(features, prediction)

        except Exception as e:
            print(f"API 调用失败：{e}，使用 fallback 模板")
            result = self._interpret_fallback(features, prediction)

        # 保存缓存
        self.cache.set(cache_key, result)
        return result

    def _interpret_openai(self, features: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
        """使用 OpenAI API 解释"""
        if not self.api_key:
            return self._interpret_fallback(features, prediction)

        prompt = self._build_prompt(features, prediction)
        risk_level = prediction.get('risk_level', 'medium')

        try:
            client = openai.OpenAI(api_key=self.api_key)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "你是一个健康顾问，擅长解释睡眠数据并给出专业建议。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3
            )

            text = response.choices[0].message.content
            return self._parse_llm_response(text, risk_level)

        except Exception as e:
            raise e

    def _interpret_anthropic(self, features: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
        """使用 Anthropic API 解释"""
        if not self.api_key:
            return self._interpret_fallback(features, prediction)

        prompt = self._build_prompt(features, prediction)
        risk_level = prediction.get('risk_level', 'medium')

        try:
            client = anthropic.Anthropic(api_key=self.api_key)
            response = client.messages.create(
                model="claude-3-5-sonnet-latest",
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1024
            )

            text = response.content[0].text
            return self._parse_llm_response(text, risk_level)

        except Exception as e:
            raise e

    def _interpret_fallback(self, features: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
        """使用预定义模板 fallback"""
        risk_level = prediction.get('risk_level', 'medium')
        template = self.fallback_templates.get(risk_level, self.fallback_templates['medium'])

        # 添加特征摘要到模板
        wake_var = features.get('晨起时间波动', {}).get('standard_deviation', 0)
        frag_score = features.get('睡眠碎片化', {}).get('fragmentation_score', 0)

        summary = f"\n【数据摘要】\n晨起波动：{wake_var}小时 | 碎片化评分：{frag_score}"

        return self._parse_llm_response(template + summary, risk_level)


def interpret_results(
    features: Dict[str, Any],
    prediction: Dict[str, Any],
    api_key: str = None,
    provider: str = 'openai'
) -> Dict[str, Any]:
    """
    快速解释函数，直接调用 LLMInterpreter

    Args:
        features: 提取的特征字典
        prediction: 风险预测结果
        api_key: API 密钥（可选）
        provider: 模型提供商 ('openai' 或 'anthropic')

    Returns:
        dict: 结构化解释结果
    """
    interpreter = LLMInterpreter(api_key=api_key, model_provider=provider)
    return interpreter.interpret(features, prediction)


if __name__ == '__main__':
    # 示例用法

    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from feature_extractor import extract_features
    from data_collector import get_sample_data
    from models.risk_predictor import RiskPredictor, create_training_dataset

    # 获取示例数据
    sample = get_sample_data(days=7)

    # 提取特征
    features = extract_features(sample)

    # 创建训练数据集并预测风险
    feature_list = []
    for feat in [features]:
        feature_dict = {
            '晨起时间波动': feat['晨起时间波动'],
            '睡眠碎片化': feat['睡眠碎片化'],
            '昼夜节律规律性': feat['昼夜节律规律性'],
            '活动模式特征': feat['活动模式特征']
        }
        feature_list.append(feature_dict)

    features_with_risks, risks = create_training_dataset(feature_list)
    predictor = RiskPredictor()
    prediction = predictor.predict_risk(features)

    # 解释结果
    print("=" * 60)
    print("Oscillation Alert - LLM Interpretation")
    print("=" * 60)
    print(f"\n风险预测：{prediction['risk_level']} (评分: {prediction['risk_score']})")

    # 使用 fallback 模板（无 API key）
    result = interpret_results(features, prediction)

    print("\n【健康建议报告】")
    print(result['text_report'])
    print(f"\n生成时间：{result['generated_at']}")
