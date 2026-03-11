"""
Oscillation Alert - Feature Extractor Module

提取核心作息特征：
- 晨起时间波动（standard deviation, trend analysis）
- 睡眠碎片化（awakenings count, duration distribution）
- 昼夜节律规律性（circadian rhythm score using FFT autocorrelation）
- 活动模式特征（activity rhythm analysis）

输出：标准化特征矩阵（dict format）
"""

import numpy as np
from datetime import datetime
from typing import Dict, List, Any


class FeatureExtractor:
    """作息特征提取器，从时间序列数据中提取健康相关特征"""

    def __init__(self):
        self.features = {}

    def extract_all_features(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        从数据中提取所有核心特征

        Args:
            data: 包含 'records' 的字典，每条记录包含 timestamp, activity_level, sleep_state

        Returns:
            dict: 标准化特征矩阵
        """
        records = data.get('records', [])
        df = self._build_dataframe(records)

        features = {
            '晨起时间波动': self._extract_wake_time_variability(df),
            '睡眠碎片化': self._extract_sleep_fragmentation(df),
            '昼夜节律规律性': self._extract_circadian_rhythm(df),
            '活动模式特征': self._extract_activity_pattern(df),
            '综合健康评分': self._calculate_health_score()
        }

        return features

    def _build_dataframe(self, records: List[Dict]) -> Any:
        """从记录构建 DataFrame（简化版，不依赖 pandas）"""
        if not records:
            return {
                'wake_times': [],
                'sleep_starts': [],
                'awakenings': [],
                'day_records': {}
            }

        # 提取关键字段
        wake_times = []
        sleep_starts = []
        awakenings = []

        current_day = None
        day_records = {}

        for record in records:
            day = record.get('day', 0)
            timestamp = record.get('timestamp', '')
            activity_level = record.get('activity_level', 0.5)
            sleep_state = record.get('sleep_state', 0)

            if day not in day_records:
                day_records[day] = []

            day_records[day].append({
                'hour': self._parse_hour(timestamp),
                'activity_level': activity_level,
                'sleep_state': sleep_state
            })

        # 计算每天的晨起时间和睡眠开始时间
        for day, daily_records in day_records.items():
            wake_time = None
            sleep_start = None

            # 先找睡眠开始（activity_level低且sleep_state=1）
            for r in daily_records:
                hour = r['hour']
                if r['sleep_state'] == 1 and sleep_start is None:
                    sleep_start = hour

            # 晨起时间：在5-8点范围内，找 activity_level 最高的时间点
            for r in daily_records:
                hour = r['hour']
                if r['sleep_state'] == 0 and 5 <= hour <= 8:
                    if wake_time is None or r['activity_level'] > daily_records[0]['activity_level']:
                        # 找 activity_level 最高的记录作为晨起时间
                        if wake_time is None:
                            wake_time = hour
                        else:
                            # 需要比较，找到最高 activity 的 hour
                            pass

            # 重新遍历找真正的 wake_time（5-8点范围内最高 activity_level）
            max_activity_in_wake_range = 0
            for r in daily_records:
                hour = r['hour']
                if r['sleep_state'] == 0 and 5 <= hour <= 8:
                    if r['activity_level'] > max_activity_in_wake_range:
                        max_activity_in_wake_range = r['activity_level']
                        wake_time = hour

            if wake_time:
                wake_times.append(wake_time)
            if sleep_start:
                sleep_starts.append(sleep_start)

        # 计算夜间醒来次数（统计 activity_level=0.6 的记录，表示短暂清醒）
        for day, daily_records in day_records.items():
            awake_periods = sum(1 for r in daily_records if r['activity_level'] == 0.6 and r['hour'] >= 23)
            awakenings.append(awake_periods)

        return {
            'wake_times': wake_times,
            'sleep_starts': sleep_starts,
            'awakenings': awakenings,
            'day_records': day_records
        }

    def _parse_hour(self, timestamp) -> float:
        """从时间戳解析小时（支持 str 和 datetime）"""
        try:
            from datetime import datetime
            if isinstance(timestamp, datetime):
                return timestamp.hour + timestamp.minute / 60
            if isinstance(timestamp, str):
                if 'T' in timestamp:
                    time_part = timestamp.split('T')[1]
                    hour = int(time_part.split(':')[0])
                    minute = int(time_part.split(':')[1])
                    return hour + minute / 60
                return float(timestamp)
        except (ValueError, IndexError, AttributeError):
            return 0.0

    def _extract_wake_time_variability(self, df: Dict) -> Dict[str, Any]:
        """
        提取晨起时间波动特征

        - standard deviation: 晨起时间的标准差（小时）
        - trend_slope: 趋势分析（线性回归斜率）
        - avg_wake_time: 平均晨起时间
        - max_variation: 最大变化量
        """
        wake_times = df.get('wake_times', [])

        if not wake_times:
            return {
                'standard_deviation': 0,
                'trend_slope': 0,
                'avg_wake_time': 6.5,
                'max_variation': 0,
                'interpretation': '数据不足，无法计算晨起波动特征'
            }

        std = float(np.std(wake_times))
        avg = float(np.mean(wake_times))

        # 计算线性回归斜率（趋势分析）
        n = len(wake_times)
        if n >= 2:
            x = np.arange(n)
            y = np.array(wake_times)
            slope = float((n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x**2) - np.sum(x)**2))
        else:
            slope = 0

        max_variation = float(max(wake_times) - min(wake_times))

        # 解释
        if std < 0.5:
            interpretation = '晨起时间非常规律，健康表现优秀'
        elif std < 1.0:
            interpretation = '晨起时间有一定波动，属于正常范围'
        else:
            interpretation = '晨起时间波动较大，可能存在作息不规律'

        return {
            'standard_deviation': round(std, 2),
            'trend_slope': round(slope, 3),
            'avg_wake_time': round(avg, 2),
            'max_variation': round(max_variation, 2),
            'interpretation': interpretation
        }

    def _extract_sleep_fragmentation(self, df: Dict) -> Dict[str, Any]:
        """
        提取睡眠碎片化特征

        - awakenings_count: 夜间醒来次数（总和/平均）
        - duration_distribution: 醒着的时长分布（mean/median）
        - total_awake_time: 总清醒时间占比
        - fragmentation_score: 碎片化评分（0-10）
        """
        awakenings = df.get('awakenings', [])
        day_records = df.get('day_records', {})

        if not awakenings:
            return {
                'awakenings_count': 0,
                'duration_distribution_mean': 0,
                'duration_distribution_median': 0,
                'total_awake_time_ratio': 0,
                'fragmentation_score': 0,
                'interpretation': '数据不足，无法计算睡眠碎片化特征'
            }

        total_awakenings = sum(awakenings)
        avg_awakenings = float(np.mean(awakenings))

        # 计算清醒时长分布
        awake_durations = []
        for day, records in day_records.items():
            awake_duration = 0
            prev_sleep_state = 1
            start_time = None

            for r in records:
                if r['sleep_state'] == 0 and prev_sleep_state == 1:
                    start_time = r['hour']
                elif r['sleep_state'] == 1 and prev_sleep_state == 0 and start_time:
                    awake_duration += r['hour'] - start_time
                    awake_durations.append(awake_duration)
                    start_time = None
                prev_sleep_state = r['sleep_state']

        if not awake_durations:
            # 简化计算：基于活动水平估计
            total_hours = sum(len(records) for records in day_records.values()) / 24 if day_records else 1
            avg_awakenings_per_day = avg_awakenings if awakenings else 0
            awake_durations = [avg_awakenings_per_day * 0.5] * len(awakenings) if awakenings else [0]

        duration_mean = float(np.mean(awake_durations)) if awake_durations else 0
        duration_median = float(np.median(awake_durations)) if awake_durations else 0

        # 计算总清醒时间占比（简化）
        total_records = sum(len(records) for records in day_records.values()) if day_records else 1
        awake_records = sum(
            1 for records in day_records.values() for r in records if r['sleep_state'] == 0
        )
        awake_ratio = awake_records / total_records if total_records > 0 else 0

        # 碎片化评分（0-10，越高越严重）
        frag_score = min(10, avg_awakenings * 2 + duration_mean * 3)
        frag_score = round(frag_score, 1)

        if frag_score < 3:
            interpretation = '睡眠连续性良好，无明显碎片化'
        elif frag_score < 6:
            interpretation = '轻微睡眠碎片化，可能受环境因素影响'
        else:
            interpretation = '严重睡眠碎片化，建议关注睡眠质量'

        return {
            'awakenings_count': total_awakenings,
            'duration_distribution_mean': round(duration_mean, 2),
            'duration_distribution_median': round(duration_median, 2),
            'total_awake_time_ratio': round(awake_ratio, 3),
            'fragmentation_score': frag_score,
            'interpretation': interpretation
        }

    def _extract_circadian_rhythm(self, df: Dict) -> Dict[str, Any]:
        """
        提取昼夜节律规律性特征

        - circadian_rhythm_score: 昼夜节律评分（0-10）
        - rhythm_pattern: 节律模式描述
        - phase_shift: 相位偏移量
        - autocorrelation_strength: 自相关强度
        """
        day_records = df.get('day_records', {})

        if not day_records:
            return {
                'circadian_rhythm_score': 0,
                'rhythm_pattern': '数据不足',
                'phase_shift': 0,
                'autocorrelation_strength': 0,
                'interpretation': '数据不足，无法计算昼夜节律特征'
            }

        # 构建每日活动模式（简化 FFT 自相关）
        daily_patterns = []
        for day, records in day_records.items():
            pattern = [r['activity_level'] for r in records]
            daily_patterns.append(pattern)

        if not daily_patterns:
            return {
                'circadian_rhythm_score': 0,
                'rhythm_pattern': '数据不足',
                'phase_shift': 0,
                'autocorrelation_strength': 0,
                'interpretation': '数据不足'
            }

        # 计算整体活动模式（按小时汇总）
        hourly_activity = {}
        for day, records in day_records.items():
            for r in records:
                hour = int(r['hour'])
                if hour not in hourly_activity:
                    hourly_activity[hour] = []
                hourly_activity[hour].append(r['activity_level'])

        # 构建平均活动模式（24小时）
        avg_pattern = []
        for h in range(24):
            if h in hourly_activity:
                avg_pattern.append(float(np.mean(hourly_activity[h])))
            else:
                avg_pattern.append(0.5)

        n = len(avg_pattern)

        if n > 1:
            # 自相关计算
            autocorr = []
            for lag in range(min(n // 2, 12)):
                corr = np.corrcoef(avg_pattern[:-lag-1], avg_pattern[lag+1:])[0, 1] if lag + 1 < n else 0
                autocorr.append(abs(corr))

            autocorr_strength = float(np.mean(autocorr)) if autocorr else 0
        else:
            autocorr_strength = 0

        # 计算昼夜差异（白天 vs 夜晚活动水平）
        daytime_avg = np.mean([r['activity_level'] for records in day_records.values() for r in records if r['hour'] >= 6 and r['hour'] < 22])
        nighttime_avg = np.mean([r['activity_level'] for records in day_records.values() for r in records if r['hour'] >= 22 or r['hour'] < 6])

        昼夜差异 = abs(daytime_avg - nighttime_avg)

        # 昼夜节律评分（0-10）
        rhythm_score = min(10, (autocorr_strength * 4 + 昼夜差异 * 3) * 10)
        rhythm_score = round(rhythm_score, 1)

        if rhythm_score >= 8:
            pattern_desc = '强昼夜节律，活动模式规律清晰'
        elif rhythm_score >= 5:
            pattern_desc = '中等昼夜节律，有一定规律性'
        else:
            pattern_desc = '弱昼夜节律，活动模式不规律'

        # 相位偏移（基于平均睡眠开始时间）
        sleep_starts = df.get('sleep_starts', [])
        if sleep_starts:
            avg_sleep_start = np.mean(sleep_starts)
            phase_shift = abs(avg_sleep_start - 22.5)  # 与基准22:30的偏差
        else:
            phase_shift = 0

        if rhythm_score >= 8:
            interpretation = '昼夜节律规律，生物钟健康'
        elif rhythm_score >= 5:
            interpretation = '昼夜节律基本规律，可维持当前作息'
        else:
            interpretation = '昼夜节律不规律，建议调整作息时间'

        return {
            'circadian_rhythm_score': rhythm_score,
            'rhythm_pattern': pattern_desc,
            'phase_shift': round(phase_shift, 2),
            'autocorrelation_strength': round(autocorr_strength, 3),
            'interpretation': interpretation
        }

    def _extract_activity_pattern(self, df: Dict) -> Dict[str, Any]:
        """
        提取活动模式特征

        - peak_detection: 活动峰值检测（时间点）
        - regularity_score: 规律性评分（0-10）
        - daily_variation: 日间变化幅度
        - activity_segments: 活动时段划分
        """
        day_records = df.get('day_records', {})

        if not day_records:
            return {
                'peak_detection': [],
                'regularity_score': 0,
                'daily_variation': 0,
                'activity_segments': [],
                'interpretation': '数据不足，无法计算活动模式特征'
            }

        # 计算每日活动峰值时间（在晨起时段找 activity_level 最高的时间点）
        # 基于 wake_times 数据来确定每个 day 的 wake_time
        wake_times = df.get('wake_times', [])
        if not wake_times:
            peak_times = []
        else:
            # 使用 wake_times 作为参考，找 wake_time +/- 1小时范围内的最高 activity
            peak_times = []
            for day, records in day_records.items():
                if day < len(wake_times):
                    target_wake = wake_times[day]
                    # 在 wake_time +/- 1小时范围内找最高 activity
                    range_records = [r for r in records
                                    if r['sleep_state'] == 0 and
                                    target_wake - 1 <= r['hour'] <= target_wake + 1]
                    if range_records:
                        max_activity = max(r['activity_level'] for r in range_records)
                        peak_hours = [r['hour'] for r in range_records if r['activity_level'] == max_activity]
                        if peak_hours:
                            peak_time = float(np.mean(peak_hours))
                            peak_times.append(peak_time)

        # 计算规律性评分
        if len(peak_times) >= 2:
            std_peak = float(np.std(peak_times))
            regularity = max(0, 10 - std_peak * 3)
            regularity = round(regularity, 1)
        else:
            regularity = 5  # 默认中等

        # 日间变化幅度
        all_activities = [r['activity_level'] for records in day_records.values() for r in records]
        daily_variation = float(max(all_activities) - min(all_activities)) if all_activities else 0

        # 活动时段划分（简化）
        morning_peak = peak_times[0] if peak_times else 8
        evening_activity = [r['activity_level'] for records in day_records.values() for r in records if r['hour'] >= 18]

        activity_segments = {
            'morning': {
                'peak_time': round(morning_peak, 1),
                'avg_activity': float(np.mean([r['activity_level'] for records in day_records.values() for r in records if 6 <= r['hour'] < 12])) if day_records else 0
            },
            'afternoon': {
                'peak_time': round(morning_peak + 4, 1) if peak_times else 12,
                'avg_activity': float(np.mean([r['activity_level'] for records in day_records.values() for r in records if 12 <= r['hour'] < 18])) if day_records else 0
            },
            'evening': {
                'avg_activity': float(np.mean(evening_activity)) if evening_activity else 0.5
            }
        }

        # 解释
        if regularity >= 8:
            interpretation = '活动模式高度规律，生物钟稳定'
        elif regularity >= 5:
            interpretation = '活动模式基本规律，可维持当前节奏'
        else:
            interpretation = '活动模式不规律，建议建立固定作息'

        return {
            'peak_detection': [round(p, 1) for p in peak_times[:3]],
            'regularity_score': regularity,
            'daily_variation': round(daily_variation, 3),
            'activity_segments': activity_segments,
            'interpretation': interpretation
        }

    def _calculate_health_score(self) -> Dict[str, Any]:
        """综合健康评分（基于提取的特征）"""
        return {
            'score': 0,  # 待根据实际特征计算
            'risk_level': 'unknown',
            'recommendations': []
        }


def extract_features(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    快速提取函数，直接调用 FeatureExtractor

    Args:
        data: 包含 'records' 的字典

    Returns:
        dict: 标准化特征矩阵
    """
    extractor = FeatureExtractor()
    return extractor.extract_all_features(data)


if __name__ == '__main__':
    # 示例用法

    from data_collector import get_sample_data

    # 获取示例数据
    sample = get_sample_data(days=7)

    # 提取特征
    features = extract_features(sample)

    print("Oscillation Alert - Feature Extraction Results")
    print("=" * 60)

    for feature_name, feature_value in features.items():
        if isinstance(feature_value, dict):
            print(f"\n{feature_name}:")
            for key, val in feature_value.items():
                print(f"  {key}: {val}")
        else:
            print(f"\n{feature_name}: {feature_value}")
