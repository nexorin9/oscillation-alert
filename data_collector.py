"""
Oscillation Alert - Data Collector Module

支持三种数据源：
1. 公开学术数据集下载（Fitbit、Sleep SSC等）
2. 模拟数据生成（sine waves + noise）
3. CLI 手动输入（JSON format）

输出：标准化 DataFrame
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os


class DataCollector:
    """作息数据收集器，整合多种数据源"""

    def __init__(self):
        self.data_sources = {
            'file': self._load_from_file,
            'simulate': self._generate_simulated_data,
            'manual': self._parse_manual_input
        }

    def _load_from_file(self, file_path: str) -> pd.DataFrame:
        """从文件加载数据（JSON or CSV）"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif file_path.endswith('.csv'):
            data = pd.read_csv(file_path).to_dict('records')
        else:
            raise ValueError("Unsupported file format. Use .json or .csv")

        return self._standardize_dataframe(data)

    def _generate_simulated_data(self, days: int = 7, seed: int = None) -> pd.DataFrame:
        """生成模拟睡眠时间序列数据

        使用 sine waves + noise 模拟：
        - 基础节律：24小时周期
        - 睡眠时段：通常在22:00-06:00
        - 添加随机波动（晨起时间变化、睡眠碎片化）
        """
        if seed is not None:
            np.random.seed(seed)

        records = []
        base_sleep_start = 22.5  # 22:30
        base_wake_time = 6.5     # 06:30

        for day in range(days):
            # 晨起时间波动（标准差约0.8小时）
            wake_time_variation = np.random.normal(0, 0.8)
            sleep_start = base_sleep_start + np.random.normal(0, 0.5)
            wake_time = base_wake_time + wake_time_variation

            # 确保时间在合理范围内
            sleep_start = max(18, min(23, sleep_start))
            wake_time = max(4, min(9, wake_time))

            # 睡眠碎片化：0-5次夜间醒来（泊松分布）
            awakenings = np.random.poisson(1.5)

            # 构建时间序列（24小时完整周期）
            current_hour = sleep_start
            while current_hour < wake_time:
                # 睡眠时段：从 sleep_start 到 wake_time
                records.append({
                    'timestamp': datetime.now().replace(hour=int(current_hour), minute=int((current_hour % 1) * 60), second=0),
                    'activity_level': 0.2,
                    'sleep_state': 1,
                    'day': day
                })
                current_hour += 1

            # 清醒时段：从 wake_time 到午夜（24）
            while current_hour < 24:
                records.append({
                    'timestamp': datetime.now().replace(hour=int(current_hour), minute=int((current_hour % 1) * 60), second=0),
                    'activity_level': np.random.uniform(0.7, 1.0),
                    'sleep_state': 0,
                    'day': day
                })
                current_hour += 1

            # 添加夜间醒来事件（在23点到午夜之间）
            for _ in range(awakenings):
                awakening_hour = np.random.uniform(23, 24)
                records.append({
                    'timestamp': datetime.now().replace(hour=int(awakening_hour), minute=0, second=0),
                    'activity_level': 0.6,
                    'sleep_state': 0,
                    'day': day
                })

        df = pd.DataFrame(records)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        return self._standardize_dataframe(records)

    def _parse_manual_input(self, input_data: str) -> pd.DataFrame:
        """解析手动输入的作息数据（JSON format）"""
        try:
            data = json.loads(input_data)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON input: {e}")

        return self._standardize_dataframe(data)

    def _standardize_dataframe(self, data) -> pd.DataFrame:
        """标准化数据格式

        - 统一时间格式为 ISO 8601
        - 填充缺失值
        - 确保关键字段存在
        """
        df = pd.DataFrame(data)

        # 标准化时间戳
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        elif 'date' in df.columns and 'time' in df.columns:
            df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'])

        # 确保关键字段存在
        required_fields = ['timestamp', 'activity_level', 'sleep_state']
        for field in required_fields:
            if field not in df.columns:
                if field == 'activity_level':
                    df[field] = np.where(df.get('sleep_state', 0) == 1, 0.2, 0.8)
                elif field == 'sleep_state':
                    df[field] = np.where(df.get('activity_level', 0.5) < 0.5, 1, 0)

        # 填充缺失值
        if 'day' not in df.columns:
            df['day'] = 0

        return df

    def collect(self, source_type: str, **kwargs) -> pd.DataFrame:
        """从指定数据源收集数据"""
        if source_type not in self.data_sources:
            raise ValueError(f"Unknown data source: {source_type}")

        return self.data_sources[source_type](**kwargs)


def download_public_dataset(dataset_name: str) -> pd.DataFrame:
    """
    下载公开学术数据集

    可用数据集：
    - 'fitbit': Fitbit 公开研究数据
    - 'sleep_ssc': Sleep SSC Dataset (PhysioNet)
    - 'shhs': Sleep Heart Health Study

    注意：实际下载需要注册和认证，此处返回模拟的元数据结构
    """
    dataset_info = {
        'fitbit': {
            'description': 'Fitbit公开研究项目 - activity and sleep data',
            'participants': 1000,
            'duration_days': 30,
            'fields': ['timestamp', 'steps', 'heart_rate', 'sleep_stage'],
            'access_url': 'https://www.fitbit.com/research',
            'requires_registration': True
        },
        'sleep_ssc': {
            'description': 'Sleep SSC Dataset - polysomnography recordings',
            'participants': 1546,
            'duration_days': 2,
            'fields': ['timestamp', 'sleep_stage', 'event_annotation'],
            'access_url': 'https://physionet.org/content/sleep-ssc/1.0/',
            'requires_registration': True
        },
        'shhs': {
            'description': 'Sleep Heart Health Study - PSG and actigraphy',
            'participants': 6000,
            'duration_days': 2,
            'fields': ['timestamp', 'activity_level', 'sleep_stage'],
            'access_url': 'https://www.sleepdata.org/datasets/shhs',
            'requires_registration': True
        }
    }

    if dataset_name not in dataset_info:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    info = dataset_info[dataset_name]

    # 返回元数据结构（实际数据需用户自行下载）
    return pd.DataFrame([{
        'source': dataset_name,
        'metadata': json.dumps(info),
        'download_required': info['requires_registration'],
        'sample_available': True
    }])


def get_sample_data(days: int = 7) -> dict:
    """获取示例睡眠数据（JSON format）"""
    np.random.seed(42)

    records = []
    for day in range(days):
        # 晨起时间波动模式：逐渐提前（6-8点范围）
        base_wake = 6.5 + (day * 0.1)  # 从06:30逐渐提前
        wake_time = base_wake + np.random.normal(0, 0.7)
        # 确保 wake_time 在合理范围（5-8点）
        wake_time = max(5.0, min(8.0, wake_time))

        # 睡眠开始时间（22-23点范围）
        sleep_start = 22.5 - np.random.uniform(0, 1)

        awakenings = np.random.poisson(1.2)

        # 构建一天的睡眠记录
        # 睡眠时段：从 sleep_start (22.x) 到午夜（sleep_state=1）
        hour = sleep_start
        while hour < 24:
            if hour < 24:
                records.append({
                    'timestamp': f"2026-03-{day+1:02d}T{int(hour):02d}:{int((hour % 1) * 60):02d}:00",
                    'activity_level': round(np.random.uniform(0.1, 0.4), 2),
                    'sleep_state': 1,
                    'day': day
                })
            hour += 1

        # 清醒时段：从午夜到 wake_time（晨起后活动逐渐增加）
        # 使用更精细的时间步进（每15分钟）
        current_hour = 0.0
        while current_hour < wake_time:
            # 晨起后 activity_level 逐渐上升，wake_time 时达到峰值
            base_activity = 0.3 + (current_hour / max(wake_time, 1)) * 0.4
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{int(current_hour):02d}:{int((current_hour % 1) * 60):02d}:00",
                'activity_level': round(np.random.uniform(base_activity, base_activity + 0.2), 2),
                'sleep_state': 0,
                'day': day
            })
            current_hour += 0.25  # 每15分钟一步

        # wake_time 后的清醒时段（到午夜，活动保持较高水平）
        for h in range(int(wake_time) + 1, 24):
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{h:02d}:00:00",
                'activity_level': round(np.random.uniform(0.7, 0.9), 2),
                'sleep_state': 0,
                'day': day
            })

        # 添加夜间醒来事件（在23点到午夜之间）
        for _ in range(awakenings):
            awakening_hour = np.random.uniform(23, 24)
            records.append({
                'timestamp': f"2026-03-{day+1:02d}T{int(awakening_hour):02d}:00:00",
                'activity_level': 0.6,
                'sleep_state': 0,
                'day': day
            })

    return {'records': records, 'total_records': len(records)}


if __name__ == '__main__':
    # 示例用法

    # 1. 模拟数据生成
    collector = DataCollector()
    df_simulated = collector.collect('simulate', days=7)
    print("Simulated data:")
    print(df_simulated.head(10))

    # 2. 获取示例数据
    sample = get_sample_data(days=3)
    print("\nSample data:")
    print(json.dumps(sample, indent=2, ensure_ascii=False))

    # 3. 公开数据集元信息
    print("\nPublic dataset info:")
    info = download_public_dataset('sleep_ssc')
    print(info.to_dict('records'))
