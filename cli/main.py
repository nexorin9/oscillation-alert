"""
Oscillation Alert - CLI Command Line Interface

提供命令行入口支持数据输入、分析和报告输出。

Usage:
    python cli/main.py --input data.json --output report.txt
    python cli/main.py --simulate 7 --model linear
    python cli/main.py --verbose
"""

import argparse
import json
import os
import sys


def main():
    """CLI 主入口"""
    parser = argparse.ArgumentParser(
        prog='oscillation-alert',
        description='从日常作息时间序列自动推断健康风险，建立作息特征→风险预测模型。',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  python cli/main.py --input data.json              # 分析文件数据
  python cli/main.py --simulate 7                   # 生成7天模拟数据并分析
  python cli/main.py --manual '{"records": [...]}'  # 手动输入 JSON 数据
  python cli/main.py --verbose                      # 输出详细日志

支持的 API 提供商：
  - openai (默认)
  - anthropic

环境变量：
  - LLM_API_KEY: OpenAI 或 Anthropic API 密钥
"""
    )

    parser.add_argument(
        '--input', '-i',
        type=str,
        help='输入文件路径（JSON 格式）'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='输出报告文件路径（文本格式）'
    )
    parser.add_argument(
        '--simulate', '-s',
        type=int,
        metavar='DAYS',
        help='生成模拟数据并分析（指定天数）'
    )
    parser.add_argument(
        '--manual', '-m',
        type=str,
        help='手动输入 JSON 数据（直接传入 JSON 字符串）'
    )
    parser.add_argument(
        '--model', '-M',
        type=str,
        choices=['linear', 'clustering'],
        default='linear',
        help='选择分析模型：linear (默认) 或 clustering'
    )
    parser.add_argument(
        '--provider', '-P',
        type=str,
        choices=['openai', 'anthropic'],
        default='openai',
        help='LLM API 提供商：openai (默认) 或 anthropic'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='输出详细日志'
    )
    parser.add_argument(
        '--version', '-V',
        action='store_true',
        help='显示版本信息'
    )

    args = parser.parse_args()

    if args.version:
        print("Oscillation Alert v1.0.0")
        print("From: https://github.com/your-org/oscillation-alert")
        return 0

    # 验证输入模式
    input_modes = [
        args.input is not None,
        args.simulate is not None,
        args.manual is not None
    ]
    if sum(input_modes) > 1:
        print("Error: Multiple input modes specified. Use only one of --input, --simulate, or --manual.")
        return 1

    # 初始化模块（动态导入）
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from data_collector import DataCollector, get_sample_data
        from feature_extractor import FeatureExtractor, extract_features
        from models.risk_predictor import RiskPredictor, create_training_dataset
        from interpreter import LLMInterpreter, interpret_results
    except ImportError as e:
        print(f"Error: Failed to import modules: {e}")
        print("Please ensure all required files exist in oscillation-alert/")
        return 1

    # 数据收集
    data = None
    if args.input:
        if args.verbose:
            print(f"[INFO] Loading data from file: {args.input}")
        try:
            with open(args.input, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            collector = DataCollector()
            df = collector.collect('file', file_path=args.input)
            if args.verbose:
                print(f"[INFO] Loaded {len(df)} records from file")
            data = {'records': df.to_dict('records')}
        except FileNotFoundError:
            print(f"Error: File not found: {args.input}")
            return 1
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON in file: {e}")
            return 1

    elif args.simulate:
        if args.verbose:
            print(f"[INFO] Generating simulated data for {args.simulate} days")
        sample = get_sample_data(days=args.simulate)
        data = sample
        if args.verbose:
            print(f"[INFO] Generated {sample['total_records']} records")

    elif args.manual:
        if args.verbose:
            print("[INFO] Parsing manual JSON input")
        try:
            raw_data = json.loads(args.manual)
            collector = DataCollector()
            df = collector.collect('manual', input_data=args.manual)
            data = {'records': df.to_dict('records')}
            if args.verbose:
                print(f"[INFO] Parsed {len(df)} records from manual input")
        except json.JSONDecodeError as e:
            print(f"Error: Invalid JSON input: {e}")
            return 1

    else:
        # 默认：生成7天模拟数据
        if args.verbose:
            print("[INFO] No input specified, generating default simulated data (7 days)")
        sample = get_sample_data(days=7)
        data = sample
        if args.verbose:
            print(f"[INFO] Generated {sample['total_records']} records")

    # 特征提取
    if args.verbose:
        print("[INFO] Extracting features from data")
    extractor = FeatureExtractor()
    features = extract_features(data)

    # 风险预测
    if args.verbose:
        print(f"[INFO] Running risk prediction model: {args.model}")
    predictor = RiskPredictor()

    # 创建训练数据集（基于单样本或多个样本）
    feature_list = [{
        '晨起时间波动': features['晨起时间波动'],
        '睡眠碎片化': features['睡眠碎片化'],
        '昼夜节律规律性': features['昼夜节律规律性'],
        '活动模式特征': features['活动模式特征']
    }]
    features_with_risks, risks = create_training_dataset(feature_list)

    if args.model == 'linear':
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

    # LLM 解释
    if args.verbose:
        print(f"[INFO] Generating health report using {args.provider} API")
    interpreter = LLMInterpreter(model_provider=args.provider)
    result = interpreter.interpret(features, prediction)

    # 输出报告
    output_lines = []
    output_lines.append("=" * 60)
    output_lines.append("Oscillation Alert - Health Analysis Report")
    output_lines.append("=" * 60)
    output_lines.append("")
    output_lines.append(f"【风险等级】{prediction['risk_level'].upper()}")
    output_lines.append(f"风险评分（0-10）：{prediction.get('risk_score', 0)}")
    output_lines.append("")
    output_lines.append("【健康建议报告】")
    output_lines.append(result['text_report'])
    output_lines.append("")
    output_lines.append("=" * 60)
    output_lines.append("分析详情")
    output_lines.append("=" * 60)

    # 添加特征摘要
    for feature_name, feature_value in features.items():
        if isinstance(feature_value, dict):
            output_lines.append(f"\n{feature_name}:")
            for key, val in feature_value.items():
                output_lines.append(f"  {key}: {val}")
        else:
            output_lines.append(f"\n{feature_name}: {feature_value}")

    # 格式化输出
    report_text = '\n'.join(output_lines)

    if args.output:
        if args.verbose:
            print(f"[INFO] Writing report to file: {args.output}")
        try:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"Report saved to: {args.output}")
        except IOError as e:
            print(f"Error: Failed to write output file: {e}")
            return 1
    else:
        # 默认输出到 stdout
        print(report_text)

    if args.verbose:
        print("[INFO] Analysis completed successfully")

    return 0


if __name__ == '__main__':
    sys.exit(main())
