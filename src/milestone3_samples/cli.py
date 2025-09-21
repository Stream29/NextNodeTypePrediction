"""
里程碑3 CLI - 处理训练数据为训练样本
"""

import argparse
from pathlib import Path
import json
from .sample_processor import SampleProcessor


def process_command(args):
    """处理数据集为训练样本"""
    processor = SampleProcessor()

    print(f"Loading dataset from {args.input}")
    processor.load_dataset(args.input)

    print(f"Processing sequences with min context length: {args.min_context}")
    samples = processor.process_sequences(min_context_length=args.min_context)

    print(f"Generated {len(samples)} training samples")

    stats = processor.get_statistics()
    print("\nStatistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")

    if args.output:
        processor.save_samples(args.output)

    if args.verbose:
        # 显示上下文长度分布
        print("\nContext length distribution:")
        dist = processor.analyze_context_distribution()
        for length, count in list(dist.items())[:10]:
            print(f"  Length {length}: {count} samples")


def analyze_command(args):
    """分析训练样本"""
    processor = SampleProcessor()

    print(f"Loading samples from {args.input}")
    processor.load_samples(args.input)

    stats = processor.get_statistics()
    print("\nDataset Statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")

    # 上下文长度分布
    print("\nContext Length Distribution (top 10):")
    context_dist = processor.analyze_context_distribution()
    for length, count in list(context_dist.items())[:10]:
        percentage = (count / len(processor.samples)) * 100
        print(f"  Length {length}: {count} samples ({percentage:.1f}%)")

    # 目标分布
    print("\nTarget Distribution (top 10):")
    target_dist = processor.analyze_target_distribution()
    for target_id, count in list(target_dist.items())[:10]:
        percentage = (count / len(processor.samples)) * 100
        node_type = processor.dataset.type_mapper.id_to_node_type.get(target_id, f"unknown_{target_id}")
        print(f"  {node_type}: {count} samples ({percentage:.1f}%)")

    if args.output:
        report = {
            'statistics': stats,
            'context_distribution': context_dist,
            'target_distribution': target_dist
        }
        with open(args.output, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to {args.output}")


def export_command(args):
    """导出样本为不同格式"""
    processor = SampleProcessor()

    print(f"Loading samples from {args.input}")
    processor.load_samples(args.input)

    if args.format == 'csv':
        import csv
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['context', 'target', 'source_id'])

            for sample in processor.samples:
                context_str = ','.join(map(str, sample.context))
                writer.writerow([context_str, sample.target, sample.source_sequence_id])

        print(f"Exported {len(processor.samples)} samples to CSV: {output_path}")

    elif args.format == 'numpy':
        import numpy as np

        # 找到最大上下文长度用于padding
        max_length = max(len(s.context) for s in processor.samples)

        contexts = []
        targets = []

        for sample in processor.samples:
            # Padding
            padded = sample.context + [0] * (max_length - len(sample.context))
            contexts.append(padded)
            targets.append(sample.target)

        X = np.array(contexts)
        y = np.array(targets)

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(output_path, X=X, y=y, max_length=max_length)
        print(f"Exported to NumPy format: {output_path}")
        print(f"  X shape: {X.shape}")
        print(f"  y shape: {y.shape}")


def main():
    parser = argparse.ArgumentParser(description="Milestone 3: Process Training Samples")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Process command
    process_parser = subparsers.add_parser('process', help='Process dataset into training samples')
    process_parser.add_argument('input', help='Path to input dataset (from milestone2)')
    process_parser.add_argument('--output', '-o', help='Path to save processed samples')
    process_parser.add_argument('--min-context', type=int, default=1,
                                help='Minimum context length (default: 1)')
    process_parser.add_argument('--verbose', '-v', action='store_true',
                                help='Show detailed statistics')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze training samples')
    analyze_parser.add_argument('input', help='Path to training samples')
    analyze_parser.add_argument('--output', '-o', help='Save analysis report to JSON')

    # Export command
    export_parser = subparsers.add_parser('export', help='Export samples to different formats')
    export_parser.add_argument('input', help='Path to training samples')
    export_parser.add_argument('output', help='Output file path')
    export_parser.add_argument('--format', choices=['csv', 'numpy'], default='csv',
                               help='Export format (default: csv)')

    args = parser.parse_args()

    if args.command == 'process':
        process_command(args)
    elif args.command == 'analyze':
        analyze_command(args)
    elif args.command == 'export':
        export_command(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()