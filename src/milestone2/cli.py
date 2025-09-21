#!/usr/bin/env python3

"""
Milestone 2 CLI: Training Data Preparation

Commands:
- convert: Convert DSL files to training sequences
- prepare: Prepare training samples from sequences
- stats: Show dataset statistics
- export: Export training data in various formats
"""

import argparse
import json
from pathlib import Path
from typing import Optional

from src.milestone2 import (
    TrainingDataConverter,
    TrainingDataset
)
from src.milestone1 import NodeTypeMapper


def cmd_convert(args):
    """Convert DSL files to training sequences."""
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: Path not found: {input_path}")
        return 1

    # Create converter
    type_mapper = NodeTypeMapper()
    converter = TrainingDataConverter(type_mapper)

    # Convert based on input type
    if input_path.is_file():
        print(f"Converting single file: {input_path}")
        sequences = converter.convert_file(
            input_path,
            max_sequence_length=args.max_length
        )

        # Create dataset
        dataset = TrainingDataset(type_mapper=type_mapper)
        for seq in sequences:
            dataset.add_sequence(seq)

        print(f"✓ Extracted {len(sequences)} sequences")

    else:
        print(f"Converting directory: {input_path}")
        dataset = converter.convert_directory(
            input_path,
            pattern=args.pattern or "*.yml",
            max_sequence_length=args.max_length,
            limit=args.limit
        )

        print(f"✓ Processed {dataset.metadata['num_files_processed']} files")
        print(f"✓ Extracted {dataset.num_sequences} sequences")

    # Save dataset
    output_path = Path(args.output)
    dataset.save(output_path)
    print(f"✓ Saved dataset to: {output_path}")

    # Show statistics
    if args.verbose:
        stats = dataset.get_statistics()
        print("\nDataset Statistics:")
        print(f"  Total sequences: {stats['num_sequences']}")
        print(f"  Unique node types: {stats['num_types']}")
        print(f"  Average length: {stats['avg_length']:.2f}")
        print(f"  Min/Max length: {stats['min_length']}/{stats['max_length']}")
        print(f"  Total tokens: {stats['total_tokens']}")

        print("\nNode Type Mapping:")
        for node_type, type_id in sorted(
            dataset.type_mapper.node_type_to_id.items(),
            key=lambda x: x[1]
        )[:10]:
            print(f"  {type_id:3d}: {node_type}")

    return 0


def cmd_prepare(args):
    """Prepare training samples from sequences."""
    dataset_path = Path(args.dataset)

    if not dataset_path.exists():
        print(f"Error: Dataset not found: {dataset_path}")
        return 1

    # Load dataset
    print(f"Loading dataset: {dataset_path}")
    dataset = TrainingDataset.load(dataset_path)
    print(f"✓ Loaded {dataset.num_sequences} sequences")

    # Create converter
    converter = TrainingDataConverter(dataset.type_mapper)

    # Create training samples
    print("Creating training samples...")
    samples = converter.create_training_samples(
        dataset,
        min_context_length=args.min_context or 1
    )
    print(f"✓ Created {len(samples)} training samples")

    # Process samples with branch handling
    print("Processing samples (handling branches)...")
    training_data = converter.create_training_batches(
        samples,
        handle_branches=not args.no_branch_handling
    )

    print(f"✓ Processed {len(training_data['contexts'])} unique contexts")
    if 'num_branches' in training_data:
        print(f"✓ Found {training_data['num_branches']} branch points")

    # Save training data
    output_path = Path(args.output)

    if output_path.suffix == '.json':
        # Convert to JSON-serializable format
        save_data = {
            'contexts': training_data['contexts'],
            'targets': training_data['targets'],
            'metadata': {
                'num_samples': len(samples),
                'num_unique_contexts': len(training_data['contexts']),
                'num_types': dataset.num_types,
                'type_mapping': dataset.type_mapper.node_type_to_id
            }
        }

        if 'distributions' in training_data:
            # Convert distributions to serializable format
            save_data['distributions'] = [
                {str(k): v for k, v in dist.items()}
                for dist in training_data['distributions']
            ]

        with open(output_path, 'w') as f:
            json.dump(save_data, f, indent=2)

    else:
        # Save as pickle for Python use
        import pickle
        with open(output_path, 'wb') as f:
            pickle.dump(training_data, f)

    print(f"✓ Saved training data to: {output_path}")

    # Show sample examples
    if args.show_samples:
        print("\nSample training examples:")
        for i in range(min(args.show_samples, len(training_data['contexts']))):
            context = training_data['contexts'][i]
            targets = training_data['targets'][i]

            # Convert IDs back to types for display
            context_types = [
                dataset.type_mapper.get_type(tid) for tid in context
            ]
            target_types = [
                dataset.type_mapper.get_type(tid) for tid in targets
            ]

            print(f"\n  Example {i+1}:")
            print(f"    Context: {' -> '.join(context_types)}")
            print(f"    Targets: {', '.join(target_types)}")

            if 'distributions' in training_data:
                dist = training_data['distributions'][i]
                print(f"    Distribution: {dist}")

    return 0


def cmd_stats(args):
    """Show dataset statistics."""
    dataset_path = Path(args.dataset)

    if not dataset_path.exists():
        print(f"Error: Dataset not found: {dataset_path}")
        return 1

    # Load dataset
    dataset = TrainingDataset.load(dataset_path)

    # Get statistics
    stats = dataset.get_statistics()

    print("=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total sequences: {stats['num_sequences']}")
    print(f"Unique files: {stats['unique_files']}")
    print(f"Unique node types: {stats['num_types']}")
    print(f"Average sequence length: {stats['avg_length']:.2f}")
    print(f"Min sequence length: {stats['min_length']}")
    print(f"Max sequence length: {stats['max_length']}")
    print(f"Total tokens: {stats['total_tokens']}")

    # Node type distribution
    print("\nNode Type Distribution:")
    type_counts = {}
    for seq in dataset.sequences:
        for type_id in seq.type_ids:
            node_type = dataset.type_mapper.get_type(type_id)
            type_counts[node_type] = type_counts.get(node_type, 0) + 1

    for node_type, count in sorted(
        type_counts.items(),
        key=lambda x: x[1],
        reverse=True
    )[:15]:
        print(f"  {node_type:20s}: {count:6d}")

    # Length distribution
    if args.verbose:
        print("\nSequence Length Distribution:")
        length_counts = {}
        for seq in dataset.sequences:
            length_counts[seq.length] = length_counts.get(seq.length, 0) + 1

        for length in sorted(length_counts.keys())[:20]:
            count = length_counts[length]
            bar = '=' * min(count, 50)
            print(f"  {length:3d}: {bar} ({count})")

    return 0


def cmd_export(args):
    """Export training data in various formats."""
    dataset_path = Path(args.dataset)

    if not dataset_path.exists():
        print(f"Error: Dataset not found: {dataset_path}")
        return 1

    # Load dataset
    dataset = TrainingDataset.load(dataset_path)

    output_path = Path(args.output)

    if args.format == 'sequences':
        # Export raw sequences
        data = []
        for seq in dataset.sequences:
            data.append({
                'id': seq.sequence_id,
                'source': seq.source_file,
                'types': seq.node_types,
                'ids': seq.type_ids
            })

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

    elif args.format == 'numpy':
        # Export as numpy arrays
        import numpy as np

        # Create padded arrays
        max_length = max(seq.length for seq in dataset.sequences)
        sequences_array = np.zeros(
            (len(dataset.sequences), max_length),
            dtype=np.int32
        )

        for i, seq in enumerate(dataset.sequences):
            sequences_array[i, :seq.length] = seq.type_ids

        np.save(output_path, sequences_array)

    elif args.format == 'csv':
        # Export as CSV
        import csv

        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['sequence_id', 'source_file', 'length', 'type_sequence'])

            for seq in dataset.sequences:
                writer.writerow([
                    seq.sequence_id,
                    seq.source_file,
                    seq.length,
                    ' '.join(seq.node_types)
                ])

    else:
        print(f"Error: Unknown format: {args.format}")
        return 1

    print(f"✓ Exported {len(dataset.sequences)} sequences to: {output_path}")
    return 0


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Milestone 2: Training Data Preparation CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Convert command
    convert_parser = subparsers.add_parser('convert', help='Convert DSL files to sequences')
    convert_parser.add_argument('input', help='Input file or directory')
    convert_parser.add_argument('output', help='Output dataset file (.json or .pkl)')
    convert_parser.add_argument('-p', '--pattern', help='File pattern for directory')
    convert_parser.add_argument('-m', '--max-length', type=int, help='Max sequence length')
    convert_parser.add_argument('-l', '--limit', type=int, help='Limit number of files')
    convert_parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')

    # Prepare command
    prepare_parser = subparsers.add_parser('prepare', help='Prepare training samples')
    prepare_parser.add_argument('dataset', help='Input dataset file')
    prepare_parser.add_argument('output', help='Output training data file')
    prepare_parser.add_argument('-c', '--min-context', type=int, help='Min context length')
    prepare_parser.add_argument('--no-branch-handling', action='store_true',
                               help='Disable branch handling')
    prepare_parser.add_argument('-s', '--show-samples', type=int,
                               help='Show N sample examples')

    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show dataset statistics')
    stats_parser.add_argument('dataset', help='Dataset file')
    stats_parser.add_argument('-v', '--verbose', action='store_true',
                             help='Show detailed statistics')

    # Export command
    export_parser = subparsers.add_parser('export', help='Export data in various formats')
    export_parser.add_argument('dataset', help='Input dataset file')
    export_parser.add_argument('output', help='Output file')
    export_parser.add_argument('-f', '--format', choices=['sequences', 'numpy', 'csv'],
                              default='sequences', help='Export format')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    commands = {
        'convert': cmd_convert,
        'prepare': cmd_prepare,
        'stats': cmd_stats,
        'export': cmd_export
    }

    return commands[args.command](args)


if __name__ == '__main__':
    exit(main())