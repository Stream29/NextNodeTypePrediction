#!/usr/bin/env python3

"""
Milestone 1 CLI: DSL Analysis and Verification

Commands:
- analyze: Analyze a single DSL file
- batch: Analyze multiple DSL files
- stats: Show statistics for DSL files
- validate: Validate DSL files structure
- extract: Extract node sequences
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

from src.milestone1 import (
    DSLLoader,
    GraphAnalyzer,
    NodeTypeMapper,
    SequenceExtractor,
    SequenceStatistics
)


def analyze_file(file_path: Path, verbose: bool = False) -> dict:
    """Analyze a single DSL file."""
    try:
        dsl = DSLLoader.load_file(file_path)
        analyzer = GraphAnalyzer(dsl)

        stats = analyzer.get_statistics()
        is_valid, issues = analyzer.validate_graph()

        result = {
            'file': str(file_path.name),
            'success': True,
            'app_name': stats['app_name'],
            'app_mode': stats['app_mode'],
            'num_nodes': stats['num_nodes'],
            'num_edges': stats['num_edges'],
            'node_types': {str(k): v for k, v in stats['node_types'].items()},
            'start_nodes': len(stats['start_nodes']),
            'end_nodes': len(stats['end_nodes']),
            'is_valid': is_valid,
            'issues': issues
        }

        if verbose:
            result['start_node_ids'] = stats['start_nodes']
            result['end_node_ids'] = stats['end_nodes']

        return result

    except Exception as e:
        return {
            'file': str(file_path.name),
            'success': False,
            'error': str(e)
        }


def cmd_analyze(args):
    """Analyze command handler."""
    file_path = Path(args.file)

    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        return 1

    result = analyze_file(file_path, args.verbose)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        if result['success']:
            print(f"✓ Successfully analyzed: {result['file']}")
            print(f"  App: {result['app_name']} ({result['app_mode']})")
            print(f"  Nodes: {result['num_nodes']}, Edges: {result['num_edges']}")
            print(f"  Node types: {result['node_types']}")
            print(f"  Valid: {'Yes' if result['is_valid'] else 'No'}")
            if result['issues']:
                print(f"  Issues: {', '.join(result['issues'])}")
        else:
            print(f"✗ Failed to analyze: {result['file']}")
            print(f"  Error: {result['error']}")

    return 0 if result['success'] else 1


def cmd_batch(args):
    """Batch analysis command handler."""
    directory = Path(args.directory)

    if not directory.exists():
        print(f"Error: Directory not found: {directory}")
        return 1

    pattern = args.pattern or "*.yml"
    files = list(directory.glob(pattern))

    if args.limit:
        files = files[:args.limit]

    print(f"Analyzing {len(files)} files from {directory}...")

    results = []
    successful = 0

    for file_path in files:
        result = analyze_file(file_path)
        results.append(result)
        if result['success']:
            successful += 1
            print(f"  ✓ {file_path.name}")
        else:
            print(f"  ✗ {file_path.name}: {result['error']}")

    print(f"\nSummary: {successful}/{len(files)} files analyzed successfully")

    if args.output:
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {output_path}")

    return 0


def cmd_stats(args):
    """Statistics command handler."""
    directory = Path(args.directory)

    if not directory.exists():
        print(f"Error: Directory not found: {directory}")
        return 1

    pattern = args.pattern or "*.yml"
    files = list(directory.glob(pattern))

    print(f"Calculating statistics for {len(files)} files...")

    total_nodes = 0
    total_edges = 0
    node_type_counts = {}
    valid_count = 0

    for file_path in files:
        result = analyze_file(file_path)
        if result['success']:
            total_nodes += result['num_nodes']
            total_edges += result['num_edges']
            if result['is_valid']:
                valid_count += 1

            for node_type, count in result['node_types'].items():
                node_type_counts[node_type] = node_type_counts.get(node_type, 0) + count

    print("\n" + "=" * 60)
    print("STATISTICS SUMMARY")
    print("=" * 60)
    print(f"Total files: {len(files)}")
    print(f"Valid graphs: {valid_count}/{len(files)}")
    print(f"Total nodes: {total_nodes}")
    print(f"Total edges: {total_edges}")
    print(f"Avg nodes per workflow: {total_nodes/len(files):.2f}")
    print(f"Avg edges per workflow: {total_edges/len(files):.2f}")
    print(f"\nNode type distribution:")

    for node_type, count in sorted(node_type_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {node_type}: {count}")

    return 0


def cmd_validate(args):
    """Validate command handler."""
    path = Path(args.path)

    if path.is_file():
        files = [path]
    elif path.is_dir():
        pattern = args.pattern or "*.yml"
        files = list(path.glob(pattern))
    else:
        print(f"Error: Path not found: {path}")
        return 1

    print(f"Validating {len(files)} file(s)...")

    all_valid = True

    for file_path in files:
        result = analyze_file(file_path)

        if not result['success']:
            print(f"✗ {file_path.name}: Failed to load")
            print(f"    Error: {result['error']}")
            all_valid = False
        elif not result['is_valid']:
            print(f"✗ {file_path.name}: Invalid graph structure")
            for issue in result['issues']:
                print(f"    - {issue}")
            all_valid = False
        else:
            if args.verbose:
                print(f"✓ {file_path.name}: Valid")

    if all_valid:
        print(f"\n✓ All {len(files)} file(s) are valid")
        return 0
    else:
        print(f"\n✗ Validation failed")
        return 1


def cmd_extract(args):
    """Extract sequences command handler."""
    file_path = Path(args.file)

    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        return 1

    try:
        dsl = DSLLoader.load_file(file_path)
        analyzer = GraphAnalyzer(dsl)

        type_mapper = NodeTypeMapper()
        extractor = SequenceExtractor(type_mapper)

        sequences = extractor.extract_all_sequences(
            analyzer,
            max_length=args.max_length
        )

        print(f"Extracted {len(sequences)} sequences from {file_path.name}")

        if args.show:
            for i, seq in enumerate(sequences[:args.show]):
                print(f"\nSequence {i+1}:")
                print(f"  Types: {seq.to_type_string()}")
                print(f"  IDs: {seq.type_ids}")

        if args.output:
            output_data = {
                'file': str(file_path),
                'num_sequences': len(sequences),
                'type_mapping': type_mapper.node_type_to_id,
                'sequences': [
                    {
                        'node_ids': seq.node_ids,
                        'node_types': seq.node_types,
                        'type_ids': seq.type_ids
                    }
                    for seq in sequences
                ]
            }

            output_path = Path(args.output)
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
            print(f"\nSequences saved to: {output_path}")

        # Show statistics
        stats = SequenceStatistics.calculate(sequences)
        print(f"\nStatistics:")
        print(f"  Average length: {stats['avg_length']:.2f}")
        print(f"  Min/Max length: {stats['min_length']}/{stats['max_length']}")
        print(f"  Unique patterns: {stats['unique_patterns']}")

        return 0

    except Exception as e:
        print(f"Error: {e}")
        return 1


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Milestone 1: DSL Analysis CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze a single DSL file')
    analyze_parser.add_argument('file', help='Path to DSL file')
    analyze_parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')
    analyze_parser.add_argument('--json', action='store_true', help='Output as JSON')

    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch analyze DSL files')
    batch_parser.add_argument('directory', help='Directory containing DSL files')
    batch_parser.add_argument('-p', '--pattern', help='File pattern (default: *.yml)')
    batch_parser.add_argument('-l', '--limit', type=int, help='Limit number of files')
    batch_parser.add_argument('-o', '--output', help='Save results to JSON file')

    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Calculate statistics')
    stats_parser.add_argument('directory', help='Directory containing DSL files')
    stats_parser.add_argument('-p', '--pattern', help='File pattern (default: *.yml)')

    # Validate command
    validate_parser = subparsers.add_parser('validate', help='Validate DSL files')
    validate_parser.add_argument('path', help='File or directory to validate')
    validate_parser.add_argument('-p', '--pattern', help='File pattern for directory')
    validate_parser.add_argument('-v', '--verbose', action='store_true', help='Show valid files too')

    # Extract command
    extract_parser = subparsers.add_parser('extract', help='Extract node sequences')
    extract_parser.add_argument('file', help='Path to DSL file')
    extract_parser.add_argument('-m', '--max-length', type=int, help='Maximum sequence length')
    extract_parser.add_argument('-s', '--show', type=int, help='Show N sequences')
    extract_parser.add_argument('-o', '--output', help='Save sequences to JSON file')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    commands = {
        'analyze': cmd_analyze,
        'batch': cmd_batch,
        'stats': cmd_stats,
        'validate': cmd_validate,
        'extract': cmd_extract
    }

    return commands[args.command](args)


if __name__ == '__main__':
    exit(main())