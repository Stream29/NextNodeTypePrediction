"""Node sequence extraction module for workflow graphs."""

from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass, field

from src.dsl_model import DifyWorkflowDSL
from .dsl_analyzer import GraphAnalyzer


@dataclass
class NodeTypeMapper:
    """Manages bidirectional mapping between node types and integer IDs."""

    node_type_to_id: Dict[str, int] = field(default_factory=dict)
    id_to_node_type: Dict[int, str] = field(default_factory=dict)
    next_id: int = 0

    def get_or_create_id(self, node_type: str) -> int:
        """
        Get existing ID or create new one for a node type.

        Args:
            node_type: String node type

        Returns:
            Integer ID for the node type
        """
        if node_type not in self.node_type_to_id:
            self.node_type_to_id[node_type] = self.next_id
            self.id_to_node_type[self.next_id] = node_type
            self.next_id += 1
        return self.node_type_to_id[node_type]

    def get_type(self, type_id: int) -> Optional[str]:
        """
        Get node type string from ID.

        Args:
            type_id: Integer ID

        Returns:
            Node type string or None if not found
        """
        return self.id_to_node_type.get(type_id)

    def get_id(self, node_type: str) -> Optional[int]:
        """
        Get ID for existing node type.

        Args:
            node_type: String node type

        Returns:
            Integer ID or None if not registered
        """
        return self.node_type_to_id.get(node_type)

    @property
    def num_types(self) -> int:
        """Get total number of registered node types."""
        return len(self.node_type_to_id)

    def get_summary(self) -> str:
        """Get a formatted summary of all mappings."""
        lines = [f"Node Type Mapping ({self.num_types} types):"]
        for node_type, type_id in sorted(self.node_type_to_id.items(), key=lambda x: x[1]):
            lines.append(f"  {type_id:3d}: {node_type}")
        return "\n".join(lines)


@dataclass
class NodeSequence:
    """Represents a sequence of nodes in a workflow."""

    node_ids: List[str]
    node_types: List[str]
    type_ids: List[int]
    source_file: Optional[str] = None
    start_node_id: Optional[str] = None

    def __len__(self) -> int:
        return len(self.node_ids)

    def to_type_string(self) -> str:
        """Convert sequence to readable type string."""
        return " -> ".join(self.node_types)

    def to_id_list(self) -> List[int]:
        """Get sequence as list of type IDs."""
        return self.type_ids.copy()


class SequenceExtractor:
    """Extracts node sequences from workflow graphs."""

    def __init__(self, type_mapper: Optional[NodeTypeMapper] = None):
        """
        Initialize extractor with optional type mapper.

        Args:
            type_mapper: Shared NodeTypeMapper instance (creates new if None)
        """
        self.type_mapper = type_mapper or NodeTypeMapper()

    def extract_all_sequences(
        self,
        analyzer: GraphAnalyzer,
        max_length: Optional[int] = None
    ) -> List[NodeSequence]:
        """
        Extract all possible node sequences from a workflow.

        Args:
            analyzer: GraphAnalyzer instance
            max_length: Maximum sequence length (None for unlimited)

        Returns:
            List of NodeSequence objects
        """
        sequences = []
        start_nodes = analyzer.find_start_nodes()

        for start_node in start_nodes:
            node_sequences = self._dfs_sequences(
                analyzer,
                start_node,
                max_length
            )
            sequences.extend(node_sequences)

        return sequences

    def _dfs_sequences(
        self,
        analyzer: GraphAnalyzer,
        start_node: str,
        max_length: Optional[int]
    ) -> List[NodeSequence]:
        """
        Use DFS to extract all sequences starting from a node.

        Args:
            analyzer: GraphAnalyzer instance
            start_node: Starting node ID
            max_length: Maximum sequence length

        Returns:
            List of NodeSequence objects
        """
        sequences = []

        def dfs(current: str, path_ids: List[str], path_types: List[str], path_type_ids: List[int]):
            # Check max length
            if max_length and len(path_ids) >= max_length:
                sequences.append(NodeSequence(
                    node_ids=path_ids.copy(),
                    node_types=path_types.copy(),
                    type_ids=path_type_ids.copy(),
                    start_node_id=start_node
                ))
                return

            # Add current node
            current_type = analyzer.get_node_type(current)
            type_id = self.type_mapper.get_or_create_id(current_type)

            new_path_ids = path_ids + [current]
            new_path_types = path_types + [current_type]
            new_path_type_ids = path_type_ids + [type_id]

            # Get neighbors
            neighbors = analyzer.adjacency_list.get(current, [])

            if not neighbors:
                # End of path
                sequences.append(NodeSequence(
                    node_ids=new_path_ids,
                    node_types=new_path_types,
                    type_ids=new_path_type_ids,
                    start_node_id=start_node
                ))
            else:
                # Continue DFS
                for neighbor in neighbors:
                    dfs(neighbor, new_path_ids, new_path_types, new_path_type_ids)

        dfs(start_node, [], [], [])
        return sequences

    def extract_with_branches(
        self,
        analyzer: GraphAnalyzer
    ) -> Tuple[List[NodeSequence], Dict[str, List[str]]]:
        """
        Extract sequences and identify branch points.

        Args:
            analyzer: GraphAnalyzer instance

        Returns:
            Tuple of (sequences, branch_points)
            where branch_points maps node_id to list of possible next types
        """
        sequences = self.extract_all_sequences(analyzer)
        branch_points = self._identify_branches(sequences)
        return sequences, branch_points

    def _identify_branches(
        self,
        sequences: List[NodeSequence]
    ) -> Dict[str, List[str]]:
        """
        Identify branch points where multiple next nodes are possible.

        Args:
            sequences: List of NodeSequence objects

        Returns:
            Dictionary mapping sequence prefixes to possible next node types
        """
        # Track what comes after each prefix
        prefix_nexts: Dict[str, Set[str]] = defaultdict(set)

        for seq in sequences:
            for i in range(len(seq.node_types) - 1):
                # Create prefix from types up to position i
                prefix = "->".join(seq.node_types[:i+1])
                next_type = seq.node_types[i+1]
                prefix_nexts[prefix].add(next_type)

        # Filter to only keep branches (multiple possibilities)
        branches = {}
        for prefix, nexts in prefix_nexts.items():
            if len(nexts) > 1:
                branches[prefix] = sorted(list(nexts))

        return branches


class SequenceStatistics:
    """Calculates statistics for extracted sequences."""

    @staticmethod
    def calculate(sequences: List[NodeSequence]) -> Dict:
        """
        Calculate comprehensive statistics for sequences.

        Args:
            sequences: List of NodeSequence objects

        Returns:
            Dictionary with various statistics
        """
        if not sequences:
            return {
                'total_sequences': 0,
                'avg_length': 0,
                'min_length': 0,
                'max_length': 0,
                'unique_patterns': 0,
                'type_frequencies': {},
                'transition_frequencies': {}
            }

        lengths = [len(seq) for seq in sequences]

        # Count type frequencies
        type_freq: Dict[str, int] = defaultdict(int)
        for seq in sequences:
            for node_type in seq.node_types:
                type_freq[node_type] += 1

        # Count transitions
        transition_freq: Dict[Tuple[str, str], int] = defaultdict(int)
        for seq in sequences:
            for i in range(len(seq.node_types) - 1):
                transition = (seq.node_types[i], seq.node_types[i+1])
                transition_freq[transition] += 1

        # Count unique patterns
        unique_patterns = len(set(seq.to_type_string() for seq in sequences))

        return {
            'total_sequences': len(sequences),
            'avg_length': sum(lengths) / len(lengths),
            'min_length': min(lengths),
            'max_length': max(lengths),
            'unique_patterns': unique_patterns,
            'type_frequencies': dict(type_freq),
            'transition_frequencies': {
                f"{t[0]}->{t[1]}": count
                for t, count in transition_freq.items()
            }
        }