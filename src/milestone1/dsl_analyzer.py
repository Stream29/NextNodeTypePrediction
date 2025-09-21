"""DSL Analyzer module for Dify Workflow files."""

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import yaml

from src.dsl_model import DifyWorkflowDSL, Node, Edge


class DSLLoader:
    """Loader for Dify Workflow DSL files."""

    @staticmethod
    def load_file(file_path: Path) -> DifyWorkflowDSL:
        """
        Load and parse a DSL YAML file using pydantic models.

        Args:
            file_path: Path to the DSL YAML file

        Returns:
            Parsed DifyWorkflowDSL object

        Raises:
            FileNotFoundError: If file doesn't exist
            yaml.YAMLError: If YAML parsing fails
            ValidationError: If pydantic validation fails
        """
        if not file_path.exists():
            raise FileNotFoundError(f"DSL file not found: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        return DifyWorkflowDSL(**data)

    @staticmethod
    def load_directory(directory: Path, pattern: str = "*.yml") -> Dict[Path, DifyWorkflowDSL]:
        """
        Load all DSL files from a directory.

        Args:
            directory: Directory containing DSL files
            pattern: Glob pattern for DSL files

        Returns:
            Dictionary mapping file paths to parsed DSL objects
        """
        results: Dict[Path, DifyWorkflowDSL] = {}

        for file_path in directory.glob(pattern):
            try:
                dsl = DSLLoader.load_file(file_path)
                results[file_path] = dsl
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

        return results


class GraphAnalyzer:
    """Analyzer for workflow graph structures."""

    def __init__(self, dsl: DifyWorkflowDSL):
        """
        Initialize analyzer with a DSL object.

        Args:
            dsl: Parsed DifyWorkflowDSL object
        """
        self.dsl = dsl
        self.graph = dsl.workflow.graph
        self._adjacency_list: Optional[Dict[str, List[str]]] = None
        self._node_map: Optional[Dict[str, Node]] = None

    @property
    def adjacency_list(self) -> Dict[str, List[str]]:
        """Get or build adjacency list representation of the graph."""
        if self._adjacency_list is None:
            self._adjacency_list = self._build_adjacency_list()
        return self._adjacency_list

    @property
    def node_map(self) -> Dict[str, Node]:
        """Get mapping from node IDs to Node objects."""
        if self._node_map is None:
            self._node_map = {node.id: node for node in self.graph.nodes}
        return self._node_map

    def _build_adjacency_list(self) -> Dict[str, List[str]]:
        """Build adjacency list from the workflow graph."""
        adjacency: Dict[str, List[str]] = {}

        # Initialize all nodes
        for node in self.graph.nodes:
            adjacency[node.id] = []

        # Add edges
        for edge in self.graph.edges:
            if edge.source not in adjacency:
                adjacency[edge.source] = []
            adjacency[edge.source].append(edge.target)

        return adjacency

    def find_start_nodes(self) -> List[str]:
        """
        Find all nodes with in-degree 0 (potential start points).

        Returns:
            List of node IDs that have no incoming edges
        """
        # Collect all target nodes
        all_targets: Set[str] = set()
        for edge in self.graph.edges:
            all_targets.add(edge.target)

        # Find nodes that are never targets
        start_nodes = []
        for node in self.graph.nodes:
            if node.id not in all_targets:
                start_nodes.append(node.id)

        return start_nodes

    def find_end_nodes(self) -> List[str]:
        """
        Find all nodes with out-degree 0 (terminal nodes).

        Returns:
            List of node IDs that have no outgoing edges
        """
        end_nodes = []
        for node_id in self.adjacency_list:
            if not self.adjacency_list[node_id]:
                end_nodes.append(node_id)
        return end_nodes

    def get_node_type(self, node_id: str) -> str:
        """
        Get the type of a node by its ID.

        Args:
            node_id: Node ID

        Returns:
            Node type string
        """
        node = self.node_map.get(node_id)
        if node:
            return node.data.type
        return "unknown"

    def get_node_connections(self, node_id: str) -> Dict[str, List[str]]:
        """
        Get incoming and outgoing connections for a node.

        Args:
            node_id: Node ID

        Returns:
            Dictionary with 'incoming' and 'outgoing' lists of node IDs
        """
        outgoing = self.adjacency_list.get(node_id, [])

        # Find incoming connections
        incoming = []
        for source_id, targets in self.adjacency_list.items():
            if node_id in targets:
                incoming.append(source_id)

        return {
            'incoming': incoming,
            'outgoing': outgoing
        }

    def get_statistics(self) -> Dict:
        """
        Get basic statistics about the workflow graph.

        Returns:
            Dictionary with various statistics
        """
        node_types = {}
        for node in self.graph.nodes:
            node_type = node.data.type
            node_types[node_type] = node_types.get(node_type, 0) + 1

        return {
            'app_name': self.dsl.app.name,
            'app_mode': self.dsl.app.mode,
            'num_nodes': len(self.graph.nodes),
            'num_edges': len(self.graph.edges),
            'node_types': node_types,
            'start_nodes': self.find_start_nodes(),
            'end_nodes': self.find_end_nodes()
        }

    def validate_graph(self) -> Tuple[bool, List[str]]:
        """
        Validate the graph structure for common issues.

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []

        # Check for disconnected nodes
        connected_nodes = set()
        for edge in self.graph.edges:
            connected_nodes.add(edge.source)
            connected_nodes.add(edge.target)

        all_nodes = {node.id for node in self.graph.nodes}
        disconnected = all_nodes - connected_nodes

        if disconnected:
            issues.append(f"Disconnected nodes found: {disconnected}")

        # Check for missing start nodes
        start_nodes = self.find_start_nodes()
        if not start_nodes:
            issues.append("No start nodes found (nodes with in-degree 0)")

        # Check for self-loops
        for edge in self.graph.edges:
            if edge.source == edge.target:
                issues.append(f"Self-loop detected at node {edge.source}")

        return len(issues) == 0, issues