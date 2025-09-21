"""
里程碑3：将训练数据处理为训练样本
对于序列A-B-C-D，生成所有子序列作为训练材料：
- A -> B
- A-B -> C
- A-B-C -> D
"""

from dataclasses import dataclass
from typing import List, Tuple, Dict
from pathlib import Path
import json
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.milestone2.data_converter import TrainingDataset


@dataclass
class TrainingSample:
    """单个训练样本"""
    context: List[int]  # 前序节点类型序列
    target: int  # 目标节点类型
    source_sequence_id: str  # 来源序列ID

    def to_dict(self) -> dict:
        return {
            'context': self.context,
            'target': self.target,
            'source_sequence_id': self.source_sequence_id
        }


class SampleProcessor:
    """将序列数据处理为训练样本"""

    def __init__(self):
        self.samples: List[TrainingSample] = []
        self.dataset: TrainingDataset = TrainingDataset()

    def load_dataset(self, path: str):
        """加载数据集"""
        self.dataset.load(path)
        print(f"Loaded {len(self.dataset.raw_sequences)} sequences")

    def process_sequences(self, min_context_length: int = 1) -> List[TrainingSample]:
        """
        将序列处理为训练样本
        对于序列[A,B,C,D]，生成:
        - [A] -> B
        - [A,B] -> C
        - [A,B,C] -> D
        """
        self.samples = []

        for raw_seq in self.dataset.raw_sequences:
            seq = raw_seq.type_ids

            # 对序列的每个位置生成训练样本
            for i in range(min_context_length, len(seq)):
                sample = TrainingSample(
                    context=seq[:i],
                    target=seq[i],
                    source_sequence_id=raw_seq.sequence_id
                )
                self.samples.append(sample)

        return self.samples

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.samples:
            return {
                'total_samples': 0,
                'avg_context_length': 0,
                'max_context_length': 0,
                'min_context_length': 0,
                'unique_targets': 0
            }

        context_lengths = [len(s.context) for s in self.samples]
        unique_targets = set(s.target for s in self.samples)

        return {
            'total_samples': len(self.samples),
            'avg_context_length': sum(context_lengths) / len(context_lengths),
            'max_context_length': max(context_lengths),
            'min_context_length': min(context_lengths),
            'unique_targets': len(unique_targets),
            'unique_sources': len(set(s.source_sequence_id for s in self.samples))
        }

    def save_samples(self, path: str):
        """保存训练样本"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        data = {
            'samples': [s.to_dict() for s in self.samples],
            'statistics': self.get_statistics(),
            'type_mapping': self.dataset.type_mapper.node_type_to_id,
            'reverse_mapping': self.dataset.type_mapper.id_to_node_type
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved {len(self.samples)} training samples to {path}")

    def load_samples(self, path: str):
        """加载训练样本"""
        with open(path, 'r') as f:
            data = json.load(f)

        self.samples = [
            TrainingSample(
                context=s['context'],
                target=s['target'],
                source_sequence_id=s['source_sequence_id']
            )
            for s in data['samples']
        ]

        # 恢复类型映射
        if 'type_mapping' in data:
            self.dataset.type_mapper.node_type_to_id = data['type_mapping']
            self.dataset.type_mapper.id_to_node_type = {
                int(k): v for k, v in data['reverse_mapping'].items()
            }

        print(f"Loaded {len(self.samples)} training samples")

    def analyze_context_distribution(self) -> Dict[int, int]:
        """分析上下文长度分布"""
        length_counts = {}
        for sample in self.samples:
            length = len(sample.context)
            length_counts[length] = length_counts.get(length, 0) + 1
        return dict(sorted(length_counts.items()))

    def analyze_target_distribution(self) -> Dict[int, int]:
        """分析目标节点类型分布"""
        target_counts = {}
        for sample in self.samples:
            target_counts[sample.target] = target_counts.get(sample.target, 0) + 1
        return dict(sorted(target_counts.items(), key=lambda x: x[1], reverse=True))