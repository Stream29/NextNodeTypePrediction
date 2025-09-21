"""
里程碑4：清洗和处理训练样本，使用概率编码
处理分叉情况，将多重可能性按概率编码
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import json
import numpy as np
from collections import defaultdict


@dataclass
class ProbabilisticSample:
    """概率编码的训练样本"""
    context: List[int]  # 前序节点类型序列
    target_distribution: Dict[int, float]  # 目标节点类型的概率分布
    count: int  # 该上下文出现的次数

    def to_dict(self) -> dict:
        return {
            'context': self.context,
            'target_distribution': self.target_distribution,
            'count': self.count
        }

    def get_most_likely_target(self) -> Tuple[int, float]:
        """获取最可能的目标节点"""
        if not self.target_distribution:
            return None, 0.0
        return max(self.target_distribution.items(), key=lambda x: x[1])


class ProbabilityEncoder:
    """将训练样本编码为概率分布"""

    def __init__(self):
        self.probabilistic_samples: List[ProbabilisticSample] = []
        self.context_map: Dict[tuple, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.vocab_size: int = 0

    def load_samples(self, path: str):
        """加载训练样本"""
        with open(path, 'r') as f:
            data = json.load(f)

        # 统计每个上下文下不同目标的出现次数
        for sample in data['samples']:
            context_key = tuple(sample['context'])
            target = sample['target']
            self.context_map[context_key][target] += 1
            self.vocab_size = max(self.vocab_size, target + 1)

        # 更新词汇表大小
        if 'reverse_mapping' in data:
            self.vocab_size = max(self.vocab_size, max(map(int, data['reverse_mapping'].keys())) + 1)

        print(f"Loaded {len(data['samples'])} samples with {len(self.context_map)} unique contexts")

    def encode_probabilities(self, smoothing: float = 0.01) -> List[ProbabilisticSample]:
        """
        将样本编码为概率分布
        smoothing: Laplace smoothing参数
        """
        self.probabilistic_samples = []

        for context, target_counts in self.context_map.items():
            # 计算总出现次数
            total_count = sum(target_counts.values())

            # 计算概率分布（带平滑）
            target_distribution = {}
            smoothed_total = total_count + smoothing * self.vocab_size

            for target_id in range(self.vocab_size):
                count = target_counts.get(target_id, 0)
                probability = (count + smoothing) / smoothed_total
                if count > 0:  # 只保存非零概率
                    target_distribution[target_id] = probability

            sample = ProbabilisticSample(
                context=list(context),
                target_distribution=target_distribution,
                count=total_count
            )
            self.probabilistic_samples.append(sample)

        return self.probabilistic_samples

    def clean_samples(self, min_count: int = 2, max_context_length: Optional[int] = None):
        """
        清洗样本
        min_count: 最小出现次数
        max_context_length: 最大上下文长度
        """
        cleaned_samples = []

        for sample in self.probabilistic_samples:
            # 过滤出现次数太少的样本
            if sample.count < min_count:
                continue

            # 过滤上下文太长的样本
            if max_context_length and len(sample.context) > max_context_length:
                continue

            cleaned_samples.append(sample)

        removed = len(self.probabilistic_samples) - len(cleaned_samples)
        self.probabilistic_samples = cleaned_samples

        print(f"Cleaned samples: removed {removed}, kept {len(cleaned_samples)}")

    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if not self.probabilistic_samples:
            return {'total_samples': 0}

        context_lengths = [len(s.context) for s in self.probabilistic_samples]
        avg_targets = np.mean([len(s.target_distribution) for s in self.probabilistic_samples])
        total_observations = sum(s.count for s in self.probabilistic_samples)

        # 分析分叉情况
        single_target = sum(1 for s in self.probabilistic_samples if len(s.target_distribution) == 1)
        multi_target = len(self.probabilistic_samples) - single_target

        return {
            'total_unique_contexts': len(self.probabilistic_samples),
            'total_observations': total_observations,
            'avg_context_length': np.mean(context_lengths),
            'max_context_length': max(context_lengths),
            'min_context_length': min(context_lengths),
            'avg_targets_per_context': avg_targets,
            'single_target_contexts': single_target,
            'multi_target_contexts': multi_target,
            'branching_ratio': multi_target / len(self.probabilistic_samples) if self.probabilistic_samples else 0
        }

    def save_encoded(self, path: str):
        """保存概率编码的样本"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        data = {
            'samples': [s.to_dict() for s in self.probabilistic_samples],
            'statistics': self.get_statistics(),
            'vocab_size': self.vocab_size
        }

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved {len(self.probabilistic_samples)} probabilistic samples to {path}")

    def load_encoded(self, path: str):
        """加载概率编码的样本"""
        with open(path, 'r') as f:
            data = json.load(f)

        self.probabilistic_samples = [
            ProbabilisticSample(
                context=s['context'],
                target_distribution={int(k): v for k, v in s['target_distribution'].items()},
                count=s['count']
            )
            for s in data['samples']
        ]

        self.vocab_size = data.get('vocab_size', 0)
        print(f"Loaded {len(self.probabilistic_samples)} probabilistic samples")

    def analyze_branching_patterns(self) -> Dict:
        """分析分叉模式"""
        branching_analysis = {
            'by_context_length': defaultdict(list),
            'high_entropy_contexts': [],
            'deterministic_contexts': []
        }

        for sample in self.probabilistic_samples:
            context_len = len(sample.context)
            num_targets = len(sample.target_distribution)

            branching_analysis['by_context_length'][context_len].append(num_targets)

            # 计算熵
            entropy = -sum(p * np.log2(p) for p in sample.target_distribution.values())

            if num_targets == 1:
                branching_analysis['deterministic_contexts'].append({
                    'context': sample.context,
                    'target': list(sample.target_distribution.keys())[0]
                })
            elif entropy > 1.5:  # 高熵阈值
                branching_analysis['high_entropy_contexts'].append({
                    'context': sample.context,
                    'entropy': entropy,
                    'targets': len(sample.target_distribution)
                })

        # 统计每个长度的平均分叉数
        avg_branching = {}
        for length, target_counts in branching_analysis['by_context_length'].items():
            avg_branching[length] = np.mean(target_counts)

        branching_analysis['avg_branching_by_length'] = avg_branching

        # 只保留前10个高熵上下文
        branching_analysis['high_entropy_contexts'] = sorted(
            branching_analysis['high_entropy_contexts'],
            key=lambda x: x['entropy'],
            reverse=True
        )[:10]

        return branching_analysis

    def export_for_training(self, path: str, format: str = 'numpy'):
        """导出为训练格式"""
        if format == 'numpy':
            # 准备数据
            max_context_len = max(len(s.context) for s in self.probabilistic_samples)

            contexts = []
            target_probs = []

            for sample in self.probabilistic_samples:
                # Padding context
                padded_context = sample.context + [0] * (max_context_len - len(sample.context))
                contexts.append(padded_context)

                # 创建完整的概率向量
                prob_vector = np.zeros(self.vocab_size)
                for target_id, prob in sample.target_distribution.items():
                    prob_vector[target_id] = prob

                target_probs.append(prob_vector)

            X = np.array(contexts)
            y = np.array(target_probs)

            np.savez(path, X=X, y=y, vocab_size=self.vocab_size, max_context_len=max_context_len)
            print(f"Exported training data to {path}")
            print(f"  X shape: {X.shape}")
            print(f"  y shape: {y.shape}")

        elif format == 'sparse':
            # 稀疏格式，只保存非零概率
            export_data = {
                'contexts': [s.context for s in self.probabilistic_samples],
                'targets': [s.target_distribution for s in self.probabilistic_samples],
                'counts': [s.count for s in self.probabilistic_samples],
                'vocab_size': self.vocab_size
            }

            with open(path, 'w') as f:
                json.dump(export_data, f)

            print(f"Exported sparse format to {path}")