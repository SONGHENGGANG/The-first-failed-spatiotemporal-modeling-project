"""
单节点训练器
负责单个节点的LSTM模型训练和邻居协作
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
import copy

from ..models.masked_lstm import NodeLSTM


class NodeTrainer:
    """单节点训练器"""
    
    def __init__(self, 
                 node_id: int,
                 node_coords: Tuple[float, float],
                 config: Dict,
                 device: torch.device):
        """
        初始化节点训练器
        
        参数:
        - node_id: 节点ID
        - node_coords: 节点坐标 (纬度, 经度)
        - config: 配置字典
        - device: 设备
        """
        self.node_id = node_id
        self.node_coords = node_coords
        self.config = config
        self.device = device
        
        # 训练配置
        training_config = config.get('node_training', {})
        self.learning_rate = training_config.get('learning_rate', 0.001)
        self.weight_decay = training_config.get('weight_decay', 0.0001)
        self.loss_weight_decay = training_config.get('loss_weight_decay', 0.9)
        self.gradient_clip = training_config.get('gradient_clip', 1.0)
        self.neighbor_weight_alpha = training_config.get('neighbor_weight_alpha', 0.3)
        
        # 模型配置
        lstm_config = config.get('masked_lstm', {})
        
        # 初始化节点LSTM模型
        self.model = NodeLSTM(
            node_id=node_id,
            input_dim=lstm_config.get('input_dim', 1),
            hidden_dim=lstm_config.get('hidden_dim', 128),
            output_dim=lstm_config.get('output_dim', 1),
            num_layers=lstm_config.get('num_layers', 2),
            dropout=lstm_config.get('dropout', 0.2),
            attention_dim=lstm_config.get('attention_dim', 64),
            num_heads=lstm_config.get('num_heads', 4),
            min_sequence_length=lstm_config.get('min_sequence_length', 6),
            max_sequence_length=lstm_config.get('max_sequence_length', 24),
            learning_rate=self.learning_rate
        ).to(device)
        
        # 优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # 损失函数
        self.loss_fn = nn.MSELoss()
        
        # 训练状态
        self.current_loss = 0.0
        self.history_losses = []
        self.neighbor_losses = {}
        self.neighbor_weights = {}
        self.training_steps = 0
        
        # 邻居信息
        self.neighbor_ids = []
        self.edge_weights = {}
        
        # 训练统计
        self.train_stats = {
            'loss_history': [],
            'mask_history': [],
            'learning_rate_history': [],
            'neighbor_influence': []
        }
    
    def set_neighbors(self, neighbor_ids: List[int], edge_weights: Dict[int, float]):
        """
        设置邻居节点
        
        参数:
        - neighbor_ids: 邻居节点ID列表
        - edge_weights: 边权重字典 {neighbor_id: weight}
        """
        self.neighbor_ids = neighbor_ids
        self.edge_weights = edge_weights
        
        # 初始化邻居损失
        for neighbor_id in neighbor_ids:
            self.neighbor_losses[neighbor_id] = 0.0
            self.neighbor_weights[neighbor_id] = edge_weights.get(neighbor_id, 1.0)
    
    def update_neighbor_loss(self, neighbor_id: int, loss: float):
        """
        更新邻居损失
        
        参数:
        - neighbor_id: 邻居节点ID
        - loss: 邻居损失
        """
        if neighbor_id in self.neighbor_losses:
            # 应用衰减
            old_loss = self.neighbor_losses[neighbor_id]
            self.neighbor_losses[neighbor_id] = (
                self.loss_weight_decay * old_loss + 
                (1 - self.loss_weight_decay) * loss
            )
    
    def train_step(self, 
                   input_sequence: torch.Tensor, 
                   target: torch.Tensor,
                   apply_robustness: bool = True) -> float:
        """
        训练一步
        
        参数:
        - input_sequence: 输入序列 (seq_len, 1)
        - target: 目标值 (1,)
        - apply_robustness: 是否应用鲁棒性增强
        
        返回:
        - 训练损失
        """
        self.model.train()
        
        # 准备数据
        input_tensor = input_sequence.unsqueeze(0).to(self.device)  # (1, seq_len, 1)
        target_tensor = target.unsqueeze(0).to(self.device)  # (1, 1)
        
        # 应用鲁棒性增强
        if apply_robustness:
            masked_input, _ = self.model.apply_mask(input_tensor, mask_ratio=0.3)
        else:
            masked_input = input_tensor
        
        # 前向传播
        output, attention_weights = self.model(masked_input, return_attention=True)
        
        # 计算原始损失
        original_loss = self.loss_fn(output, target_tensor)
        
        # 融合邻居损失
        fused_loss = self._fuse_neighbor_loss(original_loss)
        
        # 反向传播
        self.optimizer.zero_grad()
        fused_loss.backward()
        
        # 梯度裁剪
        if self.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
        
        self.optimizer.step()
        
        # 更新状态
        self.current_loss = original_loss.item()
        self.history_losses.append(self.current_loss)
        self.training_steps += 1
        
        # 更新MASK统计
        self.model.update_mask_statistics(attention_weights)

        # 更新时序统计特征（新增）
        if hasattr(self.model, 'update_temporal_statistics'):
            self.model.update_temporal_statistics(None, attention_weights)
        
        # 记录训练统计
        self.train_stats['loss_history'].append(self.current_loss)
        self.train_stats['mask_history'].append(self.model.mask_mean)
        self.train_stats['learning_rate_history'].append(self.learning_rate)
        
        return self.current_loss
    
    def _fuse_neighbor_loss(self, original_loss: torch.Tensor) -> torch.Tensor:
        """
        融合邻居损失
        
        参数:
        - original_loss: 原始损失
        
        返回:
        - 融合后的损失
        """
        if not self.neighbor_losses:
            return original_loss
        
        # 计算邻居损失的加权平均
        neighbor_weighted_loss = 0.0
        total_weight = 0.0
        
        for neighbor_id, neighbor_loss in self.neighbor_losses.items():
            weight = self.neighbor_weights.get(neighbor_id, 1.0)
            neighbor_weighted_loss += neighbor_loss * weight
            total_weight += weight
        
        if total_weight > 0:
            avg_neighbor_loss = neighbor_weighted_loss / total_weight
        else:
            avg_neighbor_loss = 0.0
        
        # 融合邻居损失和原始损失
        fused_loss = (1 - self.neighbor_weight_alpha) * original_loss + \
                    self.neighbor_weight_alpha * avg_neighbor_loss
        
        # 记录邻居影响
        self.train_stats['neighbor_influence'].append(self.neighbor_weight_alpha)
        
        return fused_loss
    
    def predict(self, input_sequence: torch.Tensor) -> torch.Tensor:
        """
        预测
        
        参数:
        - input_sequence: 输入序列 (seq_len, 1)
        
        返回:
        - 预测值
        """
        self.model.eval()
        
        with torch.no_grad():
            input_tensor = input_sequence.unsqueeze(0).to(self.device)  # (1, seq_len, 1)
            output = self.model(input_tensor)
            
        return output.squeeze(0)
    
    def get_node_state(self) -> Dict:
        """
        获取节点状态
        
        返回:
        - 节点状态字典
        """
        node_state = self.model.get_node_state()
        node_state.update({
            'training_steps': self.training_steps,
            'avg_loss': np.mean(self.history_losses[-100:]) if self.history_losses else 0.0,
            'neighbor_count': len(self.neighbor_ids),
            'neighbor_influence_recent': np.mean(self.train_stats['neighbor_influence'][-10:]) 
                                       if self.train_stats['neighbor_influence'] else 0.0
        })
        
        return node_state
    
    def update_learning_rate(self, new_lr: float):
        """
        更新学习率
        
        参数:
        - new_lr: 新的学习率
        """
        self.learning_rate = new_lr
        self.model.update_learning_rate(new_lr)

        # 更新优化器
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr

    def update_neighbor_alpha(self, multiplier: float, max_alpha: float = 0.5):
        """
        更新邻居权重融合系数

        参数:
        - multiplier: 乘法因子
        - max_alpha: 上限
        """
        self.neighbor_weight_alpha = min(max_alpha, self.neighbor_weight_alpha * multiplier)

    def get_model_weights(self) -> Dict:
        """
        获取模型权重
        
        返回:
        - 模型权重字典
        """
        return {
            'state_dict': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict()
        }
    
    def load_model_weights(self, weights: Dict):
        """
        加载模型权重
        
        参数:
        - weights: 模型权重字典
        """
        if 'state_dict' in weights:
            self.model.load_state_dict(weights['state_dict'])
        
        if 'optimizer_state' in weights:
            self.optimizer.load_state_dict(weights['optimizer_state'])
    
    def get_training_summary(self) -> Dict:
        """
        获取训练摘要
        
        返回:
        - 训练摘要字典
        """
        if not self.history_losses:
            return {}
            
        recent_losses = self.history_losses[-100:]
        
        return {
            'node_id': self.node_id,
            'total_steps': self.training_steps,
            'current_loss': self.current_loss,
            'avg_loss_recent': np.mean(recent_losses),
            'std_loss_recent': np.std(recent_losses),
            'mask_mean': self.model.mask_mean,
            'learning_rate': self.learning_rate,
            'neighbor_count': len(self.neighbor_ids),
            'neighbor_influence': np.mean(self.train_stats['neighbor_influence'][-10:]) 
                                if self.train_stats['neighbor_influence'] else 0.0
        }
    
    def reset_training_stats(self):
        """重置训练统计"""
        self.train_stats = {
            'loss_history': [],
            'mask_history': [],
            'learning_rate_history': [],
            'neighbor_influence': []
        }


class NodeTrainerManager:
    """节点训练器管理器"""
    
    def __init__(self, 
                 config: Dict,
                 node_coords: np.ndarray,
                 device: torch.device):
        """
        初始化节点训练器管理器
        
        参数:
        - config: 配置字典
        - node_coords: 节点坐标数组，形状为 (n_nodes, 2)
        - device: 设备
        """
        self.config = config
        self.node_coords = node_coords
        self.device = device
        self.n_nodes = len(node_coords)
        
        # 创建所有节点的训练器
        self.trainers = []
        self._initialize_trainers()
        
        # 邻居关系
        self.neighbor_graph = {}
        
    def _initialize_trainers(self):
        """初始化所有节点的训练器"""
        for node_id in range(self.n_nodes):
            coords = (self.node_coords[node_id, 0], self.node_coords[node_id, 1])
            trainer = NodeTrainer(node_id, coords, self.config, self.device)
            self.trainers.append(trainer)
    
    def set_neighbor_graph(self, neighbor_graph: Dict[int, List[int]]):
        """
        设置邻居图
        
        参数:
        - neighbor_graph: 邻居图字典 {node_id: [neighbor_ids]}
        """
        self.neighbor_graph = neighbor_graph
        
        # 为每个训练器设置邻居
        for node_id, neighbors in neighbor_graph.items():
            if node_id < len(self.trainers):
                edge_weights = {neighbor: 1.0 for neighbor in neighbors}
                self.trainers[node_id].set_neighbors(neighbors, edge_weights)
    
    def update_edge_weights(self, edge_weights: Dict[Tuple[int, int], float]):
        """
        更新边权重
        
        参数:
        - edge_weights: 边权重字典 {(node_id, neighbor_id): weight}
        """
        # 重新组织为每个节点的邻居权重
        node_neighbor_weights = {}
        
        for (node_id, neighbor_id), weight in edge_weights.items():
            if node_id not in node_neighbor_weights:
                node_neighbor_weights[node_id] = {}
            node_neighbor_weights[node_id][neighbor_id] = weight
        
        # 更新每个训练器的邻居权重
        for node_id, neighbor_weights in node_neighbor_weights.items():
            if node_id < len(self.trainers):
                self.trainers[node_id].neighbor_weights.update(neighbor_weights)
    
    def train_batch(self, 
                   node_inputs: List[torch.Tensor], 
                   node_targets: List[torch.Tensor],
                   update_neighbors: bool = True) -> List[float]:
        """
        训练一个批次
        
        参数:
        - node_inputs: 节点输入列表，每个元素为 (seq_len, 1)
        - node_targets: 节点目标列表，每个元素为 (1,)
        - update_neighbors: 是否更新邻居损失
        
        返回:
        - 每个节点的训练损失列表
        """
        losses = []
        
        # 第一步：所有节点独立训练
        for node_id in range(self.n_nodes):
            if node_id < len(node_inputs) and node_id < len(node_targets):
                loss = self.trainers[node_id].train_step(
                    node_inputs[node_id], 
                    node_targets[node_id]
                )
                losses.append(loss)
            else:
                losses.append(0.0)
        
        # 第二步：更新邻居损失
        if update_neighbors and self.neighbor_graph:
            self._update_neighbor_losses(losses)
        
        return losses
    
    def _update_neighbor_losses(self, losses: List[float]):
        """更新邻居损失"""
        for node_id, node_loss in enumerate(losses):
            if node_id in self.neighbor_graph:
                neighbors = self.neighbor_graph[node_id]
                for neighbor_id in neighbors:
                    if neighbor_id < len(self.trainers):
                        self.trainers[neighbor_id].update_neighbor_loss(node_id, node_loss)
    
    def get_all_node_states(self) -> List[Dict]:
        """获取所有节点状态"""
        return [trainer.get_node_state() for trainer in self.trainers]
    
    def get_training_summaries(self) -> List[Dict]:
        """获取所有节点的训练摘要"""
        return [trainer.get_training_summary() for trainer in self.trainers]
    
    def update_learning_rates(self, learning_rates: List[float]):
        """
        更新所有节点的学习率

        参数:
        - learning_rates: 学习率列表
        """
        for i, lr in enumerate(learning_rates):
            if i < len(self.trainers):
                self.trainers[i].update_learning_rate(lr)

    def update_neighbor_alphas(self, node_ids: List[int], multiplier: float, max_alpha: float = 0.5):
        """
        更新指定节点的邻居权重融合系数

        参数:
        - node_ids: 节点ID列表
        - multiplier: 乘法因子
        - max_alpha: 上限
        """
        for node_id in node_ids:
            if node_id < len(self.trainers):
                self.trainers[node_id].update_neighbor_alpha(multiplier, max_alpha)

    def save_models(self, save_path: str):
        """保存所有模型"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        for node_id, trainer in enumerate(self.trainers):
            model_path = os.path.join(save_path, f'node_{node_id}.pt')
            torch.save(trainer.get_model_weights(), model_path)
    
    def load_models(self, load_path: str):
        """加载所有模型"""
        import os
        
        for node_id, trainer in enumerate(self.trainers):
            model_path = os.path.join(load_path, f'node_{node_id}.pt')
            if os.path.exists(model_path):
                weights = torch.load(model_path, map_location=self.device)
                trainer.load_model_weights(weights)


if __name__ == "__main__":
    # 测试节点训练器
    print("测试节点训练器...")
    
    # 创建测试配置
    config = {
        'masked_lstm': {
            'input_dim': 1,
            'hidden_dim': 128,
            'output_dim': 1,
            'num_layers': 2,
            'dropout': 0.2,
            'attention_dim': 64,
            'num_heads': 4,
            'min_sequence_length': 6,
            'max_sequence_length': 24
        },
        'node_training': {
            'learning_rate': 0.001,
            'weight_decay': 0.0001,
            'loss_weight_decay': 0.9,
            'gradient_clip': 1.0,
            'neighbor_weight_alpha': 0.3
        }
    }
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建测试节点坐标
    n_nodes = 3
    test_coords = np.array([
        [31.0, 118.0],
        [31.5, 118.5],
        [31.0, 118.5]
    ])
    
    # 创建节点训练器管理器
    manager = NodeTrainerManager(config, test_coords, device)
    
    # 设置邻居关系
    neighbor_graph = {
        0: [1, 2],
        1: [0, 2],
        2: [0, 1]
    }
    manager.set_neighbor_graph(neighbor_graph)
    
    # 创建测试数据
    seq_len = 24
    test_inputs = []
    test_targets = []
    
    for i in range(n_nodes):
        # 创建正弦波数据
        t = np.linspace(0, 2*np.pi, seq_len + 1)
        data = np.sin(t) * 1000 + 1000  # 辐照度数据
        
        input_seq = torch.FloatTensor(data[:-1]).unsqueeze(-1)  # (seq_len, 1)
        target_val = torch.FloatTensor([data[-1]])  # (1,)
        
        test_inputs.append(input_seq)
        test_targets.append(target_val)
    
    # 训练一个批次
    losses = manager.train_batch(test_inputs, test_targets, update_neighbors=True)
    print(f"训练损失: {losses}")
    
    # 获取节点状态
    node_states = manager.get_all_node_states()
    print(f"节点0状态: {node_states[0]}")
    
    # 获取训练摘要
    summaries = manager.get_training_summaries()
    print(f"节点0训练摘要: {summaries[0]}")
    
    # 测试预测
    prediction = manager.trainers[0].predict(test_inputs[0])
    print(f"节点0预测值: {prediction.item():.2f}")
    print(f"节点0实际值: {test_targets[0].item():.2f}")
    
    print("节点训练器测试完成!")