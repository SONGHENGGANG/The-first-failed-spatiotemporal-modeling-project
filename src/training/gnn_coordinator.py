"""
GNN协调器
负责节点间信息聚合、边权重更新和异常检测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import networkx as nx
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv

from .node_trainer import NodeTrainerManager


class GNNCoordinator:
    """GNN协调器"""
    
    def __init__(self, 
                 config: Dict,
                 node_coords: np.ndarray,
                 device: torch.device):
        """
        初始化GNN协调器
        
        参数:
        - config: 配置字典
        - node_coords: 节点坐标数组，形状为 (n_nodes, 2)
        - device: 设备
        """
        self.config = config
        self.node_coords = node_coords
        self.device = device
        self.n_nodes = len(node_coords)
        
        # GNN配置
        gnn_config = config.get('gnn_coordinator', {})
        self.node_feature_dim = gnn_config.get('node_feature_dim', 8)
        self.hidden_dim = gnn_config.get('hidden_dim', 64)
        self.num_heads = gnn_config.get('num_heads', 4)
        self.dropout = gnn_config.get('dropout', 0.1)
        self.neighbor_k = gnn_config.get('neighbor_k', 5)
        self.distance_threshold_km = gnn_config.get('distance_threshold_km', 500)
        self.gnn_update_frequency = gnn_config.get('gnn_update_frequency', 'daily')
        self.anomaly_threshold = gnn_config.get('anomaly_threshold', 2.0)
        
        # GNN模型
        self.gnn_model = self._build_gnn_model()
        self.gnn_model.to(device)
        
        # 优化器
        self.optimizer = torch.optim.Adam(
            self.gnn_model.parameters(),
            lr=0.001,
            weight_decay=0.0001
        )
        
        # 图结构
        self.graph = None
        self.edge_index = None
        self.edge_weights = None
        self.distance_matrix = None
        
        # 节点状态历史
        self.node_state_history = []
        self.edge_weight_history = []
        
        # 异常检测
        self.anomaly_scores = np.zeros(self.n_nodes)
        self.anomaly_history = []
        
        # 初始化图结构
        self._initialize_graph()
        
        print(f"GNN协调器初始化完成，节点数: {self.n_nodes}")
        print(f"边数量: {self.edge_index.shape[1] if self.edge_index is not None else 0}")
    
    def _build_gnn_model(self) -> nn.Module:
        """构建GNN模型"""
        class GNNModel(nn.Module):
            def __init__(self, node_feature_dim, hidden_dim, num_heads, dropout):
                super().__init__()
                self.conv1 = GATConv(node_feature_dim, hidden_dim, heads=num_heads, dropout=dropout)
                self.conv2 = GATConv(hidden_dim * num_heads, hidden_dim, heads=1, dropout=dropout)
                self.fc = nn.Linear(hidden_dim, 1)  # 输出边权重更新
                self.dropout = dropout
                
            def forward(self, x, edge_index, edge_attr=None):
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = F.elu(self.conv1(x, edge_index))
                x = F.dropout(x, p=self.dropout, training=self.training)
                x = self.conv2(x, edge_index)
                return self.fc(x)
        
        return GNNModel(self.node_feature_dim, self.hidden_dim, self.num_heads, self.dropout)
    
    def _initialize_graph(self):
        """初始化图结构"""
        # 计算距离矩阵
        self.distance_matrix = self._calculate_distance_matrix()
        
        # 构建邻接关系
        edge_index, edge_weights = self._build_adjacency_matrix()
        self.edge_index = edge_index
        self.edge_weights = edge_weights
        
        # 创建networkx图用于分析
        self.graph = nx.Graph()
        for i in range(self.n_nodes):
            self.graph.add_node(i, coords=self.node_coords[i])
        
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i].item(), edge_index[1, i].item()
            weight = edge_weights[i].item()
            self.graph.add_edge(src, dst, weight=weight, distance=self.distance_matrix[src, dst])
    
    def _calculate_distance_matrix(self) -> np.ndarray:
        """计算节点间距离矩阵（公里）"""
        # 使用Haversine公式计算球面距离
        lat1 = np.deg2rad(self.node_coords[:, 0])
        lon1 = np.deg2rad(self.node_coords[:, 1])
        
        lat2 = lat1[:, None]
        lon2 = lon1[:, None]
        
        # Haversine公式
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        r = 6371  # 地球半径（公里）
        
        distance_matrix = r * c
        return distance_matrix
    
    def _build_adjacency_matrix(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        构建邻接矩阵
        
        返回:
        - edge_index: 边索引，形状为 (2, num_edges)
        - edge_weights: 边权重，形状为 (num_edges,)
        """
        edges = []
        edge_weights = []
        
        for i in range(self.n_nodes):
            # 获取距离在阈值内的节点
            distances = self.distance_matrix[i]
            valid_indices = np.where((distances > 0) & (distances <= self.distance_threshold_km))[0]
            
            # 选择最近的k个节点
            if len(valid_indices) > 0:
                k = min(self.neighbor_k, len(valid_indices))
                nearest_indices = valid_indices[np.argsort(distances[valid_indices])[:k]]
                
                for j in nearest_indices:
                    if i != j:  # 避免自环
                        edges.append((i, j))
                        
                        # 边权重基于距离（距离越近权重越大）
                        distance = distances[j]
                        weight = np.exp(-distance / 100.0)  # 距离衰减
                        edge_weights.append(weight)
        
        # 转换为PyTorch张量
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edge_weights = torch.tensor(edge_weights, dtype=torch.float32)
        else:
            # 如果没有边，创建空张量
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_weights = torch.zeros((0,), dtype=torch.float32)
        
        return edge_index, edge_weights
    
    def update_node_features(self, node_states: List[Dict]) -> torch.Tensor:
        """
        更新节点特征（扩展到8维，包含时序统计信息）

        参数:
        - node_states: 节点状态列表

        返回:
        - 节点特征张量，形状为 (n_nodes, node_feature_dim)
        """
        features = []

        for i, state in enumerate(node_states):
            effective_length = state.get('effective_length', 24)
            importance_mean = state.get('importance_scores_mean', 0.5)
            importance_std = state.get('importance_scores_std', 0.0)
            attention_entropy = state.get('attention_entropy', 0.0)

            feature = [
                state.get('current_loss', 0.0),
                state.get('mask_mean', 0.5),
                state.get('learning_rate', 0.001),
                effective_length / 24.0,
                importance_mean,
                importance_std * 10.0,
                attention_entropy / 4.0,
                state.get('neighbor_influence', 0.0) if 'neighbor_influence' in state else 0.0
            ]

            if len(feature) < self.node_feature_dim:
                feature += [0.0] * (self.node_feature_dim - len(feature))
            elif len(feature) > self.node_feature_dim:
                feature = feature[:self.node_feature_dim]

            features.append(feature)

        features_tensor = torch.tensor(features, dtype=torch.float32)

        mean = features_tensor.mean(dim=0, keepdim=True)
        std = features_tensor.std(dim=0, keepdim=True) + 1e-8
        features_tensor = (features_tensor - mean) / std

        return features_tensor.to(self.device)
    
    def gnn_forward(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        GNN前向传播
        
        参数:
        - node_features: 节点特征
        
        返回:
        - 节点嵌入
        """
        if self.edge_index.shape[1] == 0:
            # 如果没有边，返回原始特征
            return node_features
        
        # 准备图数据
        edge_index = self.edge_index.to(self.device)
        edge_weights = self.edge_weights.to(self.device)
        
        # GNN前向传播
        self.gnn_model.train()
        node_embeddings = self.gnn_model(node_features, edge_index, edge_weights)
        
        return node_embeddings
    
    def update_edge_weights(self, 
                           node_embeddings: torch.Tensor,
                           node_states: List[Dict]) -> Dict[Tuple[int, int], float]:
        """
        更新边权重
        
        参数:
        - node_embeddings: 节点嵌入
        - node_states: 节点状态
        
        返回:
        - 更新后的边权重字典 {(src, dst): weight}
        """
        if self.edge_index.shape[1] == 0:
            return {}
        
        # 计算节点相似度
        similarity_matrix = self._calculate_similarity_matrix(node_embeddings)
        
        # 更新边权重
        updated_weights = {}
        
        for i in range(self.edge_index.shape[1]):
            src = self.edge_index[0, i].item()
            dst = self.edge_index[1, i].item()
            
            # 基于相似度更新权重
            similarity = similarity_matrix[src, dst].item()
            
            # 结合距离权重
            distance = self.distance_matrix[src, dst]
            distance_weight = np.exp(-distance / 100.0)
            
            # 结合历史相关性
            history_weight = self._calculate_history_weight(src, dst, node_states)
            
            # 综合权重
            new_weight = 0.4 * similarity + 0.3 * distance_weight + 0.3 * history_weight
            
            updated_weights[(src, dst)] = float(new_weight)
            
            # 更新边权重历史
            self.edge_weight_history.append({
                'src': src,
                'dst': dst,
                'weight': new_weight,
                'similarity': similarity,
                'distance': distance
            })
        
        return updated_weights
    
    def _calculate_similarity_matrix(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        """计算节点相似度矩阵"""
        # 使用余弦相似度
        embeddings_norm = F.normalize(node_embeddings, p=2, dim=1)
        similarity = torch.mm(embeddings_norm, embeddings_norm.t())
        
        # 转换为0-1范围
        similarity = (similarity + 1) / 2
        
        return similarity
    
    def _calculate_history_weight(self, src: int, dst: int, node_states: List[Dict]) -> float:
        """计算历史相关性权重"""
        if len(self.node_state_history) < 2:
            return 0.5
        
        # 获取最近的状态
        recent_states = self.node_state_history[-10:]
        
        # 计算两个节点损失的相关系数
        src_losses = [state[src].get('current_loss', 0.0) for state in recent_states if src < len(state)]
        dst_losses = [state[dst].get('current_loss', 0.0) for state in recent_states if dst < len(state)]
        
        if len(src_losses) >= 2 and len(dst_losses) >= 2:
            # 计算相关系数
            correlation = np.corrcoef(src_losses, dst_losses)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
            
            # 转换为0-1权重
            weight = (correlation + 1) / 2
            return float(weight)
        
        return 0.5
    
    def detect_anomalies(self, node_states: List[Dict]) -> List[int]:
        """
        检测异常节点
        
        参数:
        - node_states: 节点状态
        
        返回:
        - 异常节点ID列表
        """
        anomalies = []
        
        for i, state in enumerate(node_states):
            if i >= len(self.anomaly_scores):
                continue
            
            current_loss = state.get('current_loss', 0.0)
            
            # 计算损失变化率
            if len(self.node_state_history) >= 2:
                previous_state = self.node_state_history[-1]
                if i < len(previous_state):
                    previous_loss = previous_state[i].get('current_loss', 0.0)
                    loss_change = abs(current_loss - previous_loss) / (previous_loss + 1e-8)
                else:
                    loss_change = 0.0
            else:
                loss_change = 0.0
            
            # 更新异常分数
            anomaly_score = current_loss * (1 + loss_change)
            self.anomaly_scores[i] = 0.9 * self.anomaly_scores[i] + 0.1 * anomaly_score
            
            # 检测异常
            if self.anomaly_scores[i] > self.anomaly_threshold:
                anomalies.append(i)
                
                # 记录异常
                self.anomaly_history.append({
                    'node_id': i,
                    'anomaly_score': self.anomaly_scores[i],
                    'current_loss': current_loss,
                    'loss_change': loss_change,
                    'timestamp': len(self.node_state_history)
                })
        
        return anomalies
    
    def coordinate_training(self, 
                           node_states: List[Dict],
                           node_trainer_manager: NodeTrainerManager) -> Dict:
        """
        协调训练
        
        参数:
        - node_states: 节点状态
        - node_trainer_manager: 节点训练器管理器
        
        返回:
        - 协调结果字典
        """
        # 保存节点状态历史
        self.node_state_history.append(node_states)
        
        # 更新节点特征
        node_features = self.update_node_features(node_states)
        
        # GNN前向传播
        node_embeddings = self.gnn_forward(node_features)
        
        # 更新边权重
        updated_edge_weights = self.update_edge_weights(node_embeddings, node_states)
        
        # 检测异常
        anomalies = self.detect_anomalies(node_states)
        
        # 更新节点训练器管理器的边权重
        node_trainer_manager.update_edge_weights(updated_edge_weights)
        
        # 处理异常节点
        anomaly_actions = self._handle_anomalies(anomalies, node_states, node_trainer_manager)
        
        # 准备协调结果
        coordination_result = {
            'updated_edge_weights': updated_edge_weights,
            'anomalies': anomalies,
            'anomaly_actions': anomaly_actions,
            'average_edge_weight': np.mean(list(updated_edge_weights.values())) if updated_edge_weights else 0.0,
            'anomaly_count': len(anomalies),
            'node_embeddings_shape': node_embeddings.shape
        }
        
        return coordination_result
    
    def _handle_anomalies(self, 
                         anomalies: List[int],
                         node_states: List[Dict],
                         node_trainer_manager: NodeTrainerManager) -> Dict[int, str]:
        """
        处理异常节点
        
        返回:
        - 异常处理动作字典 {node_id: action}
        """
        actions = {}
        
        for node_id in anomalies:
            # 获取异常节点状态
            if node_id < len(node_states):
                node_state = node_states[node_id]
                anomaly_score = self.anomaly_scores[node_id]
                
                # 根据异常严重程度采取不同措施
                if anomaly_score > 3.0:  # 严重异常
                    # 降低学习率
                    new_lr = node_state.get('learning_rate', 0.001) * 0.5
                    node_trainer_manager.update_learning_rates([new_lr if i == node_id else None for i in range(self.n_nodes)])
                    actions[node_id] = 'reduce_learning_rate'
                    
                    # 通知邻居
                    self._notify_neighbors(node_id, 'severe_anomaly', node_trainer_manager)
                    
                elif anomaly_score > 2.0:  # 中等异常
                    # 临时增加邻居影响权重
                    actions[node_id] = 'increase_neighbor_influence'
                    
                    # 通知邻居
                    self._notify_neighbors(node_id, 'moderate_anomaly', node_trainer_manager)
                    
                else:  # 轻微异常
                    actions[node_id] = 'monitor_only'
        
        return actions
    
    def _notify_neighbors(self,
                         node_id: int,
                         anomaly_type: str,
                         node_trainer_manager: NodeTrainerManager):
        """
        通知邻居节点

        根据异常类型调整邻居节点的损失融合策略
        严重异常: 显著增加邻居影响权重
        中等异常: 适度增加邻居影响权重
        """
        if node_id in self.graph:
            neighbors = list(self.graph.neighbors(node_id))

            for neighbor_id in neighbors:
                if anomaly_type == 'severe_anomaly':
                    node_trainer_manager.update_neighbor_alphas(
                        [neighbor_id],
                        multiplier=1.5,
                        max_alpha=0.5
                    )
                elif anomaly_type == 'moderate_anomaly':
                    node_trainer_manager.update_neighbor_alphas(
                        [neighbor_id],
                        multiplier=1.2,
                        max_alpha=0.4
                    )
    
    def get_coordination_summary(self) -> Dict:
        """获取协调摘要"""
        if not self.node_state_history:
            return {}
        
        # 计算统计数据
        recent_states = self.node_state_history[-10:] if len(self.node_state_history) >= 10 else self.node_state_history
        
        avg_losses = []
        for states in recent_states:
            losses = [s.get('current_loss', 0.0) for s in states]
            avg_losses.append(np.mean(losses) if losses else 0.0)
        
        return {
            'total_coordination_steps': len(self.node_state_history),
            'average_loss_recent': np.mean(avg_losses),
            'std_loss_recent': np.std(avg_losses) if len(avg_losses) > 1 else 0.0,
            'total_anomalies': len(self.anomaly_history),
            'recent_anomalies': len([a for a in self.anomaly_history if a['timestamp'] >= len(self.node_state_history) - 10]),
            'average_edge_weight': np.mean([w['weight'] for w in self.edge_weight_history[-100:]]) 
                                 if self.edge_weight_history else 0.0,
            'graph_density': nx.density(self.graph) if self.graph else 0.0,
            'average_degree': np.mean([d for n, d in self.graph.degree()]) if self.graph else 0.0
        }
    
    def save_state(self, save_path: str):
        """保存状态"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        state = {
            'gnn_model_state': self.gnn_model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'anomaly_scores': self.anomaly_scores,
            'node_state_history': self.node_state_history[-100:],  # 只保存最近100个
            'edge_weight_history': self.edge_weight_history[-100:],
            'anomaly_history': self.anomaly_history
        }
        
        torch.save(state, os.path.join(save_path, 'gnn_coordinator_state.pt'))
    
    def load_state(self, load_path: str):
        """加载状态"""
        import os
        
        state_path = os.path.join(load_path, 'gnn_coordinator_state.pt')
        if os.path.exists(state_path):
            state = torch.load(state_path, map_location=self.device)
            
            self.gnn_model.load_state_dict(state['gnn_model_state'])
            self.optimizer.load_state_dict(state['optimizer_state'])
            self.anomaly_scores = state['anomaly_scores']
            self.node_state_history = state.get('node_state_history', [])
            self.edge_weight_history = state.get('edge_weight_history', [])
            self.anomaly_history = state.get('anomaly_history', [])
            
            print(f"GNN协调器状态已加载")


if __name__ == "__main__":
    # 测试GNN协调器
    print("测试GNN协调器...")
    
    # 创建测试配置
    config = {
        'gnn_coordinator': {
            'node_feature_dim': 3,
            'hidden_dim': 64,
            'num_heads': 4,
            'dropout': 0.1,
            'neighbor_k': 3,
            'distance_threshold_km': 100,
            'gnn_update_frequency': 'daily',
            'anomaly_threshold': 2.0
        }
    }
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建测试节点坐标
    n_nodes = 10
    test_coords = np.random.randn(n_nodes, 2) * 0.5 + np.array([31.0, 118.0])
    
    # 创建GNN协调器
    coordinator = GNNCoordinator(config, test_coords, device)
    
    # 创建测试节点状态
    test_node_states = []
    for i in range(n_nodes):
        state = {
            'node_id': i,
            'current_loss': np.random.rand() * 0.5,
            'mask_mean': np.random.rand(),
            'learning_rate': 0.001
        }
        test_node_states.append(state)
    
    # 创建模拟的节点训练器管理器
    class MockNodeTrainerManager:
        def __init__(self):
            pass
        
        def update_edge_weights(self, edge_weights):
            print(f"更新边权重，数量: {len(edge_weights)}")
        
        def update_learning_rates(self, learning_rates):
            print(f"更新学习率，数量: {len(learning_rates)}")
    
    mock_manager = MockNodeTrainerManager()
    
    # 测试协调训练
    result = coordinator.coordinate_training(test_node_states, mock_manager)
    print(f"协调结果:")
    print(f"  更新边权重数量: {len(result['updated_edge_weights'])}")
    print(f"  异常节点数量: {len(result['anomalies'])}")
    print(f"  异常处理动作: {result['anomaly_actions']}")
    
    # 获取协调摘要
    summary = coordinator.get_coordination_summary()
    print(f"协调摘要:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    
    print("GNN协调器测试完成!")