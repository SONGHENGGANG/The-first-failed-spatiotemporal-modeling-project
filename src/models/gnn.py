"""
简化版GNN模型
用于时空相关性分析
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GNNModel(nn.Module):
    """图神经网络模型用于时空分析"""
    
    def __init__(self, node_feature_dim=8, hidden_dim=64, num_heads=4, dropout=0.1):
        """
        初始化GNN模型
        
        参数:
        - node_feature_dim: 节点特征维度
        - hidden_dim: 隐藏层维度
        - num_heads: 注意力头数
        - dropout: Dropout率
        """
        super().__init__()
        
        # 图注意力层
        self.attention1 = nn.MultiheadAttention(
            embed_dim=node_feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(node_feature_dim)
        self.dropout1 = nn.Dropout(dropout)
        
        # 前馈网络
        self.feed_forward = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, node_feature_dim)
        )
        
        self.norm2 = nn.LayerNorm(node_feature_dim)
        self.dropout2 = nn.Dropout(dropout)
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)  # 预测时间滞后或相关性
        )
        
    def forward(self, node_features, edge_index=None, edge_weight=None):
        """
        前向传播
        
        参数:
        - node_features: 节点特征，形状为 (batch_size, num_nodes, node_feature_dim)
        - edge_index: 边索引（可选）
        - edge_weight: 边权重（可选）
        
        返回:
        - output: 输出，形状为 (batch_size, num_nodes, 1)
        """
        # 第一层注意力
        attn_output, _ = self.attention1(node_features, node_features, node_features)
        x = self.norm1(node_features + self.dropout1(attn_output))
        
        # 前馈网络
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        
        # 输出层
        output = self.output_layer(x)
        return output
    
    def compute_attention_weights(self, node_features):
        """计算注意力权重"""
        with torch.no_grad():
            _, attention_weights = self.attention1(
                node_features, node_features, node_features
            )
        return attention_weights