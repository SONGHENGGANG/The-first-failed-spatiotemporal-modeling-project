"""
带注意力MASK的单变量LSTM模型
用于太阳辐照度时间序列预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MaskedLSTM(nn.Module):
    """带注意力MASK的单变量LSTM模型"""
    
    def __init__(self, 
                 input_dim=1, 
                 hidden_dim=128, 
                 output_dim=1, 
                 num_layers=2, 
                 dropout=0.2,
                 attention_dim=64,
                 num_heads=4,
                 min_sequence_length=6,
                 max_sequence_length=24):
        """
        初始化MaskedLSTM模型
        
        参数:
        - input_dim: 输入特征维度（单变量为1）
        - hidden_dim: 隐藏层维度
        - output_dim: 输出维度
        - num_layers: LSTM层数
        - dropout: Dropout率
        - attention_dim: 注意力维度
        - num_heads: 注意力头数
        - min_sequence_length: 最小序列长度
        - max_sequence_length: 最大序列长度
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.min_seq_len = min_sequence_length
        self.max_seq_len = max_sequence_length
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 序列长度选择器
        self.length_selector = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(attention_dim, 1),
            nn.Sigmoid()
        )
        
        # 输出层
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # 注意力权重缓存
        self.attention_weights = None

        # 新增：时序统计特征
        self.effective_length = max_sequence_length
        self.importance_scores_mean = 0.5
        self.importance_scores_std = 0.0
        self.attention_entropy = 0.0
        self.last_importance_scores = None
        
    def forward(self, x, return_attention=False):
        """
        前向传播
        
        参数:
        - x: 输入张量，形状为 (batch_size, seq_len, input_dim)
        - return_attention: 是否返回注意力权重
        
        返回:
        - output: 输出张量，形状为 (batch_size, output_dim)
        - attention_weights: 如果return_attention为True，返回注意力权重
        """
        batch_size, seq_len, _ = x.shape
        
        # LSTM编码
        lstm_out, _ = self.lstm(x)  # (batch_size, seq_len, hidden_dim)
        lstm_out = self.layer_norm(lstm_out)
        
        # 计算每个时间步的重要性分数
        importance_scores = self.length_selector(lstm_out)  # (batch_size, seq_len, 1)

        # 动态调整有效序列长度
        effective_length = self._calculate_effective_length(importance_scores)

        # 更新时序统计特征
        self._update_temporal_statistics(importance_scores, return_attention)

        # 注意力机制
        attn_output, attn_weights = self.attention(
            lstm_out, lstm_out, lstm_out,
            need_weights=return_attention
        )
        
        # 加权聚合
        if effective_length < seq_len:
            # 只使用重要的时间步
            weighted_output = torch.sum(attn_output * importance_scores, dim=1) / torch.sum(importance_scores, dim=1)
        else:
            # 使用最后一个时间步
            weighted_output = attn_output[:, -1, :]
        
        # 输出
        output = self.fc(weighted_output)
        
        if return_attention:
            self.attention_weights = attn_weights.detach()
            return output, attn_weights
        else:
            return output
    
    def _calculate_effective_length(self, importance_scores):
        """
        计算有效序列长度
        """
        threshold = 0.5
        effective_mask = (importance_scores > threshold).float()
        effective_length = torch.sum(effective_mask, dim=1).mean().item()
        effective_length = max(self.min_seq_len, min(self.max_seq_len, effective_length))
        return int(round(effective_length))

    def _update_temporal_statistics(self, importance_scores, return_attention):
        """
        更新时序统计特征，用于GNN融合
        """
        if importance_scores is not None and len(importance_scores) > 0:
            scores = importance_scores.detach()
            self.importance_scores_mean = scores.mean().item()
            if scores.numel() > 1:
                self.importance_scores_std = scores.std().item()
            else:
                self.importance_scores_std = 0.0
            self.last_importance_scores = scores

        if return_attention and self.attention_weights is not None:
            attn = self.attention_weights.detach()
            if attn.dim() == 3:
                attn_flat = attn.flatten(start_dim=1)
            else:
                attn_flat = attn
            attn_sum = attn_flat.sum(dim=-1, keepdim=True) + 1e-8
            attn_norm = attn_flat / attn_sum
            entropy = -torch.sum(attn_norm * torch.log(attn_norm + 1e-8), dim=-1)
            self.attention_entropy = entropy.mean().item()
        elif self.attention_weights is not None:
            attn = self.attention_weights.detach()
            if attn.numel() > 0:
                attn_flat = attn.flatten()
                attn_sum = attn_flat.sum() + 1e-8
                attn_norm = attn_flat / attn_sum
                entropy = -torch.sum(attn_norm * torch.log(attn_norm + 1e-8))
                self.attention_entropy = entropy.item()
            else:
                self.attention_entropy = 0.0

    def get_temporal_statistics(self):
        """
        获取时序统计特征，供GNN使用
        """
        return {
            'effective_length': self.effective_length,
            'importance_scores_mean': self.importance_scores_mean,
            'importance_scores_std': self.importance_scores_std,
            'attention_entropy': self.attention_entropy
        }

    def get_attention_weights(self):
        """获取注意力权重"""
        return self.attention_weights
    
    def predict(self, x):
        """预测方法"""
        return self.forward(x)
    
    def apply_mask(self, x, mask_ratio=0.3):
        """
        应用随机MASK以增强鲁棒性
        
        参数:
        - x: 输入张量
        - mask_ratio: MASK比例
        
        返回:
        - masked_x: 应用MASK后的输入
        - mask: MASK位置
        """
        batch_size, seq_len, _ = x.shape
        mask = torch.rand(batch_size, seq_len) > mask_ratio
        mask = mask.unsqueeze(-1).to(x.device)
        
        # 使用均值填充MASK位置
        mean_value = x.mean(dim=1, keepdim=True)
        masked_x = x * mask + mean_value * (~mask)
        
        return masked_x, mask


class NodeLSTM(MaskedLSTM):
    """节点专用LSTM，继承自MaskedLSTM"""
    
    def __init__(self, node_id, **kwargs):
        """
        初始化节点LSTM
        
        参数:
        - node_id: 节点ID
        - **kwargs: MaskedLSTM参数
        """
        super().__init__(**kwargs)
        self.node_id = node_id
        self.learning_rate = kwargs.get('learning_rate', 0.001)
        self.current_loss = 0.0
        self.mask_mean = 0.5  # 平均MASK权重
        
    def update_learning_rate(self, new_lr):
        """更新学习率"""
        self.learning_rate = new_lr
        
    def update_mask_statistics(self, attention_weights):
        """更新MASK统计信息"""
        if attention_weights is not None:
            self.mask_mean = attention_weights.mean().item()

    def update_temporal_statistics(self, importance_scores, attention_weights):
        """更新时序统计信息"""
        self._update_temporal_statistics(importance_scores, True)

    def get_node_state(self):
        """获取节点状态，包含丰富的时序统计特征"""
        temporal_stats = self.get_temporal_statistics()
        return {
            'node_id': self.node_id,
            'current_loss': self.current_loss,
            'mask_mean': self.mask_mean,
            'learning_rate': self.learning_rate,
            'effective_length': temporal_stats['effective_length'],
            'importance_scores_mean': temporal_stats['importance_scores_mean'],
            'importance_scores_std': temporal_stats['importance_scores_std'],
            'attention_entropy': temporal_stats['attention_entropy']
        }


if __name__ == "__main__":
    # 测试模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建测试数据
    batch_size = 32
    seq_len = 24
    input_dim = 1
    
    test_input = torch.randn(batch_size, seq_len, input_dim).to(device)
    
    # 测试MaskedLSTM
    model = MaskedLSTM(
        input_dim=input_dim,
        hidden_dim=128,
        output_dim=1,
        num_layers=2,
        dropout=0.2,
        attention_dim=64,
        num_heads=4
    ).to(device)
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试前向传播
    output, attn_weights = model(test_input, return_attention=True)
    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")
    print(f"注意力权重形状: {attn_weights.shape if attn_weights is not None else 'None'}")
    
    # 测试MASK功能
    masked_input, mask = model.apply_mask(test_input, mask_ratio=0.3)
    print(f"应用MASK后输入形状: {masked_input.shape}")
    print(f"MASK形状: {mask.shape}")
    
    print("模型测试完成!")