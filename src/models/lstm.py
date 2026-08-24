"""
简化版LSTM模型
用于太阳辐照度时间序列预测
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """LSTM模型用于太阳辐照度预测"""
    
    def __init__(self, input_dim=1, hidden_dim=50, output_dim=1, num_layers=2, dropout=0.2):
        """
        初始化LSTM模型
        
        参数:
        - input_dim: 输入特征维度
        - hidden_dim: 隐藏层维度
        - output_dim: 输出维度
        - num_layers: LSTM层数
        - dropout: Dropout率
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x):
        """
        前向传播
        
        参数:
        - x: 输入张量，形状为 (batch_size, seq_len, input_dim)
        
        返回:
        - output: 输出张量，形状为 (batch_size, output_dim)
        """
        lstm_out, _ = self.lstm(x)
        last_time_step = lstm_out[:, -1, :]
        output = self.fc(last_time_step)
        return output
    
    def predict(self, x):
        """预测方法（与forward相同，但更语义化）"""
        return self.forward(x)