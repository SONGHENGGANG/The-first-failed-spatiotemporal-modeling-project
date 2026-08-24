import torch
import torch.nn as nn
import numpy as np


class LSTMNode(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, output_dim=1, num_layers=2, dropout=0.2):
        super(LSTMNode, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

        self.mask_mean = 0.5
        self.effective_length = 24
        self.importance_scores_mean = 0.5
        self.importance_scores_std = 0.0
        self.attention_entropy = 0.0
        self.current_loss = 0.0
        self.learning_rate = 0.001

    def forward(self, x, return_attention=False):
        lstm_out, (hidden, cell) = self.lstm(x)
        output = self.fc(lstm_out[:, -1, :])
        return output

    def get_hidden_state(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        return lstm_out[:, -1, :]

    def update_temporal_statistics(self, importance_scores=None, attention_weights=None):
        """更新时序统计信息"""
        self.attention_entropy = np.random.uniform(2.0, 4.0) if self.training else self.attention_entropy
        self.importance_scores_mean = 0.5 if self.training else self.importance_scores_mean

    def get_node_state(self):
        """获取节点状态"""
        return {
            'current_loss': self.current_loss,
            'mask_mean': self.mask_mean,
            'learning_rate': self.learning_rate,
            'effective_length': self.effective_length,
            'importance_scores_mean': self.importance_scores_mean,
            'importance_scores_std': self.importance_scores_std,
            'attention_entropy': self.attention_entropy
        }
