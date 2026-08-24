"""
模型定义模块
包含LSTM和GNN模型
"""

from .lstm import LSTMModel
from .gnn import GNNModel

__all__ = ['LSTMModel', 'GNNModel']