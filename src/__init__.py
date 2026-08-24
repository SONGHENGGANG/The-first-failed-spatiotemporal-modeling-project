"""
太阳能时间滞后分析项目 - 核心模块
简化版项目结构
"""

__version__ = "1.0.0"
__author__ = "Solar Time Lag Analysis Team"

from .models import LSTMModel, GNNModel
from .utils import DataLoader, CloudSimulator, MetricsTracker
from .trainer import Trainer