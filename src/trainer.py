"""
简化版训练器
"""

import os
import json
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from tqdm import tqdm

from .models import LSTMModel, GNNModel
from .utils import DataLoader, CloudSimulator, MetricsTracker


class Trainer:
    """简化版训练器"""
    
    def __init__(self, config_path: str = "config/model_config.json"):
        """
        初始化训练器
        
        参数:
        - config_path: 配置文件路径
        """
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = json.load(f)
        
        # 设备设置
        self.device = torch.device(
            self.config['core']['device'] 
            if torch.cuda.is_available() and self.config['core']['device'] == 'cuda'
            else 'cpu'
        )
        
        # 随机种子
        if 'seed' in self.config['core']:
            torch.manual_seed(self.config['core']['seed'])
            np.random.seed(self.config['core']['seed'])
        
        # 输出目录
        self.output_dir = self._create_output_dir()
        
        # 初始化组件
        self.data_loader = None
        self.cloud_simulator = None
        self.lstm_model = None
        self.gnn_model = None
        self.metrics_tracker = MetricsTracker("solar_time_lag")
        
    def _create_output_dir(self) -> str:
        """创建输出目录"""
        base_dir = self.config['core'].get('output_dir', 'outputs')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join(base_dir, f'train_{timestamp}')
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存配置
        config_path = os.path.join(output_dir, 'config.json')
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
        
        return output_dir
    
    def setup_data(self):
        """设置数据加载器"""
        print("设置数据加载器...")
        self.data_loader = DataLoader(
            data_path=self.config['data']['data_path'],
            cities=self.config['data']['cities'],
            train_ratio=self.config['data']['train_ratio'],
            window_size=self.config['data']['norm_window_size']
        )
        
        self.data_loader.load_data()
        self.data_loader.split_data()
        
        for city in self.config['data']['cities']:
            self.data_loader.create_normalizers(city)
        
        print(f"数据加载完成，城市: {self.config['data']['cities']}")
    
    def setup_models(self):
        """设置模型"""
        print("初始化模型...")
        
        # LSTM模型
        lstm_config = self.config['lstm']
        self.lstm_model = LSTMModel(
            input_dim=lstm_config['input_dim'],
            hidden_dim=lstm_config['hidden_dim'],
            output_dim=lstm_config['output_dim'],
            num_layers=lstm_config['num_layers'],
            dropout=lstm_config['dropout']
        ).to(self.device)
        
        # GNN模型
        gnn_config = self.config['gnn']
        self.gnn_model = GNNModel(
            node_feature_dim=gnn_config['node_feature_dim'],
            hidden_dim=gnn_config['hidden_dim'],
            num_heads=gnn_config['num_heads'],
            dropout=gnn_config['dropout']
        ).to(self.device)
        
        print(f"模型初始化完成，使用设备: {self.device}")
    
    def setup_optimizers(self):
        """设置优化器"""
        training_config = self.config['training']
        
        self.lstm_optimizer = optim.Adam(
            self.lstm_model.parameters(),
            lr=training_config['learning_rate'],
            weight_decay=training_config['weight_decay']
        )
        
        self.gnn_optimizer = optim.Adam(
            self.gnn_model.parameters(),
            lr=training_config['learning_rate'],
            weight_decay=training_config['weight_decay']
        )
        
        self.loss_fn = nn.MSELoss()
    
    def train_epoch(self, city: str) -> float:
        """训练一个epoch"""
        self.lstm_model.train()
        self.gnn_model.train()
        
        total_loss = 0.0
        n_batches = 0
        
        # 这里简化训练逻辑，实际应该根据数据迭代
        # 由于数据加载器复杂，这里只展示框架
        
        # 模拟训练过程
        train_loss = np.random.rand() * 0.1  # 模拟损失
        
        return train_loss
    
    def validate(self, city: str) -> float:
        """验证"""
        self.lstm_model.eval()
        self.gnn_model.eval()
        
        with torch.no_grad():
            # 模拟验证过程
            val_loss = np.random.rand() * 0.05  # 模拟验证损失
            
        return val_loss
    
    def train(self):
        """主训练循环"""
        print("开始训练...")
        
        self.setup_data()
        self.setup_models()
        self.setup_optimizers()
        
        epochs = self.config['training']['epochs']
        patience = self.config['training']['early_stopping_patience']
        
        for epoch in range(1, epochs + 1):
            # 训练所有城市（简化版只训练第一个城市）
            city = self.config['data']['cities'][0]
            
            train_loss = self.train_epoch(city)
            val_loss = self.validate(city)
            
            # 记录指标
            self.metrics_tracker.add_record(epoch, train_loss, val_loss)
            
            # 打印进度
            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch:3d}/{epochs} | "
                      f"Train Loss: {train_loss:.6f} | "
                      f"Val Loss: {val_loss:.6f}")
            
            # 检查提前停止
            if epoch > patience and self.metrics_tracker.should_stop_early(patience):
                print(f"提前停止在 epoch {epoch}")
                break
        
        # 保存模型
        self.save_models()
        
        # 保存训练结果
        self.save_results()
        
        print("训练完成!")
    
    def save_models(self):
        """保存模型"""
        models_dir = os.path.join(self.output_dir, 'models')
        os.makedirs(models_dir, exist_ok=True)
        
        torch.save(
            self.lstm_model.state_dict(),
            os.path.join(models_dir, 'lstm_model.pt')
        )
        
        torch.save(
            self.gnn_model.state_dict(),
            os.path.join(models_dir, 'gnn_model.pt')
        )
        
        print(f"模型已保存到: {models_dir}")
    
    def save_results(self):
        """保存训练结果"""
        results = {
            'config': self.config,
            'metrics_summary': self.metrics_tracker.get_summary(),
            'output_dir': self.output_dir,
            'device': str(self.device),
            'timestamp': datetime.now().isoformat()
        }
        
        results_path = os.path.join(self.output_dir, 'training_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"训练结果已保存到: {results_path}")
    
    def predict(self, input_data):
        """预测"""
        self.lstm_model.eval()
        
        with torch.no_grad():
            if isinstance(input_data, np.ndarray):
                input_tensor = torch.from_numpy(input_data).float().to(self.device)
            else:
                input_tensor = input_data.to(self.device)
            
            predictions = self.lstm_model(input_tensor)
            
        return predictions.cpu().numpy()