"""
评估指标模块
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
from datetime import datetime


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-8:
        return 0.0
    return 1 - (ss_res / ss_tot)


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean(np.abs(y_true - y_pred))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true > 1.0
    if mask.sum() == 0:
        return 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        'r2': compute_r2(y_true, y_pred),
        'mae': compute_mae(y_true, y_pred),
        'rmse': compute_rmse(y_true, y_pred),
        'mape': compute_mape(y_true, y_pred)
    }


def compute_stability_index(errors: List[float], window: int = 10) -> float:
    if len(errors) < window:
        return 0.0
    
    recent_errors = errors[-window:]
    mean_error = np.mean(recent_errors)
    std_error = np.std(recent_errors)
    
    if mean_error < 1e-8:
        return 1.0
    
    return 1.0 - min(std_error / mean_error, 1.0)


def compute_loss_trend(losses: List[float], window: int = 10) -> float:
    if len(losses) < window + 1:
        return 0.0
    
    recent_losses = losses[-window:]
    older_losses = losses[-(window*2):-window] if len(losses) >= window * 2 else losses[:-window]
    
    if len(older_losses) == 0:
        return 0.0
    
    recent_mean = np.mean(recent_losses)
    older_mean = np.mean(older_losses)
    
    if older_mean < 1e-8:
        return 0.0
    
    return (older_mean - recent_mean) / older_mean


def evaluate_by_period(y_true: np.ndarray, 
                       y_pred: np.ndarray,
                       cloud_factors: np.ndarray,
                       threshold: float = 0.8) -> Dict[str, Dict[str, float]]:
    sunny_mask = cloud_factors >= threshold
    cloudy_mask = cloud_factors < threshold
    
    results = {}
    
    if sunny_mask.sum() > 0:
        results['sunny'] = compute_all_metrics(y_true[sunny_mask], y_pred[sunny_mask])
    else:
        results['sunny'] = {'r2': 0, 'mae': 0, 'rmse': 0, 'mape': 0}
    
    if cloudy_mask.sum() > 0:
        results['cloudy'] = compute_all_metrics(y_true[cloudy_mask], y_pred[cloudy_mask])
    else:
        results['cloudy'] = {'r2': 0, 'mae': 0, 'rmse': 0, 'mape': 0}
    
    return results


@dataclass
class MetricRecord:
    epoch: int
    train_loss: float
    val_loss: float
    test_loss: float = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class MetricsTracker:
    def __init__(self, name: str = "default"):
        self.name = name
        self.records: List[MetricRecord] = []
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.train_losses = []
        self.rl_rewards = []
        self.rl_actions = []
        
    def add_record(self, epoch: int, train_loss: float, val_loss: float, test_loss: float = None):
        record = MetricRecord(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            test_loss=test_loss
        )
        self.records.append(record)
        
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
            
        return record
    
    def add_train_loss(self, loss: float):
        self.train_losses.append(loss)
    
    def add_rl_reward(self, reward: float):
        self.rl_rewards.append(reward)
    
    def add_rl_action(self, action: int):
        self.rl_actions.append(action)
    
    def get_summary(self) -> Dict:
        return {
            'train_loss': {
                'mean': np.mean(self.train_losses) if self.train_losses else 0,
                'std': np.std(self.train_losses) if self.train_losses else 0,
                'min': np.min(self.train_losses) if self.train_losses else 0,
                'max': np.max(self.train_losses) if self.train_losses else 0
            },
            'val_loss': {
                'mean': np.mean([r.val_loss for r in self.records]) if self.records else 0,
                'std': np.std([r.val_loss for r in self.records]) if self.records else 0,
                'min': np.min([r.val_loss for r in self.records]) if self.records else 0,
                'max': np.max([r.val_loss for r in self.records]) if self.records else 0
            },
            'r2': {
                'mean': 0,
                'std': 0,
                'min': 0,
                'max': 0
            },
            'mae': {
                'mean': 0,
                'std': 0,
                'min': 0,
                'max': 0
            },
            'rl_reward': {
                'mean': np.mean(self.rl_rewards) if self.rl_rewards else 0,
                'std': np.std(self.rl_rewards) if self.rl_rewards else 0
            },
            'rl_action_distribution': {
                str(i): self.rl_actions.count(i) for i in range(4)
            } if self.rl_actions else {}
        }
    
    def get_loss_history(self) -> Tuple[List[int], List[float], List[float]]:
        epochs = [r.epoch for r in self.records]
        train_losses = [float(r.train_loss) for r in self.records]
        val_losses = [float(r.val_loss) for r in self.records]
        return epochs, train_losses, val_losses
    
    def compute_convergence_rate(self, window: int = 10) -> float:
        if len(self.records) < window * 2:
            return 0.0
            
        recent_losses = [r.val_loss for r in self.records[-window:]]
        earlier_losses = [r.val_loss for r in self.records[-window*2:-window]]
        
        if not earlier_losses:
            return 0.0
            
        recent_avg = np.mean(recent_losses)
        earlier_avg = np.mean(earlier_losses)
        
        if earlier_avg == 0:
            return 0.0
            
        return (earlier_avg - recent_avg) / earlier_avg
    
    def should_stop_early(self, patience: int = 10) -> bool:
        if len(self.records) < patience + 1:
            return False
            
        recent_val_losses = [r.val_loss for r in self.records[-patience:]]
        best_in_recent = min(recent_val_losses)
        
        return best_in_recent >= self.best_val_loss
    
    def clear(self):
        self.records.clear()
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.train_losses.clear()
        self.rl_rewards.clear()
        self.rl_actions.clear()
