"""
数据切分器
负责将时间序列数据切分为训练集和测试集，考虑云团事件
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta


class DataSplitter:
    """数据切分器"""
    
    def __init__(self, 
                 total_hours: int = 8784,  # 全年小时数
                 train_ratio: float = 0.7,
                 sequence_length: int = 24,
                 prediction_horizon: int = 6,
                 cloud_event_windows: Optional[List[Tuple[int, int]]] = None):
        """
        初始化数据切分器
        
        参数:
        - total_hours: 总小时数
        - train_ratio: 训练集比例
        - sequence_length: 输入序列长度
        - prediction_horizon: 预测时域
        - cloud_event_windows: 云团事件时间窗口列表
        """
        self.total_hours = total_hours
        self.train_ratio = train_ratio
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.cloud_event_windows = cloud_event_windows or []
        
        # 计算基础切分点
        self.base_split_point = int(total_hours * train_ratio)
        
        # 检测云团事件并调整切分点
        self.adjusted_split_point = self._adjust_split_for_cloud_events()
        
        print(f"数据切分初始化:")
        print(f"  总小时数: {total_hours}")
        print(f"  基础切分点: {self.base_split_point}")
        print(f"  调整后切分点: {self.adjusted_split_point}")
        print(f"  云团事件数量: {len(self.cloud_event_windows)}")
    
    def _adjust_split_for_cloud_events(self) -> int:
        """
        根据云团事件调整切分点
        
        返回:
        - 调整后的切分点
        """
        split_point = self.base_split_point
        
        # 检查切分点是否在云团事件窗口中
        for start_hour, end_hour in self.cloud_event_windows:
            if start_hour <= split_point <= end_hour:
                # 切分点在云团事件中，需要调整
                # 尝试向后调整到云团结束后
                adjusted_forward = end_hour + 1
                
                # 尝试向前调整到云团开始前
                adjusted_backward = start_hour - 1
                
                # 选择更接近原始比例的那个
                forward_diff = abs(adjusted_forward - self.base_split_point)
                backward_diff = abs(adjusted_backward - self.base_split_point)
                
                if forward_diff < backward_diff:
                    split_point = adjusted_forward
                else:
                    split_point = max(0, adjusted_backward)
                
                print(f"  切分点调整: {self.base_split_point} -> {split_point}")
                print(f"  云团事件: [{start_hour}, {end_hour}]")
                
                break
        
        # 确保切分点在合理范围内（68%-72%）
        min_split = int(self.total_hours * 0.68)
        max_split = int(self.total_hours * 0.72)
        
        split_point = max(min_split, min(max_split, split_point))
        
        # 计算实际比例
        actual_ratio = split_point / self.total_hours
        print(f"  实际训练比例: {actual_ratio:.3f} ({split_point}/{self.total_hours})")
        
        return split_point
    
    def get_split_points(self) -> Dict:
        """获取切分点信息"""
        return {
            'total_hours': self.total_hours,
            'train_hours': self.adjusted_split_point,
            'test_hours': self.total_hours - self.adjusted_split_point,
            'train_ratio': self.adjusted_split_point / self.total_hours,
            'test_ratio': (self.total_hours - self.adjusted_split_point) / self.total_hours,
            'base_split_point': self.base_split_point,
            'adjusted_split_point': self.adjusted_split_point,
            'cloud_event_count': len(self.cloud_event_windows)
        }
    
    def create_sliding_windows(self, 
                              data: np.ndarray,
                              split_type: str = 'train') -> Tuple[np.ndarray, np.ndarray]:
        """
        创建滑动窗口
        
        参数:
        - data: 原始数据
        - split_type: 'train' 或 'test'
        
        返回:
        - X: 输入序列
        - y: 目标序列
        """
        if split_type == 'train':
            data_subset = data[:self.adjusted_split_point]
        elif split_type == 'test':
            data_subset = data[self.adjusted_split_point:]
        else:
            raise ValueError("split_type 必须是 'train' 或 'test'")
        
        n_samples = len(data_subset) - self.sequence_length - self.prediction_horizon + 1
        
        if n_samples <= 0:
            return np.array([]), np.array([])
        
        X = np.zeros((n_samples, self.sequence_length, 1))
        y = np.zeros((n_samples, self.prediction_horizon))
        
        for i in range(n_samples):
            # 输入序列
            X[i, :, 0] = data_subset[i:i + self.sequence_length]
            
            # 目标序列（未来 prediction_horizon 小时）
            y[i, :] = data_subset[i + self.sequence_length:i + self.sequence_length + self.prediction_horizon]
        
        return X, y
    
    def create_daily_batches(self, 
                            data: np.ndarray,
                            split_type: str = 'train') -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        创建按天分组的批次
        
        参数:
        - data: 原始数据
        - split_type: 'train' 或 'test'
        
        返回:
        - 批次列表，每个批次是 (X_day, y_day)
        """
        if split_type == 'train':
            data_subset = data[:self.adjusted_split_point]
        elif split_type == 'test':
            data_subset = data[self.adjusted_split_point:]
        else:
            raise ValueError("split_type 必须是 'train' 或 'test'")
        
        # 计算总天数
        total_days = len(data_subset) // 24
        batches = []
        
        for day in range(total_days):
            start_idx = day * 24
            end_idx = (day + 1) * 24
            
            if end_idx + self.prediction_horizon > len(data_subset):
                continue
            
            # 创建按天的批次
            X_day = []
            y_day = []
            
            # 每个小时创建一个样本（24个样本/天）
            for hour in range(24):
                seq_start = start_idx + hour
                seq_end = seq_start + self.sequence_length
                pred_start = seq_end
                pred_end = pred_start + self.prediction_horizon
                
                if pred_end > len(data_subset):
                    break
                
                X_seq = data_subset[seq_start:seq_end]
                y_seq = data_subset[pred_start:pred_end]
                
                X_day.append(X_seq)
                y_day.append(y_seq)
            
            if X_day:
                X_day_array = np.array(X_day).reshape(-1, self.sequence_length, 1)
                y_day_array = np.array(y_day).reshape(-1, self.prediction_horizon)
                batches.append((X_day_array, y_day_array))
        
        return batches
    
    def add_cloud_event_window(self, start_hour: int, end_hour: int):
        """添加云团事件窗口"""
        self.cloud_event_windows.append((start_hour, end_hour))
        self.adjusted_split_point = self._adjust_split_for_cloud_events()
    
    def get_data_statistics(self, data: np.ndarray) -> Dict:
        """获取数据统计信息"""
        train_data = data[:self.adjusted_split_point]
        test_data = data[self.adjusted_split_point:]
        
        return {
            'train': {
                'n_samples': len(train_data),
                'mean': float(np.mean(train_data)),
                'std': float(np.std(train_data)),
                'min': float(np.min(train_data)),
                'max': float(np.max(train_data)),
                'median': float(np.median(train_data))
            },
            'test': {
                'n_samples': len(test_data),
                'mean': float(np.mean(test_data)),
                'std': float(np.std(test_data)),
                'min': float(np.min(test_data)),
                'max': float(np.max(test_data)),
                'median': float(np.median(test_data))
            },
            'overall': {
                'n_samples': len(data),
                'mean': float(np.mean(data)),
                'std': float(np.std(data)),
                'min': float(np.min(data)),
                'max': float(np.max(data)),
                'median': float(np.median(data))
            }
        }
    
    def validate_split(self) -> bool:
        """验证切分是否合理"""
        # 检查切分点是否在合理范围内
        min_allowed = int(self.total_hours * 0.68)
        max_allowed = int(self.total_hours * 0.72)
        
        is_valid = min_allowed <= self.adjusted_split_point <= max_allowed
        
        if not is_valid:
            print(f"警告: 切分点 {self.adjusted_split_point} 超出合理范围 [{min_allowed}, {max_allowed}]")
        
        # 检查是否有足够的训练和测试数据
        train_hours = self.adjusted_split_point
        test_hours = self.total_hours - self.adjusted_split_point
        
        has_enough_train = train_hours >= self.sequence_length + self.prediction_horizon
        has_enough_test = test_hours >= self.sequence_length + self.prediction_horizon
        
        if not has_enough_train:
            print(f"警告: 训练数据不足，需要至少 {self.sequence_length + self.prediction_horizon} 小时")
        
        if not has_enough_test:
            print(f"警告: 测试数据不足，需要至少 {self.sequence_length + self.prediction_horizon} 小时")
        
        return is_valid and has_enough_train and has_enough_test
    
    def create_time_indices(self, 
                           split_type: str = 'train') -> List[datetime]:
        """
        创建时间索引
        
        参数:
        - split_type: 'train' 或 'test'
        
        返回:
        - 时间索引列表
        """
        # 假设数据从2024-01-01 00:00开始
        start_date = datetime(2024, 1, 1, 0, 0, 0)
        
        if split_type == 'train':
            n_hours = self.adjusted_split_point
        elif split_type == 'test':
            n_hours = self.total_hours - self.adjusted_split_point
            start_date += timedelta(hours=self.adjusted_split_point)
        else:
            raise ValueError("split_type 必须是 'train' 或 'test'")
        
        time_indices = []
        for i in range(n_hours):
            time_indices.append(start_date + timedelta(hours=i))
        
        return time_indices


class MultiNodeDataSplitter:
    """多节点数据切分器"""
    
    def __init__(self, 
                 node_data: Dict[int, np.ndarray],
                 train_ratio: float = 0.7,
                 sequence_length: int = 24,
                 prediction_horizon: int = 6):
        """
        初始化多节点数据切分器
        
        参数:
        - node_data: 节点数据字典 {node_id: data_array}
        - train_ratio: 训练集比例
        - sequence_length: 输入序列长度
        - prediction_horizon: 预测时域
        """
        self.node_data = node_data
        self.n_nodes = len(node_data)
        self.train_ratio = train_ratio
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        
        # 创建每个节点的切分器
        self.splitters = {}
        for node_id, data in node_data.items():
            self.splitters[node_id] = DataSplitter(
                total_hours=len(data),
                train_ratio=train_ratio,
                sequence_length=sequence_length,
                prediction_horizon=prediction_horizon
            )
        
        print(f"多节点数据切分器初始化完成:")
        print(f"  节点数量: {self.n_nodes}")
        print(f"  序列长度: {sequence_length}")
        print(f"  预测时域: {prediction_horizon}")
    
    def get_all_split_points(self) -> Dict[int, Dict]:
        """获取所有节点的切分点"""
        split_points = {}
        for node_id, splitter in self.splitters.items():
            split_points[node_id] = splitter.get_split_points()
        return split_points
    
    def create_all_sliding_windows(self, 
                                  split_type: str = 'train') -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """
        为所有节点创建滑动窗口
        
        返回:
        - 字典 {node_id: (X, y)}
        """
        windows = {}
        for node_id, (data, splitter) in enumerate(zip(self.node_data.values(), self.splitters.values())):
            X, y = splitter.create_sliding_windows(data, split_type)
            windows[node_id] = (X, y)
        return windows
    
    def create_all_daily_batches(self, 
                                split_type: str = 'train') -> Dict[int, List[Tuple[np.ndarray, np.ndarray]]]:
        """
        为所有节点创建按天的批次
        
        返回:
        - 字典 {node_id: batches}
        """
        batches = {}
        for node_id, (data, splitter) in enumerate(zip(self.node_data.values(), self.splitters.values())):
            day_batches = splitter.create_daily_batches(data, split_type)
            batches[node_id] = day_batches
        return batches
    
    def get_all_data_statistics(self) -> Dict[int, Dict]:
        """获取所有节点的数据统计信息"""
        stats = {}
        for node_id, (data, splitter) in enumerate(zip(self.node_data.values(), self.splitters.values())):
            stats[node_id] = splitter.get_data_statistics(data)
        return stats
    
    def add_cloud_events_to_all_nodes(self, 
                                     cloud_events: Dict[int, List[Tuple[int, int]]]):
        """为所有节点添加云团事件"""
        for node_id, events in cloud_events.items():
            if node_id in self.splitters:
                for start_hour, end_hour in events:
                    self.splitters[node_id].add_cloud_event_window(start_hour, end_hour)
    
    def validate_all_splits(self) -> Dict[int, bool]:
        """验证所有节点的切分"""
        validations = {}
        for node_id, splitter in self.splitters.items():
            validations[node_id] = splitter.validate_split()
        return validations


if __name__ == "__main__":
    # 测试数据切分器
    print("测试数据切分器...")
    
    # 创建测试数据
    total_hours = 8784
    test_data = np.random.randn(total_hours) * 100 + 1000  # 模拟辐照度数据
    
    # 模拟云团事件
    cloud_events = [
        (6000, 6020),  # 云团事件1
        (6100, 6120),  # 云团事件2
    ]
    
    # 创建切分器
    splitter = DataSplitter(
        total_hours=total_hours,
        train_ratio=0.7,
        sequence_length=24,
        prediction_horizon=6,
        cloud_event_windows=cloud_events
    )
    
    # 获取切分点信息
    split_info = splitter.get_split_points()
    print(f"\n切分点信息:")
    for key, value in split_info.items():
        print(f"  {key}: {value}")
    
    # 创建滑动窗口
    X_train, y_train = splitter.create_sliding_windows(test_data, 'train')
    X_test, y_test = splitter.create_sliding_windows(test_data, 'test')
    
    print(f"\n训练数据: X.shape={X_train.shape}, y.shape={y_train.shape}")
    print(f"测试数据: X.shape={X_test.shape}, y.shape={y_test.shape}")
    
    # 创建按天批次
    train_batches = splitter.create_daily_batches(test_data, 'train')
    print(f"训练批次数量: {len(train_batches)}")
    if train_batches:
        print(f"第一个训练批次: X.shape={train_batches[0][0].shape}, y.shape={train_batches[0][1].shape}")
    
    # 获取数据统计
    stats = splitter.get_data_statistics(test_data)
    print(f"\n数据统计:")
    print(f"训练集均值: {stats['train']['mean']:.2f}")
    print(f"测试集均值: {stats['test']['mean']:.2f}")
    
    # 验证切分
    is_valid = splitter.validate_split()
    print(f"\n切分验证: {'通过' if is_valid else '失败'}")
    
    print("数据切分器测试完成!")