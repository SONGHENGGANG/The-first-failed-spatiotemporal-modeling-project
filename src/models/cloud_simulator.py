"""
云团入侵模拟器
用于模拟随机云团运动轨迹和对太阳辐照度的影响
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional
import torch


class Cloud:
    """单个云团类"""
    
    def __init__(self, 
                 center_lat: float,
                 center_lon: float,
                 radius_km: float,
                 speed_km_per_hour: float,
                 direction_degrees: float,
                 radiation_reduction: float,
                 start_time: int,
                 duration_hours: int):
        """
        初始化云团
        
        参数:
        - center_lat: 中心纬度
        - center_lon: 中心经度
        - radius_km: 半径（公里）
        - speed_km_per_hour: 移动速度（公里/小时）
        - direction_degrees: 移动方向（度，0-360，0表示正北）
        - radiation_reduction: 辐射衰减比例（0-1）
        - start_time: 开始时间（小时索引）
        - duration_hours: 持续时间（小时）
        """
        self.center_lat = center_lat
        self.center_lon = center_lon
        self.radius_km = radius_km
        self.speed_km_per_hour = speed_km_per_hour
        self.direction_degrees = direction_degrees
        self.radiation_reduction = radiation_reduction
        self.start_time = start_time
        self.duration_hours = duration_hours
        self.end_time = start_time + duration_hours
        
        # 计算移动速度分量
        self._calculate_velocity()
        
    def _calculate_velocity(self):
        """计算速度分量（公里/小时）"""
        # 将角度转换为弧度
        direction_rad = np.deg2rad(self.direction_degrees)
        
        # 假设地球是球体，计算纬度方向的速度分量
        # 纬度每度约111公里
        self.velocity_lat = self.speed_km_per_hour * np.cos(direction_rad) / 111.0
        self.velocity_lon = self.speed_km_per_hour * np.sin(direction_rad) / (111.0 * np.cos(np.deg2rad(self.center_lat)))
    
    def update_position(self, time_hour: int):
        """更新云团位置到指定时间"""
        if time_hour < self.start_time or time_hour > self.end_time:
            return
        
        # 计算从开始时间到当前时间的移动
        elapsed_hours = time_hour - self.start_time
        
        # 更新位置
        self.center_lat += self.velocity_lat * elapsed_hours
        self.center_lon += self.velocity_lon * elapsed_hours
    
    def get_affect_factor(self, node_lat: float, node_lon: float, time_hour: int) -> float:
        """
        获取对指定节点的影响因子
        
        返回:
        - 影响因子（0-1），0表示无影响，1表示完全影响
        """
        if time_hour < self.start_time or time_hour > self.end_time:
            return 0.0
        
        # 计算节点到云团中心的距离（公里）
        lat_diff = (node_lat - self.center_lat) * 111.0  # 纬度每度约111公里
        lon_diff = (node_lon - self.center_lon) * 111.0 * np.cos(np.deg2rad(node_lat))
        distance_km = np.sqrt(lat_diff**2 + lon_diff**2)
        
        if distance_km > self.radius_km:
            return 0.0
        
        # 计算影响因子（距离越近影响越大）
        affect_factor = 1.0 - (distance_km / self.radius_km)
        return affect_factor * self.radiation_reduction
    
    def is_active(self, time_hour: int) -> bool:
        """检查云团在指定时间是否活跃"""
        return self.start_time <= time_hour <= self.end_time


class CloudSimulator:
    """云团入侵模拟器"""
    
    def __init__(self, 
                 config: Dict,
                 node_coords: np.ndarray):
        """
        初始化云团模拟器
        
        参数:
        - config: 配置字典
        - node_coords: 节点坐标数组，形状为 (n_nodes, 2) [纬度, 经度]
        """
        self.config = config
        self.node_coords = node_coords
        self.n_nodes = len(node_coords)
        
        # 云团相关配置
        cloud_config = config.get('cloud_simulation', {})
        self.num_clouds_per_day = cloud_config.get('num_clouds_per_day', [0, 5])
        self.cloud_radius_km = cloud_config.get('cloud_radius_km', [10, 50])
        self.cloud_speed_km_per_hour = cloud_config.get('cloud_speed_km_per_hour', [5, 30])
        self.radiation_reduction = cloud_config.get('radiation_reduction', [0.3, 0.8])
        self.affect_radius_km = cloud_config.get('affect_radius_km', 60)
        self.enabled = cloud_config.get('enabled', True)
        self.apply_to_train_only = cloud_config.get('apply_to_train_only', True)
        
        # 存储生成的云团
        self.clouds: List[Cloud] = []
        self.cloud_events = []  # 云团事件记录
        
        # 计算边界
        self._calculate_bounds()
        
    def _calculate_bounds(self):
        """计算节点坐标的边界"""
        if len(self.node_coords) == 0:
            self.min_lat = 0.0
            self.max_lat = 0.0
            self.min_lon = 0.0
            self.max_lon = 0.0
            return
            
        self.min_lat = np.min(self.node_coords[:, 0])
        self.max_lat = np.max(self.node_coords[:, 0])
        self.min_lon = np.min(self.node_coords[:, 1])
        self.max_lon = np.max(self.node_coords[:, 1])
        
    def generate_clouds_for_day(self, day_index: int, total_days: int) -> List[Cloud]:
        """
        为指定天数生成云团
        
        参数:
        - day_index: 天数索引（0-based）
        - total_days: 总天数
        
        返回:
        - 生成的云团列表
        """
        if not self.enabled:
            return []
        
        # 随机确定当天云团数量
        min_clouds, max_clouds = self.num_clouds_per_day
        num_clouds = random.randint(min_clouds, max_clouds)
        
        day_clouds = []
        
        for _ in range(num_clouds):
            # 随机选择云团参数
            radius = random.uniform(*self.cloud_radius_km)
            speed = random.uniform(*self.cloud_speed_km_per_hour)
            direction = random.uniform(0, 360)
            reduction = random.uniform(*self.radiation_reduction)
            
            # 随机选择云团出现时间（在当天24小时内）
            start_hour = day_index * 24 + random.randint(0, 23)
            duration = random.randint(1, 6)  # 持续时间1-6小时
            
            # 随机选择云团初始位置（在节点边界内）
            center_lat = random.uniform(self.min_lat, self.max_lat)
            center_lon = random.uniform(self.min_lon, self.max_lon)
            
            # 创建云团
            cloud = Cloud(
                center_lat=center_lat,
                center_lon=center_lon,
                radius_km=radius,
                speed_km_per_hour=speed,
                direction_degrees=direction,
                radiation_reduction=reduction,
                start_time=start_hour,
                duration_hours=duration
            )
            
            day_clouds.append(cloud)
            
            # 记录云团事件
            self.cloud_events.append({
                'day': day_index,
                'start_hour': start_hour,
                'end_hour': start_hour + duration,
                'center_lat': center_lat,
                'center_lon': center_lon,
                'radius_km': radius,
                'reduction': reduction
            })
        
        self.clouds.extend(day_clouds)
        return day_clouds
    
    def apply_cloud_effects(self, 
                           irradiance_data: np.ndarray,
                           time_hour: int,
                           is_training: bool = True) -> np.ndarray:
        """
        应用云团影响
        
        参数:
        - irradiance_data: 原始辐照度数据，形状为 (n_nodes,)
        - time_hour: 当前时间（小时索引）
        - is_training: 是否为训练数据
        
        返回:
        - 受影响后的辐照度数据
        """
        if not self.enabled:
            return irradiance_data.copy()
        
        # 如果只对训练数据应用云团影响
        if self.apply_to_train_only and not is_training:
            return irradiance_data.copy()
        
        # 复制原始数据
        affected_data = irradiance_data.copy()
        
        # 获取所有活跃云团对每个节点的影响
        for node_idx in range(self.n_nodes):
            node_lat, node_lon = self.node_coords[node_idx]
            total_reduction = 0.0
            
            for cloud in self.clouds:
                if cloud.is_active(time_hour):
                    affect_factor = cloud.get_affect_factor(node_lat, node_lon, time_hour)
                    total_reduction = max(total_reduction, affect_factor)
            
            # 应用衰减
            if total_reduction > 0:
                affected_data[node_idx] *= (1.0 - total_reduction)
        
        return affected_data
    
    def get_cloud_event_windows(self) -> List[Tuple[int, int]]:
        """
        获取云团事件时间窗口
        
        返回:
        - 云团事件时间窗口列表 [(start_hour, end_hour), ...]
        """
        windows = []
        for cloud in self.clouds:
            windows.append((cloud.start_time, cloud.end_time))
        return windows
    
    def get_active_clouds_at_time(self, time_hour: int) -> List[Cloud]:
        """获取指定时间活跃的云团"""
        return [cloud for cloud in self.clouds if cloud.is_active(time_hour)]
    
    def reset(self):
        """重置模拟器"""
        self.clouds = []
        self.cloud_events = []
    
    def get_simulation_summary(self) -> Dict:
        """获取模拟摘要"""
        return {
            'total_clouds': len(self.clouds),
            'cloud_events': self.cloud_events,
            'affected_nodes_per_cloud': self._calculate_affected_nodes(),
            'average_reduction': self._calculate_average_reduction()
        }
    
    def _calculate_affected_nodes(self) -> List[int]:
        """计算每个云团影响的节点数量"""
        affected_counts = []
        for cloud in self.clouds:
            count = 0
            for node_idx in range(self.n_nodes):
                node_lat, node_lon = self.node_coords[node_idx]
                if cloud.get_affect_factor(node_lat, node_lon, cloud.start_time) > 0:
                    count += 1
            affected_counts.append(count)
        return affected_counts
    
    def _calculate_average_reduction(self) -> float:
        """计算平均辐射衰减"""
        if not self.clouds:
            return 0.0
        
        total_reduction = sum(cloud.radiation_reduction for cloud in self.clouds)
        return total_reduction / len(self.clouds)


class AdvancedCloudSimulator(CloudSimulator):
    """高级云团模拟器，支持更多功能"""
    
    def __init__(self, config: Dict, node_coords: np.ndarray):
        super().__init__(config, node_coords)
        
        # 高级配置
        self.seasonal_pattern = config.get('seasonal_pattern', True)
        self.diurnal_pattern = config.get('diurnal_pattern', True)
        
    def generate_clouds_for_day(self, day_index: int, total_days: int) -> List[Cloud]:
        """
        高级云团生成，考虑季节和昼夜模式
        """
        if not self.enabled:
            return []
        
        # 基础云团生成
        day_clouds = super().generate_clouds_for_day(day_index, total_days)
        
        # 应用季节性模式（夏季更多云团）
        if self.seasonal_pattern:
            self._apply_seasonal_pattern(day_index, total_days, day_clouds)
        
        # 应用昼夜模式（下午更多云团）
        if self.diurnal_pattern:
            self._apply_diurnal_pattern(day_clouds)
        
        return day_clouds
    
    def _apply_seasonal_pattern(self, day_index: int, total_days: int, day_clouds: List[Cloud]):
        """应用季节性模式"""
        # 夏季（6-8月）增加云团
        season_factor = 1.0
        month = (day_index // 30) % 12 + 1  # 近似月份
        
        if 6 <= month <= 8:  # 夏季
            season_factor = 1.5
        elif 12 <= month or month <= 2:  # 冬季
            season_factor = 0.7
        
        # 调整云团参数
        for cloud in day_clouds:
            cloud.radiation_reduction *= season_factor
    
    def _apply_diurnal_pattern(self, day_clouds: List[Cloud]):
        """应用昼夜模式"""
        for cloud in day_clouds:
            # 下午（12-18点）云团更强
            hour_of_day = cloud.start_time % 24
            
            if 12 <= hour_of_day <= 18:
                cloud.radiation_reduction *= 1.2
            elif 0 <= hour_of_day <= 6:  # 凌晨较弱
                cloud.radiation_reduction *= 0.8


if __name__ == "__main__":
    # 测试云团模拟器
    print("测试云团模拟器...")
    
    # 创建测试配置
    config = {
        'cloud_simulation': {
            'enabled': True,
            'num_clouds_per_day': [1, 3],
            'cloud_radius_km': [20, 40],
            'cloud_speed_km_per_hour': [10, 20],
            'radiation_reduction': [0.3, 0.6],
            'affect_radius_km': 50
        }
    }
    
    # 创建测试节点（5个节点）
    test_coords = np.array([
        [31.0, 118.0],  # 南京中心
        [31.5, 118.5],
        [31.0, 118.5],
        [31.5, 118.0],
        [31.25, 118.25]
    ])
    
    # 创建模拟器
    simulator = CloudSimulator(config, test_coords)
    
    # 生成第一天的云团
    day_clouds = simulator.generate_clouds_for_day(0, 365)
    print(f"第1天生成 {len(day_clouds)} 个云团")
    
    # 测试云团影响
    test_irradiance = np.ones(5) * 1000.0  # 1000 W/m²
    time_hour = 12  # 中午12点
    
    affected_irradiance = simulator.apply_cloud_effects(test_irradiance, time_hour)
    print(f"原始辐照度: {test_irradiance}")
    print(f"受影响后辐照度: {affected_irradiance}")
    
    # 获取活跃云团
    active_clouds = simulator.get_active_clouds_at_time(time_hour)
    print(f"时间 {time_hour} 活跃云团: {len(active_clouds)}")
    
    # 获取摘要
    summary = simulator.get_simulation_summary()
    print(f"模拟摘要:")
    print(f"  总云团数: {summary['total_clouds']}")
    print(f"  平均衰减: {summary['average_reduction']:.2%}")
    
    print("云团模拟器测试完成!")