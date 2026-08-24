import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import deque


class RollingNormalizer:
    def __init__(self, window_size: int = 24):
        self.window_size = window_size
        self.window = deque(maxlen=window_size)
        self.mean = 0.0
        self.std = 1.0
        
    def update(self, value: float):
        self.window.append(value)
        if len(self.window) >= 2:
            self.mean = np.mean(self.window)
            self.std = np.std(self.window) + 1e-8
        
    def normalize(self, value: float) -> float:
        return (value - self.mean) / self.std
    
    def denormalize(self, normalized_value: float) -> float:
        return normalized_value * self.std + self.mean
    
    def get_params(self) -> Tuple[float, float]:
        return self.mean, self.std
    
    def set_params(self, mean: float, std: float):
        self.mean = mean
        self.std = std


class DataLoader:
    def __init__(self, 
                 data_path: str,
                 cities: List[str] = None,
                 train_ratio: float = 0.7,
                 window_size: int = 24):
        self.data_path = data_path
        self.cities = cities or ['南京', '深圳', '乌鲁木齐', '西安']
        self.train_ratio = train_ratio
        self.window_size = window_size
        
        self.raw_data = {}
        self.train_data = {}
        self.test_data = {}
        self.normalizers = {}
        self.node_id_map = {}
        
    def load_data(self) -> Dict:
        with open(self.data_path, 'rb') as f:
            all_data = pickle.load(f)
        
        for city in self.cities:
            if city in all_data:
                self.raw_data[city] = all_data[city]
        
        return self.raw_data
    
    def split_data(self) -> Tuple[Dict, Dict]:
        for city, city_data in self.raw_data.items():
            train_data = {}
            test_data = {}
            node_id_map = {}
            
            coord_keys = list(city_data.keys())
            for i, coord_key in enumerate(coord_keys):
                node_id_map[i] = coord_key
            
            self.node_id_map[city] = node_id_map
            
            for i, coord_key in enumerate(coord_keys):
                df = city_data[coord_key]
                
                if isinstance(df, pd.DataFrame):
                    if 'ALLSKY_SFC_SW_DWN' in df.columns:
                        irradiance = df['ALLSKY_SFC_SW_DWN'].values
                    else:
                        irradiance = df.iloc[:, -1].values
                else:
                    irradiance = np.array(df)
                
                irradiance = np.where(irradiance < 0, 0, irradiance)
                
                coords = np.array(coord_key)
                
                total_hours = len(irradiance)
                split_point = int(total_hours * self.train_ratio)
                
                train_data[i] = {
                    'coords': coords,
                    'base_irradiance': irradiance[:split_point],
                    'total_hours': split_point
                }
                
                test_data[i] = {
                    'coords': coords,
                    'base_irradiance': irradiance[split_point:],
                    'total_hours': total_hours - split_point
                }
            
            self.train_data[city] = train_data
            self.test_data[city] = test_data
        
        return self.train_data, self.test_data
    
    def create_normalizers(self, city: str) -> Dict[int, RollingNormalizer]:
        normalizers = {}
        city_data = self.train_data.get(city, {})
        
        for node_id, node_data in city_data.items():
            normalizers[node_id] = RollingNormalizer(window_size=self.window_size)
            
            base_irradiance = node_data['base_irradiance']
            for val in base_irradiance[:self.window_size]:
                if val >= 0:
                    normalizers[node_id].update(val)
        
        self.normalizers[city] = normalizers
        return normalizers
    
    def get_node_coords(self, city: str) -> np.ndarray:
        city_data = self.train_data.get(city, {})
        coords = []
        node_ids = sorted(city_data.keys())
        
        for node_id in node_ids:
            coords.append(city_data[node_id]['coords'])
        
        return np.array(coords)
    
    def get_node_features(self, 
                         city: str,
                         hour: int,
                         predictions: np.ndarray,
                         errors: np.ndarray) -> np.ndarray:
        city_data = self.train_data.get(city, {})
        n_nodes = len(city_data)
        
        features = []
        node_ids = sorted(city_data.keys())
        
        for i, node_id in enumerate(node_ids):
            node_data = city_data[node_id]
            coords = node_data['coords']
            
            base_irradiance = node_data['base_irradiance']
            current_val = base_irradiance[hour] if hour < len(base_irradiance) else 0
            prev_val = base_irradiance[hour - 1] if hour > 0 else current_val
            
            feature = [
                coords[0] / 40.0,
                coords[1] / 120.0,
                current_val / 1000.0,
                prev_val / 1000.0,
                predictions[i] / 1000.0 if i < len(predictions) else 0,
                errors[i] / 100.0 if i < len(errors) else 0,
                np.mean(errors) / 100.0 if len(errors) > 0 else 0,
                np.std(errors) / 100.0 if len(errors) > 0 else 0
            ]
            features.append(feature)
        
        return np.array(features, dtype=np.float32)
    
    def get_training_window(self,
                           city: str,
                           node_id: int,
                           start_hour: int,
                           window_len: int) -> np.ndarray:
        city_data = self.train_data.get(city, {})
        if node_id not in city_data:
            return None
        
        base_irradiance = city_data[node_id]['base_irradiance']
        end_hour = min(start_hour + window_len, len(base_irradiance))
        
        return base_irradiance[start_hour:end_hour]
    
    def update_normalizers(self, city: str, node_id: int, value: float):
        if city in self.normalizers and node_id in self.normalizers[city]:
            self.normalizers[city][node_id].update(value)
    
    def normalize_value(self, city: str, node_id: int, value):
        if city in self.normalizers and node_id in self.normalizers[city]:
            if isinstance(value, (list, np.ndarray, tuple)):
                return np.array([self.normalizers[city][node_id].normalize(v) for v in value])
            return self.normalizers[city][node_id].normalize(value)
        return value
    
    def denormalize_value(self, city: str, node_id: int, normalized_value):
        if city in self.normalizers and node_id in self.normalizers[city]:
            if isinstance(normalized_value, (list, np.ndarray, tuple)):
                return np.array([self.normalizers[city][node_id].denormalize(v) for v in normalized_value])
            return self.normalizers[city][node_id].denormalize(normalized_value)
        return normalized_value
    
    def get_normalizer_change_rate(self, city: str) -> float:
        if city not in self.normalizers:
            return 0.0
        
        changes = []
        for normalizer in self.normalizers[city].values():
            if len(normalizer.window) > 1:
                recent_mean = np.mean(list(normalizer.window)[-12:])
                older_mean = np.mean(list(normalizer.window)[:12]) if len(normalizer.window) >= 24 else recent_mean
                if older_mean > 0:
                    changes.append(abs(recent_mean - older_mean) / older_mean)
        
        return np.mean(changes) if changes else 0.0
