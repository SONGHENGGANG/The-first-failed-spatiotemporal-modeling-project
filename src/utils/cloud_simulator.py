import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json


@dataclass
class CloudEvent:
    start_hour: int
    duration: int
    center_x: float
    center_y: float
    radius: float
    intensity: float
    velocity_x: float
    velocity_y: float
    
    def to_dict(self) -> Dict:
        return {
            'start_hour': int(self.start_hour),
            'duration': int(self.duration),
            'center_x': float(self.center_x),
            'center_y': float(self.center_y),
            'radius': float(self.radius),
            'intensity': float(self.intensity),
            'velocity_x': float(self.velocity_x),
            'velocity_y': float(self.velocity_y)
        }


class CloudSimulator:
    def __init__(self, 
                 city_center: Tuple[float, float] = (0, 0),
                 city_radius: float = 200.0,
                 seed: Optional[int] = None):
        self.city_center = city_center
        self.city_radius = city_radius
        self.rng = np.random.RandomState(seed)
        self.cloud_events: List[CloudEvent] = []
        
    def generate_cloud_events(self,
                             total_hours: int,
                             cloud_prob: float = 0.3,
                             min_duration: int = 2,
                             max_duration: int = 6) -> List[CloudEvent]:
        self.cloud_events = []
        
        hour = 0
        while hour < total_hours:
            if self.rng.random() < cloud_prob:
                duration = self.rng.randint(min_duration, max_duration + 1)
                
                center_x = self.rng.uniform(-self.city_radius, self.city_radius)
                center_y = self.rng.uniform(-self.city_radius, self.city_radius)
                
                radius = self.rng.uniform(20, 80)
                
                intensity = self.rng.uniform(0.3, 0.9)
                
                velocity_x = self.rng.uniform(-30, 30)
                velocity_y = self.rng.uniform(-30, 30)
                
                event = CloudEvent(
                    start_hour=hour,
                    duration=duration,
                    center_x=center_x,
                    center_y=center_y,
                    radius=radius,
                    intensity=intensity,
                    velocity_x=velocity_x,
                    velocity_y=velocity_y
                )
                self.cloud_events.append(event)
                
                hour += duration + self.rng.randint(1, 5)
            else:
                hour += 1
        
        return self.cloud_events
    
    def compute_cloud_factor(self,
                            node_coords: np.ndarray,
                            hour: int) -> np.ndarray:
        n_nodes = len(node_coords)
        cloud_factors = np.ones(n_nodes)
        
        for event in self.cloud_events:
            if event.start_hour <= hour < event.start_hour + event.duration:
                elapsed = hour - event.start_hour
                
                current_center_x = event.center_x + event.velocity_x * elapsed
                current_center_y = event.center_y + event.velocity_y * elapsed
                
                for i, (nx, ny) in enumerate(node_coords):
                    dist = np.sqrt((nx - current_center_x)**2 + (ny - current_center_y)**2)
                    
                    if dist < event.radius:
                        factor = 1 - event.intensity * (1 - dist / event.radius)
                        cloud_factors[i] = min(cloud_factors[i], factor)
        
        return cloud_factors
    
    def apply_cloud_effects(self,
                           base_irradiance: np.ndarray,
                           node_coords: np.ndarray,
                           start_hour: int,
                           duration: int) -> np.ndarray:
        n_nodes = len(node_coords)
        actual_irradiance = base_irradiance.copy()
        
        for h in range(duration):
            hour = start_hour + h
            cloud_factors = self.compute_cloud_factor(node_coords, hour)
            
            for i in range(n_nodes):
                actual_irradiance[i, h] = base_irradiance[i, h] * cloud_factors[i]
        
        return actual_irradiance
    
    def get_cloud_intensity(self, hour: int) -> float:
        total_intensity = 0.0
        for event in self.cloud_events:
            if event.start_hour <= hour < event.start_hour + event.duration:
                total_intensity += event.intensity
        return min(total_intensity, 1.0)
    
    def save_events(self, filepath: str):
        events_data = [e.to_dict() for e in self.cloud_events]
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(events_data, f, indent=2, ensure_ascii=False)
    
    def load_events(self, filepath: str):
        with open(filepath, 'r', encoding='utf-8') as f:
            events_data = json.load(f)
        
        self.cloud_events = []
        for e in events_data:
            event = CloudEvent(
                start_hour=e['start_hour'],
                duration=e['duration'],
                center_x=e['center_x'],
                center_y=e['center_y'],
                radius=e['radius'],
                intensity=e['intensity'],
                velocity_x=e['velocity_x'],
                velocity_y=e['velocity_y']
            )
            self.cloud_events.append(event)
    
    def get_summary(self) -> Dict:
        if not self.cloud_events:
            return {
                'total_events': 0,
                'total_cloud_hours': 0,
                'avg_intensity': 0,
                'avg_duration': 0
            }
        
        return {
            'total_events': len(self.cloud_events),
            'total_cloud_hours': sum(e.duration for e in self.cloud_events),
            'avg_intensity': np.mean([e.intensity for e in self.cloud_events]),
            'avg_duration': np.mean([e.duration for e in self.cloud_events])
        }
