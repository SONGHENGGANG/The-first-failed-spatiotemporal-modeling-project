"""
完整的训练流水线
整合所有组件，实现方案一的完整训练流程
"""

import torch
import torch.nn as nn
import numpy as np
import json
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pickle

from ..utils.progress_bar import ProgressBar, create_progress_bar

from .node_trainer import NodeTrainerManager
from .gnn_coordinator import GNNCoordinator
from ..models.cloud_simulator import CloudSimulator
from ..data.graph_builder import GraphBuilder
from ..data.splitter import MultiNodeDataSplitter
from ..utils.data_loader import DataLoader
from ..utils.data_exporter import TrainingDataExporter


class SolarTrainingPipeline:
    """太阳能训练流水线"""
    
    def __init__(self, config_path: str = "config/model_config_nanjing.json"):
        """
        初始化训练流水线
        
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
        
        # 数据导出器
        self.data_exporter = TrainingDataExporter(
            os.path.join(self.output_dir, 'exports')
        )
        
        # 组件
        self.data_loader = None
        self.graph_builder = None
        self.cloud_simulator = None
        self.node_data_splitter = None
        self.node_trainer_manager = None
        self.gnn_coordinator = None
        
        # 训练状态
        self.current_epoch = 0
        self.training_history = []
        self.validation_history = []
        
        # 云团数据记录
        self.original_irradiance_data = {}
        self.affected_irradiance_data = {}
        
        print("="*60)
        print("太阳能训练流水线初始化")
        print("="*60)
        print(f"配置文件: {config_path}")
        print(f"使用设备: {self.device}")
        print(f"输出目录: {self.output_dir}")
    
    def _create_output_dir(self) -> str:
        """创建输出目录"""
        base_dir = self.config['core'].get('output_dir', 'outputs_nanjing')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = os.path.join(base_dir, f'train_{timestamp}')
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存配置
        config_path = os.path.join(output_dir, 'config.json')
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
        
        return output_dir
    
    def setup_data(self):
        """设置数据"""
        print("\n1. 设置数据...")
        
        # 加载原始数据
        data_path = self.config['data']['data_path']
        print(f"  加载数据: {data_path}")
        
        with open(data_path, 'rb') as f:
            all_data = pickle.load(f)
        
        # 获取南京数据（使用第一个城市）
        city_key = 0  # 根据检查，数据使用数字索引
        if city_key in all_data:
            city_data = all_data[city_key]
            print(f"  找到城市数据，站点数量: {len(city_data)}")
        else:
            raise ValueError(f"城市 {city_key} 不在数据中")
        
        # 提取节点坐标和辐照度数据
        node_coords = []
        node_irradiance = []
        
        # city_data的键是 'times', 'base_irradiance', 'actual_irradiance'
        # 我们需要的是base_irradiance
        if 'base_irradiance' in city_data:
            # 对于单个节点，我们需要创建多个节点数据
            # 这里简化处理：假设每个站点数据是独立的
            base_irradiance = city_data['base_irradiance']
            # 创建100个节点的数据（实际可能需要根据数据结构调整）
            for i in range(self.config['data'].get('num_nodes', 100)):
                # 为每个节点创建稍微不同的数据（实际应用中应该从文件中加载真正的100个站点数据）
                noise = np.random.randn(len(base_irradiance)) * 0.1 * base_irradiance
                node_irradiance.append(base_irradiance + noise)
                
                # 创建随机坐标（南京附近）
                lat = 31.0 + np.random.randn() * 0.5
                lon = 118.0 + np.random.randn() * 0.5
                node_coords.append([lat, lon])
        
        # 转换为numpy数组
        self.node_coords = np.array(node_coords)
        self.node_irradiance = node_irradiance
        
        print(f"  节点坐标形状: {self.node_coords.shape}")
        print(f"  辐照度数据: {len(self.node_irradiance)} 个节点，每个节点 {len(self.node_irradiance[0])} 小时")
    
    def setup_components(self):
        """设置各个组件"""
        print("\n2. 设置组件...")
        
        # 图构建器
        print("  初始化图构建器...")
        self.graph_builder = GraphBuilder(
            node_coords=self.node_coords,
            neighbor_k=self.config['gnn_coordinator'].get('neighbor_k', 5),
            distance_threshold_km=self.config['gnn_coordinator'].get('distance_threshold_km', 500)
        )
        
        # 云团模拟器
        print("  初始化云团模拟器...")
        self.cloud_simulator = CloudSimulator(
            config=self.config,
            node_coords=self.node_coords
        )
        
        # 数据切分器
        print("  初始化数据切分器...")
        node_data_dict = {i: data for i, data in enumerate(self.node_irradiance)}
        self.node_data_splitter = MultiNodeDataSplitter(
            node_data=node_data_dict,
            train_ratio=self.config['data']['train_ratio'],
            sequence_length=self.config['data']['sequence_length'],
            prediction_horizon=self.config['data']['prediction_horizon']
        )
        
        # 节点训练器管理器
        print("  初始化节点训练器管理器...")
        self.node_trainer_manager = NodeTrainerManager(
            config=self.config,
            node_coords=self.node_coords,
            device=self.device
        )
        
        # 设置邻居图
        neighbor_graph = {}
        for node_id in range(len(self.node_coords)):
            neighbors = self.graph_builder.get_neighbors(node_id)
            neighbor_graph[node_id] = neighbors
        
        self.node_trainer_manager.set_neighbor_graph(neighbor_graph)
        
        # GNN协调器
        print("  初始化GNN协调器...")
        self.gnn_coordinator = GNNCoordinator(
            config=self.config,
            node_coords=self.node_coords,
            device=self.device
        )
        
        print("  所有组件初始化完成!")
    
    def train_epoch(self, epoch: int) -> Dict:
        """
        训练一个epoch
        
        返回:
        - 训练统计信息
        """
        epoch_stats = {
            'train_losses': [],
            'val_losses': [],
            'anomalies': [],
            'coordination_results': []
        }
        
        # 获取训练数据批次（按天）
        train_batches = self.node_data_splitter.create_all_daily_batches('train')
        
        # 计算总批次数用于进度条
        total_batches = 0
        for _, node_batches in train_batches.items():
            total_batches += len(node_batches)
        total_batches = min(total_batches, 10 * 5)  # 限制：10天×5小时
        
        # 创建epoch级别进度条
        if TQDM_AVAILABLE:
            batch_iterator = tqdm(
                total=total_batches,
                desc=f"Epoch {epoch+1}",
                unit="batch",
                leave=False
            )
            current_batch = 0
        
        # 每天的批次训练
        for day_idx, (node_id, day_batches) in enumerate(train_batches.items()):
            if day_idx >= 10:  # 为了测试，只训练前10天
                break
            
            if not day_batches:
                continue
            
            # 为当天生成云团
            self.cloud_simulator.generate_clouds_for_day(day_idx, total_days=365)
            
            # 训练当天的每个小时批次
            for hour_idx, (X_batch, y_batch) in enumerate(day_batches):
                if hour_idx >= 5:  # 为了测试，只训练前5个小时
                    break
                
                # 转换为PyTorch张量
                X_tensor = torch.FloatTensor(X_batch)
                y_tensor = torch.FloatTensor(y_batch)
                
                # 应用云团影响（仅对训练数据）
                current_hour = day_idx * 24 + hour_idx
                
                # 获取原始和受影响后的数据（用于导出）
                if hour_idx == 0 and node_id not in self.original_irradiance_data:
                    # 这里简化处理：实际应该保存完整的时间序列
                    if node_id < len(self.node_irradiance):
                        self.original_irradiance_data[node_id] = self.node_irradiance[node_id]
                        # 应用云团影响
                        affected_data = self.cloud_simulator.apply_cloud_effects(
                            self.node_irradiance[node_id], 
                            current_hour,
                            is_training=True
                        )
                        self.affected_irradiance_data[node_id] = affected_data
                
                # 节点训练
                losses = self.node_trainer_manager.train_batch(
                    node_inputs=[X_tensor],  # 简化：所有节点使用相同输入
                    node_targets=[y_tensor],  # 简化：所有节点使用相同目标
                    update_neighbors=True
                )
                
                # 导出每个batch的训练损失
                for node_idx, loss in enumerate(losses):
                    self.data_exporter.export_batch_loss(
                        epoch=epoch,
                        batch_idx=hour_idx,
                        node_id=node_idx,
                        loss=loss,
                        additional_info={
                            'day': day_idx,
                            'hour': hour_idx
                        }
                    )
                
                # 获取节点状态
                node_states = self.node_trainer_manager.get_all_node_states()
                
                # GNN协调（每天协调一次）
                if hour_idx == 0:  # 每天第一次训练后进行协调
                    coordination_result = self.gnn_coordinator.coordinate_training(
                        node_states=node_states,
                        node_trainer_manager=self.node_trainer_manager
                    )
                    
                    epoch_stats['coordination_results'].append(coordination_result)
                    epoch_stats['anomalies'].extend(coordination_result['anomalies'])
                
                # 记录损失
                epoch_stats['train_losses'].extend(losses)
                
                # 更新进度条
                if TQDM_AVAILABLE:
                    current_batch += 1
                    avg_loss = np.mean(losses) if losses else 0.0
                    batch_iterator.set_postfix({
                        '天': day_idx + 1,
                        '小时': hour_idx + 1,
                        '损失': f"{avg_loss:.6f}"
                    }, refresh=False)
                    batch_iterator.update(1)
        
        # 关闭epoch进度条
        if TQDM_AVAILABLE:
            batch_iterator.close()
        
        # 验证
        val_stats = self.validate()
        epoch_stats['val_losses'].extend(val_stats['val_losses'])
        
        # 计算统计信息
        avg_train_loss = np.mean(epoch_stats['train_losses']) if epoch_stats['train_losses'] else 0.0
        avg_val_loss = np.mean(epoch_stats['val_losses']) if epoch_stats['val_losses'] else 0.0
        
        if not TQDM_AVAILABLE:
            print(f"  Epoch {epoch+1} - 训练损失: {avg_train_loss:.6f}, 验证损失: {avg_val_loss:.6f}")
            print(f"  异常节点: {len(set(epoch_stats['anomalies']))}")
        
        # 导出epoch总结、节点特征、边权重
        node_states = self.node_trainer_manager.get_all_node_states()
        
        # 从GNN协调器获取边权重
        edge_weights = {}
        if self.gnn_coordinator and hasattr(self.gnn_coordinator, 'graph_builder'):
            for i in range(self.gnn_coordinator.edge_index.shape[1]):
                src = self.gnn_coordinator.edge_index[0, i].item()
                dst = self.gnn_coordinator.edge_index[1, i].item()
                weight = self.gnn_coordinator.edge_weights[i].item()
                edge_weights[(src, dst)] = weight
        
        # 获取协调结果（如果有的话）
        coordination_result = None
        if epoch_stats['coordination_results']:
            coordination_result = epoch_stats['coordination_results'][0]
        
        self.data_exporter.export_epoch_summary(
            epoch=epoch,
            train_loss=avg_train_loss,
            val_loss=avg_val_loss,
            node_states=node_states,
            edge_weights=edge_weights,
            coordination_result=coordination_result
        )
        
        # 导出模型
        for i, trainer in enumerate(self.node_trainer_manager.trainers):
            self.data_exporter.export_model(
                model=trainer.model,
                model_name=f'node_{i}',
                epoch=epoch,
                additional_info={
                    'node_id': i,
                    'loss': trainer.model.current_loss if hasattr(trainer.model, 'current_loss') else 0.0
                }
            )
        
        return {
            'epoch': epoch,
            'avg_train_loss': avg_train_loss,
            'avg_val_loss': avg_val_loss,
            'anomaly_count': len(set(epoch_stats['anomalies'])),
            'coordination_steps': len(epoch_stats['coordination_results'])
        }
    
    def validate(self) -> Dict:
        """验证"""
        val_stats = {
            'val_losses': [],
            'predictions': [],
            'targets': []
        }
        
        all_predictions = []
        all_targets = []
        
        # 获取验证数据（简化验证）
        # 实际应该使用单独的验证集
        test_batches = self.node_data_splitter.create_all_daily_batches('test')
        
        for node_id, day_batches in test_batches.items():
            if not day_batches:
                continue
            
            # 使用第一个批次进行验证
            X_batch, y_batch = day_batches[0]
            
            # 转换为PyTorch张量
            X_tensor = torch.FloatTensor(X_batch)
            y_tensor = torch.FloatTensor(y_batch)
            
            # 预测
            predictions = []
            for i in range(len(self.node_coords)):
                if i < len(self.node_trainer_manager.trainers):
                    pred = self.node_trainer_manager.trainers[i].predict(X_tensor[0])
                    predictions.append(pred.item())
            
            # 计算损失
            if predictions:
                pred_tensor = torch.FloatTensor(predictions)
                loss = torch.nn.functional.mse_loss(pred_tensor, y_tensor[0, :len(predictions)])
                val_stats['val_losses'].append(loss.item())
                
                # 收集预测和真实值用于导出
                all_predictions.extend(predictions)
                all_targets.extend(y_tensor[0, :len(predictions)].cpu().numpy().tolist())
        
        # 导出测试结果
        if all_predictions and all_targets:
            predictions_array = np.array(all_predictions).reshape(-1, 1)
            targets_array = np.array(all_targets).reshape(-1, 1)
            
            avg_test_loss = np.mean(val_stats['val_losses']) if val_stats['val_losses'] else 0.0
            
            self.data_exporter.export_test_results(
                test_loss=avg_test_loss,
                predictions=predictions_array,
                true_values=targets_array,
                node_ids=list(range(len(self.node_coords))),
                timestamps=None
            )
        
        return val_stats
    
    def train(self):
        """主训练循环"""
        print("\n" + "="*60)
        print("开始训练")
        print("="*60)
        
        # 设置数据
        self.setup_data()
        
        # 保存原始辐射数据
        for node_id in range(len(self.node_irradiance)):
            self.original_irradiance_data[node_id] = self.node_irradiance[node_id]
        
        # 设置组件
        self.setup_components()
        
        # 训练参数
        epochs = self.config['training']['epochs']
        patience = self.config['training'].get('early_stopping_patience', 10)
        save_frequency = self.config['training'].get('save_frequency', 10)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        # 创建总体进度条
        if TQDM_AVAILABLE:
            epoch_iterator = tqdm(range(epochs), desc="总体训练进度", unit="epoch")
        else:
            epoch_iterator = range(epochs)
            print(f"\n开始训练，共 {epochs} 个epoch")
        
        for epoch in epoch_iterator:
            # 训练一个epoch
            epoch_stats = self.train_epoch(epoch)
            
            # 记录历史
            self.training_history.append(epoch_stats)
            
            # 检查提前停止
            current_val_loss = epoch_stats['avg_val_loss']
            if current_val_loss < best_val_loss:
                best_val_loss = current_val_loss
                patience_counter = 0
                
                # 保存最佳模型
                self.save_models('best')
                if TQDM_AVAILABLE:
                    epoch_iterator.set_postfix({
                        '最佳验证损失': f"{best_val_loss:.6f}",
                        '当前训练损失': f"{epoch_stats['avg_train_loss']:.6f}"
                    }, refresh=True)
                else:
                    print(f"  [Epoch {epoch+1}] 最佳模型已保存 (验证损失: {best_val_loss:.6f})")
            else:
                patience_counter += 1
                if TQDM_AVAILABLE:
                    epoch_iterator.set_postfix({
                        '当前验证损失': f"{current_val_loss:.6f}",
                        '当前训练损失': f"{epoch_stats['avg_train_loss']:.6f}",
                        '耐心计数': patience_counter
                    }, refresh=True)
            
            # 定期保存
            if (epoch + 1) % save_frequency == 0:
                self.save_models(f'epoch_{epoch+1}')
                if not TQDM_AVAILABLE:
                    print(f"  [Epoch {epoch+1}] 周期保存完成")
            
            # 打印进度（非tqdm模式）
            if not TQDM_AVAILABLE and (epoch + 1) % self.config['training'].get('log_interval', 10) == 0:
                print(f"\n[Epoch {epoch+1}] 总结:")
                print(f"  训练损失: {epoch_stats['avg_train_loss']:.6f}")
                print(f"  验证损失: {epoch_stats['avg_val_loss']:.6f}")
                print(f"  异常节点: {epoch_stats['anomaly_count']}")
                print(f"  协调步骤: {epoch_stats['coordination_steps']}")
            
            # 检查提前停止
            if patience_counter >= patience:
                if TQDM_AVAILABLE:
                    epoch_iterator.close()
                print(f"\n提前停止在 epoch {epoch+1}")
                break
        
        # 训练完成
        print("\n" + "="*60)
        print("训练完成")
        print("="*60)
        
        # 导出云团影响后的数据
        print("\n导出云团影响后的数据...")
        for node_id in range(len(self.node_coords)):
            if node_id in self.original_irradiance_data:
                original_data = self.original_irradiance_data[node_id]
                affected_data = self.affected_irradiance_data.get(node_id, original_data)
                
                # 从云团模拟器获取云团事件
                cloud_events = []
                if self.cloud_simulator:
                    cloud_events = self.cloud_simulator.cloud_events
                
                self.data_exporter.export_cloud_affected_data(
                    node_id=node_id,
                    original_data=original_data,
                    affected_data=affected_data,
                    cloud_events=cloud_events,
                    timestamps=None
                )
                print(f"  节点 {node_id} 数据已导出")
        
        # 保存最终模型
        self.save_models('final')
        
        # 保存训练结果
        self.save_training_results()
        
        # 完成数据导出
        print("\n完成数据导出...")
        self.data_exporter.finalize()
        
        # 打印总结
        self.print_training_summary()
    
    def save_models(self, suffix: str):
        """保存模型"""
        save_dir = os.path.join(self.output_dir, 'models', suffix)
        
        # 保存节点训练器模型
        self.node_trainer_manager.save_models(os.path.join(save_dir, 'node_trainers'))
        
        # 保存GNN协调器状态
        self.gnn_coordinator.save_state(os.path.join(save_dir, 'gnn_coordinator'))
        
        print(f"  模型已保存到: {save_dir}")
    
    def save_training_results(self):
        """保存训练结果"""
        results = {
            'config': self.config,
            'training_history': self.training_history,
            'node_coords': self.node_coords.tolist(),
            'device': str(self.device),
            'output_dir': self.output_dir,
            'timestamp': datetime.now().isoformat(),
            'graph_info': {
                'n_nodes': len(self.node_coords),
                'n_edges': self.graph_builder.graph.number_of_edges() if self.graph_builder.graph else 0
            }
        }
        
        results_path = os.path.join(self.output_dir, 'training_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"训练结果已保存到: {results_path}")
    
    def print_training_summary(self):
        """打印训练总结"""
        if not self.training_history:
            print("没有训练历史")
            return
        
        print("\n训练总结:")
        print("-"*40)
        
        # 计算统计信息
        train_losses = [epoch['avg_train_loss'] for epoch in self.training_history]
        val_losses = [epoch['avg_val_loss'] for epoch in self.training_history]
        anomaly_counts = [epoch['anomaly_count'] for epoch in self.training_history]
        
        print(f"总训练轮数: {len(self.training_history)}")
        print(f"最终训练损失: {train_losses[-1]:.6f}")
        print(f"最终验证损失: {val_losses[-1]:.6f}")
        print(f"最佳验证损失: {min(val_losses):.6f}")
        print(f"平均异常节点数: {np.mean(anomaly_counts):.1f}")
        
        # GNN协调摘要
        coordination_summary = self.gnn_coordinator.get_coordination_summary()
        if coordination_summary:
            print(f"\nGNN协调摘要:")
            print(f"  总协调步骤: {coordination_summary['total_coordination_steps']}")
            print(f"  总异常数: {coordination_summary['total_anomalies']}")
            print(f"  平均边权重: {coordination_summary['average_edge_weight']:.4f}")
            print(f"  图密度: {coordination_summary['graph_density']:.4f}")
        
        # 节点训练摘要
        node_summaries = self.node_trainer_manager.get_training_summaries()
        if node_summaries:
            avg_steps = np.mean([s.get('total_steps', 0) for s in node_summaries])
            avg_loss = np.mean([s.get('avg_loss_recent', 0) for s in node_summaries])
            
            print(f"\n节点训练摘要:")
            print(f"  平均训练步数: {avg_steps:.0f}")
            print(f"  平均最近损失: {avg_loss:.6f}")
            print(f"  平均邻居数: {np.mean([s.get('neighbor_count', 0) for s in node_summaries]):.1f}")
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        预测
        
        参数:
        - input_data: 输入数据，形状为 (n_nodes, sequence_length, 1)
        
        返回:
        - 预测结果，形状为 (n_nodes, prediction_horizon)
        """
        predictions = []
        
        for node_id in range(len(self.node_coords)):
            if node_id < len(self.node_trainer_manager.trainers):
                # 转换为张量
                input_tensor = torch.FloatTensor(input_data[node_id]).unsqueeze(0)  # (1, seq_len, 1)
                
                # 预测
                pred = self.node_trainer_manager.trainers[node_id].predict(input_tensor.squeeze(0))
                predictions.append(pred.cpu().numpy())
            else:
                predictions.append(np.zeros(self.config['data']['prediction_horizon']))
        
        return np.array(predictions)


if __name__ == "__main__":
    # 测试训练流水线
    print("测试训练流水线...")
    
    # 创建训练流水线
    pipeline = SolarTrainingPipeline("config/model_config_nanjing.json")
    
    # 运行训练（为了测试，只运行少量epoch）
    try:
        # 为了快速测试，我们只运行设置和简化的训练
        pipeline.setup_data()
        pipeline.setup_components()
        
        print("\n组件设置完成!")
        print(f"节点数量: {len(pipeline.node_coords)}")
        print(f"图边数: {pipeline.graph_builder.graph.number_of_edges()}")
        print(f"训练器数量: {len(pipeline.node_trainer_manager.trainers)}")
        
        # 测试预测
        test_input = np.random.randn(len(pipeline.node_coords), 
                                     pipeline.config['data']['sequence_length'], 
                                     1)
        predictions = pipeline.predict(test_input)
        print(f"\n预测测试:")
        print(f"输入形状: {test_input.shape}")
        print(f"预测形状: {predictions.shape}")
        
        print("\n训练流水线测试完成!")
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()