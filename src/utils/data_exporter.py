"""
综合数据导出器
负责导出训练和测试过程中的所有数据
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import torch
from datetime import datetime
import matplotlib.pyplot as plt


class TrainingDataExporter:
    """训练数据导出器"""
    
    def __init__(self, export_dir: str):
        """
        初始化数据导出器
        
        参数:
        - export_dir: 导出目录
        """
        self.export_dir = export_dir
        os.makedirs(export_dir, exist_ok=True)
        
        # 存储不同类型的数据
        self.batch_losses = []  # 每个batch的损失
        self.epoch_losses = []  # 每个epoch的损失
        self.test_losses = []   # 测试损失
        self.predictions = []   # 预测结果
        self.true_values = []   # 真实值
        self.node_features_history = []  # 节点特征历史
        self.edge_weights_history = []   # 边权重历史
        self.cloud_affected_data = {}    # 云团影响后的数据
        
        # 创建子目录
        self.subdirs = {
            'batch_losses': os.path.join(export_dir, 'batch_losses'),
            'epoch_summaries': os.path.join(export_dir, 'epoch_summaries'),
            'test_results': os.path.join(export_dir, 'test_results'),
            'predictions': os.path.join(export_dir, 'predictions'),
            'node_features': os.path.join(export_dir, 'node_features'),
            'edge_weights': os.path.join(export_dir, 'edge_weights'),
            'cloud_data': os.path.join(export_dir, 'cloud_affected_data'),
            'models': os.path.join(export_dir, 'models'),
            'plots': os.path.join(export_dir, 'plots')
        }
        
        for subdir in self.subdirs.values():
            os.makedirs(subdir, exist_ok=True)
        
        print(f"数据导出器初始化完成，导出目录: {export_dir}")
    
    def export_batch_loss(self, 
                         epoch: int,
                         batch_idx: int,
                         node_id: int,
                         loss: float,
                         additional_info: Optional[Dict] = None):
        """
        导出每个batch的训练损失
        
        参数:
        - epoch: 当前epoch
        - batch_idx: batch索引
        - node_id: 节点ID
        - loss: 损失值
        - additional_info: 附加信息
        """
        batch_data = {
            'timestamp': datetime.now().isoformat(),
            'epoch': epoch,
            'batch': batch_idx,
            'node_id': node_id,
            'loss': float(loss),
            'additional_info': additional_info or {}
        }
        
        self.batch_losses.append(batch_data)
        
        # 实时保存到文件
        if len(self.batch_losses) % 100 == 0:  # 每100个batch保存一次
            self._save_batch_losses()
    
    def _save_batch_losses(self):
        """保存batch损失数据"""
        if not self.batch_losses:
            return
        
        # 保存为CSV
        df = pd.DataFrame(self.batch_losses)
        csv_path = os.path.join(self.subdirs['batch_losses'], 'batch_losses.csv')
        df.to_csv(csv_path, index=False)
        
        # 保存为JSON（保持结构）
        json_path = os.path.join(self.subdirs['batch_losses'], 'batch_losses.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.batch_losses, f, indent=2, ensure_ascii=False)
    
    def export_epoch_summary(self,
                            epoch: int,
                            train_loss: float,
                            val_loss: float,
                            node_states: List[Dict],
                            edge_weights: Dict[Tuple[int, int], float],
                            coordination_result: Optional[Dict] = None):
        """
        导出每个epoch的总结
        
        参数:
        - epoch: epoch编号
        - train_loss: 训练损失
        - val_loss: 验证损失
        - node_states: 节点状态列表
        - edge_weights: 边权重字典
        - coordination_result: GNN协调结果
        """
        epoch_data = {
            'timestamp': datetime.now().isoformat(),
            'epoch': epoch,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'node_states': node_states,
            'edge_weights': self._format_edge_weights(edge_weights),
            'coordination_result': coordination_result or {}
        }
        
        self.epoch_losses.append(epoch_data)
        self.node_features_history.append(node_states)
        self.edge_weights_history.append(edge_weights)
        
        # 保存epoch数据
        epoch_file = os.path.join(self.subdirs['epoch_summaries'], f'epoch_{epoch:04d}.json')
        with open(epoch_file, 'w', encoding='utf-8') as f:
            json.dump(epoch_data, f, indent=2, ensure_ascii=False)
        
        # 保存节点特征
        self._export_node_features(epoch, node_states)
        
        # 保存边权重
        self._export_edge_weights(epoch, edge_weights)
    
    def _format_edge_weights(self, edge_weights: Dict[Tuple[int, int], float]) -> List[Dict]:
        """格式化边权重为可序列化格式"""
        formatted = []
        for (src, dst), weight in edge_weights.items():
            formatted.append({
                'source': int(src),
                'target': int(dst),
                'weight': float(weight)
            })
        return formatted
    
    def _export_node_features(self, epoch: int, node_states: List[Dict]):
        """导出节点特征"""
        # 保存为CSV
        features_data = []
        for node_state in node_states:
            features_data.append({
                'epoch': epoch,
                'node_id': node_state.get('node_id', -1),
                'current_loss': node_state.get('current_loss', 0.0),
                'mask_mean': node_state.get('mask_mean', 0.5),
                'learning_rate': node_state.get('learning_rate', 0.001),
                'training_steps': node_state.get('training_steps', 0),
                'avg_loss_recent': node_state.get('avg_loss_recent', 0.0)
            })
        
        df = pd.DataFrame(features_data)
        csv_path = os.path.join(self.subdirs['node_features'], f'epoch_{epoch:04d}_node_features.csv')
        df.to_csv(csv_path, index=False)
        
        # 保存为numpy数组
        np_path = os.path.join(self.subdirs['node_features'], f'epoch_{epoch:04d}_node_features.npy')
        np.save(np_path, np.array([list(row.values()) for row in features_data]))
    
    def _export_edge_weights(self, epoch: int, edge_weights: Dict[Tuple[int, int], float]):
        """导出边权重"""
        # 保存为CSV
        edges_data = []
        for (src, dst), weight in edge_weights.items():
            edges_data.append({
                'epoch': epoch,
                'source': src,
                'target': dst,
                'weight': weight
            })
        
        df = pd.DataFrame(edges_data)
        csv_path = os.path.join(self.subdirs['edge_weights'], f'epoch_{epoch:04d}_edge_weights.csv')
        df.to_csv(csv_path, index=False)
        
        # 保存为邻接矩阵
        if edge_weights:
            max_node = max(max(src, dst) for (src, dst) in edge_weights.keys())
            adj_matrix = np.zeros((max_node + 1, max_node + 1))
            for (src, dst), weight in edge_weights.items():
                adj_matrix[src, dst] = weight
                adj_matrix[dst, src] = weight  # 假设是无向图
            
            np_path = os.path.join(self.subdirs['edge_weights'], f'epoch_{epoch:04d}_adj_matrix.npy')
            np.save(np_path, adj_matrix)
    
    def export_test_results(self,
                           test_loss: float,
                           predictions: np.ndarray,
                           true_values: np.ndarray,
                           node_ids: List[int],
                           timestamps: Optional[List] = None):
        """
        导出测试结果
        
        参数:
        - test_loss: 测试损失
        - predictions: 预测值数组
        - true_values: 真实值数组
        - node_ids: 节点ID列表
        - timestamps: 时间戳列表
        """
        test_data = {
            'timestamp': datetime.now().isoformat(),
            'test_loss': float(test_loss),
            'predictions_shape': predictions.shape,
            'true_values_shape': true_values.shape
        }
        
        self.test_losses.append(test_data)
        
        # 保存测试结果
        test_file = os.path.join(self.subdirs['test_results'], 'test_results.json')
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, indent=2, ensure_ascii=False)
        
        # 导出详细预测结果
        self._export_predictions(predictions, true_values, node_ids, timestamps)
    
    def _export_predictions(self,
                           predictions: np.ndarray,
                           true_values: np.ndarray,
                           node_ids: List[int],
                           timestamps: Optional[List] = None):
        """导出预测结果"""
        # 预测结果数据
        pred_data = []
        
        # 假设predictions形状为 (n_samples, prediction_horizon)
        # 假设true_values形状为 (n_samples, prediction_horizon)
        
        n_samples = min(predictions.shape[0], true_values.shape[0])
        n_horizon = predictions.shape[1] if len(predictions.shape) > 1 else 1
        
        for i in range(n_samples):
            for h in range(n_horizon):
                pred_item = {
                    'sample_idx': i,
                    'node_id': node_ids[i % len(node_ids)] if node_ids else i,
                    'horizon': h,
                    'prediction': float(predictions[i, h] if n_horizon > 1 else predictions[i]),
                    'true_value': float(true_values[i, h] if n_horizon > 1 else true_values[i]),
                    'error': float(abs((predictions[i, h] if n_horizon > 1 else predictions[i]) - 
                                     (true_values[i, h] if n_horizon > 1 else true_values[i])))
                }
                
                if timestamps and i < len(timestamps):
                    pred_item['timestamp'] = timestamps[i]
                
                pred_data.append(pred_item)
        
        # 保存为CSV
        df = pd.DataFrame(pred_data)
        csv_path = os.path.join(self.subdirs['predictions'], 'detailed_predictions.csv')
        df.to_csv(csv_path, index=False)
        
        # 保存为numpy数组
        np_path = os.path.join(self.subdirs['predictions'], 'predictions.npy')
        np.save(np_path, predictions)
        
        np_path = os.path.join(self.subdirs['predictions'], 'true_values.npy')
        np.save(np_path, true_values)
        
        self.predictions = predictions
        self.true_values = true_values
    
    def export_cloud_affected_data(self,
                                 node_id: int,
                                 original_data: np.ndarray,
                                 affected_data: np.ndarray,
                                 cloud_events: List[Dict],
                                 timestamps: Optional[List] = None):
        """
        导出云团影响后的数据
        
        参数:
        - node_id: 节点ID
        - original_data: 原始辐射数据
        - affected_data: 受影响后的数据
        - cloud_events: 云团事件列表
        - timestamps: 时间戳列表
        """
        if node_id not in self.cloud_affected_data:
            self.cloud_affected_data[node_id] = {
                'original': [],
                'affected': [],
                'cloud_events': []
            }
        
        # 保存数据
        cloud_data = {
            'node_id': node_id,
            'original_data_shape': original_data.shape,
            'affected_data_shape': affected_data.shape,
            'cloud_events': cloud_events,
            'reduction_stats': self._calculate_reduction_stats(original_data, affected_data)
        }
        
        # 保存为JSON
        json_path = os.path.join(self.subdirs['cloud_data'], f'node_{node_id}_cloud_data.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(cloud_data, f, indent=2, ensure_ascii=False)
        
        # 保存为numpy数组
        np_path = os.path.join(self.subdirs['cloud_data'], f'node_{node_id}_original.npy')
        np.save(np_path, original_data)
        
        np_path = os.path.join(self.subdirs['cloud_data'], f'node_{node_id}_affected.npy')
        np.save(np_path, affected_data)
        
        # 保存为CSV（时间序列）
        if timestamps is not None and len(timestamps) == len(original_data):
            ts_data = []
            for i, ts in enumerate(timestamps):
                if i < len(original_data) and i < len(affected_data):
                    ts_data.append({
                        'timestamp': ts.isoformat() if hasattr(ts, 'isoformat') else str(ts),
                        'original': float(original_data[i]),
                        'affected': float(affected_data[i]),
                        'reduction': float(original_data[i] - affected_data[i]) if original_data[i] > 0 else 0.0
                    })
            
            df = pd.DataFrame(ts_data)
            csv_path = os.path.join(self.subdirs['cloud_data'], f'node_{node_id}_timeseries.csv')
            df.to_csv(csv_path, index=False)
    
    def _calculate_reduction_stats(self, original: np.ndarray, affected: np.ndarray) -> Dict:
        """计算衰减统计信息"""
        mask = original > 0
        if np.sum(mask) > 0:
            reductions = (original[mask] - affected[mask]) / original[mask]
            return {
                'mean_reduction': float(np.mean(reductions)),
                'max_reduction': float(np.max(reductions)),
                'min_reduction': float(np.min(reductions)),
                'std_reduction': float(np.std(reductions)),
                'affected_points': int(np.sum(affected < original * 0.95))  # 衰减超过5%的点
            }
        return {}
    
    def export_model(self, 
                    model: torch.nn.Module,
                    model_name: str,
                    epoch: int,
                    additional_info: Optional[Dict] = None):
        """
        导出模型
        
        参数:
        - model: 模型对象
        - model_name: 模型名称
        - epoch: epoch编号
        - additional_info: 附加信息
        """
        model_dir = os.path.join(self.subdirs['models'], model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        # 保存模型状态
        model_path = os.path.join(model_dir, f'epoch_{epoch:04d}.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'additional_info': additional_info or {}
        }, model_path)
        
        # 保存模型架构信息
        arch_info = {
            'model_name': model_name,
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'model_class': model.__class__.__name__,
            'parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)
        }
        
        if additional_info:
            arch_info.update(additional_info)
        
        arch_path = os.path.join(model_dir, f'epoch_{epoch:04d}_arch.json')
        with open(arch_path, 'w', encoding='utf-8') as f:
            json.dump(arch_info, f, indent=2, ensure_ascii=False)
    
    def plot_training_curves(self):
        """绘制训练曲线图"""
        if not self.epoch_losses:
            print("没有训练数据可绘制")
            return
        
        # 提取训练和验证损失
        epochs = [data['epoch'] for data in self.epoch_losses]
        train_losses = [data['train_loss'] for data in self.epoch_losses]
        val_losses = [data['val_loss'] for data in self.epoch_losses]
        
        plt.figure(figsize=(12, 8))
        
        # 训练损失曲线
        plt.subplot(2, 2, 1)
        plt.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('训练损失')
        plt.title('训练损失曲线')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 验证损失曲线
        plt.subplot(2, 2, 2)
        plt.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('验证损失')
        plt.title('验证损失曲线')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 损失对比
        plt.subplot(2, 2, 3)
        plt.plot(epochs, train_losses, 'b-', label='训练损失', alpha=0.7)
        plt.plot(epochs, val_losses, 'r-', label='验证损失', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('损失')
        plt.title('训练与验证损失对比')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 损失比率
        plt.subplot(2, 2, 4)
        if all(vl > 0 for vl in val_losses):
            loss_ratios = [tl/vl for tl, vl in zip(train_losses, val_losses)]
            plt.plot(epochs, loss_ratios, 'g-', label='训练/验证损失比')
            plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='理想比例 (1.0)')
            plt.xlabel('Epoch')
            plt.ylabel('损失比率')
            plt.title('训练验证损失比率')
            plt.grid(True, alpha=0.3)
            plt.legend()
        
        plt.tight_layout()
        plot_path = os.path.join(self.subdirs['plots'], 'training_curves.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"训练曲线图已保存到: {plot_path}")
    
    def plot_prediction_results(self, sample_indices: Optional[List[int]] = None):
        """绘制预测结果图"""
        if self.predictions is None or self.true_values is None:
            print("没有预测数据可绘制")
            return
        
        predictions = self.predictions
        true_values = self.true_values
        
        # 如果predictions是多维的，取第一个维度
        if len(predictions.shape) > 2:
            predictions = predictions.reshape(-1, predictions.shape[-1])
            true_values = true_values.reshape(-1, true_values.shape[-1])
        
        n_samples = min(predictions.shape[0], true_values.shape[0])
        
        if sample_indices is None:
            sample_indices = list(range(min(5, n_samples)))  # 默认显示前5个样本
        
        plt.figure(figsize=(15, 10))
        
        for i, idx in enumerate(sample_indices):
            if idx >= n_samples:
                continue
            
            plt.subplot(len(sample_indices), 1, i + 1)
            
            # 获取预测和真实值
            if len(predictions.shape) == 1:
                pred_sample = [predictions[idx]]
                true_sample = [true_values[idx]]
                x_labels = ['预测点']
            else:
                pred_sample = predictions[idx]
                true_sample = true_values[idx]
                x_labels = [f't+{h+1}' for h in range(len(pred_sample))]
            
            x = range(len(pred_sample))
            
            plt.plot(x, true_sample, 'b-', label='真实值', marker='o', linewidth=2)
            plt.plot(x, pred_sample, 'r--', label='预测值', marker='s', linewidth=2)
            
            # 填充误差区域
            plt.fill_between(x, true_sample, pred_sample, 
                           where=np.array(pred_sample) > np.array(true_sample),
                           color='red', alpha=0.2, label='高估')
            plt.fill_between(x, true_sample, pred_sample,
                           where=np.array(pred_sample) <= np.array(true_sample),
                           color='blue', alpha=0.2, label='低估')
            
            plt.xlabel('预测时域')
            plt.ylabel('辐照度')
            plt.title(f'样本 {idx} 预测结果对比')
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.xticks(x, x_labels)
        
        plt.tight_layout()
        plot_path = os.path.join(self.subdirs['plots'], 'prediction_results.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"预测结果图已保存到: {plot_path}")
    
    def plot_node_features_evolution(self, node_ids: Optional[List[int]] = None):
        """绘制节点特征演化图"""
        if not self.node_features_history:
            print("没有节点特征数据可绘制")
            return
        
        # 提取数据
        epochs = list(range(len(self.node_features_history)))
        
        if node_ids is None:
            # 选择前几个节点
            first_epoch_features = self.node_features_history[0]
            node_ids = list(range(min(3, len(first_epoch_features))))
        
        plt.figure(figsize=(15, 10))
        
        features_to_plot = ['current_loss', 'mask_mean', 'learning_rate', 'avg_loss_recent']
        
        for i, node_id in enumerate(node_ids):
            for j, feature in enumerate(features_to_plot):
                plt.subplot(len(node_ids), len(features_to_plot), i * len(features_to_plot) + j + 1)
                
                # 提取该节点该特征在所有epoch的值
                feature_values = []
                for epoch_features in self.node_features_history:
                    if node_id < len(epoch_features):
                        feature_values.append(epoch_features[node_id].get(feature, 0.0))
                    else:
                        feature_values.append(0.0)
                
                plt.plot(epochs, feature_values, 'b-', linewidth=1.5)
                plt.xlabel('Epoch')
                plt.ylabel(feature)
                plt.title(f'节点 {node_id} - {feature}')
                plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(self.subdirs['plots'], 'node_features_evolution.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"节点特征演化图已保存到: {plot_path}")
    
    def plot_edge_weights_heatmap(self, epoch: int):
        """绘制边权重热力图"""
        if epoch >= len(self.edge_weights_history):
            print(f"epoch {epoch} 的边权重数据不存在")
            return
        
        edge_weights = self.edge_weights_history[epoch]
        if not edge_weights:
            print("边权重数据为空")
            return
        
        # 创建邻接矩阵
        max_node = max(max(src, dst) for (src, dst) in edge_weights.keys())
        adj_matrix = np.zeros((max_node + 1, max_node + 1))
        
        for (src, dst), weight in edge_weights.items():
            adj_matrix[src, dst] = weight
            adj_matrix[dst, src] = weight  # 假设是无向图
        
        plt.figure(figsize=(10, 8))
        plt.imshow(adj_matrix, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='边权重')
        plt.title(f'Epoch {epoch} 边权重热力图')
        plt.xlabel('节点ID')
        plt.ylabel('节点ID')
        
        plot_path = os.path.join(self.subdirs['plots'], f'epoch_{epoch:04d}_edge_weights_heatmap.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"边权重热力图已保存到: {plot_path}")
    
    def export_summary_report(self):
        """导出总结报告"""
        summary = {
            'export_timestamp': datetime.now().isoformat(),
            'export_directory': self.export_dir,
            'total_batches': len(self.batch_losses),
            'total_epochs': len(self.epoch_losses),
            'total_test_results': len(self.test_losses),
            'total_nodes_with_cloud_data': len(self.cloud_affected_data),
            'summary_statistics': self._calculate_summary_statistics()
        }
        
        # 保存总结报告
        report_path = os.path.join(self.export_dir, 'summary_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        # 生成HTML报告
        self._generate_html_report(summary)
        
        print(f"总结报告已保存到: {report_path}")
    
    def _calculate_summary_statistics(self) -> Dict:
        """计算总结统计信息"""
        stats = {}
        
        # batch损失统计
        if self.batch_losses:
            batch_losses = [data['loss'] for data in self.batch_losses]
            stats['batch_loss'] = {
                'mean': float(np.mean(batch_losses)),
                'std': float(np.std(batch_losses)),
                'min': float(np.min(batch_losses)),
                'max': float(np.max(batch_losses)),
                'median': float(np.median(batch_losses))
            }
        
        # epoch损失统计
        if self.epoch_losses:
            train_losses = [data['train_loss'] for data in self.epoch_losses]
            val_losses = [data['val_loss'] for data in self.epoch_losses]
            
            stats['epoch_loss'] = {
                'train_mean': float(np.mean(train_losses)),
                'train_std': float(np.std(train_losses)),
                'val_mean': float(np.mean(val_losses)),
                'val_std': float(np.std(val_losses)),
                'best_train': float(np.min(train_losses)),
                'best_val': float(np.min(val_losses))
            }
        
        # 测试损失统计
        if self.test_losses:
            test_loss_values = [data['test_loss'] for data in self.test_losses]
            stats['test_loss'] = {
                'mean': float(np.mean(test_loss_values)),
                'std': float(np.std(test_loss_values)),
                'min': float(np.min(test_loss_values)),
                'max': float(np.max(test_loss_values))
            }
        
        # 预测误差统计
        if self.predictions is not None and self.true_values is not None:
            predictions = self.predictions.flatten()
            true_values = self.true_values.flatten()
            errors = np.abs(predictions - true_values)
            
            stats['prediction_error'] = {
                'mae': float(np.mean(errors)),
                'rmse': float(np.sqrt(np.mean(errors**2))),
                'mape': float(np.mean(np.abs(errors / (true_values + 1e-8))) * 100),
                'max_error': float(np.max(errors))
            }
        
        return stats
    
    def _generate_html_report(self, summary: Dict):
        """生成HTML报告"""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>训练数据导出报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                .stat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; }}
                .stat-item {{ background-color: #f9f9f9; padding: 10px; border-radius: 3px; }}
                .plot {{ margin: 20px 0; }}
                .plot img {{ max-width: 100%; height: auto; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>训练数据导出报告</h1>
                <p>导出时间: {summary['export_timestamp']}</p>
                <p>导出目录: {summary['export_directory']}</p>
            </div>
            
            <div class="section">
                <h2>总体统计</h2>
                <div class="stat-grid">
                    <div class="stat-item">总batch数: {summary['total_batches']}</div>
                    <div class="stat-item">总epoch数: {summary['total_epochs']}</div>
                    <div class="stat-item">测试结果数: {summary['total_test_results']}</div>
                    <div class="stat-item">云团数据节点数: {summary['total_nodes_with_cloud_data']}</div>
                </div>
            </div>
        </html>
        """
        
        html_path = os.path.join(self.export_dir, 'summary_report.html')
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"HTML报告已保存到: {html_path}")
    
    def finalize(self):
        """完成导出，保存所有数据"""
        # 保存所有剩余数据
        self._save_batch_losses()
        
        # 生成所有图表
        self.plot_training_curves()
        if self.predictions is not None:
            self.plot_prediction_results()
        if self.node_features_history:
            self.plot_node_features_evolution()
        if self.edge_weights_history:
            self.plot_edge_weights_heatmap(0)  # 绘制第一个epoch的热力图
        
        # 导出总结报告
        self.export_summary_report()
        
        print(f"所有数据已导出完成，目录: {self.export_dir}")
        print("包含以下文件:")
        for root, dirs, files in os.walk(self.export_dir):
            level = root.replace(self.export_dir, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            subindent = ' ' * 2 * (level + 1)
            for file in files[:5]:  # 只显示前5个文件
                print(f"{subindent}{file}")
            if len(files) > 5:
                print(f"{subindent}... 还有 {len(files) - 5} 个文件")


if __name__ == "__main__":
    # 测试数据导出器
    print("测试数据导出器...")
    
    # 创建导出器
    exporter = TrainingDataExporter("test_export")
    
    # 测试batch损失导出
    for i in range(10):
        exporter.export_batch_loss(
            epoch=0,
            batch_idx=i,
            node_id=i % 5,
            loss=np.random.rand() * 0.1,
            additional_info={'learning_rate': 0.001}
        )
    
    # 测试epoch总结导出
    node_states = []
    for j in range(5):
        node_states.append({
            'node_id': j,
            'current_loss': np.random.rand() * 0.05,
            'mask_mean': np.random.rand(),
            'learning_rate': 0.001,
            'training_steps': j * 100,
            'avg_loss_recent': np.random.rand() * 0.1
        })
    
    edge_weights = {(0, 1): 0.8, (1, 2): 0.6, (2, 3): 0.7, (3, 4): 0.9}
    
    exporter.export_epoch_summary(
        epoch=0,
        train_loss=0.05,
        val_loss=0.06,
        node_states=node_states,
        edge_weights=edge_weights,
        coordination_result={'anomalies': [1], 'updated_edges': 4}
    )
    
    # 测试测试结果导出
    predictions = np.random.randn(10, 6) * 100 + 500
    true_values = np.random.randn(10, 6) * 100 + 500
    
    exporter.export_test_results(
        test_loss=0.07,
        predictions=predictions,
        true_values=true_values,
        node_ids=list(range(5)),
        timestamps=[datetime.now() for _ in range(10)]
    )
    
    # 测试云团数据导出
    original_data = np.random.rand(100) * 1000
    affected_data = original_data * np.random.uniform(0.3, 1.0, 100)
    
    exporter.export_cloud_affected_data(
        node_id=0,
        original_data=original_data,
        affected_data=affected_data,
        cloud_events=[{'start': 10, 'end': 20, 'reduction': 0.5}],
        timestamps=[datetime.now() for _ in range(100)]
    )
    
    # 完成导出
    exporter.finalize()
    
    print("数据导出器测试完成!")