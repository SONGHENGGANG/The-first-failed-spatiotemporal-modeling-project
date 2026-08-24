"""
可视化和分析工具
用于分析和可视化训练过程中导出的各种数据
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple
import pickle
from datetime import datetime
import seaborn as sns


class TrainingVisualizer:
    """训练数据可视化器"""
    
    def __init__(self, export_dir: str):
        """
        初始化可视化器
        
        参数:
        - export_dir: 数据导出目录
        """
        self.export_dir = export_dir
        self.plots_dir = os.path.join(export_dir, 'analysis_plots')
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # 加载数据
        self.batch_losses = self._load_batch_losses()
        self.epoch_summaries = self._load_epoch_summaries()
        self.test_results = self._load_test_results()
        self.predictions = self._load_predictions()
        
        # 设置matplotlib
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        
        print(f"可视化器初始化完成，目录: {export_dir}")
        print(f"  Batch损失记录: {len(self.batch_losses)} 条")
        print(f"  Epoch总结: {len(self.epoch_summaries)} 个")
        print(f"  测试结果: {len(self.test_results)} 个")
    
    def _load_batch_losses(self) -> List[Dict]:
        """加载batch损失数据"""
        batch_losses_file = os.path.join(self.export_dir, 'batch_losses', 'batch_losses.json')
        if os.path.exists(batch_losses_file):
            with open(batch_losses_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def _load_epoch_summaries(self) -> List[Dict]:
        """加载epoch总结数据"""
        summaries = []
        epoch_dir = os.path.join(self.export_dir, 'epoch_summaries')
        
        if os.path.exists(epoch_dir):
            files = sorted([f for f in os.listdir(epoch_dir) if f.endswith('.json')])
            for file in files:
                with open(os.path.join(epoch_dir, file), 'r', encoding='utf-8') as f:
                    summaries.append(json.load(f))
        
        return summaries
    
    def _load_test_results(self) -> List[Dict]:
        """加载测试结果数据"""
        test_file = os.path.join(self.export_dir, 'test_results', 'test_results.json')
        if os.path.exists(test_file):
            with open(test_file, 'r', encoding='utf-8') as f:
                return [json.load(f)]
        return []
    
    def _load_predictions(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """加载预测结果"""
        pred_file = os.path.join(self.export_dir, 'predictions', 'predictions.npy')
        true_file = os.path.join(self.export_dir, 'predictions', 'true_values.npy')
        
        predictions = None
        true_values = None
        
        if os.path.exists(pred_file):
            predictions = np.load(pred_file)
        if os.path.exists(true_file):
            true_values = np.load(true_file)
        
        return predictions, true_values
    
    def plot_batch_loss_evolution(self):
        """绘制batch损失演化图"""
        if not self.batch_losses:
            print("没有batch损失数据")
            return
        
        # 转换为DataFrame
        df = pd.DataFrame(self.batch_losses)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 总体损失演化
        ax1 = axes[0, 0]
        ax1.plot(df.index, df['loss'], 'b-', alpha=0.6, linewidth=0.5)
        
        # 滚动平均
        window_size = min(100, len(df) // 10)
        if window_size > 0:
            rolling_mean = df['loss'].rolling(window=window_size).mean()
            ax1.plot(df.index, rolling_mean, 'r-', linewidth=2, 
                    label=f'{window_size}点滚动平均')
        
        ax1.set_xlabel('Batch索引')
        ax1.set_ylabel('损失')
        ax1.set_title('Batch损失演化')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 按epoch分组的损失
        ax2 = axes[0, 1]
        if 'epoch' in df.columns:
            epoch_losses = df.groupby('epoch')['loss'].agg(['mean', 'std', 'min', 'max'])
            x = epoch_losses.index
            ax2.errorbar(x, epoch_losses['mean'], yerr=epoch_losses['std'],
                        fmt='o-', capsize=5, linewidth=2, markersize=6)
            ax2.fill_between(x, epoch_losses['min'], epoch_losses['max'],
                            alpha=0.2, label='范围')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('平均损失')
            ax2.set_title('按Epoch的平均损失')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 按节点分组的损失
        ax3 = axes[1, 0]
        if 'node_id' in df.columns:
            node_losses = df.groupby('node_id')['loss'].mean().sort_values()
            colors = plt.cm.viridis(np.linspace(0, 1, len(node_losses)))
            node_losses.plot(kind='bar', ax=ax3, color=colors, alpha=0.7)
            ax3.set_xlabel('节点ID')
            ax3.set_ylabel('平均损失')
            ax3.set_title('按节点的平均损失')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3, axis='y')
        
        # 损失分布
        ax4 = axes[1, 1]
        ax4.hist(df['loss'], bins=50, alpha=0.7, edgecolor='black')
        ax4.axvline(df['loss'].mean(), color='red', linestyle='--', 
                    linewidth=2, label=f'均值: {df["loss"].mean():.4f}')
        ax4.axvline(df['loss'].median(), color='orange', linestyle=':', 
                    linewidth=2, label=f'中位数: {df["loss"].median():.4f}')
        ax4.set_xlabel('损失值')
        ax4.set_ylabel('频数')
        ax4.set_title('损失分布')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(self.plots_dir, 'batch_loss_evolution.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Batch损失演化图已保存到: {plot_path}")
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        if not self.epoch_summaries:
            print("没有epoch总结数据")
            return
        
        # 提取数据
        epochs = [s['epoch'] for s in self.epoch_summaries]
        train_losses = [s['train_loss'] for s in self.epoch_summaries]
        val_losses = [s['val_loss'] for s in self.epoch_summaries]
        anomaly_counts = [len(s.get('coordination_result', {}).get('anomalies', [])) 
                         for s in self.epoch_summaries]
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 训练和验证损失
        ax1 = axes[0, 0]
        ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='训练损失', marker='o', markersize=4)
        ax1.plot(epochs, val_losses, 'r-', linewidth=2, label='验证损失', marker='s', markersize=4)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失')
        ax1.set_title('训练与验证损失曲线')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 损失比率
        ax2 = axes[0, 1]
        loss_ratios = [t/(v+1e-8) for t, v in zip(train_losses, val_losses)]
        ax2.plot(epochs, loss_ratios, 'g-', linewidth=2, marker='^', markersize=4)
        ax2.axhline(y=1.0, color='red', linestyle='--', alpha=0.5, label='理想值')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('训练/验证损失比')
        ax2.set_title('训练验证损失比率')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 异常节点数
        ax3 = axes[1, 0]
        ax3.plot(epochs, anomaly_counts, 'm-', linewidth=2, marker='d', markersize=4)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('异常节点数量')
        ax3.set_title('异常节点演化')
        ax3.grid(True, alpha=0.3)
        
        # 损失差异
        ax4 = axes[1, 1]
        loss_diff = [abs(t - v) for t, v in zip(train_losses, val_losses)]
        ax4.bar(epochs, loss_diff, alpha=0.7, color='orange')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('|训练损失 - 验证损失|')
        ax4.set_title('训练与验证损失差异')
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = os.path.join(self.plots_dir, 'training_curves.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"训练曲线图已保存到: {plot_path}")
    
    def plot_prediction_analysis(self):
        """绘制预测分析图"""
        predictions, true_values = self.predictions
        
        if predictions is None or true_values is None:
            print("没有预测数据")
            return
        
        # 确保形状一致
        if len(predictions.shape) == 1:
            predictions = predictions.reshape(-1, 1)
        if len(true_values.shape) == 1:
            true_values = true_values.reshape(-1, 1)
        
        # 展平用于分析
        pred_flat = predictions.flatten()
        true_flat = true_values.flatten()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 预测 vs 真实值散点图
        ax1 = axes[0, 0]
        min_val = min(pred_flat.min(), true_flat.min())
        max_val = max(pred_flat.max(), true_flat.max())
        ax1.scatter(true_flat, pred_flat, alpha=0.5, s=20)
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='完美预测')
        ax1.set_xlabel('真实值')
        ax1.set_ylabel('预测值')
        ax1.set_title('预测值 vs 真实值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 误差分布
        ax2 = axes[0, 1]
        errors = pred_flat - true_flat
        ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('预测误差')
        ax2.set_ylabel('频数')
        ax2.set_title('预测误差分布')
        ax2.grid(True, alpha=0.3)
        
        # 误差箱线图（按预测时域）
        ax3 = axes[1, 0]
        if predictions.shape[1] > 1:
            error_data = []
            labels = []
            for h in range(predictions.shape[1]):
                error_data.append(predictions[:, h] - true_values[:, h])
                labels.append(f't+{h+1}')
            
            bp = ax3.boxplot(error_data, labels=labels, patch_artist=True)
            
            # 着色
            colors = plt.cm.viridis(np.linspace(0, 1, len(error_data)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            ax3.set_xlabel('预测时域')
            ax3.set_ylabel('预测误差')
            ax3.set_title('不同预测时域的误差分布')
            ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            ax3.grid(True, alpha=0.3, axis='y')
        
        # 累积误差曲线
        ax4 = axes[1, 1]
        sorted_errors = np.sort(np.abs(errors))
        cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        ax4.plot(sorted_errors, cumulative, 'b-', linewidth=2)
        ax4.set_xlabel('绝对误差')
        ax4.set_ylabel('累积概率')
        ax4.set_title('累积误差分布')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(self.plots_dir, 'prediction_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"预测分析图已保存到: {plot_path}")
    
    def plot_node_features_evolution(self):
        """绘制节点特征演化"""
        if not self.epoch_summaries:
            print("没有epoch总结数据")
            return
        
        # 提取节点特征
        epochs = [s['epoch'] for s in self.epoch_summaries]
        
        # 获取所有节点ID
        if self.epoch_summaries and 'node_states' in self.epoch_summaries[0]:
            node_ids = [s['node_id'] for s in self.epoch_summaries[0]['node_states']]
            # 选择几个典型节点
            sample_nodes = node_ids[:min(5, len(node_ids))]
            
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            features = ['current_loss', 'mask_mean', 'learning_rate', 'avg_loss_recent']
            
            for ax, feature in zip(axes.flatten(), features):
                for node_id in sample_nodes:
                    values = []
                    for summary in self.epoch_summaries:
                        if 'node_states' in summary:
                            for node_state in summary['node_states']:
                                if node_state['node_id'] == node_id:
                                    values.append(node_state.get(feature, 0))
                                    break
                    if values:
                        ax.plot(epochs, values, linewidth=1.5, marker='o', markersize=3,
                               label=f'节点 {node_id}')
                
                ax.set_xlabel('Epoch')
                ax.set_ylabel(feature)
                ax.set_title(f'{feature} 演化')
                ax.legend(loc='best', fontsize='small')
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = os.path.join(self.plots_dir, 'node_features_evolution.png')
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"节点特征演化图已保存到: {plot_path}")
    
    def generate_html_report(self):
        """生成HTML分析报告"""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>训练数据分析报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }}
                .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
                .header {{ text-align: center; margin-bottom: 30px; padding-bottom: 20px; border-bottom: 2px solid #3498db; }}
                .section {{ margin: 30px 0; padding: 20px; background-color: #fafafa; border-radius: 5px; }}
                .plot-container {{ margin: 20px 0; text-align: center; }}
                .plot-container img {{ max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 5px; }}
                .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
                .stat-card {{ background-color: white; padding: 15px; border-radius: 5px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); text-align: center; }}
                .stat-value {{ font-size: 24px; font-weight: bold; color: #3498db; }}
                .stat-label {{ color: #666; margin-top: 5px; }}
                h1, h2, h3 {{ color: #2c3e50; }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                th {{ background-color: #3498db; color: white; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>训练数据分析报告</h1>
                    <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                    <p>数据目录: {self.export_dir}</p>
                </div>
                
                <div class="section">
                    <h2>数据统计摘要</h2>
                    <div class="stats">
                        <div class="stat-card">
                            <div class="stat-value">{len(self.batch_losses)}</div>
                            <div class="stat-label">总Batch数</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">{len(self.epoch_summaries)}</div>
                            <div class="stat-label">总Epoch数</div>
                        </div>
        """
        
        if self.batch_losses:
            df = pd.DataFrame(self.batch_losses)
            html_content += f"""
                        <div class="stat-card">
                            <div class="stat-value">{df['loss'].mean():.4f}</div>
                            <div class="stat-label">平均Batch损失</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">{df['loss'].min():.4f}</div>
                            <div class="stat-label">最小Batch损失</div>
                        </div>
            """
        
        html_content += """
                    </div>
                </div>
                
                <div class="section">
                    <h2>数据可视化</h2>
                    
                    <div class="plot-container">
                        <h3>Batch损失演化</h3>
                        <img src="analysis_plots/batch_loss_evolution.png" alt="Batch损失演化">
                    </div>
                    
                    <div class="plot-container">
                        <h3>训练曲线</h3>
                        <img src="analysis_plots/training_curves.png" alt="训练曲线">
                    </div>
        """
        
        if self.predictions[0] is not None:
            html_content += """
                    <div class="plot-container">
                        <h3>预测分析</h3>
                        <img src="analysis_plots/prediction_analysis.png" alt="预测分析">
                    </div>
            """
        
        html_content += """
                    <div class="plot-container">
                        <h3>节点特征演化</h3>
                        <img src="analysis_plots/node_features_evolution.png" alt="节点特征演化">
                    </div>
                </div>
                
                <div class="section">
                    <h2>Epoch详情</h2>
                    <table>
                        <tr>
                            <th>Epoch</th>
                            <th>训练损失</th>
                            <th>验证损失</th>
                            <th>协调步数</th>
                        </tr>
        """
        
        for summary in self.epoch_summaries:
            html_content += f"""
                        <tr>
                            <td>{summary['epoch']}</td>
                            <td>{summary.get('train_loss', 'N/A'):.6f}</td>
                            <td>{summary.get('val_loss', 'N/A'):.6f}</td>
                            <td>{summary.get('coordination_steps', 0)}</td>
                        </tr>
            """
        
        html_content += """
                    </table>
                </div>
                
                <div class="section" style="text-align: center; color: #666; padding-top: 20px; border-top: 1px solid #ddd;">
                    <p>报告生成完成</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        report_path = os.path.join(self.export_dir, 'analysis_report.html')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"HTML分析报告已保存到: {report_path}")
    
    def generate_all_visualizations(self):
        """生成所有可视化图表"""
        print("\n开始生成可视化图表...")
        
        self.plot_batch_loss_evolution()
        self.plot_training_curves()
        self.plot_prediction_analysis()
        self.plot_node_features_evolution()
        self.generate_html_report()
        
        print("\n所有可视化图表生成完成!")
        print(f"查看目录: {self.plots_dir}")
        print(f"HTML报告: {os.path.join(self.export_dir, 'analysis_report.html')}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python visualizer.py <export_directory>")
        print("示例: python visualizer.py outputs_nanjing/train_20240101_120000/exports")
        sys.exit(1)
    
    export_dir = sys.argv[1]
    
    if not os.path.exists(export_dir):
        print(f"错误: 目录不存在: {export_dir}")
        sys.exit(1)
    
    # 创建可视化器
    visualizer = TrainingVisualizer(export_dir)
    
    # 生成所有可视化
    visualizer.generate_all_visualizations()