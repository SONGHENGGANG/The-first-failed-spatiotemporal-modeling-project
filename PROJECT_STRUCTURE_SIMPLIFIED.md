# 简化版项目结构文档

## 重构概述

已将原项目从50+个Python文件简化到12个核心文件，保留了核心功能，大幅减少了复杂性。

## 文件数量对比

| 目录/文件类型 | 原数量 | 简化后数量 | 减少比例 |
|--------------|--------|------------|----------|
| Python文件总数 | 50+ | 12 | 76% |
| src/目录文件 | 31 | 8 | 74% |
| scripts/目录文件 | 15+ | 5 | 67% |
| config/配置文件 | 3 | 1 | 67% |

## 核心文件说明

### 1. 模型文件 (src/models/)
- `lstm.py` - LSTM时间序列预测模型
- `gnn.py` - 图神经网络时空分析模型

### 2. 工具文件 (src/utils/)
- `data_loader.py` - 数据加载和预处理
- `cloud_simulator.py` - 云团运动模拟
- `metrics.py` - 训练指标跟踪

### 3. 核心逻辑
- `trainer.py` - 统一的训练器
- `main.py` - 主程序入口

### 4. 配置文件
- `config/model_config.json` - 统一配置文件

### 5. 脚本文件 (scripts/)
- `train.py` - 主训练脚本
- `create_dataset.py` - 数据集创建
- `generate_cloud_dataset.py` - 云数据集生成
- `run_cloud_simulation.py` - 云模拟运行
- `run_training.py` - 训练运行

## 核心功能保留

### ✅ 保留的功能
1. **太阳辐照度预测** - LSTM模型
2. **云团运动仿真** - CloudSimulator类
3. **时空相关性分析** - GNN模型
4. **数据加载和预处理** - DataLoader类
5. **训练和评估** - Trainer类

### ❌ 移除的功能
1. **强化学习模块** - 复杂度高，非核心
2. **联邦学习系统** - 过于复杂
3. **动态长度调整** - 高级功能
4. **LangGraph扩展** - 实验性功能
5. **重复的分析脚本** - 多个相似脚本

## 使用方式

### 训练模型
```bash
python main.py --mode train
```

### 测试配置
```bash
python main.py --mode test
```

### 使用脚本
```bash
# 创建数据集
python scripts/create_dataset.py

# 运行训练
python scripts/train.py
```

## 配置说明

所有配置集中在 `config/model_config.json` 中：

```json
{
  "core": {...},      // 核心设置
  "data": {...},      // 数据参数
  "lstm": {...},      // LSTM模型参数
  "gnn": {...},       // GNN模型参数
  "training": {...},  // 训练参数
  "cloud_simulation": {...}  // 云模拟参数
}
```

## 扩展建议

如需扩展功能，建议按以下方式：

1. **添加新模型**：在 `src/models/` 目录创建新文件
2. **添加新工具**：在 `src/utils/` 目录创建新文件
3. **添加新训练逻辑**：扩展 `Trainer` 类
4. **添加新配置**：在 `model_config.json` 中添加相应部分

## 总结

简化版项目保留了原项目的核心功能，同时：
1. 大幅减少了文件数量和复杂度
2. 统一了配置管理
3. 明确了代码结构
4. 便于维护和扩展
5. 保持了核心的数据分析和预测能力