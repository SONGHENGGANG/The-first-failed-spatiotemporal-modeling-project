# 太阳能时间滞后分析项目（简化版）

## 项目概述

这是一个专注于太阳能辐照度时空相关性分析的简化项目。使用LSTM和GNN模型分析不同地理位置间太阳辐照度的时间滞后效应。

## 核心功能

1. **太阳辐照度预测** - 使用LSTM模型进行时间序列预测
2. **云团运动仿真** - 模拟云团对太阳辐照度的影响
3. **时空相关性分析** - 使用GNN分析地理位置间的时间滞后

## 简化版项目结构

```
project_root/
├── src/                    # 源代码
│   ├── models/            # 模型定义 (2个文件)
│   │   ├── lstm.py       # LSTM模型
│   │   ├── gnn.py        # GNN模型
│   │   └── __init__.py
│   ├── utils/             # 工具函数 (4个文件)
│   │   ├── data_loader.py
│   │   ├── cloud_simulator.py
│   │   ├── metrics.py
│   │   └── __init__.py
│   ├── trainer.py         # 训练器 (1个文件)
│   └── __init__.py
├── config/                # 配置文件
│   └── model_config.json  # 统一配置文件
├── scripts/               # 运行脚本 (5个文件)
│   ├── train.py          # 主训练脚本
│   ├── create_dataset.py
│   ├── generate_cloud_dataset.py
│   ├── run_cloud_simulation.py
│   └── run_training.py
├── Data/                  # 数据目录
│   ├── 动态时序数据_原始/
│   ├── 动态时序数据_后处理/
│   ├── 静态数据/
│   └── 文档/
├── main.py               # 主程序入口
└── requirements.txt      # 依赖列表
```

## 环境配置

项目已配置本地Python环境和CUDA设置：

### 📁 配置文件位置
- `config/environment_config.json` - 环境配置（Python路径、CUDA信息）
- `config/model_config.json` - 模型和训练配置
- `config/langgraph_config.json` - LangGraph工作流配置

### 🖥️ 本地环境设置
- **Python路径**: `E:\Local_Project_Management_Platform\Project_python_LocalEnvironment\LocalTest_Project\python.exe`
- **CUDA设备**: NVIDIA GeForce RTX 3050 Laptop GPU (4GB显存)
- **CUDA版本**: 11.8
- **PyTorch版本**: 2.5.1

### 🚀 快速启动
1. **双击运行** `run_with_local_python.bat` - 使用配置的Python环境
2. **手动运行**:
   ```bash
   "E:\Local_Project_Management_Platform\Project_python_LocalEnvironment\LocalTest_Project\python.exe" main.py
   ```
3. **检查环境**:
   ```bash
   "E:\Local_Project_Management_Platform\Project_python_LocalEnvironment\LocalTest_Project\python.exe" config/check_environment.py
   ```

### ⚙️ 环境检查脚本
运行 `config/check_environment.py` 可验证：
- ✓ Python路径是否正确
- ✓ CUDA是否可用
- ✓ GPU设备信息
- ✓ 项目路径结构

## 技术栈

- **深度学习框架**: PyTorch
- **数据处理**: pandas, numpy
- **工具库**: tqdm, dataclasses

## 快速开始

### 环境配置

1. 创建虚拟环境：
```bash
python -m venv venv
venv\Scripts\activate     # Windows
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

### 运行训练

```bash
# 使用默认配置
python main.py --mode train

# 使用自定义配置
python main.py --mode train --config config/my_config.json
```

### 运行测试

```bash
python main.py --mode test
```

## 配置文件说明

- `config/model_config.json` - 统一配置文件，包含：
  - 核心设置（设备、随机种子）
  - 数据参数
  - 模型参数（LSTM、GNN）
  - 训练参数
  - 云模拟参数

## 数据说明

项目使用以下数据：
1. NASA POWER API获取的太阳辐照度数据
2. 城市坐标数据
3. 云团模拟生成的数据
4. 距离矩阵数据

## 简化特点

1. **文件数量大幅减少**：从50+个Python文件减少到12个核心文件
2. **配置统一**：多个配置文件合并为1个
3. **结构清晰**：模块划分明确，易于理解
4. **功能聚焦**：保留核心功能，移除冗余

## 许可证

MIT License