# GPU训练使用指南

## 当前配置状态

✅ **GPU训练已完全配置并可用**

### 已验证的配置
1. **硬件**: NVIDIA GeForce RTX 3050 Laptop GPU (4GB显存)
2. **软件**: 
   - CUDA 11.8
   - PyTorch 2.5.1 (支持CUDA)
3. **项目配置**:
   - `config/model_config.json`: `"device": "cuda"`
   - `config/environment_config.json`: CUDA已启用

## 如何启动GPU训练

### 方法1: 使用主程序 (推荐)
```bash
# 使用项目配置的Python环境
"E:\Local_Project_Management_Platform\Project_python_LocalEnvironment\LocalTest_Project\python.exe" main.py --mode train
```

### 方法2: 使用训练脚本
```bash
# 直接运行训练脚本
"E:\Local_Project_Management_Platform\Project_python_LocalEnvironment\LocalTest_Project\python.exe" scripts\train.py
```

### 方法3: 使用南京专用配置
```bash
# 使用南京特定的配置
"E:\Local_Project_Management_Platform\Project_python_LocalEnvironment\LocalTest_Project\python.exe" scripts\run_nanjing_training.py
```

## 验证GPU是否正常工作

### 快速检查脚本
```bash
# 运行环境检查
"E:\Local_Project_Management_Platform\Project_python_LocalEnvironment\LocalTest_Project\python.exe" -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

### 预期输出
```
CUDA可用: True
GPU: NVIDIA GeForce RTX 3050 Laptop GPU
```

## 配置文件说明

### `config/model_config.json`
```json
{
  "core": {
    "device": "cuda",  // 关键配置: 指定使用GPU
    "seed": 42,
    "output_dir": "outputs"
  },
  "data": {
    "batch_size": 32,  // 根据GPU内存调整
    "sequence_length": 24
  }
}
```

### `config/environment_config.json`
```json
{
  "cuda": {
    "available": true,
    "device_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
    "cuda_version": "11.8",
    "torch_cuda_version": "11.8"
  },
  "training": {
    "default_device": "cuda",
    "fallback_device": "cpu"
  }
}
```

## GPU内存优化建议

### 1. 根据GPU内存调整批次大小
- **4GB GPU**: 建议 `batch_size: 16-32`
- **8GB+ GPU**: 可尝试 `batch_size: 32-64`

### 2. 启用混合精度训练 (已在配置中启用)
```json
{
  "gpu_optimization": {
    "mixed_precision": true,
    "tensor_cores": true
  }
}
```

### 3. 监控GPU使用
在训练过程中，可运行以下命令监控GPU:
```bash
nvidia-smi
```

## 故障排除

### 问题1: CUDA不可用
**症状**: `torch.cuda.is_available()` 返回 `False`
**解决方案**:
1. 检查NVIDIA驱动版本
2. 确认安装了支持CUDA的PyTorch版本
3. 验证CUDA Toolkit安装

### 问题2: GPU内存不足
**症状**: `CUDA out of memory` 错误
**解决方案**:
1. 减小 `batch_size`
2. 启用梯度累积
3. 使用更小的模型

### 问题3: 训练速度慢
**解决方案**:
1. 确保 `mixed_precision: true`
2. 检查 `cudnn_benchmark: true`
3. 使用 `num_workers: 0` (Windows下推荐)

## 性能预期

基于当前配置 (RTX 3050 4GB):
- **训练速度**: 比CPU快 5-10倍
- **内存使用**: ~2-3GB (32批次大小)
- **训练时间**: 100轮约 10-20分钟

## 注意事项

1. **显存管理**: 训练过程中会动态分配显存
2. **温度监控**: 长时间训练注意GPU温度
3. **自动回退**: 如果GPU不可用，会自动回退到CPU
4. **检查点**: 定期保存检查点，防止训练中断

## 技术支持

如果遇到GPU训练问题:
1. 检查上述故障排除步骤
2. 运行环境检查脚本
3. 查看训练日志中的设备信息

---
*最后更新: 2025-03-12*
*配置已验证: ✅ 通过*