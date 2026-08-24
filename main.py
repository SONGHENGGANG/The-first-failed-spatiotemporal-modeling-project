"""
太阳能时间滞后分析 - 简化版主程序
"""

import argparse
import json
from src.trainer import Trainer


def main():
    """主函数"""
    print("="*60)
    print("太阳能时间滞后分析 - 简化版")
    print("="*60)
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='太阳能时间滞后分析')
    parser.add_argument('--config', type=str, default='config/model_config.json',
                       help='配置文件路径')
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'predict', 'test'],
                       help='运行模式')
    parser.add_argument('--data', type=str,
                       help='预测数据路径（predict模式时使用）')
    
    args = parser.parse_args()
    
    # 根据模式执行
    if args.mode == 'train':
        print("训练模式")
        trainer = Trainer(args.config)
        trainer.train()
        
    elif args.mode == 'predict':
        print("预测模式")
        # 这里可以添加预测逻辑
        print("预测功能待实现")
        
    elif args.mode == 'test':
        print("测试模式")
        # 测试配置加载
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
        print(f"配置加载成功: {args.config}")
        print(f"设备: {config['core']['device']}")
        print(f"城市: {config['data']['cities']}")
    
    print("\n程序执行完成!")


if __name__ == "__main__":
    main()

