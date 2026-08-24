"""
进度条工具
提供统一的进度条接口
"""

import sys
import time
from typing import Optional, Dict, Any

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("提示: 安装tqdm库可获得更好的进度条显示: pip install tqdm")


class ProgressBar:
    """进度条包装器"""
    
    def __init__(self, 
                 total: int, 
                 desc: str = "进度",
                 unit: str = "item",
                 use_tqdm: Optional[bool] = None):
        """
        初始化进度条
        
        参数:
        - total: 总数量
        - desc: 描述文本
        - unit: 单位
        - use_tqdm: 是否使用tqdm，None则自动检测
        """
        self.total = total
        self.desc = desc
        self.unit = unit
        self.current = 0
        self.start_time = time.time()
        self.postfix = {}
        
        # 决定使用哪个实现
        if use_tqdm is None:
            self.use_tqdm = TQDM_AVAILABLE
        else:
            self.use_tqdm = use_tqdm
        
        if self.use_tqdm:
            self._tqdm_bar = tqdm(total=total, desc=desc, unit=unit)
        else:
            self._tqdm_bar = None
            self._last_print_time = 0
            self._print_interval = 0.5  # 秒
    
    def update(self, n: int = 1, postfix: Optional[Dict[str, Any]] = None):
        """
        更新进度条
        
        参数:
        - n: 增加的数量
        - postfix: 附加信息字典
        """
        self.current += n
        
        if postfix:
            self.postfix.update(postfix)
        
        if self.use_tqdm:
            self._tqdm_bar.update(n)
            if self.postfix:
                self._tqdm_bar.set_postfix(self.postfix, refresh=False)
        else:
            self._print_simple_progress()
    
    def set_postfix(self, postfix: Dict[str, Any], refresh: bool = False):
        """
        设置附加信息
        
        参数:
        - postfix: 附加信息字典
        - refresh: 是否立即刷新
        """
        self.postfix = postfix
        
        if self.use_tqdm:
            self._tqdm_bar.set_postfix(postfix, refresh=refresh)
        elif refresh:
            self._print_simple_progress()
    
    def _print_simple_progress(self):
        """打印简单进度条"""
        current_time = time.time()
        
        # 避免打印太频繁
        if current_time - self._last_print_time < self._print_interval and self.current < self.total:
            return
        
        self._last_print_time = current_time
        
        # 计算进度
        progress = self.current / self.total
        percent = progress * 100
        
        # 计算ETA
        elapsed = current_time - self.start_time
        if self.current > 0:
            eta = (elapsed / self.current) * (self.total - self.current)
        else:
            eta = 0
        
        # 构建输出
        bar_length = 40
        filled_length = int(bar_length * progress)
        bar = '=' * filled_length + '-' * (bar_length - filled_length)
        
        output = f"\r{self.desc} [{bar}] {percent:.1f}% ({self.current}/{self.total})"
        
        # 添加附加信息
        if self.postfix:
            postfix_str = " | ".join([f"{k}: {v}" for k, v in self.postfix.items()])
            output += f" | {postfix_str}"
        
        # 添加ETA
        if eta > 0:
            output += f" | ETA: {self._format_time(eta)}"
        
        # 清除行并打印
        sys.stdout.write(output)
        sys.stdout.flush()
        
        # 完成时换行
        if self.current >= self.total:
            print()
    
    def _format_time(self, seconds: float) -> str:
        """格式化时间"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = seconds / 3600
            return f"{hours:.1f}h"
    
    def close(self):
        """关闭进度条"""
        if self.use_tqdm:
            self._tqdm_bar.close()
        elif self.current < self.total:
            # 完成简单进度条
            self.current = self.total
            self._print_simple_progress()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def create_progress_bar(total: int, desc: str = "进度", unit: str = "item") -> ProgressBar:
    """
    创建进度条的便捷函数
    
    参数:
    - total: 总数量
    - desc: 描述
    - unit: 单位
    
    返回:
    - ProgressBar实例
    """
    return ProgressBar(total, desc, unit)


if __name__ == "__main__":
    # 测试进度条
    print("测试进度条...")
    
    # 测试1: 简单进度条
    print("\n1. 简单进度条:")
    with create_progress_bar(100, "测试进度", "项") as bar:
        for i in range(100):
            time.sleep(0.02)
            bar.update(1, postfix={"当前": i + 1})
    
    # 测试2: 带更多信息
    print("\n2. 带附加信息的进度条:")
    with create_progress_bar(50, "处理数据", "样本") as bar:
        for i in range(50):
            time.sleep(0.03)
            loss = 1.0 / (i + 1)
            accuracy = 0.5 + 0.5 * i / 50
            bar.update(1, postfix={"损失": f"{loss:.4f}", "准确率": f"{accuracy:.2%}"})
    
    print("\n进度条测试完成!")