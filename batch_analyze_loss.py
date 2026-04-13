"""
批量分析所有训练日志脚本

用法:
    python batch_analyze_loss.py [--directory DIR] [--output_dir OUTPUT_DIR]
    
例如:
    python batch_analyze_loss.py
    python batch_analyze_loss.py --directory ./saved_models/usb_cv/
    python batch_analyze_loss.py --directory ./saved_models/usb_cv/ --output_dir ./loss_analysis_results/
"""

import argparse
import os
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FLOAT_PATTERN = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _extract_metric(line: str, key: str):
    """从日志行中提取指定 key 对应的浮点数值。"""
    import re

    match = re.search(rf"{re.escape(key)}:\s*({FLOAT_PATTERN})", line)
    return float(match.group(1)) if match else None


def parse_log_file(log_path: str) -> pd.DataFrame:
    """解析训练日志文件 (与 analyze_loss.py 中的函数相同)
    
    Args:
        log_path: 日志文件路径
        
    Returns:
        包含训练数据的DataFrame
    """
    import re
    
    data = {
        'iteration': [],
        'train_sup_loss': [],
        'train_unsup_loss': [],
        'train_total_loss': [],
        'eval_loss': [],
        'eval_top1_acc': [],
        'lr': [],
        'timestamp': []
    }
    
    iter_pattern = r'(\d+)\s+iteration'
    timestamp_pattern = r'\[([\d\-\s:,]+)\]'
    
    with open(log_path, 'r') as f:
        current_time = None
        for line in f:
            time_match = re.search(timestamp_pattern, line)
            if time_match:
                current_time = time_match.group(1)
            
            if 'iteration' in line and 'train/sup_loss' in line and 'train/total_loss' in line:
                iter_match = re.search(iter_pattern, line)
                if iter_match:
                    iteration = int(iter_match.group(1))
                    sup_loss = _extract_metric(line, 'train/sup_loss')
                    unsup_loss = _extract_metric(line, 'train/unsup_loss')
                    total_loss = _extract_metric(line, 'train/total_loss')
                    lr = _extract_metric(line, 'lr')

                    if sup_loss is not None and unsup_loss is not None and total_loss is not None:
                        data['iteration'].append(iteration)
                        data['train_sup_loss'].append(sup_loss)
                        data['train_unsup_loss'].append(unsup_loss)
                        data['train_total_loss'].append(total_loss)
                        data['eval_loss'].append(np.nan)
                        data['eval_top1_acc'].append(np.nan)
                        data['lr'].append(np.nan if lr is None else lr)
                        data['timestamp'].append(current_time)

            if 'iteration' in line and 'eval/loss' in line and ('eval/top-1-acc' in line or 'eval/top1-acc' in line):
                iter_match = re.search(iter_pattern, line)
                if iter_match:
                    iteration = int(iter_match.group(1))
                    eval_loss = _extract_metric(line, 'eval/loss')
                    top1_acc = _extract_metric(line, 'eval/top-1-acc')
                    if top1_acc is None:
                        top1_acc = _extract_metric(line, 'eval/top1-acc')

                    if eval_loss is not None and top1_acc is not None:
                        updated = False
                        for i in range(len(data['iteration']) - 1, -1, -1):
                            if data['iteration'][i] == iteration and pd.isna(data['eval_loss'][i]):
                                data['eval_loss'][i] = eval_loss
                                data['eval_top1_acc'][i] = top1_acc
                                updated = True
                                break

                        if not updated:
                            data['iteration'].append(iteration)
                            data['train_sup_loss'].append(np.nan)
                            data['train_unsup_loss'].append(np.nan)
                            data['train_total_loss'].append(np.nan)
                            data['eval_loss'].append(eval_loss)
                            data['eval_top1_acc'].append(top1_acc)
                            data['lr'].append(np.nan)
                            data['timestamp'].append(current_time)
    
    return pd.DataFrame(data)


def find_log_files(directory: str) -> Dict[str, str]:
    """在目录中查找所有 log.txt 文件
    
    Args:
        directory: 搜索目录
        
    Returns:
        {model_name: log_path} 字典
    """
    log_files = {}
    
    if not os.path.isdir(directory):
        print(f"警告: 目录不存在: {directory}")
        return log_files
    
    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        if os.path.isdir(item_path):
            log_path = os.path.join(item_path, 'log.txt')
            if os.path.exists(log_path):
                log_files[item] = log_path
    
    return log_files


def plot_single_model(df: pd.DataFrame, model_name: str, output_path: str = None):
    """为单个模型绘制损失曲线
    
    Args:
        df: 训练数据
        model_name: 模型名称
        output_path: 输出路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Training Loss Analysis - {model_name}', fontsize=16, fontweight='bold')
    
    train_data = df[df['train_total_loss'].notna()].copy()
    eval_data = df[df['eval_loss'].notna()].copy()
    
    # 总损失
    ax = axes[0, 0]
    ax.plot(train_data['iteration'], train_data['train_total_loss'], 'b-', label='Total Loss', linewidth=1.5, alpha=0.7)
    if len(eval_data) > 0:
        ax.plot(eval_data['iteration'], eval_data['eval_loss'], 'r-o', label='Eval Loss', linewidth=1.5, markersize=4, alpha=0.7)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_title('Total Loss vs Eval Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 有监督/无监督损失
    ax = axes[0, 1]
    ax.plot(train_data['iteration'], train_data['train_sup_loss'], 'g-', label='Supervised Loss', linewidth=1.5, alpha=0.7)
    ax.plot(train_data['iteration'], train_data['train_unsup_loss'], 'orange', label='Unsupervised Loss', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss')
    ax.set_title('Supervised vs Unsupervised Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 准确率
    ax = axes[1, 0]
    if len(eval_data) > 0:
        ax.plot(eval_data['iteration'], eval_data['eval_top1_acc'], 'purple', marker='o', linewidth=2, markersize=5)
        max_acc = eval_data['eval_top1_acc'].max()
        max_iter = eval_data.loc[eval_data['eval_top1_acc'].idxmax(), 'iteration']
        ax.annotate(f'Max: {max_acc:.4f}', xy=(max_iter, max_acc), xytext=(10, 10), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Accuracy')
    ax.set_title('Evaluation Top-1 Accuracy')
    ax.grid(True, alpha=0.3)
    
    # 学习率
    ax = axes[1, 1]
    ax.plot(train_data['iteration'], train_data['lr'], 'brown', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    plt.close()


def get_model_stats(df: pd.DataFrame) -> Dict:
    """提取模型统计信息
    
    Args:
        df: 训练数据
        
    Returns:
        统计字典
    """
    train_data = df[df['train_total_loss'].notna()].copy()
    eval_data = df[df['eval_loss'].notna()].copy()
    
    stats = {
        'total_iterations': int(train_data['iteration'].max()) if len(train_data) > 0 else 0,
        'train_records': len(train_data),
        'eval_records': len(eval_data),
        'initial_sup_loss': float(train_data['train_sup_loss'].iloc[0]) if len(train_data) > 0 else None,
        'final_sup_loss': float(train_data['train_sup_loss'].iloc[-1]) if len(train_data) > 0 else None,
        'min_sup_loss': float(train_data['train_sup_loss'].min()) if len(train_data) > 0 else None,
        'best_eval_acc': float(eval_data['eval_top1_acc'].max()) if len(eval_data) > 0 else None,
        'best_eval_acc_iter': int(eval_data.loc[eval_data['eval_top1_acc'].idxmax(), 'iteration']) if len(eval_data) > 0 else None,
    }
    
    return stats


def print_summary_table(models_stats: Dict[str, Dict]):
    """打印总结表格
    
    Args:
        models_stats: {model_name: stats_dict}
    """
    print("\n" + "="*100)
    print("模型分析总结")
    print("="*100)
    print(f"{'模型名称':<40} {'迭代数':<10} {'最佳准确率':<12} {'最终损失':<12} {'最小损失':<12}")
    print("-"*100)
    
    for model_name, stats in sorted(models_stats.items()):
        best_acc = f"{stats['best_eval_acc']:.4f}" if stats['best_eval_acc'] is not None else "N/A"
        final_loss = f"{stats['final_sup_loss']:.6f}" if stats['final_sup_loss'] is not None else "N/A"
        min_loss = f"{stats['min_sup_loss']:.6f}" if stats['min_sup_loss'] is not None else "N/A"
        
        print(f"{model_name:<40} {stats['total_iterations']:<10} {best_acc:<12} {final_loss:<12} {min_loss:<12}")
    
    print("="*100 + "\n")


def main():
    parser = argparse.ArgumentParser(description='批量分析训练日志')
    parser.add_argument('--directory', type=str, default='./saved_models/usb_cv/', 
                       help='包含模型的目录路径')
    parser.add_argument('--output_dir', type=str, default=None, 
                       help='分析结果输出目录 (默认为当前目录)')
    parser.add_argument('--summary', action='store_true', default=True,
                       help='显示汇总统计表')
    
    args = parser.parse_args()
    
    # 查找日志文件
    print(f"🔍 在 {args.directory} 中搜索日志文件...")
    log_files = find_log_files(args.directory)
    
    if not log_files:
        print(f"⚠️ 未找到任何日志文件")
        return
    
    print(f"✓ 找到 {len(log_files)} 个模型的日志文件\n")
    
    # 创建输出目录
    output_dir = args.output_dir or args.directory
    os.makedirs(output_dir, exist_ok=True)
    
    # 分析每个模型
    models_stats = {}
    
    for model_name, log_path in sorted(log_files.items()):
        print(f"📊 分析 {model_name}...", end=' ', flush=True)
        
        try:
            df = parse_log_file(log_path)
            
            if df.empty:
                print("⚠️ 无数据")
                continue
            
            # 生成图表
            output_path = os.path.join(output_dir, f"{model_name}_loss_analysis.png")
            plot_single_model(df, model_name, output_path)
            
            # 收集统计信息
            stats = get_model_stats(df)
            models_stats[model_name] = stats
            
            print(f"✓ (准确率: {stats['best_eval_acc']:.4f})" if stats['best_eval_acc'] is not None else "✓")
        
        except Exception as e:
            print(f"✗ 错误: {e}")
    
    # 打印汇总
    if models_stats and args.summary:
        print_summary_table(models_stats)
    
    print(f"✓ 批量分析完成! 结果已保存到: {output_dir}")


if __name__ == '__main__':
    main()
