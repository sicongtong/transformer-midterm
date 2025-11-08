import torch
import random
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

def set_seed(seed):
    """设置随机种子以确保结果可重现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def save_checkpoint(model, optimizer, scheduler, epoch, loss, path):
    """保存模型检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
    }, path)

def load_checkpoint(model, optimizer, scheduler, path):
    """加载模型检查点"""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']

def plot_training_curves(train_losses, val_losses, save_path):
    """绘制训练和验证损失曲线（修复字体问题）"""
    # 设置matplotlib使用英文字体，避免中文警告
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def plot_ppl_curves(train_ppls, val_ppls, save_path):
    """绘制训练和验证困惑度曲线"""
    # 设置matplotlib使用英文字体
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_ppls, 'b-', label='Training PPL')
    plt.plot(val_ppls, 'r-', label='Validation PPL')
    plt.xlabel('Epoch')
    plt.ylabel('Perplexity')
    plt.title('Training and Validation Perplexity')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.semilogy(train_ppls, 'b-', label='Training PPL (log)')
    plt.semilogy(val_ppls, 'r-', label='Validation PPL (log)')
    plt.xlabel('Epoch')
    plt.ylabel('Perplexity (log scale)')
    plt.title('Perplexity Curves (Log Scale)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_comprehensive_training_curves(train_losses, val_losses, train_ppls, val_ppls, save_dir):
    """绘制完整的训练曲线，包括损失和困惑度"""
    # 设置matplotlib使用英文字体
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 损失曲线
    ax1.plot(train_losses, 'b-', label='Training Loss')
    ax1.plot(val_losses, 'r-', label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # 损失曲线（对数坐标）
    ax2.semilogy(train_losses, 'b-', label='Training Loss (log)')
    ax2.semilogy(val_losses, 'r-', label='Validation Loss (log)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss (log scale)')
    ax2.set_title('Loss Curves (Log Scale)')
    ax2.legend()
    ax2.grid(True)
    
    # 困惑度曲线
    ax3.plot(train_ppls, 'b-', label='Training PPL')
    ax3.plot(val_ppls, 'r-', label='Validation PPL')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Perplexity')
    ax3.set_title('Training and Validation Perplexity')
    ax3.legend()
    ax3.grid(True)
    
    # 困惑度曲线（对数坐标）
    ax4.semilogy(train_ppls, 'b-', label='Training PPL (log)')
    ax4.semilogy(val_ppls, 'r-', label='Validation PPL (log)')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Perplexity (log scale)')
    ax4.set_title('Perplexity Curves (Log Scale)')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comprehensive_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

class LearningRateScheduler:
    """Transformer学习率调度器（带预热，支持状态保存）"""
    def __init__(self, d_model, warmup_steps):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.step_num = 0  # 记录当前步数（需要保存的状态）
        
    def get_lr(self):
        """获取当前学习率并自动递增步数"""
        self.step_num += 1
        return self.d_model ** -0.5 * min(
            self.step_num ** -0.5, 
            self.step_num * self.warmup_steps ** -1.5
        )
    
    def state_dict(self):
        """返回需要保存的状态字典"""
        return {
            'd_model': self.d_model,
            'warmup_steps': self.warmup_steps,
            'step_num': self.step_num  # 保存当前步数，确保恢复训练时步数连续
        }
    
    def load_state_dict(self, state_dict):
        """从状态字典加载参数"""
        self.d_model = state_dict['d_model']
        self.warmup_steps = state_dict['warmup_steps']
        self.step_num = state_dict['step_num']  # 恢复步数