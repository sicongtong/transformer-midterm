import os
import yaml
import torch
import torch.nn as nn
import time
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from model import (
    Transformer, TokenEmbedding, PositionalEncoding, 
    MultiHeadAttention, PositionWiseFFN,
    TransformerEncoderLayer, TransformerDecoderLayer
)
from data_loader import get_data_loaders
from utils import set_seed, save_checkpoint, LearningRateScheduler
from train import load_config


# ---------------------------
# 消融实验模型定义（复用现有组件）
# ---------------------------

class AblationTransformerBase(Transformer):
    """消融实验基类，复用原始Transformer的大部分组件"""
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, 
                 d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 2, num_decoder_layers: int = 2,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 max_seq_length: int = 64, pad_idx: int = 0):
        super().__init__(
            src_vocab_size, tgt_vocab_size, d_model, nhead,
            num_encoder_layers, num_decoder_layers, dim_feedforward,
            dropout, max_seq_length, pad_idx
        )


class AblationNoPositionalEncoding(AblationTransformerBase):
    """消融实验：移除位置编码"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 移除位置编码层
        self.positional_encoding = None

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        # 不使用位置编码
        src_emb = self.src_embedding(src)
        for layer in self.encoder_layers:
            src_emb = layer(src_emb, src_mask)
        return src_emb

    def forward(self, src: torch.Tensor, tgt: torch.Tensor, 
                src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None, 
                memory_mask: torch.Tensor = None) -> tuple[torch.Tensor, dict]:
        memory = self.encode(src, src_mask)
        # 不使用位置编码
        decoder_output = self.tgt_embedding(tgt)
        final_attn_weights = None

        for i, layer in enumerate(self.decoder_layers):
            decoder_output, attn = layer(decoder_output, memory, tgt_mask, memory_mask)
            if i == len(self.decoder_layers) - 1:
                final_attn_weights = attn

        output = self.generator(decoder_output)
        return output, {'decoder_layer_final': final_attn_weights}


class AblationSingleHeadAttention(AblationTransformerBase):
    """消融实验：单头注意力"""
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, 
                 d_model: int = 128, nhead: int = 1,  # 强制单头
                 num_encoder_layers: int = 2, num_decoder_layers: int = 2,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 max_seq_length: int = 64, pad_idx: int = 0):
        # 确保nhead=1
        assert nhead == 1, "单头注意力实验必须设置nhead=1"
        super().__init__(
            src_vocab_size, tgt_vocab_size, d_model, nhead,
            num_encoder_layers, num_decoder_layers, dim_feedforward,
            dropout, max_seq_length, pad_idx
        )


class NoResidualEncoderLayer(nn.Module):
    """无残差连接的编码器层"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionWiseFFN(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        # 无残差连接：直接使用注意力输出
        attn_output, _ = self.self_attn(src, src, src, src_mask)
        src = self.norm1(self.dropout1(attn_output))  # 没有 + src
        
        # 无残差连接：直接使用FFN输出
        ffn_output = self.ffn(src)
        src = self.norm2(self.dropout2(ffn_output))  # 没有 + src
        
        return src


class NoResidualDecoderLayer(nn.Module):
    """无残差连接的解码器层"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionWiseFFN(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, 
                tgt_mask: torch.Tensor = None, memory_mask: torch.Tensor = None) -> tuple[torch.Tensor, dict]:
        # 无残差连接
        self_attn_output, self_attn_weights = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = self.norm1(self.dropout1(self_attn_output))  # 没有 + tgt

        # 无残差连接
        cross_attn_output, cross_attn_weights = self.cross_attn(tgt, memory, memory, memory_mask)
        tgt = self.norm2(self.dropout2(cross_attn_output))  # 没有 + tgt

        # 无残差连接
        ffn_output = self.ffn(tgt)
        tgt = self.norm3(self.dropout3(ffn_output))  # 没有 + tgt

        return tgt, {'self_attn': self_attn_weights, 'cross_attn': cross_attn_weights}


class AblationNoResidualConnection(AblationTransformerBase):
    """消融实验：移除残差连接"""
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, 
                 d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 2, num_decoder_layers: int = 2,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 max_seq_length: int = 64, pad_idx: int = 0):
        super().__init__(
            src_vocab_size, tgt_vocab_size, d_model, nhead,
            num_encoder_layers, num_decoder_layers, dim_feedforward,
            dropout, max_seq_length, pad_idx
        )
        
        # 替换编码器层为无残差版本
        self.encoder_layers = nn.ModuleList([
            NoResidualEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # 替换解码器层为无残差版本
        self.decoder_layers = nn.ModuleList([
            NoResidualDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_decoder_layers)
        ])


class NoLayerNormEncoderLayer(nn.Module):
    """无层归一化的编码器层"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionWiseFFN(d_model, dim_feedforward, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        # 有残差连接，无层归一化
        attn_output, _ = self.self_attn(src, src, src, src_mask)
        src = src + self.dropout1(attn_output)  # 有残差，无归一化
        
        # 有残差连接，无层归一化
        ffn_output = self.ffn(src)
        src = src + self.dropout2(ffn_output)  # 有残差，无归一化
        
        return src


class NoLayerNormDecoderLayer(nn.Module):
    """无层归一化的解码器层"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionWiseFFN(d_model, dim_feedforward, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, 
                tgt_mask: torch.Tensor = None, memory_mask: torch.Tensor = None) -> tuple[torch.Tensor, dict]:
        # 有残差连接，无层归一化
        self_attn_output, self_attn_weights = self.self_attn(tgt, tgt, tgt, tgt_mask)
        tgt = tgt + self.dropout1(self_attn_output)  # 有残差，无归一化

        # 有残差连接，无层归一化
        cross_attn_output, cross_attn_weights = self.cross_attn(tgt, memory, memory, memory_mask)
        tgt = tgt + self.dropout2(cross_attn_output)  # 有残差，无归一化

        # 有残差连接，无层归一化
        ffn_output = self.ffn(tgt)
        tgt = tgt + self.dropout3(ffn_output)  # 有残差，无归一化

        return tgt, {'self_attn': self_attn_weights, 'cross_attn': cross_attn_weights}


class AblationNoLayerNormalization(AblationTransformerBase):
    """消融实验：移除层归一化"""
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, 
                 d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 2, num_decoder_layers: int = 2,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 max_seq_length: int = 64, pad_idx: int = 0):
        super().__init__(
            src_vocab_size, tgt_vocab_size, d_model, nhead,
            num_encoder_layers, num_decoder_layers, dim_feedforward,
            dropout, max_seq_length, pad_idx
        )
        
        # 替换编码器层为无层归一化版本
        self.encoder_layers = nn.ModuleList([
            NoLayerNormEncoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # 替换解码器层为无层归一化版本
        self.decoder_layers = nn.ModuleList([
            NoLayerNormDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_decoder_layers)
        ])


# ---------------------------
# 消融实验训练器（复用现有训练逻辑）
# ---------------------------

class AblationTrainer:
    def __init__(self, config: dict, ablation_type: str):
        self.config = config
        self.ablation_type = ablation_type
        self.device = torch.device(
            config['system']['device'] if torch.cuda.is_available() else "cpu"
        )
        print(f"\n消融实验: {ablation_type}")
        print(f"使用设备: {self.device}")
        
        # 初始化随机种子
        set_seed(config['system']['seed'])
        
        # 创建保存目录
        self.save_dir = os.path.join(config['system']['save_dir'], f"ablation_{ablation_type}")
        self.log_dir = os.path.join(config['system']['log_dir'], f"ablation_{ablation_type}")
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 加载数据和分词器
        self.train_loader, self.val_loader, self.tokenizer, vocab_size = get_data_loaders(config)
        self.pad_idx = self.tokenizer.pad_token_id

        # 根据消融类型选择模型
        model_kwargs = {
            'src_vocab_size': vocab_size,
            'tgt_vocab_size': vocab_size,
            'd_model': config['model']['d_model'],
            'nhead': config['model']['nhead'],
            'num_encoder_layers': config['model']['num_encoder_layers'],
            'num_decoder_layers': config['model']['num_decoder_layers'],
            'dim_feedforward': config['model']['dim_feedforward'],
            'dropout': config['model']['dropout'],
            'max_seq_length': config['model']['max_seq_length'],
            'pad_idx': self.pad_idx
        }
        
        if ablation_type == "no_positional_encoding":
            self.model = AblationNoPositionalEncoding(**model_kwargs).to(self.device)
        elif ablation_type == "single_head_attention":
            # 对于单头注意力，需要确保nhead=1
            model_kwargs['nhead'] = 1
            self.model = AblationSingleHeadAttention(**model_kwargs).to(self.device)
        elif ablation_type == "no_residual_connection":
            self.model = AblationNoResidualConnection(**model_kwargs).to(self.device)
        elif ablation_type == "no_layer_normalization":
            self.model = AblationNoLayerNormalization(**model_kwargs).to(self.device)
        elif ablation_type == "baseline":
            # 基线模型（完整Transformer）
            self.model = Transformer(**model_kwargs).to(self.device)
        else:
            raise ValueError(f"未知的消融类型: {ablation_type}")
        
        # 初始化优化器、损失函数和调度器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            betas=(0.9, 0.98),
            eps=1e-9,
            weight_decay=config['training']['weight_decay']
        )
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)
        self.scheduler = LearningRateScheduler(
            d_model=config['model']['d_model'],
            warmup_steps=config['training']['warmup_steps']
        )
        
        # 训练日志记录
        self.train_losses = []
        self.val_losses = []
        self.train_ppls = []
        self.val_ppls = []
        
        print(f"模型参数数量: {sum(p.numel() for p in self.model.parameters()):,}")

    def train_epoch(self, epoch: int) -> tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_tokens = 0
        
        progress_bar = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc=f'{self.ablation_type} - 第 {epoch} 轮训练'
        )
        
        for batch_idx, batch in progress_bar:
            # 加载数据
            source = batch.src_ids.to(self.device)
            tgt_in = batch.tgt_in_ids.to(self.device)
            tgt_out = batch.tgt_out_ids.to(self.device)

            # 生成掩码
            src_mask, tgt_mask, memory_mask = self.model.create_masks(source, tgt_in)

            # 前向传播
            self.optimizer.zero_grad()
            output, _ = self.model(
                src=source,
                tgt=tgt_in,
                src_mask=src_mask,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask
            )

            # 计算损失
            loss = self.criterion(
                output.reshape(-1, output.size(-1)),
                tgt_out.reshape(-1)
            )
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['training']['gradient_clip']
            )
            
            # 调整学习率
            current_lr = self.scheduler.get_lr()
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = current_lr
            
            self.optimizer.step()
            
            # 累计损失
            non_pad_tokens = (tgt_out != self.pad_idx).sum().item()
            total_loss += loss.item() * non_pad_tokens
            total_tokens += non_pad_tokens
            
            # 更新进度条
            batch_ppl = math.exp(min(loss.item(), 20))
            progress_bar.set_postfix({
                '损失': f'{loss.item():.4f}',
                '学习率': f'{current_lr:.6f}',
                'PPL': f'{batch_ppl:.2f}'
            })
        
        # 计算平均损失和PPL
        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
        avg_ppl = math.exp(min(avg_loss, 20)) if avg_loss != 0 else float('inf')
        
        return avg_loss, avg_ppl

    def validate(self) -> tuple[float, float]:
        """验证"""
        if len(self.val_loader) == 0:
            return 0.0, float('inf')
        
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                source = batch.src_ids.to(self.device)
                tgt_in = batch.tgt_in_ids.to(self.device)
                tgt_out = batch.tgt_out_ids.to(self.device)
                
                src_mask, tgt_mask, memory_mask = self.model.create_masks(source, tgt_in)
                
                output = self.model(
                    src=source,
                    tgt=tgt_in,
                    src_mask=src_mask,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask
                )[0]
                
                loss = self.criterion(
                    output.reshape(-1, output.size(-1)),
                    tgt_out.reshape(-1)
                )
                
                non_pad_tokens = (tgt_out != self.pad_idx).sum().item()
                total_loss += loss.item() * non_pad_tokens
                total_tokens += non_pad_tokens
        
        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
        avg_ppl = math.exp(min(avg_loss, 20)) if avg_loss != 0 else float('inf')
        
        return avg_loss, avg_ppl

    def train(self) -> dict:
        """完整训练流程"""
        best_val_loss = float('inf')
        best_val_ppl = float('inf')
        
        for epoch in range(1, self.config['training']['epochs'] + 1):
            start_time = time.time()
            
            # 训练与验证
            train_loss, train_ppl = self.train_epoch(epoch)
            val_loss, val_ppl = self.validate()
            
            # 记录指标
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_ppls.append(train_ppl)
            self.val_ppls.append(val_ppl)
            
            # 打印结果
            epoch_time = time.time() - start_time
            print(f"{self.ablation_type} - 第 {epoch} 轮: "
                  f"训练损失={train_loss:.4f}, "
                  f"验证损失={val_loss:.4f}, "
                  f"训练PPL={train_ppl:.2f}, "
                  f"验证PPL={val_ppl:.2f}, "
                  f"耗时={epoch_time:.2f}秒")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_ppl = val_ppl
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    loss=val_loss,
                    path=os.path.join(self.save_dir, 'best_model.pth')
                )
        
        # 返回最终结果
        return {
            'ablation_type': self.ablation_type,
            'final_train_loss': self.train_losses[-1],
            'final_val_loss': self.val_losses[-1],
            'final_train_ppl': self.train_ppls[-1],
            'final_val_ppl': self.val_ppls[-1],
            'best_val_loss': best_val_loss,
            'best_val_ppl': best_val_ppl,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_ppls': self.train_ppls,
            'val_ppls': self.val_ppls
        }


# ---------------------------
# 消融实验主函数
# ---------------------------

def run_ablation_experiments():
    """运行所有消融实验"""
    # 加载配置
    config = load_config('configs/base.yaml')
    
    # 消融实验列表（包含基线模型）
    ablation_types = [
        "baseline",                  # 基线模型（完整Transformer）
        "no_positional_encoding",    # 移除位置编码
        "single_head_attention",     # 单头注意力
        "no_residual_connection",    # 移除残差连接
        "no_layer_normalization"     # 移除层归一化
    ]
    
    # 运行所有消融实验
    results = {}
    
    for ablation_type in ablation_types:
        print(f"\n{'='*60}")
        print(f"开始消融实验: {ablation_type}")
        print(f"{'='*60}")
        
        try:
            trainer = AblationTrainer(config, ablation_type)
            result = trainer.train()
            results[ablation_type] = result
            print(f"消融实验 {ablation_type} 完成!")
        except Exception as e:
            print(f"消融实验 {ablation_type} 失败: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 分析并比较结果
    analyze_ablation_results(results)
    
    return results


def analyze_ablation_results(results):
    """分析消融实验结果并生成比较图表"""
    if not results:
        print("没有可用的实验结果")
        return
    
    # 创建比较图表
    plt.figure(figsize=(16, 12))
    
    # 颜色映射
    colors = {'baseline': 'blue', 'no_positional_encoding': 'red', 
              'single_head_attention': 'green', 'no_residual_connection': 'orange',
              'no_layer_normalization': 'purple'}
    
    # 1. 最终验证损失比较
    plt.subplot(2, 2, 1)
    ablation_names = list(results.keys())
    final_val_losses = [results[name]['final_val_loss'] for name in ablation_names]
    
    bar_colors = [colors.get(name, 'gray') for name in ablation_names]
    bars = plt.bar(ablation_names, final_val_losses, color=bar_colors)
    plt.title('Final Validation Loss Comparison')
    plt.ylabel('Loss')
    plt.xticks(rotation=45)
    
    # 在柱状图上添加数值标签
    for bar, value in zip(bars, final_val_losses):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontsize=8)
    
    # 2. 最终验证困惑度比较
    plt.subplot(2, 2, 2)
    final_val_ppls = [results[name]['final_val_ppl'] for name in ablation_names]
    
    bars = plt.bar(ablation_names, final_val_ppls, color=bar_colors)
    plt.title('Final Validation PPL Comparison')
    plt.ylabel('Perplexity')
    plt.xticks(rotation=45)
    
    for bar, value in zip(bars, final_val_ppls):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
                f'{value:.1f}', ha='center', va='bottom', fontsize=8)
    
    # 3. 训练损失曲线比较
    plt.subplot(2, 2, 3)
    for name in ablation_names:
        plt.plot(results[name]['train_losses'], label=name, color=colors.get(name, 'gray'))
    plt.title('Training Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # 4. 验证损失曲线比较
    plt.subplot(2, 2, 4)
    for name in ablation_names:
        plt.plot(results[name]['val_losses'], label=name, color=colors.get(name, 'gray'))
    plt.title('Validation Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('ablation_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 打印详细结果
    print("\n" + "="*80)
    print("消融实验最终结果比较")
    print("="*80)
    
    baseline_result = results.get('baseline', {})
    baseline_val_loss = baseline_result.get('final_val_loss', float('inf'))
    baseline_val_ppl = baseline_result.get('final_val_ppl', float('inf'))
    
    for ablation_type in ablation_names:
        result = results[ablation_type]
        val_loss = result['final_val_loss']
        val_ppl = result['final_val_ppl']
        
        # 计算相对于基线的性能下降
        if ablation_type != 'baseline' and baseline_val_loss != float('inf'):
            loss_increase = ((val_loss - baseline_val_loss) / baseline_val_loss) * 100
            ppl_increase = ((val_ppl - baseline_val_ppl) / baseline_val_ppl) * 100
        else:
            loss_increase = 0.0
            ppl_increase = 0.0
        
        print(f"\n{ablation_type}:")
        print(f"  最终验证损失: {val_loss:.4f} ({loss_increase:+.1f}%)")
        print(f"  最终验证PPL: {val_ppl:.2f} ({ppl_increase:+.1f}%)")
        print(f"  最佳验证损失: {result['best_val_loss']:.4f}")
        print(f"  最佳验证PPL: {result['best_val_ppl']:.2f}")
    
    # 保存结果到文件
    import json
    with open('ablation_results.json', 'w') as f:
        # 转换numpy数组为列表以便JSON序列化
        serializable_results = {}
        for key, value in results.items():
            serializable_results[key] = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v) 
                for k, v in value.items()
            }
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n结果已保存到: ablation_results.json")
    print(f"比较图表已保存到: ablation_comparison.png")


if __name__ == '__main__':
    # 解决tokenizers并行化警告
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # 运行消融实验
    results = run_ablation_experiments()