import torch
import torch.nn as nn
from torch.optim import AdamW
import torch.nn.functional as F
import yaml
import time
import os
import math
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import Transformer  # 假设已优化模型代码
from data_loader import get_data_loaders  # 已提供的数据加载代码
from utils import set_seed, save_checkpoint, plot_training_curves, LearningRateScheduler  # 假设utils模块存在


def load_config(config_path: str) -> dict:
    """加载并验证配置文件，确保数值类型正确"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 模型配置
    config['model']['d_model'] = int(config['model']['d_model'])
    config['model']['nhead'] = int(config['model']['nhead'])
    config['model']['num_encoder_layers'] = int(config['model']['num_encoder_layers'])
    config['model']['num_decoder_layers'] = int(config['model']['num_decoder_layers'])
    config['model']['dim_feedforward'] = int(config['model']['dim_feedforward'])
    config['model']['dropout'] = float(config['model']['dropout'])
    config['model']['max_seq_length'] = int(config['model']['max_seq_length'])
    config['model']['max_src_len'] = int(config['model']['max_src_len'])
    config['model']['max_tgt_len'] = int(config['model']['max_tgt_len'])
    config['model']['vocab_size'] = int(config['model']['vocab_size'])
    
    # 训练配置
    config['training']['batch_size'] = int(config['training']['batch_size'])
    config['training']['epochs'] = int(config['training']['epochs'])
    config['training']['learning_rate'] = float(config['training']['learning_rate'])
    config['training']['weight_decay'] = float(config['training']['weight_decay'])
    config['training']['gradient_clip'] = float(config['training']['gradient_clip'])
    config['training']['warmup_steps'] = int(config['training']['warmup_steps'])
    
    # 系统配置
    config['system']['seed'] = int(config['system']['seed'])
    config['system']['device'] = config['system'].get('device', 'cuda')
    
    return config


class Trainer:
    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device(
            config['system']['device'] if torch.cuda.is_available() else "cpu"
        )
        print(f"使用设备: {self.device}")
        
        # 初始化随机种子
        set_seed(config['system']['seed'])
        
        # 创建保存目录
        self.save_dir = config['system']['save_dir']
        self.log_dir = config['system']['log_dir']
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 加载数据和分词器（注意：get_data_loaders返回顺序调整为tokenizer在前）
        self.train_loader, self.val_loader, self.tokenizer, vocab_size = get_data_loaders(config)
        self.pad_idx = self.tokenizer.pad_token_id

        # 数据检查：使用TranslationBatch的属性访问（点语法）
        # for batch in self.train_loader:
        #     # 源序列token（src_ids）和目标序列token（tgt_out_ids用于损失计算）
        #     source = batch.src_ids[0]  # 取第一个样本的源序列
        #     target = batch.tgt_out_ids[0]  # 取第一个样本的目标序列（用于损失）
        #     print("源序列token:", source.tolist())
        #     print("目标序列token:", target.tolist())
        #     # 原始文本（数据集保留的src_text和tgt_text属性）
        #     print("源文本:", batch.src_text[0])
        #     print("目标文本:", batch.tgt_text[0])
        #     break  # 只检查第一个样本
        
        # 初始化模型（传入pad_idx用于掩码生成）
        self.model = Transformer(
            src_vocab_size=vocab_size,
            tgt_vocab_size=vocab_size,
            d_model=config['model']['d_model'],
            nhead=config['model']['nhead'],
            num_encoder_layers=config['model']['num_encoder_layers'],
            num_decoder_layers=config['model']['num_decoder_layers'],
            dim_feedforward=config['model']['dim_feedforward'],
            dropout=config['model']['dropout'],
            max_seq_length=config['model']['max_seq_length'],
            pad_idx=self.pad_idx
        ).to(self.device)
        
        # 初始化优化器、损失函数和调度器
        self.optimizer = AdamW(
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
        print(f"训练集批次: {len(self.train_loader)}, 验证集批次: {len(self.val_loader)}")

    def train_epoch(self, epoch: int) -> tuple[float, float]:
        """训练一个epoch并返回平均损失和困惑度"""
        self.model.train()
        total_loss = 0.0
        total_tokens = 0
        
        # 计算当前epoch的起始步数
        total_batches = len(self.train_loader)
        start_step = (epoch - 1) * total_batches
        
        progress_bar = tqdm(
            enumerate(self.train_loader),
            total=total_batches,
            desc=f'第 {epoch} 轮训练'
        )
        
        for batch_idx, batch in progress_bar:
            # 1. 加载当前批次数据
            source = batch.src_ids.to(self.device)
            tgt_in = batch.tgt_in_ids.to(self.device)
            tgt_out = batch.tgt_out_ids.to(self.device)

            # 2. 动态生成掩码（直接调用修正后的create_masks）
            src_mask, tgt_mask, memory_mask = self.model.create_masks(source, tgt_in)

            # 3. 前向传播
            self.optimizer.zero_grad()
            output, attn_weights = self.model(
                src=source,
                tgt=tgt_in,
                src_mask=src_mask,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask
            )

            # 取解码器最后一层的自注意力权重（假设返回的是最后一层）
            # 形状：[batch_size, nhead, tgt_seq_len, tgt_seq_len]
            decoder_self_attn = attn_weights['decoder_layer_final']['self_attn']

            # 取第一个样本、第一个注意力头的权重
            # sample_idx = 0
            # head_idx = 0
            # attn = decoder_self_attn[sample_idx, head_idx].cpu().detach().numpy()  # [tgt_seq_len, tgt_seq_len]
            # tgt_mask_np = tgt_mask[sample_idx, 0].cpu().detach().numpy()  # [tgt_seq_len, tgt_seq_len]

            # 打印目标掩码（-inf 表示被屏蔽）和对应位置的注意力权重
            # print("目标掩码（-inf 表示被屏蔽）：")
            # print(tgt_mask_np[:5, :5])  # 前5x5的掩码
            # print("\n对应位置的注意力权重（应接近0）：")
            # print(attn[:5, :5].round(4))  # 前5x5的权重（保留4位小数）
            
            # 计算损失（忽略填充位）
            loss = self.criterion(
                output.reshape(-1, output.size(-1)),  # [batch_size*tgt_seq_len, vocab_size]
                tgt_out.reshape(-1)                   # [batch_size*tgt_seq_len]
            )
            
            # 反向传播与参数更新
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config['training']['gradient_clip']
            )  # 梯度裁剪
            
            # 动态调整学习率
            current_lr = self.scheduler.get_lr()  # 调度器内部管理步数
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = current_lr
            
            self.optimizer.step()
            
            # 累计损失（按非填充token数加权）
            non_pad_tokens = (tgt_out != self.pad_idx).sum().item()
            total_loss += loss.item() * non_pad_tokens
            total_tokens += non_pad_tokens
            
            # 计算当前批次PPL（困惑度）
            batch_ppl = math.exp(min(loss.item(), 20))  # 防止数值溢出
            
            # 更新进度条
            progress_bar.set_postfix({
                '损失': f'{loss.item():.4f}',
                '学习率': f'{current_lr:.6f}',
                'PPL': f'{batch_ppl:.2f}'
            })
        
        # 计算 epoch 平均损失和PPL
        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
        avg_ppl = math.exp(min(avg_loss, 20)) if avg_loss != 0 else float('inf')
        
        return avg_loss, avg_ppl

    def validate(self) -> tuple[float, float]:
        """在验证集上评估模型"""
        if len(self.val_loader) == 0:
            print("警告：验证集为空，跳过验证")
            return 0.0, float('inf')
        
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():  # 关闭梯度计算
            for batch in self.val_loader:
                # 从batch中获取数据（属性访问）
                source = batch.src_ids.to(self.device)
                tgt_in = batch.tgt_in_ids.to(self.device)  # 解码器输入
                tgt_out = batch.tgt_out_ids.to(self.device)  # 损失计算目标
                
                # 生成掩码
                src_mask, tgt_mask, memory_mask = self.model.create_masks(source, tgt_in)
                
                # 前向传播
                output = self.model(
                    src=source,
                    tgt=tgt_in,
                    src_mask=src_mask,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask
                )[0]  # 只取输出logits
                
                # 计算损失
                loss = self.criterion(
                    output.reshape(-1, output.size(-1)),
                    tgt_out.reshape(-1)
                )
                
                # 累计损失
                non_pad_tokens = (tgt_out != self.pad_idx).sum().item()
                total_loss += loss.item() * non_pad_tokens
                total_tokens += non_pad_tokens
        
        # 计算平均损失和PPL
        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
        avg_ppl = math.exp(min(avg_loss, 20)) if avg_loss != 0 else float('inf')
        
        return avg_loss, avg_ppl

    def plot_training_curves_with_ppl(self) -> None:
        """绘制损失和困惑度曲线（英文标签，避免字体警告）"""
        # 绘制损失曲线
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, 'b-', label='Training Loss')
        plt.plot(self.val_losses, 'r-', label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        
        # 绘制PPL曲线（线性刻度）
        plt.subplot(1, 2, 2)
        plt.plot(self.train_ppls, 'b-', label='Training PPL')
        plt.plot(self.val_ppls, 'r-', label='Validation PPL')
        plt.xlabel('Epoch')
        plt.ylabel('Perplexity')
        plt.title('Training and Validation Perplexity')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.log_dir, 'loss_ppl_curves.png'))
        plt.close()
        
        # 绘制PPL曲线（对数刻度）
        plt.figure(figsize=(10, 5))
        plt.semilogy(self.train_ppls, 'b-', label='Training PPL')
        plt.semilogy(self.val_ppls, 'r-', label='Validation PPL')
        plt.xlabel('Epoch')
        plt.ylabel('Perplexity (Log Scale)')
        plt.title('Perplexity Curves (Log Scale)')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(self.log_dir, 'ppl_log_scale.png'))
        plt.close()

    def save_training_logs(self) -> None:
        """保存训练日志到文件"""
        # 文本格式日志
        with open(os.path.join(self.log_dir, 'training_log.txt'), 'w') as f:
            for i in range(len(self.train_losses)):
                f.write(
                    f"轮次 {i+1}: "
                    f"训练损失={self.train_losses[i]:.4f}, "
                    f"验证损失={self.val_losses[i]:.4f}, "
                    f"训练PPL={self.train_ppls[i]:.2f}, "
                    f"验证PPL={self.val_ppls[i]:.2f}\n"
                )
        
        # CSV格式日志（便于后续分析）
        with open(os.path.join(self.log_dir, 'training_log.csv'), 'w') as f:
            f.write('epoch,train_loss,val_loss,train_ppl,val_ppl\n')
            for i in range(len(self.train_losses)):
                f.write(
                    f"{i+1},"
                    f"{self.train_losses[i]:.6f},"
                    f"{self.val_losses[i]:.6f},"
                    f"{self.train_ppls[i]:.6f},"
                    f"{self.val_ppls[i]:.6f}\n"
                )

    def print_training_summary(self, epoch: int) -> None:
        """打印训练摘要信息"""
        print("\n" + "="*80)
        print(f"训练摘要 - 第 {epoch} 轮")
        print("="*80)
        
        # 计算性能改进
        if len(self.train_losses) > 1:
            train_loss_improve = (self.train_losses[0] - self.train_losses[-1]) / self.train_losses[0] * 100
            val_loss_improve = (self.val_losses[0] - self.val_losses[-1]) / self.val_losses[0] * 100
            train_ppl_improve = (self.train_ppls[0] - self.train_ppls[-1]) / self.train_ppls[0] * 100
            val_ppl_improve = (self.val_ppls[0] - self.val_ppls[-1]) / self.val_ppls[0] * 100
            
            print(f"训练损失改进: {train_loss_improve:.1f}% "
                  f"({self.train_losses[0]:.4f} → {self.train_losses[-1]:.4f})")
            print(f"验证损失改进: {val_loss_improve:.1f}% "
                  f"({self.val_losses[0]:.4f} → {self.val_losses[-1]:.4f})")
            print(f"训练PPL改进: {train_ppl_improve:.1f}% "
                  f"({self.train_ppls[0]:.2f} → {self.train_ppls[-1]:.2f})")
            print(f"验证PPL改进: {val_ppl_improve:.1f}% "
                  f"({self.val_ppls[0]:.2f} → {self.val_ppls[-1]:.2f})")
        
        # 最佳性能记录
        best_val_idx = self.val_losses.index(min(self.val_losses)) if self.val_losses else 0
        print(f"\n最佳验证损失: {self.val_losses[best_val_idx]:.4f} (第 {best_val_idx+1} 轮)")
        print(f"最佳验证PPL: {self.val_ppls[best_val_idx]:.2f} (第 {best_val_idx+1} 轮)")
        
        # 训练建议
        current_ppl = self.val_ppls[-1] if self.val_ppls else float('inf')
        if current_ppl < 50:
            print("\n优秀! 验证PPL < 50，模型表现良好")
        elif current_ppl < 100:
            print("\n良好! 验证PPL < 100，模型表现不错")
        elif current_ppl < 200:
            print("\n一般! 验证PPL < 200，建议继续训练")
        else:
            print("\n需优化! 验证PPL > 200，建议调整超参数（如增大d_model、增加层数）")
        
        print("="*80 + "\n")

    def train(self) -> None:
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
            
            # 打印本轮结果
            epoch_time = time.time() - start_time
            print(f"\n第 {epoch} 轮总结: "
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
                print(f"新最佳模型已保存（验证损失: {val_loss:.4f}）")
            
            # 定期保存中间模型
            if epoch % 5 == 0:
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    loss=val_loss,
                    path=os.path.join(self.save_dir, f'model_epoch_{epoch}.pth')
                )
            
            # 更新可视化与日志
            self.plot_training_curves_with_ppl()
            self.save_training_logs()
            
            # 打印训练摘要（每10轮）
            if epoch % 10 == 0:
                self.print_training_summary(epoch)
        
        # 训练结束后打印最终摘要
        print("\n" + "="*80)
        print("训练完全结束!")
        print(f"最终最佳验证损失: {best_val_loss:.4f}")
        print(f"最终最佳验证PPL: {best_val_ppl:.2f}")
        print("="*80)


def main():
    """主函数：加载配置并启动训练"""
    config = load_config('configs/base.yaml')
    trainer = Trainer(config)
    trainer.train()


if __name__ == '__main__':
    # 解决tokenizers并行化警告
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main()