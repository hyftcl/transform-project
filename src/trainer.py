import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import time
import os
from tqdm import tqdm

class Trainer:
    def __init__(self, model, optimizer, criterion, config):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.config = config
        self.device = config.device
        
        # 学习率调度器
        self.scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs)
        
        # 创建保存目录
        os.makedirs(config.save_dir, exist_ok=True)
        os.makedirs('results', exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        total_tokens = 0
        
        progress_bar = tqdm(train_loader, desc='Training')
        
        for batch_idx, (data, targets) in enumerate(progress_bar):
            data, targets = data.to(self.device), targets.to(self.device)
            
            # 准备输入和目标（用于语言建模）
            src = data[:-1]  # 除了最后一个token
            tgt = data[:-1]  # 输入是前n-1个token
            tgt_targets = targets  # 目标是后n-1个token（即下一个token预测）
            
            # 创建因果掩码
            seq_len = src.size(0)
            tgt_mask = self.model.generate_square_subsequent_mask(seq_len).to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            output = self.model(src, tgt, tgt_mask=tgt_mask)
            output = output.view(-1, output.size(-1))
            loss = self.criterion(output, tgt_targets)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            
            self.optimizer.step()
            
            total_loss += loss.item() * len(tgt_targets)
            total_tokens += len(tgt_targets)
            
            if batch_idx % self.config.log_interval == 0:
                current_loss = total_loss / total_tokens
                progress_bar.set_postfix({'loss': f'{current_loss:.4f}'})
        
        return total_loss / total_tokens

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                
                src = data[:-1]
                tgt = data[:-1]
                tgt_targets = targets
                
                seq_len = src.size(0)
                tgt_mask = self.model.generate_square_subsequent_mask(seq_len).to(self.device)
                
                output = self.model(src, tgt, tgt_mask=tgt_mask)
                output = output.view(-1, output.size(-1))
                loss = self.criterion(output, tgt_targets)
                
                total_loss += loss.item() * len(tgt_targets)
                total_tokens += len(tgt_targets)
        
        return total_loss / total_tokens

    def train(self, train_loader, val_loader):
        print(f"开始训练，模型参数数量: {self._count_parameters():,}")
        print(f"训练设备: {self.device}")
        
        for epoch in range(1, self.config.num_epochs + 1):
            start_time = time.time()
            
            # 训练一个epoch
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # 验证
            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # 更新学习率
            self.scheduler.step()
            
            epoch_time = time.time() - start_time
            
            print(f'Epoch {epoch:03d} | Time: {epoch_time:.2f}s | '
                  f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | '
                  f'LR: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                checkpoint_path = os.path.join(self.config.save_dir, 'best_model.pth')
                self._save_checkpoint(epoch, val_loss, checkpoint_path)
                print(f'新的最佳模型已保存，验证损失: {val_loss:.4f}')
            
            # 每10个epoch保存一次检查点
            if epoch % 10 == 0:
                checkpoint_path = os.path.join(self.config.save_dir, f'checkpoint_epoch_{epoch}.pth')
                self._save_checkpoint(epoch, val_loss, checkpoint_path)
        
        return self.train_losses, self.val_losses

    def _count_parameters(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def _save_checkpoint(self, epoch, loss, path):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
        }, path)