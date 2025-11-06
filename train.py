import torch
import torch.nn as nn
import yaml
import sys
import os

# 添加src目录到Python路径
sys.path.append('src')

def main():
    print("=" * 60)
    print("Transformer模型训练")
    print("=" * 60)
    
    # 检查CUDA可用性
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载配置 - 修复编码问题
    try:
        with open('configs/base.yaml', 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
    except UnicodeDecodeError:
        # 如果UTF-8失败，尝试其他编码
        try:
            with open('configs/base.yaml', 'r', encoding='gbk') as f:
                config_dict = yaml.safe_load(f)
        except:
            # 如果都失败，使用默认配置
            print("警告: 无法读取配置文件，使用默认配置")
            config_dict = {}
    
    # 覆盖设备设置
    config_dict['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 使用简单的Config类
    class Config:
        def __init__(self, **kwargs):
            # Model Hyperparameters
            self.d_model = kwargs.get('d_model', 128)
            self.nhead = kwargs.get('nhead', 4)
            self.num_encoder_layers = kwargs.get('num_encoder_layers', 2)
            self.num_decoder_layers = kwargs.get('num_decoder_layers', 2)
            self.dim_feedforward = kwargs.get('dim_feedforward', 512)
            self.dropout = kwargs.get('dropout', 0.1)
            
            # Training Hyperparameters
            self.batch_size = kwargs.get('batch_size', 8)
            self.learning_rate = kwargs.get('learning_rate', 0.001)
            self.num_epochs = kwargs.get('num_epochs', 50)
            self.betas = kwargs.get('betas', [0.9, 0.98])
            self.eps = kwargs.get('eps', 1.0e-9)
            self.grad_clip = kwargs.get('grad_clip', 1.0)
            
            # Data
            self.dataset_name = kwargs.get('dataset_name', "tiny_shakespeare")
            self.seq_len = kwargs.get('seq_len', 32)
            self.train_split = kwargs.get('train_split', 0.8)
            
            # Misc
            self.device = kwargs.get('device', "cuda")
            self.seed = kwargs.get('seed', 42)
            self.log_interval = kwargs.get('log_interval', 5)
            self.save_dir = kwargs.get('save_dir', "checkpoints")
    
    config = Config(**config_dict)

    # 设置随机种子
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)

    # 创建必要的目录
    os.makedirs(config.save_dir, exist_ok=True)
    os.makedirs('results', exist_ok=True)

    try:
        # 获取数据加载器
        print("加载数据集...")
        from src.utils import get_dataloaders
        
        train_loader, val_loader, vocab = get_dataloaders(
            config.dataset_name, 
            config.batch_size, 
            config.seq_len,
            config.train_split
        )
        vocab_size = len(vocab)
        print(f"词汇表大小: {vocab_size}")
        
        if train_loader.num_batches == 0 or val_loader.num_batches == 0:
            print("错误: 没有足够的数据生成批次")
            return

        # 初始化模型
        print("初始化模型...")
        from src.model import Transformer
        
        model = Transformer(
            vocab_size=vocab_size,
            d_model=config.d_model,
            nhead=config.nhead,
            num_encoder_layers=config.num_encoder_layers,
            num_decoder_layers=config.num_decoder_layers,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            max_seq_len=config.seq_len
        ).to(config.device)

        # 初始化优化器和损失函数
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=config.learning_rate, 
            betas=tuple(config.betas),
            eps=config.eps
        )
        criterion = nn.CrossEntropyLoss()

        # 打印模型信息
        from src.utils import count_parameters
        num_params = count_parameters(model)
        print(f"模型参数数量: {num_params:,}")

        # 训练循环
        print("开始训练...")
        train_losses = []
        val_losses = []
        
        for epoch in range(1, config.num_epochs + 1):
            # 训练阶段
            model.train()
            total_train_loss = 0
            train_batches = 0
            
            for batch_idx, (data, targets) in enumerate(train_loader):
                data, targets = data.to(device), targets.to(device)
                
                # 打印形状信息用于调试
                if batch_idx == 0:
                    print(f"数据形状: {data.shape}, 目标形状: {targets.shape}")
                
                # 准备输入
                src = data
                tgt = data  # 对于语言建模，输入和目标相同
                
                # 生成因果掩码
                seq_len = src.size(1)
                tgt_mask = model.generate_square_subsequent_mask(seq_len).to(device)
                
                optimizer.zero_grad()
                
                # 前向传播
                output = model(src, tgt, tgt_mask=tgt_mask)
                
                # 确保输出和目标的形状匹配
                output_flat = output.view(-1, vocab_size)
                targets_flat = targets
                
                # 检查形状是否匹配
                if output_flat.size(0) != targets_flat.size(0):
                    # 如果不匹配，调整目标大小
                    min_size = min(output_flat.size(0), targets_flat.size(0))
                    output_flat = output_flat[:min_size]
                    targets_flat = targets_flat[:min_size]
                    print(f"警告: 形状不匹配，调整为: {output_flat.shape} vs {targets_flat.shape}")
                
                loss = criterion(output_flat, targets_flat)
                
                # 反向传播
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                
                total_train_loss += loss.item()
                train_batches += 1
            
            avg_train_loss = total_train_loss / train_batches if train_batches > 0 else 0
            train_losses.append(avg_train_loss)
            
            # 验证阶段
            model.eval()
            total_val_loss = 0
            val_batches = 0
            
            with torch.no_grad():
                for data, targets in val_loader:
                    data, targets = data.to(device), targets.to(device)
                    
                    src = data
                    tgt = data
                    seq_len = src.size(1)
                    tgt_mask = model.generate_square_subsequent_mask(seq_len).to(device)
                    
                    output = model(src, tgt, tgt_mask=tgt_mask)
                    
                    # 确保形状匹配
                    output_flat = output.view(-1, vocab_size)
                    targets_flat = targets
                    
                    if output_flat.size(0) != targets_flat.size(0):
                        min_size = min(output_flat.size(0), targets_flat.size(0))
                        output_flat = output_flat[:min_size]
                        targets_flat = targets_flat[:min_size]
                    
                    loss = criterion(output_flat, targets_flat)
                    
                    total_val_loss += loss.item()
                    val_batches += 1
            
            avg_val_loss = total_val_loss / val_batches if val_batches > 0 else 0
            val_losses.append(avg_val_loss)
            
            print(f'Epoch {epoch:03d}/{config.num_epochs} | '
                  f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')
            
            # 保存检查点
            if epoch % 5 == 0 or epoch == config.num_epochs:
                checkpoint_path = os.path.join(config.save_dir, f'epoch_{epoch}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'vocab_size': vocab_size,
                    'config': config_dict,
                }, checkpoint_path)
                print(f'检查点已保存: {checkpoint_path}')
        
        # 绘制训练曲线
        from src.utils import plot_training_curves
        plot_training_curves(train_losses, val_losses)
        
        # 保存最终模型
        final_path = os.path.join(config.save_dir, 'final_model.pth')
        torch.save({
            'model_state_dict': model.state_dict(),
            'vocab_size': vocab_size,
            'config': config_dict,
            'vocab_chars': vocab.get_itos(),
        }, final_path)
        
        print(f"\n训练完成! 模型已保存到: {final_path}")
        
        # 生成示例文本
        print("\n生成示例文本...")
        from src.utils import generate_text
        
        start_text = "First Citizen:"
        generated = generate_text(model, vocab, start_text, max_length=50, temperature=0.8)
        print(f"输入: {start_text}")
        print(f"生成: {generated}")
        
        # 打印训练总结
        print("\n" + "=" * 60)
        print("训练总结:")
        print(f"- 最终训练损失: {train_losses[-1]:.4f}")
        print(f"- 最终验证损失: {val_losses[-1]:.4f}")
        print(f"- 总参数数量: {num_params:,}")
        print(f"- 总训练轮数: {config.num_epochs}")
        print("=" * 60)
        
    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()