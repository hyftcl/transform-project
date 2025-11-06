import torch
import math
import os
import requests
import matplotlib.pyplot as plt
import numpy as np

def download_tiny_shakespeare(data_dir='data'):
    """下载Tiny Shakespeare数据集"""
    os.makedirs(data_dir, exist_ok=True)
    url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
    file_path = os.path.join(data_dir, 'tinyshakespeare.txt')
    
    if not os.path.exists(file_path):
        print("Downloading Tiny Shakespeare dataset...")
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(response.text)
            print("Download completed!")
        except Exception as e:
            print(f"Download failed: {e}")
            # 创建一个小样本用于测试
            sample_text = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price."""
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(sample_text)
            print("Created sample text file for testing.")
    
    return file_path

def load_dataset(dataset_name):
    """加载数据集"""
    if dataset_name == "tiny_shakespeare":
        file_path = download_tiny_shakespeare()
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        return text
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

class SimpleDataLoader:
    """简单的数据加载器 - 修复版本"""
    def __init__(self, data, batch_size, seq_len, is_train=True):
        self.data = data
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.is_train = is_train
        
        # 确保序列长度不超过数据长度
        if seq_len >= len(data):
            self.seq_len = len(data) - 2
            print(f"警告: 序列长度超过数据长度，调整为: {self.seq_len}")
        
        # 计算可以生成的完整序列数量
        self.num_sequences = (len(data) - 1) // self.seq_len
        self.num_batches = self.num_sequences // self.batch_size
        
        # 如果批次数量为0，调整参数
        if self.num_batches == 0:
            self.batch_size = min(batch_size, self.num_sequences)
            self.num_batches = self.num_sequences // self.batch_size
            if self.num_batches == 0:
                self.batch_size = 1
                self.num_batches = self.num_sequences
        
        print(f"{'训练' if is_train else '验证'}数据加载器:")
        print(f"  - 数据长度: {len(data)}")
        print(f"  - 批次大小: {self.batch_size}")
        print(f"  - 序列长度: {self.seq_len}")
        print(f"  - 批次数量: {self.num_batches}")
    
    def __len__(self):
        """返回批次数量"""
        return self.num_batches
    
    def __iter__(self):
        self.current_batch = 0
        return self
    
    def __next__(self):
        if self.current_batch >= self.num_batches:
            raise StopIteration
        
        batch_data = []
        batch_targets = []
        
        for i in range(self.batch_size):
            # 计算这个序列的起始位置
            seq_start = (self.current_batch * self.batch_size + i) * self.seq_len
            
            # 检查边界
            if seq_start + self.seq_len + 1 >= len(self.data):
                raise StopIteration
            
            seq_end = seq_start + self.seq_len
            target_end = seq_end + 1
            
            # 获取序列数据
            seq_data = self.data[seq_start:seq_end]
            seq_target = self.data[seq_start + 1:target_end]
            
            batch_data.append(seq_data)
            batch_targets.append(seq_target)
        
        self.current_batch += 1
        
        # 转换为张量
        batch_data_tensor = torch.stack(batch_data)  # shape: [batch_size, seq_len]
        batch_targets_tensor = torch.cat(batch_targets)  # shape: [batch_size * seq_len]
        
        return batch_data_tensor, batch_targets_tensor

def get_dataloaders(dataset_name, batch_size=32, seq_len=64, train_split=0.8):
    """获取数据加载器"""
    text = load_dataset(dataset_name)
    
    print(f"数据集统计:")
    print(f"- 总字符数: {len(text)}")
    
    # 字符级分词
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    print(f"- 唯一字符数: {vocab_size}")
    print(f"- 前20个字符: {''.join(chars[:20])}...")
    
    # 创建字符到索引的映射
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    
    # 将文本转换为索引序列
    data = torch.tensor([char_to_idx[ch] for ch in text], dtype=torch.long)
    
    print(f"- 数据张量形状: {data.shape}")
    
    # 分割训练集和验证集
    n = int(train_split * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    print(f"- 训练集大小: {len(train_data)}")
    print(f"- 验证集大小: {len(val_data)}")
    
    # 创建数据加载器
    train_loader = SimpleDataLoader(train_data, batch_size, seq_len, is_train=True)
    val_loader = SimpleDataLoader(val_data, batch_size, seq_len, is_train=False)
    
    # 创建简单的vocab对象
    class SimpleVocab:
        def __init__(self, chars):
            self.itos = chars
            self.stoi = {ch: i for i, ch in enumerate(chars)}
        
        def get_itos(self):
            return self.itos
        
        def __len__(self):
            return len(self.itos)
    
    vocab = SimpleVocab(chars)
    
    return train_loader, val_loader, vocab

def save_checkpoint(model, optimizer, epoch, loss, path):
    """保存检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)

def load_checkpoint(model, optimizer, path):
    """加载检查点"""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']

def plot_training_curves(train_losses, val_losses, save_path='results/training_curves.png'):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', alpha=0.8)
    plt.plot(val_losses, label='Validation Loss', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def count_parameters(model):
    """统计模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def generate_text(model, vocab, start_text, max_length=100, temperature=1.0, device=None):
    """使用模型生成文本"""
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    chars = vocab.get_itos()
    
    # 创建字符到索引的映射
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    
    generated = start_text
    
    # 将输入文本转换为索引序列
    input_indices = [char_to_idx.get(ch, 0) for ch in start_text]
    input_seq = torch.tensor(input_indices, dtype=torch.long).unsqueeze(0).to(device)
    
    with torch.no_grad():
        for _ in range(max_length):
            if input_seq.size(1) == 0:
                break
                
            try:
                # 编码输入序列
                memory = model.encode(input_seq)
                
                # 解码生成下一个字符
                output = model.decode(input_seq, memory)
                logits = model.output_layer(output[:, -1, :]) / temperature
                probabilities = torch.softmax(logits, dim=-1)
                
                next_char_idx = torch.multinomial(probabilities, 1).item()
                
                # 确保索引在有效范围内
                if next_char_idx >= len(chars):
                    next_char_idx = 0
                    
                next_char = chars[next_char_idx]
                generated += next_char
                
                # 更新输入序列
                next_char_tensor = torch.tensor([[next_char_idx]], dtype=torch.long).to(device)
                input_seq = torch.cat([input_seq, next_char_tensor], dim=1)
                
                # 限制输入序列长度
                if input_seq.size(1) > 100:
                    input_seq = input_seq[:, -100:]
                
                if next_char == '\n' and len(generated) > 20:
                    break
                    
            except Exception as e:
                print(f"生成文本时出错: {e}")
                break
    
    return generated