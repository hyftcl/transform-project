import torch
import torch.nn as nn
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import json
from datetime import datetime

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 现在导入本地模块
from model import Transformer, MultiHeadAttention, PositionalEncoding
from utils import get_dataloaders, count_parameters

class AblationStudy:
    def __init__(self, base_config, experiment_name="ablation_study"):
        self.base_config = base_config
        self.experiment_name = experiment_name
        self.results = {}
        self.training_curves = {}
        
        # 创建结果目录
        self.results_dir = f"../results/{experiment_name}"
        os.makedirs(self.results_dir, exist_ok=True)
        
    def define_experiments(self):
        """定义消融实验配置"""
        experiments = {
            'baseline': {
                'description': '完整Transformer模型（基线）',
                'config': {
                    'd_model': 64,  # 减小模型规模以加快训练
                    'nhead': 2,
                    'num_encoder_layers': 1,
                    'num_decoder_layers': 1,
                    'dim_feedforward': 128,
                    'dropout': 0.1,
                    'use_positional_encoding': True,
                    'use_residual_connections': True,
                    'use_layer_norm': True,
                    'use_attention': True
                }
            },
            'no_positional_encoding': {
                'description': '移除位置编码',
                'config': {
                    'd_model': 64,
                    'nhead': 2,
                    'num_encoder_layers': 1,
                    'num_decoder_layers': 1,
                    'dim_feedforward': 128,
                    'dropout': 0.1,
                    'use_positional_encoding': False,
                    'use_residual_connections': True,
                    'use_layer_norm': True,
                    'use_attention': True
                }
            },
            'single_attention_head': {
                'description': '单注意力头',
                'config': {
                    'd_model': 64,
                    'nhead': 1,
                    'num_encoder_layers': 1,
                    'num_decoder_layers': 1,
                    'dim_feedforward': 128,
                    'dropout': 0.1,
                    'use_positional_encoding': True,
                    'use_residual_connections': True,
                    'use_layer_norm': True,
                    'use_attention': True
                }
            },
            'single_layer': {
                'description': '单层编码器/解码器',
                'config': {
                    'd_model': 64,
                    'nhead': 2,
                    'num_encoder_layers': 1,
                    'num_decoder_layers': 1,
                    'dim_feedforward': 128,
                    'dropout': 0.1,
                    'use_positional_encoding': True,
                    'use_residual_connections': True,
                    'use_layer_norm': True,
                    'use_attention': True
                }
            },
            'no_residual_connections': {
                'description': '移除残差连接',
                'config': {
                    'd_model': 64,
                    'nhead': 2,
                    'num_encoder_layers': 1,
                    'num_decoder_layers': 1,
                    'dim_feedforward': 128,
                    'dropout': 0.1,
                    'use_positional_encoding': True,
                    'use_residual_connections': False,
                    'use_layer_norm': True,
                    'use_attention': True
                }
            }
        }
        return experiments

    def create_modified_transformer(self, config, vocab_size):
        """创建修改后的Transformer模型"""
        class ModifiedTransformer(nn.Module):
            def __init__(self, vocab_size, config):
                super(ModifiedTransformer, self).__init__()
                self.config = config
                self.d_model = config['d_model']
                self.embedding = nn.Embedding(vocab_size, self.d_model)
                
                # 条件性使用位置编码
                if config['use_positional_encoding']:
                    self.pos_encoding = PositionalEncoding(self.d_model, config.get('dropout', 0.1))
                else:
                    self.pos_encoding = nn.Identity()
                
                # 编码器层
                self.encoder_layers = nn.ModuleList([self.create_encoder_layer(config) for _ in range(config['num_encoder_layers'])])
                
                # 解码器层
                self.decoder_layers = nn.ModuleList([self.create_decoder_layer(config) for _ in range(config['num_decoder_layers'])])
                
                self.output_layer = nn.Linear(self.d_model, vocab_size)
                self._init_weights()

            def _init_weights(self):
                for p in self.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)

            def create_encoder_layer(self, config):
                """创建编码器层"""
                class ModifiedEncoderLayer(nn.Module):
                    def __init__(self, config):
                        super().__init__()
                        self.config = config
                        self.d_model = config['d_model']
                        
                        # 注意力机制
                        if config['use_attention']:
                            self.self_attn = MultiHeadAttention(self.d_model, config['nhead'], config.get('dropout', 0.1))
                        else:
                            self.self_attn = None
                        
                        self.feed_forward = nn.Sequential(
                            nn.Linear(self.d_model, config['dim_feedforward']),
                            nn.ReLU(),
                            nn.Dropout(config.get('dropout', 0.1)),
                            nn.Linear(config['dim_feedforward'], self.d_model)
                        )
                        
                        # 条件性使用层归一化和残差连接
                        if config['use_layer_norm']:
                            self.norm1 = nn.LayerNorm(self.d_model)
                            self.norm2 = nn.LayerNorm(self.d_model)
                        else:
                            self.norm1 = nn.Identity()
                            self.norm2 = nn.Identity()
                        
                        self.dropout = nn.Dropout(config.get('dropout', 0.1))

                    def forward(self, x, mask=None):
                        # 自注意力
                        if self.config['use_attention']:
                            attn_output, _ = self.self_attn(x, x, x, mask)
                        else:
                            # 简单平均池化替代注意力
                            attn_output = x.mean(dim=1, keepdim=True).expand_as(x)
                        
                        # 残差连接和归一化
                        if self.config['use_residual_connections']:
                            x = x + self.dropout(attn_output)
                        else:
                            x = self.dropout(attn_output)
                        x = self.norm1(x)
                        
                        # 前馈网络
                        ff_output = self.feed_forward(x)
                        
                        # 残差连接和归一化
                        if self.config['use_residual_connections']:
                            x = x + self.dropout(ff_output)
                        else:
                            x = self.dropout(ff_output)
                        x = self.norm2(x)
                        
                        return x
                
                return ModifiedEncoderLayer(config)

            def create_decoder_layer(self, config):
                """创建解码器层"""
                class ModifiedDecoderLayer(nn.Module):
                    def __init__(self, config):
                        super().__init__()
                        self.config = config
                        self.d_model = config['d_model']
                        
                        # 自注意力
                        if config['use_attention']:
                            self.self_attn = MultiHeadAttention(self.d_model, config['nhead'], config.get('dropout', 0.1))
                            self.cross_attn = MultiHeadAttention(self.d_model, config['nhead'], config.get('dropout', 0.1))
                        else:
                            self.self_attn = None
                            self.cross_attn = None
                        
                        self.feed_forward = nn.Sequential(
                            nn.Linear(self.d_model, config['dim_feedforward']),
                            nn.ReLU(),
                            nn.Dropout(config.get('dropout', 0.1)),
                            nn.Linear(config['dim_feedforward'], self.d_model)
                        )
                        
                        # 条件性使用层归一化和残差连接
                        if config['use_layer_norm']:
                            self.norm1 = nn.LayerNorm(self.d_model)
                            self.norm2 = nn.LayerNorm(self.d_model)
                            self.norm3 = nn.LayerNorm(self.d_model)
                        else:
                            self.norm1 = nn.Identity()
                            self.norm2 = nn.Identity()
                            self.norm3 = nn.Identity()
                        
                        self.dropout = nn.Dropout(config.get('dropout', 0.1))

                    def forward(self, x, memory, src_mask=None, tgt_mask=None):
                        # 自注意力
                        if self.config['use_attention']:
                            self_attn_output, _ = self.self_attn(x, x, x, tgt_mask)
                        else:
                            self_attn_output = x.mean(dim=1, keepdim=True).expand_as(x)
                        
                        if self.config['use_residual_connections']:
                            x = x + self.dropout(self_attn_output)
                        else:
                            x = self.dropout(self_attn_output)
                        x = self.norm1(x)
                        
                        # 交叉注意力
                        if self.config['use_attention']:
                            cross_attn_output, _ = self.cross_attn(x, memory, memory, src_mask)
                        else:
                            cross_attn_output = memory.mean(dim=1, keepdim=True).expand_as(x)
                        
                        if self.config['use_residual_connections']:
                            x = x + self.dropout(cross_attn_output)
                        else:
                            x = self.dropout(cross_attn_output)
                        x = self.norm2(x)
                        
                        # 前馈网络
                        ff_output = self.feed_forward(x)
                        
                        if self.config['use_residual_connections']:
                            x = x + self.dropout(ff_output)
                        else:
                            x = self.dropout(ff_output)
                        x = self.norm3(x)
                        
                        return x
                
                return ModifiedDecoderLayer(config)

            def encode(self, src, src_mask=None):
                src_emb = self.embedding(src) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
                src_emb = self.pos_encoding(src_emb)
                
                for layer in self.encoder_layers:
                    src_emb = layer(src_emb, src_mask)
                return src_emb

            def decode(self, tgt, memory, memory_mask=None, tgt_mask=None):
                tgt_emb = self.embedding(tgt) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
                tgt_emb = self.pos_encoding(tgt_emb)
                
                for layer in self.decoder_layers:
                    tgt_emb = layer(tgt_emb, memory, memory_mask, tgt_mask)
                return tgt_emb

            def forward(self, src, tgt, src_mask=None, tgt_mask=None):
                memory = self.encode(src, src_mask)
                output = self.decode(tgt, memory, src_mask, tgt_mask)
                return self.output_layer(output)

            def generate_square_subsequent_mask(self, sz):
                mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
                mask = mask.float().masked_fill(mask == 0, float('-inf'))
                mask = mask.masked_fill(mask == 1, float(0.0))
                return mask.unsqueeze(0).unsqueeze(0)

        return ModifiedTransformer(vocab_size, config)

    def train_experiment(self, exp_name, exp_config, train_loader, val_loader, vocab_size, device):
        """训练单个实验配置"""
        print(f"\n{'='*60}")
        print(f"开始实验: {exp_name}")
        print(f"描述: {exp_config['description']}")
        print(f"{'='*60}")
        
        # 创建模型
        model = self.create_modified_transformer(exp_config['config'], vocab_size)
        model = model.to(device)
        
        # 训练配置（使用少量轮次以加快实验）
        num_epochs = 5
        learning_rate = 0.001
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        # 训练记录
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        
        # 训练循环
        for epoch in range(num_epochs):
            # 训练
            model.train()
            total_train_loss = 0
            train_batches = 0
            
            for data, targets in train_loader:
                data, targets = data.to(device), targets.to(device)
                
                src = tgt = data
                seq_len = src.size(1)
                tgt_mask = model.generate_square_subsequent_mask(seq_len).to(device)
                
                optimizer.zero_grad()
                output = model(src, tgt, tgt_mask=tgt_mask)
                loss = criterion(output.view(-1, vocab_size), targets)
                loss.backward()
                optimizer.step()
                
                total_train_loss += loss.item()
                train_batches += 1
            
            avg_train_loss = total_train_loss / train_batches
            train_losses.append(avg_train_loss)
            
            # 验证
            model.eval()
            total_val_loss = 0
            val_batches = 0
            
            with torch.no_grad():
                for data, targets in val_loader:
                    data, targets = data.to(device), targets.to(device)
                    
                    src = tgt = data
                    seq_len = src.size(1)
                    tgt_mask = model.generate_square_subsequent_mask(seq_len).to(device)
                    
                    output = model(src, tgt, tgt_mask=tgt_mask)
                    loss = criterion(output.view(-1, vocab_size), targets)
                    
                    total_val_loss += loss.item()
                    val_batches += 1
            
            avg_val_loss = total_val_loss / val_batches
            val_losses.append(avg_val_loss)
            
            # 更新最佳验证损失
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
            
            print(f'Epoch {epoch+1}/{num_epochs} | '
                  f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')
        
        # 记录结果
        self.results[exp_name] = {
            'description': exp_config['description'],
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'best_val_loss': best_val_loss,
            'num_parameters': count_parameters(model),
            'config': exp_config['config']
        }
        
        self.training_curves[exp_name] = {
            'train_losses': train_losses,
            'val_losses': val_losses
        }
        
        print(f"实验完成: {exp_name}")
        print(f"最佳验证损失: {best_val_loss:.4f}")
        print(f"参数数量: {count_parameters(model):,}")
        
        return best_val_loss

    def run_study(self):
        """运行完整的消融实验"""
        print("开始消融实验研究")
        print(f"结果将保存到: {self.results_dir}")
        
        # 检查设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        # 获取数据（使用小规模配置以加快实验）
        train_loader, val_loader, vocab = get_dataloaders(
            "tiny_shakespeare", 
            batch_size=8,   # 小批次
            seq_len=16,    # 短序列
            train_split=0.8
        )
        vocab_size = len(vocab)
        
        print(f"词汇表大小: {vocab_size}")
        
        # 定义实验
        experiments = self.define_experiments()
        
        # 运行所有实验
        for exp_name, exp_config in experiments.items():
            try:
                val_loss = self.train_experiment(
                    exp_name, exp_config, train_loader, val_loader, vocab_size, device
                )
                print(f"✅ {exp_name} 完成, 验证损失: {val_loss:.4f}")
            except Exception as e:
                print(f"❌ {exp_name} 失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 保存结果
        self.save_results()
        
        # 生成可视化
        self.generate_visualizations()
        
        print("\n消融实验完成!")
        return self.results

    def save_results(self):
        """保存实验结果"""
        # 保存数值结果
        results_file = os.path.join(self.results_dir, 'results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            # 转换numpy类型为Python原生类型
            serializable_results = {}
            for exp_name, result in self.results.items():
                serializable_results[exp_name] = {
                    'description': result['description'],
                    'final_train_loss': float(result['final_train_loss']),
                    'final_val_loss': float(result['final_val_loss']),
                    'best_val_loss': float(result['best_val_loss']),
                    'num_parameters': int(result['num_parameters']),
                    'config': result['config']
                }
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"结果已保存到: {results_file}")

    def generate_visualizations(self):
        """生成可视化图表"""
        # 创建图表
        plt.figure(figsize=(12, 8))
        
        # 子图1: 验证损失对比
        plt.subplot(2, 2, 1)
        exp_names = list(self.results.keys())
        val_losses = [self.results[name]['best_val_loss'] for name in exp_names]
        
        bars = plt.bar(range(len(exp_names)), val_losses, color='skyblue', alpha=0.8)
        plt.ylabel('验证损失')
        plt.title('各实验配置验证损失对比')
        plt.xticks(range(len(exp_names)), [name.replace('_', '\n') for name in exp_names], rotation=45)
        
        # 在柱子上添加数值
        for bar, loss in zip(bars, val_losses):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{loss:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 子图2: 参数数量对比
        plt.subplot(2, 2, 2)
        param_counts = [self.results[name]['num_parameters'] for name in exp_names]
        
        bars = plt.bar(range(len(exp_names)), param_counts, color='lightgreen', alpha=0.8)
        plt.ylabel('参数数量')
        plt.title('各实验配置参数数量对比')
        plt.xticks(range(len(exp_names)), [name.replace('_', '\n') for name in exp_names], rotation=45)
        
        for bar, count in zip(bars, param_counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                    f'{count:,}', ha='center', va='bottom', fontsize=8)
        
        # 子图3: 训练曲线对比
        plt.subplot(2, 2, 3)
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.training_curves)))
        for i, (exp_name, curves) in enumerate(self.training_curves.items()):
            plt.plot(curves['val_losses'], label=exp_name, color=colors[i], alpha=0.8)
        plt.xlabel('训练轮次')
        plt.ylabel('验证损失')
        plt.title('训练过程验证损失曲线')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'ablation_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"图表已保存到: {os.path.join(self.results_dir, 'ablation_comparison.png')}")

def run_ablation_study():
    """运行消融实验"""
    # 基础配置
    base_config = {
        'batch_size': 8,
        'seq_len': 16,
        'learning_rate': 0.001,
        'num_epochs': 5
    }
    
    # 创建消融研究
    study = AblationStudy(base_config, "transformer_ablation_study")
    
    # 运行实验
    results = study.run_study()
    
    # 打印总结
    print("\n" + "="*80)
    print("消融实验总结")
    print("="*80)
    
    if 'baseline' in results:
        baseline_loss = results['baseline']['best_val_loss']
        print(f"基线模型验证损失: {baseline_loss:.4f}")
        print("\n各实验配置相对性能:")
        
        for exp_name, result in results.items():
            if exp_name != 'baseline':
                relative_performance = baseline_loss / result['best_val_loss']
                print(f"{result['description']}: {relative_performance:.2f}x")
    
    return results

if __name__ == '__main__':
    run_ablation_study()