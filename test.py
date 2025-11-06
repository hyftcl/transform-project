import torch
import torch.nn as nn
import yaml
import sys
import os

# 添加src目录到Python路径
sys.path.append('src')

def test_basic_functionality():
    """测试基本功能"""
    print("=" * 60)
    print("测试Transformer模型基本功能")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 测试模型组件
    print("\n1. 测试模型组件...")
    
    from src.model import MultiHeadAttention, PositionalEncoding, PositionwiseFeedForward
    
    # 测试配置
    d_model = 64
    seq_len = 16
    batch_size = 4
    
    # 测试位置编码
    pos_enc = PositionalEncoding(d_model)
    test_input = torch.randn(batch_size, seq_len, d_model)
    output = pos_enc(test_input)
    print(f"✓ 位置编码: {test_input.shape} -> {output.shape}")
    
    # 测试多头注意力
    attn = MultiHeadAttention(d_model, nhead=4)
    query = key = value = torch.randn(batch_size, seq_len, d_model)
    attn_output, weights = attn(query, key, value)
    print(f"✓ 多头注意力: {query.shape} -> {attn_output.shape}, 权重: {weights.shape}")
    
    # 测试前馈网络
    ffn = PositionwiseFeedForward(d_model, d_ff=128)
    ffn_output = ffn(torch.randn(batch_size, seq_len, d_model))
    print(f"✓ 前馈网络: 输入维度 {d_model} -> 输出维度 {d_model}")
    
    print("\n2. 测试完整模型...")
    
    from src.model import Transformer
    
    vocab_size = 100  # 测试用的小词汇表
    model = Transformer(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=128,
        dropout=0.1
    ).to(device)
    
    # 测试前向传播
    src = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)
    tgt = torch.randint(0, vocab_size, (batch_size, seq_len)).to(device)
    
    # 生成因果掩码
    tgt_mask = model.generate_square_subsequent_mask(seq_len).to(device)
    
    output = model(src, tgt, tgt_mask=tgt_mask)
    print(f"✓ 完整模型: src{tgt.shape}, tgt{tgt.shape} -> {output.shape}")
    
    # 测试参数统计
    num_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型参数数量: {num_params:,}")
    
    print("\n3. 测试数据加载...")
    
    try:
        from src.utils import get_dataloaders
        
        # 使用小配置测试数据加载
        train_loader, val_loader, vocab = get_dataloaders(
            "tiny_shakespeare", 
            batch_size=8,  # 小批次
            seq_len=32,    # 短序列
            train_split=0.9
        )
        
        print(f"✓ 词汇表大小: {len(vocab)}")
        print(f"✓ 训练批次: {train_loader.num_batches}")
        print(f"✓ 验证批次: {val_loader.num_batches}")
        
        # 测试一个批次
        for i, (data, targets) in enumerate(train_loader):
            if i >= 1:  # 只测试第一个批次
                break
            print(f"✓ 数据批次: {data.shape} -> 目标: {targets.shape}")
            
    except Exception as e:
        print(f"数据加载测试失败: {e}")
        # 继续其他测试
    
    print("\n4. 测试文本生成...")
    
    try:
        from src.utils import generate_text
        
        # 创建测试用的词汇表
        class TestVocab:
            def get_itos(self):
                return ['a', 'b', 'c', ' ', '\n']
        
        test_vocab = TestVocab()
        start_text = "hello"
        
        # 使用小模型测试生成
        small_model = Transformer(
            vocab_size=5,
            d_model=32,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64
        ).to(device)
        
        generated = generate_text(small_model, test_vocab, start_text, max_length=10)
        print(f"✓ 文本生成: '{start_text}' -> '{generated}'")
        
    except Exception as e:
        print(f"文本生成测试失败: {e}")
    
    print("\n" + "=" * 60)
    print("基本功能测试完成!")
    print("=" * 60)

if __name__ == '__main__':
    test_basic_functionality()