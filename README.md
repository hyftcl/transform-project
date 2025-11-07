# 创建虚拟环境
		conda create -n transformer python=3.8
		conda activate transformer
		
		# 安装依赖
		pip install -r requirements.txt

# 基础训练
		python train.py
		
		# 使用特定配置
		python train.py --config configs/base.yaml --seed 42
		
		# 消融实验
		python ablation.py --seed 42
        export PYTHONHASHSEED=42
		export CUBLAS_WORKAROUND_CONFIG=1:0
		
		python train.py --config configs/base.yaml --seed 42
		python ablation.py --seed 42