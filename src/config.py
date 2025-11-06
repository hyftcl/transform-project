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
        self.batch_size = kwargs.get('batch_size', 16)
        self.learning_rate = kwargs.get('learning_rate', 0.001)
        self.num_epochs = kwargs.get('num_epochs', 20)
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
        self.log_interval = kwargs.get('log_interval', 10)
        self.save_dir = kwargs.get('save_dir', "checkpoints")