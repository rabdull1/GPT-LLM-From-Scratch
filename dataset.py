import os
import torch

class CharTokenizer:
    def __init__(self, text):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        
    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]
        
    def decode(self, l):
        return ''.join([self.itos[i] for i in l])

class BPETokenizer:
    def __init__(self):
        import tiktoken
        self.enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = 50257
        
    def encode(self, s):
        return self.enc.encode(s, allowed_special={"<|endoftext|>"})
        
    def decode(self, l):
        return self.enc.decode(l)

class DataLoader:
    def __init__(self, file_path="input.txt", tokenizer_type="char", train_ratio=0.9):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found at {file_path}. Please run download_data.py first.")
            
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
            
        print(f"Loading data from {file_path}. Total characters: {len(text)}")
        
        # Initialize Tokenizer
        if tokenizer_type == "bpe":
            try:
                print("Initializing BPE Tokenizer (tiktoken)...")
                self.tokenizer = BPETokenizer()
            except ImportError:
                print("Warning: tiktoken not installed. Falling back to Character-level tokenizer.")
                self.tokenizer = CharTokenizer(text)
                tokenizer_type = "char"
        else:
            print("Initializing Character-level Tokenizer...")
            self.tokenizer = CharTokenizer(text)
            
        self.tokenizer_type = tokenizer_type
        
        # Tokenize the data
        print("Tokenizing entire dataset...")
        data_ids = self.tokenizer.encode(text)
        self.data_tensor = torch.tensor(data_ids, dtype=torch.long)
        
        # Train / Val split
        n = len(self.data_tensor)
        self.train_data = self.data_tensor[:int(n * train_ratio)]
        self.val_data = self.data_tensor[int(n * train_ratio):]
        
        print(f"Tokenized dataset size: {n} tokens")
        print(f"Train set: {len(self.train_data)} tokens")
        print(f"Validation set: {len(self.val_data)} tokens")
        print(f"Vocabulary size: {self.tokenizer.vocab_size}")

    def get_batch(self, split, batch_size, block_size, device):
        data = self.train_data if split == 'train' else self.val_data
        
        # Randomly choose starting indices for the batches
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1:i+block_size+1] for i in ix])
        
        # Pin memory/transfer to device
        if device.startswith('cuda'):
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
            
        return x, y
