import os
import time
import math
import argparse
import json
import torch
import torch.nn as nn
from dataset import DataLoader
from model import GPT, GPTConfig

def parse_args():
    parser = argparse.ArgumentParser(description="Train GPT-2 from Scratch")
    parser.add_argument("--lr", type=float, default=6e-4, help="Learning rate")
    parser.add_argument("--n_layer", type=int, default=12, help="Number of transformer layers")
    parser.add_argument("--n_embd", type=int, default=768, help="Embedding dimension")
    parser.add_argument("--n_head", type=int, default=12, help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability")
    parser.add_argument("--no_dropout", action="store_true", help="Disable dropout entirely")
    parser.add_argument("--no_layernorm", action="store_true", help="Disable layernorm entirely")
    parser.add_argument("--vocab_type", type=str, default="char", choices=["char", "bpe"], help="Tokenizer type")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--block_size", type=int, default=256, help="Context length")
    parser.add_argument("--max_iters", type=int, default=1000, help="Max iterations")
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluation interval")
    parser.add_argument("--eval_iters", type=int, default=20, help="Evaluation iterations")
    parser.add_argument("--warmup_iters", type=int, default=50, help="Warmup iterations")
    parser.add_argument("--device", type=str, default="auto", help="Device (cuda, cpu, etc.)")
    parser.add_argument("--out_dir", type=str, default="out", help="Output directory")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")
    return parser.parse_args()

@torch.no_grad()
def estimate_loss(model, dataloader, eval_iters, batch_size, block_size, device):
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = dataloader.get_batch(split, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def get_lr(it, base_lr, warmup_iters, max_iters):
    # 1) Linear warmup for warmup_iters steps
    if it < warmup_iters:
        return base_lr * (it + 1) / warmup_iters
    # 2) If it > max_iters, return min learning rate
    if it > max_iters:
        return base_lr * 0.1
    # 3) In between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # ranges from 1.0 down to 0.0
    return base_lr * (0.1 + 0.9 * coeff)

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Device setup
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Enable TF32 for speed on compatible GPUs
    torch.set_float32_matmul_precision('high')
    
    # Load dataset
    dataloader = DataLoader(file_path="input.txt", tokenizer_type=args.vocab_type)
    vocab_size = dataloader.tokenizer.vocab_size
    
    # Model config and setup
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        bias=True,
        dropout=args.dropout,
        use_dropout=not args.no_dropout,
        use_layernorm=not args.no_layernorm
    )
    
    print("Initializing GPT model from scratch...")
    print(f"Config: {config}")
    model = GPT(config).to(device)
    
    # Optimizer configuration (only apply weight decay to 2D parameters like weights, not biases/LNs)
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {'params': decay_params, 'weight_decay': args.weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=args.lr, betas=(0.9, 0.95))
    
    # Track statistics
    history = {
        "step": [],
        "train_loss": [],
        "val_loss": [],
        "lr": [],
        "step_time": []
    }
    
    print("Starting training...")
    t0 = time.time()
    
    for it in range(args.max_iters):
        # Determine learning rate for this step
        lr = get_lr(it, args.lr, args.warmup_iters, args.max_iters)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
            
        # Periodically evaluate loss on train and val splits
        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            losses = estimate_loss(model, dataloader, args.eval_iters, args.batch_size, args.block_size, device)
            print(f"Step {it:4d}: Train Loss = {losses['train']:.4f}, Val Loss = {losses['val']:.4f}, lr = {lr:.6e}")
            history["step"].append(it)
            history["train_loss"].append(losses['train'])
            history["val_loss"].append(losses['val'])
            history["lr"].append(lr)
            history["step_time"].append(time.time() - t0 if it > 0 else 0)
            
            # Save checkpoint
            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
                'args': vars(args),
                'tokenizer_type': args.vocab_type,
                'chars': dataloader.tokenizer.chars if args.vocab_type == "char" else None
            }
            torch.save(checkpoint, os.path.join(args.out_dir, "checkpoint.pt"))
            
        # Get batch and run forward/backward pass
        t_start = time.time()
        x, y = dataloader.get_batch('train', args.batch_size, args.block_size, device)
        
        # Mixed precision training if on CUDA
        if device.startswith('cuda'):
            with torch.cuda.amp.autocast():
                logits, loss = model(x, y)
        else:
            logits, loss = model(x, y)
            
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        
        t_end = time.time()
        
        # Logging progress
        if it % 10 == 0:
            print(f"Step {it:4d} (dt: {(t_end - t_start)*1000:.1f}ms): Loss = {loss.item():.4f}")
            
    # Save final metrics history to output dir
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(history, f, indent=4)
        
    print("Training completed successfully!")

if __name__ == "__main__":
    main()
