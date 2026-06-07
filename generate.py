import os
import argparse
import torch
from model import GPT, GPTConfig
from dataset import CharTokenizer, BPETokenizer

def parse_args():
    parser = argparse.ArgumentParser(description="Generate text using trained GPT-2 checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file (.pt)")
    parser.add_argument("--prompt", type=str, default="\n", help="Prompt to start generation")
    parser.add_argument("--max_new_tokens", type=int, default=300, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling cutoff")
    parser.add_argument("--device", type=str, default="auto", help="Device (cuda, cpu, etc.)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}")
    
    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at {args.checkpoint}")
        
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    config = checkpoint['config']
    print(f"Model config: {config}")
    
    # Recreate tokenizer
    tokenizer_type = checkpoint.get('tokenizer_type', 'char')
    if tokenizer_type == 'char':
        # Recreate character tokenizer using the saved characters list
        chars = checkpoint['chars']
        if chars is None:
            # Fallback in case chars list is empty (e.g. read from input.txt)
            with open("input.txt", "r", encoding="utf-8") as f:
                text = f.read()
            chars = sorted(list(set(text)))
        tokenizer = CharTokenizer("".join(chars))
    else:
        tokenizer = BPETokenizer()
        
    # Instantiate and load model
    model = GPT(config)
    
    # Handle state dict compatibility
    state_dict = checkpoint['model_state_dict']
    
    # Fix potential key mismatch issues (e.g. compilation prefixes)
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    # Encode prompt
    prompt = args.prompt
    print(f"\nConditioning Prompt: {repr(prompt)}")
    print("-" * 50)
    
    x = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
    
    # Generate tokens
    with torch.no_grad():
        y = model.generate(x, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
        generated_text = tokenizer.decode(y[0].tolist())
        print(generated_text)
    print("-" * 50)

if __name__ == "__main__":
    main()
