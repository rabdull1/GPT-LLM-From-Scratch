import os
import sys
import subprocess
import json
import matplotlib.pyplot as plt

def run_cmd(cmd):
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error executing command: {result.stderr}")
    return result

def main():
    # 1. Setup the training parameters
    base_args = [
        sys.executable, "train.py",
        "--vocab_type", "char",
        "--batch_size", "16",
        "--block_size", "128",
        "--max_iters", "400",
        "--eval_interval", "50",
        "--eval_iters", "15",
        "--warmup_iters", "20",
        "--n_embd", "256",
        "--n_head", "8",
    ]
    
    # Define our 5 unique experiment runs (which map to the 4 comparative experiments)
    experiments = {
        "baseline": base_args + ["--lr", "6e-4", "--n_layer", "6", "--dropout", "0.1", "--out_dir", "out_baseline"],
        "lr_low": base_args + ["--lr", "1e-4", "--n_layer", "6", "--dropout", "0.1", "--out_dir", "out_lr_low"],
        "layers_12": base_args + ["--lr", "6e-4", "--n_layer", "12", "--dropout", "0.1", "--out_dir", "out_layers_12"],
        "no_dropout": base_args + ["--lr", "6e-4", "--n_layer", "6", "--no_dropout", "--out_dir", "out_no_dropout"],
        "no_layernorm": base_args + ["--lr", "6e-4", "--n_layer", "6", "--dropout", "0.1", "--no_layernorm", "--out_dir", "out_no_layernorm"],
    }
    
    # Run the downloads script first to make sure input.txt is available
    if not os.path.exists("input.txt"):
        print("Downloading data first...")
        run_cmd([sys.executable, "download_data.py"])
        
    # Run all 5 configurations
    print("=" * 60)
    print("STARTING EXPERIMENT RUNS")
    print("=" * 60)
    
    for name, cmd in experiments.items():
        print(f"\n--- Running Experiment: {name.upper()} ---")
        metrics_file = os.path.join(cmd[cmd.index("--out_dir") + 1], "metrics.json")
        
        # Skip training if metrics already exist to allow resumption
        if os.path.exists(metrics_file):
            print(f"Metrics file {metrics_file} already exists. Skipping training for {name}.")
            continue
            
        run_cmd(cmd)
        
    print("\nAll experiments finished. Generating plots...")
    
    # Load all metrics
    results = {}
    for name, cmd in experiments.items():
        out_dir = cmd[cmd.index("--out_dir") + 1]
        metrics_path = os.path.join(out_dir, "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                results[name] = json.load(f)
        else:
            print(f"Warning: Metrics not found for {name} at {metrics_path}")
            
    if not results:
        print("Error: No experiment results could be loaded. Cannot plot.")
        return
        
    # Generate the 2x2 comparison plot
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("GPT-2 Comparative Training Experiments", fontsize=16, fontweight='bold')
    
    # Helper to plot comparison
    def plot_comparison(ax, run1_name, run2_name, run1_label, run2_label, title):
        if run1_name in results and run2_name in results:
            r1 = results[run1_name]
            r2 = results[run2_name]
            
            # Plot training losses
            ax.plot(r1["step"], r1["train_loss"], 'b--', label=f"{run1_label} (Train)")
            ax.plot(r1["step"], r1["val_loss"], 'b-', label=f"{run1_label} (Val)")
            
            ax.plot(r2["step"], r2["train_loss"], 'r--', label=f"{run2_label} (Train)")
            ax.plot(r2["step"], r2["val_loss"], 'r-', label=f"{run2_label} (Val)")
            
            ax.set_title(title, fontsize=12, fontweight='semibold')
            ax.set_xlabel("Steps")
            ax.set_ylabel("Cross Entropy Loss")
            ax.legend()
            ax.grid(True, linestyle=':', alpha=0.6)
            
            # Set y-limit to avoid huge scales if loss explodes (like in no-layernorm)
            # Find max val excluding inf/nan, capped at 15 for readability
            all_losses = r1["train_loss"] + r1["val_loss"] + r2["train_loss"] + r2["val_loss"]
            valid_losses = [l for l in all_losses if l == l and l != float('inf')]
            if valid_losses:
                max_l = min(max(valid_losses) * 1.1, 12.0)
                min_l = max(min(valid_losses) * 0.9, 0.0)
                ax.set_ylim(min_l, max_l)
        else:
            ax.text(0.5, 0.5, "Data Missing", ha='center', va='center')
            
    # Subplot 1: Different Learning Rates (Baseline 6e-4 vs Low 1e-4)
    plot_comparison(axs[0, 0], "baseline", "lr_low", "LR = 6e-4 (Standard)", "LR = 1e-4 (Low)", "Experiment 1: Learning Rates")
    
    # Subplot 2: Different Transformer Layers (Baseline 6 layers vs 12 layers)
    plot_comparison(axs[0, 1], "baseline", "layers_12", "6 Layers (Shallow)", "12 Layers (Deep)", "Experiment 2: Transformer Layers")
    
    # Subplot 3: With vs Without Dropout (Baseline 0.1 vs No Dropout)
    plot_comparison(axs[1, 0], "baseline", "no_dropout", "Dropout = 0.1", "No Dropout", "Experiment 3: Regularization (Dropout)")
    
    # Subplot 4: With vs Without LayerNorm (Baseline vs No LayerNorm)
    plot_comparison(axs[1, 1], "baseline", "no_layernorm", "With LayerNorm", "No LayerNorm", "Experiment 4: Normalization (LayerNorm)")
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot_path = "loss_curves.png"
    plt.savefig(plot_path, dpi=150)
    print(f"Plots saved successfully to {plot_path}")
    
    # Compile a final summary dictionary
    summary = {}
    for name, r in results.items():
        summary[name] = {
            "final_train_loss": r["train_loss"][-1],
            "final_val_loss": r["val_loss"][-1],
            "min_val_loss": min(r["val_loss"]),
            "step_time_avg_ms": (r["step_time"][-1] / r["step"][-1] * 1000) if r["step"][-1] > 0 else 0
        }
        
    with open("experiment_results.json", "w") as f:
        json.dump(summary, f, indent=4)
        
    print("\nSummary results:")
    print(json.dumps(summary, indent=4))
    
if __name__ == "__main__":
    main()
