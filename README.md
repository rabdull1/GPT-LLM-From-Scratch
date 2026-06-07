# GPT-2 From Scratch: Comparative Experiments

This project implements and trains a small GPT-style decoder-only Transformer from scratch in PyTorch. It compares how learning rate, model depth, dropout, and LayerNorm affect training behavior on a character-level text dataset.

The completed experiment outputs include trained checkpoints, per-run metric logs, a combined results summary, a loss-curve plot, and a short report.

## Project Structure

| Path | Description |
| --- | --- |
| `model.py` | GPT model implementation: embeddings, causal self-attention, MLP blocks, optional dropout, optional LayerNorm, and text generation. |
| `dataset.py` | Character and BPE tokenizer helpers plus batch loading for train/validation splits. |
| `train.py` | Single-run training script with configurable hyperparameters, checkpoint saving, and metric logging. |
| `run_experiments.py` | Runs all comparative experiments, skips runs with existing metrics, plots loss curves, and writes summary results. |
| `generate.py` | Loads a trained checkpoint and generates sample text from a prompt. |
| `download_data.py` | Downloads the dataset if `input.txt` is missing. |
| `input.txt` | Training corpus used by the experiments. |
| `requirements.txt` | Python package requirements. |
| `experiment_results.json` | Final summary metrics for all completed experiments. |
| `loss_curves.png` | Combined 2x2 plot comparing training and validation losses. |
| `REPORT.md` | Written analysis of the experiments and conclusions. |
| `out_*` directories | Output folders containing `checkpoint.pt` and `metrics.json` for each run. |

## Requirements

- Python 3.10 or newer recommended
- PyTorch
- NumPy
- Matplotlib
- tiktoken

Install dependencies:

```powershell
pip install -r requirements.txt
```

If using a CUDA-enabled GPU, install a PyTorch build that matches your CUDA version. The scripts automatically use CUDA when available unless `--device cpu` is passed.

## Dataset

The project expects a text dataset at:

```text
input.txt
```

If the file is missing, `run_experiments.py` automatically calls:

```powershell
python download_data.py
```

The completed workspace already includes `input.txt`.

## Run All Experiments

To reproduce the full comparison:

```powershell
python run_experiments.py
```

This script runs five configurations:

| Run | Main Change | Output Directory |
| --- | --- | --- |
| `baseline` | 6 layers, learning rate `6e-4`, dropout `0.1`, LayerNorm enabled | `out_baseline` |
| `lr_low` | Lower learning rate `1e-4` | `out_lr_low` |
| `layers_12` | Deeper model with 12 Transformer layers | `out_layers_12` |
| `no_dropout` | Dropout disabled | `out_no_dropout` |
| `no_layernorm` | LayerNorm disabled | `out_no_layernorm` |

The script is resumable. If an output directory already contains `metrics.json`, that training run is skipped and the existing metrics are reused.

After running, it writes:

- `loss_curves.png`
- `experiment_results.json`

## Train One Model Manually

Example baseline run:

```powershell
python train.py --vocab_type char --batch_size 16 --block_size 128 --max_iters 400 --eval_interval 50 --eval_iters 15 --warmup_iters 20 --n_embd 256 --n_head 8 --lr 6e-4 --n_layer 6 --dropout 0.1 --out_dir out_baseline
```

Useful options:

```text
--lr              Learning rate
--n_layer         Number of Transformer blocks
--n_embd          Embedding dimension
--n_head          Number of attention heads
--dropout         Dropout probability
--no_dropout      Disable dropout
--no_layernorm    Disable LayerNorm
--vocab_type      char or bpe
--batch_size      Batch size
--block_size      Context length
--max_iters       Training iterations
--device          auto, cuda, or cpu
--out_dir         Output folder
```

## Generate Text

Use a trained checkpoint with `generate.py`:

```powershell
python generate.py --checkpoint out_no_dropout\checkpoint.pt --prompt "ROMEO:" --max_new_tokens 120 --device cpu
```

The best checkpoint from the completed experiments is in:

```text
out_no_dropout\checkpoint.pt
```

You can adjust sampling with:

```text
--temperature
--top_k
--max_new_tokens
```

## Completed Results

| Experiment | Final Train Loss | Final Val Loss | Min Val Loss | Avg Step Time |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 2.2270 | 2.2494 | 2.2494 | 1584.14 ms |
| Low learning rate | 2.4185 | 2.3940 | 2.3940 | 1594.22 ms |
| 12 layers | 2.2064 | 2.2215 | 2.2215 | 3114.63 ms |
| No dropout | 2.1446 | 2.1570 | 2.1570 | 1236.60 ms |
| No LayerNorm | 2.4082 | 2.4086 | 2.4086 | 1525.60 ms |

## Main Findings

- The no-dropout model produced the best validation loss: `2.1570`.
- The 12-layer model improved slightly over the 6-layer baseline but required almost twice the average step time.
- The lower learning rate learned too slowly for the 400-iteration training budget.
- Removing LayerNorm produced the weakest validation loss, showing that LayerNorm is important for stable Transformer training.

## Best Configuration

For this experiment budget, the best-performing setup was:

```text
6 Transformer layers
n_embd = 256
n_head = 8
learning rate = 6e-4
dropout disabled
LayerNorm enabled
character-level tokenizer
```

## Notes

- The generated text is expected to be rough because the model is small and trained for only 400 iterations.
- `run_experiments.py` regenerates plots and summary JSON without retraining completed runs.
- `REPORT.md` contains the final written analysis suitable for submission.
