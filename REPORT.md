# GPT-2 Comparative Training Experiments

## Objective

This project trains a small GPT-style decoder-only Transformer from scratch and compares how key architectural and optimization choices affect training and validation loss.

The experiments vary four factors:

- Learning rate: standard `6e-4` vs lower `1e-4`
- Depth: `6` Transformer layers vs `12` Transformer layers
- Dropout: `0.1` dropout vs no dropout
- Normalization: LayerNorm enabled vs disabled

All runs use character-level tokenization, `batch_size=16`, `block_size=128`, `n_embd=256`, `n_head=8`, `max_iters=400`, and validation every 50 steps.

## Results

| Experiment | Final Train Loss | Final Val Loss | Min Val Loss | Avg Step Time |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 2.2270 | 2.2494 | 2.2494 | 1584.14 ms |
| Low learning rate | 2.4185 | 2.3940 | 2.3940 | 1594.22 ms |
| 12 layers | 2.2064 | 2.2215 | 2.2215 | 3114.63 ms |
| No dropout | 2.1446 | 2.1570 | 2.1570 | 1236.60 ms |
| No LayerNorm | 2.4082 | 2.4086 | 2.4086 | 1525.60 ms |

The combined loss curves are saved in `loss_curves.png`.

## Analysis

The no-dropout model achieved the best validation loss in this short training budget. Its final validation loss was `2.1570`, compared with the baseline's `2.2494`. This suggests that for this small dataset/model setting and only 400 iterations, dropout regularization slowed optimization more than it helped generalization.

The 12-layer model slightly improved over the 6-layer baseline, reaching a validation loss of `2.2215`. However, it was almost twice as slow per step, averaging about `3114.63 ms` compared with `1584.14 ms` for the baseline. The deeper model may become more useful with more training, but under this budget the gain is modest relative to the compute cost.

The lower learning rate underperformed the baseline, ending at `2.3940` validation loss. This indicates that `1e-4` was too conservative for the 400-step schedule and did not let the model learn quickly enough.

Removing LayerNorm also hurt performance, producing the weakest validation loss at `2.4086`. This confirms that LayerNorm is important for stable and effective Transformer training, even in a compact implementation.

## Conclusion

For this experiment set, the best configuration was the 6-layer model without dropout. The most important negative result was removing LayerNorm, which reduced training effectiveness. Increasing depth helped slightly but was much more expensive, while lowering the learning rate made the model learn too slowly for the chosen iteration budget.

The trained checkpoints can be sampled with `generate.py`. For example:

```powershell
python generate.py --checkpoint out_no_dropout\checkpoint.pt --prompt "ROMEO:" --max_new_tokens 120 --device cpu
```
