# AGENTS.md

## Project
Gemma probe classifier for multilabel `hate` and `violence`.

## Canonical Paths
- Project root: `/Users/bobbanavya/Documents/Code/gemma_probe`
- Remote host: `root@209.20.159.50 -p 1234`
- Remote project: `/root/gemma-probe`
- Active remote config: `/root/gemma-probe/configs/probe.remote.yaml`

## Required Model Guard
- Must use real Gemma weights under `/root/gemma-probe/models/gemma`.
- Training should fail if model is tiny/random (`hidden_size < 512`).

## Remote Train Command
```bash
cd /root/gemma-probe
python3 train_probe.py --config /root/gemma-probe/configs/probe.remote.yaml
```

## Current Training Defaults (Remote)
- `model_torch_dtype: float16`
- `use_bfloat16_autocast: false`
- `probe_type: mlp`
- `feature_pooling: attn`
- `pooling_set: [attn, max]`
- `selected_layer_indices: [8, 12, 16, 20, 24]`
- `layer_merge: concat`
- `loss_type: focal`
- `class_weight: [1.0, 3.0]`
- `use_weighted_sampler: true`
- `augment_violence_paraphrases: true`
- `violence_augment_factor: 3`

## Evaluation Commands
```bash
python3 /root/gemma-probe/scripts/show_metrics.py --out /root/gemma-probe/out

python3 /root/gemma-probe/scripts/evaluate_probe.py \
  --config /root/gemma-probe/configs/probe.remote.yaml \
  --checkpoint /root/gemma-probe/out/probe.pt \
  --data-jsonl /root/gemma-probe/data/val.jsonl \
  --out-dir /root/gemma-probe/out/eval
```

## Key Outputs
- `/root/gemma-probe/out/metrics.json`
- `/root/gemma-probe/out/epoch_metrics.csv`
- `/root/gemma-probe/out/eval/evaluation_summary.json`
- `/root/gemma-probe/out/eval/predictions_with_gold.jsonl`

## Known Pitfalls
- If `avg_loss=nan`, stop run and verify config/runtime.
- On this stack, BF16 caused non-finite activations for Gemma2; prefer FP16 model dtype.
- If eval throws FP16 overflow in Gemma attention path, ensure latest `scripts/evaluate_probe.py` is deployed.
