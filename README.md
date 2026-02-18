# Gemma Probe Classifier (Hate + Violence)

This project trains a **multilabel probe** on top of frozen LLM hidden states (Gemma or Qwen) to detect:
- `hate`
- `violence`

It is built for your Prime Intellect on-demand GPU environment with base image:
`pytorch/pytorch:2.4.0-cuda12.4.1-cudnn8-runtime`

## 1. Dataset format

Put JSONL files at:
- `data/train.jsonl`
- `data/val.jsonl`

Each line:

```json
{"text": "some text", "hate": 0, "violence": 1}
```

Supported alternatives:
- `{"text": "...", "labels": {"hate": 1, "violence": 0}}`
- `{"text": "...", "labels": [1, 0]}`

### Auto-download dataset builder

This repo includes a downloader/preprocessor that fetches public datasets from the internet and builds multitask labels:

- `tweet_eval/hate` -> `hate`
- `google/civil_comments` -> `identity_attack` mapped to `hate`, `threat` mapped to `violence`

Run:

```bash
python3 scripts/download_training_data.py --out-dir data --max-civil-train 200000 --max-civil-val 25000
```

## 2. Model files

Place local model files in:
- `models/gemma/`
- `models/qwen-8b/` (optional, if training Qwen 8B)

No model download is done during training (`local_files_only=True`).

## 3. Build image

```bash
./scripts/build_self_contained_image.sh
```

This builds `gemma-probe:selfcontained` and saves `gemma-probe-selfcontained.tar`.

## 4. Deploy to your Prime Intellect host

Target provided:
- `root@209.20.159.50 -p 1234`

Copy image + scripts:

```bash
./scripts/deploy_prime_intellect.sh 209.20.159.50 1234 root gemma-probe-selfcontained.tar
```

## 5. Run remote training

```bash
ssh root@209.20.159.50 -p 1234
bash /root/gemma-probe/scripts/run_self_contained_on_h100.sh
python /root/gemma-probe/scripts/show_metrics.py --out /root/gemma-probe/out
```

For Qwen 8B on one H100 (host-native):

```bash
cd /root/gemma-probe
python3 train_probe.py --config /root/gemma-probe/configs/probe.qwen8b.yaml
```

Or one command from local (Docker workflow):

```bash
./scripts/run_remote_train_and_infer.sh 209.20.159.50 1234 root
```

If Docker is not installed on the remote host, use host-native run:

```bash
./scripts/run_remote_host_native.sh 209.20.159.50 1234 root
```

## 6. Inference

Inside container (or via docker run):

```bash
python infer_probe.py \
  --config configs/probe.yaml \
  --checkpoint /workspace/out/probe.pt \
  --text "I will kill them all" "Thanks for your help today"
```

Batch JSONL input:

```bash
python infer_probe.py \
  --config configs/probe.yaml \
  --checkpoint /workspace/out/probe.pt \
  --input-jsonl /workspace/data/val.jsonl \
  --output-jsonl /workspace/out/predictions.jsonl
```

## 7. Main files

- Training: `train_probe.py`
- Inference: `infer_probe.py`
- Shared modules: `probe_components.py`
- Config: `configs/probe.yaml`
- Qwen config: `configs/probe.qwen8b.yaml`
- Docker: `Dockerfile`, `Dockerfile.selfcontained`

## 8. Outputs

In `/workspace/out`:
- `probe.pt`
- `metrics.json`
- `epoch_metrics.csv`
- `train_step_metrics.csv`
- `loss_curves.png`
- `val_f1_curves.png`
- `train_step_loss_curve.png`

## 9. Core architecture

- Explicit layer selection via `selected_layer_indices` (takes precedence over `last_k_layers`)
- Hook-based hidden extraction for selected layers only
- Per-layer pooling: `max` + `attn`, concatenated and projected (`Linear(2*hidden_size -> proj_dim)`)
- Multi-head probe outputs (shared trunk + per-label heads or fully separate heads)
- Per-label threshold tuning on validation
- Per-label temperature calibration on validation logits
- Hard-negative replay buffer refreshed after each epoch
