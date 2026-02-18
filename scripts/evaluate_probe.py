#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from transformers import AutoModel, AutoTokenizer

sys.path.append(str(Path(__file__).resolve().parents[1]))
from probe_components import FeatureExtractorWithPooling, ProbeHead, ThresholdCalibrator


def load_jsonl(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_torch_dtype(name: str) -> torch.dtype:
    n = str(name).strip().lower()
    if n in {"float16", "fp16", "half"}:
        return torch.float16
    if n in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if n in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported model_torch_dtype: {name}")


def resolve_proj_dim(cfg: Dict, ckpt: Dict) -> int:
    if ckpt.get("proj_dim") is not None:
        return int(ckpt["proj_dim"])
    if cfg.get("per_layer_pool_proj_dim") is not None:
        return int(cfg["per_layer_pool_proj_dim"])
    return int(cfg.get("proj_dim", 768))


def resolve_head_hparams(cfg: Dict, ckpt: Dict):
    head_mode = ckpt.get("head_mode")
    if head_mode is None:
        if cfg.get("head_mode") is not None:
            head_mode = str(cfg["head_mode"]).strip().lower()
        else:
            probe_type = str(cfg.get("probe_type", "mlp")).strip().lower()
            head_mode = "shared_trunk" if probe_type in {"mlp", "linear"} else "shared_trunk"
    else:
        head_mode = str(head_mode).strip().lower()

    if ckpt.get("trunk_hidden_dim") is not None:
        trunk_hidden_dim = int(ckpt["trunk_hidden_dim"])
    elif cfg.get("trunk_hidden_dim") is not None:
        trunk_hidden_dim = int(cfg["trunk_hidden_dim"])
    else:
        trunk_hidden_dim = int(cfg.get("mlp_hidden_dim", 1024))

    if ckpt.get("trunk_dropout") is not None:
        trunk_dropout = float(ckpt["trunk_dropout"])
    elif cfg.get("trunk_dropout") is not None:
        trunk_dropout = float(cfg["trunk_dropout"])
    else:
        trunk_dropout = float(cfg.get("mlp_dropout", 0.2))

    if ckpt.get("separate_hidden_dim") is not None:
        separate_hidden_dim = int(ckpt["separate_hidden_dim"])
    else:
        separate_hidden_dim = int(cfg.get("separate_hidden_dim", trunk_hidden_dim))

    return head_mode, trunk_hidden_dim, trunk_dropout, separate_hidden_dim


def resolve_thresholds(value, num_labels: int) -> List[float]:
    if isinstance(value, list):
        return [float(x) for x in value]
    if isinstance(value, str):
        mode = value.strip().lower()
        if mode in {"per_label_from_val", "auto", "from_val"}:
            return [0.5] * num_labels
        return [float(mode)] * num_labels
    return [float(value)] * num_labels


def resolve_attn_implementation(cfg: Dict, model_source: str):
    explicit = cfg.get("attn_implementation")
    if explicit is not None:
        return str(explicit).strip().lower()

    model_type = str(cfg.get("model_type", "")).strip().lower()
    src = str(model_source).strip().lower()
    if "gemma2" in model_type or "gemma-2" in src or "/gemma" in src:
        return "eager"
    if bool(cfg.get("use_flash_attention_2", True)):
        return "flash_attention_2"
    return None


def safe_div(n: float, d: float) -> float:
    return float(n) / float(d) if d > 0 else 0.0


def per_label_metrics(scores: List[float], labels: List[int], threshold: float) -> Dict:
    tp = tn = fp = fn = 0
    for s, y in zip(scores, labels):
        p = 1 if s >= threshold else 0
        if p == 1 and y == 1:
            tp += 1
        elif p == 0 and y == 0:
            tn += 1
        elif p == 1 and y == 0:
            fp += 1
        else:
            fn += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    acc = safe_div(tp + tn, tp + tn + fp + fn)

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
    }


def pr_curve_points(scores: List[float], labels: List[int], num_thresholds: int = 51) -> List[Dict]:
    pts: List[Dict] = []
    for i in range(num_thresholds):
        t = i / (num_thresholds - 1)
        m = per_label_metrics(scores, labels, t)
        pts.append({"threshold": t, "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
    return pts


@torch.no_grad()
def predict_all(
    feature_extractor,
    probe,
    tokenizer,
    texts: List[str],
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> torch.Tensor:
    all_logits: List[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        feats = feature_extractor(
            input_ids=input_ids,
            attention_mask=attention_mask,
            freeze_backbone=True,
        )
        logits = probe(feats)
        all_logits.append(logits.float().cpu())

    return torch.cat(all_logits, dim=0)


def plot_score_hist(scores: List[float], labels: List[int], out_path: Path, label_name: str) -> None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    plt.figure(figsize=(7, 4.5))
    if neg:
        plt.hist(neg, bins=40, alpha=0.6, label="negative", density=True)
    if pos:
        plt.hist(pos, bins=40, alpha=0.6, label="positive", density=True)
    plt.title(f"Score Distribution: {label_name}")
    plt.xlabel("Predicted probability")
    plt.ylabel("Density")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_pr_curve(points: List[Dict], out_path: Path, label_name: str) -> None:
    rec = [p["recall"] for p in points]
    prec = [p["precision"] for p in points]
    plt.figure(figsize=(6, 5))
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR Curve: {label_name}")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/probe.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-jsonl", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out-dir", type=str, default="out/eval")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_jsonl = args.data_jsonl or cfg["val_file"]

    rows = load_jsonl(data_jsonl)
    texts = [r["text"] for r in rows]

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    label_names = ckpt.get("label_names", cfg.get("label_names", ["hate", "violence"]))

    ckpt_threshold = ckpt.get("threshold", cfg.get("threshold", [0.5] * len(label_names)))
    if args.threshold is not None:
        thresholds: List[float] = [float(args.threshold)] * len(label_names)
    else:
        thresholds = resolve_thresholds(ckpt_threshold, len(label_names))

    temperatures = [float(x) for x in ckpt.get("temperatures", [1.0] * len(label_names))]

    selected_layer_indices = ckpt.get("selected_layer_indices", cfg.get("selected_layer_indices"))
    if selected_layer_indices is None or len(selected_layer_indices) == 0:
        raise ValueError("Checkpoint must contain selected_layer_indices")

    proj_dim = resolve_proj_dim(cfg, ckpt)

    gold = []
    for r in rows:
        if "labels" in r and isinstance(r["labels"], dict):
            gold.append([int(r["labels"].get(name, 0)) for name in label_names])
        else:
            gold.append([int(r.get(name, 0)) for name in label_names])
    gold_t = torch.tensor(gold, dtype=torch.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_source = cfg.get("model_name_or_path", cfg.get("model_path"))
    if not model_source:
        raise ValueError("Provide model_name_or_path (or model_path)")

    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_dtype = parse_torch_dtype(cfg.get("model_torch_dtype", "float16")) if device.type == "cuda" else torch.float32
    model_kwargs = {
        "local_files_only": True,
        "torch_dtype": model_dtype,
        "device_map": None,
    }
    attn_impl = resolve_attn_implementation(cfg, model_source)
    if device.type == "cuda" and attn_impl is not None:
        model_kwargs["attn_implementation"] = attn_impl

    try:
        llm = AutoModel.from_pretrained(model_source, **model_kwargs)
    except Exception:
        model_kwargs.pop("attn_implementation", None)
        llm = AutoModel.from_pretrained(model_source, **model_kwargs)

    llm.to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False

    hidden_size = int(ckpt.get("hidden_size", llm.config.hidden_size))
    feature_extractor = FeatureExtractorWithPooling(
        llm=llm,
        layer_indices=selected_layer_indices,
        hidden_size=hidden_size,
        proj_dim=proj_dim,
    ).to(device=device, dtype=torch.float32)
    feature_extractor.projections.load_state_dict(ckpt["feature_projector_state_dict"])
    feature_extractor.eval()

    head_mode, trunk_hidden_dim, trunk_dropout, separate_hidden_dim = resolve_head_hparams(cfg, ckpt)
    probe = ProbeHead(
        input_dim=feature_extractor.output_dim,
        num_labels=len(label_names),
        head_mode=head_mode,
        trunk_hidden_dim=trunk_hidden_dim,
        trunk_dropout=trunk_dropout,
        separate_hidden_dim=separate_hidden_dim,
    ).to(device=device, dtype=torch.float32)
    probe.load_state_dict(ckpt["probe_state_dict"])
    probe.eval()

    logits = predict_all(
        feature_extractor=feature_extractor,
        probe=probe,
        tokenizer=tokenizer,
        texts=texts,
        batch_size=args.batch_size,
        max_length=int(cfg["max_length"]),
        device=device,
    )

    calibrated_logits = ThresholdCalibrator.apply(logits, temperatures)
    probs = torch.sigmoid(calibrated_logits)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "num_samples": len(rows),
        "label_names": label_names,
        "threshold": {label_names[j]: float(thresholds[j]) for j in range(len(label_names))},
        "temperatures": {label_names[j]: float(temperatures[j]) for j in range(len(label_names))},
        "selected_layer_indices": selected_layer_indices,
        "feature_pooling": "max+attn+proj",
        "proj_dim": proj_dim,
        "head_mode": head_mode,
        "per_label": {},
    }

    predictions_out = out_dir / "predictions_with_gold.jsonl"
    with open(predictions_out, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            item = {
                "text": row["text"],
                "gold": {label_names[j]: int(gold_t[i, j].item()) for j in range(len(label_names))},
                "scores": {label_names[j]: float(probs[i, j].item()) for j in range(len(label_names))},
                "pred": {label_names[j]: int(probs[i, j].item() >= thresholds[j]) for j in range(len(label_names))},
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    macro_f1 = 0.0
    micro_tp = micro_fp = micro_fn = 0

    for j, name in enumerate(label_names):
        scores = [float(x) for x in probs[:, j].tolist()]
        labels = [int(x) for x in gold_t[:, j].tolist()]
        m = per_label_metrics(scores, labels, thresholds[j])
        curve = pr_curve_points(scores, labels)

        best_f1 = max(curve, key=lambda x: x["f1"])

        summary["per_label"][name] = {
            **m,
            "best_f1_over_thresholds": best_f1,
        }

        macro_f1 += m["f1"]
        micro_tp += m["tp"]
        micro_fp += m["fp"]
        micro_fn += m["fn"]

        with open(out_dir / f"pr_points_{name}.json", "w", encoding="utf-8") as f:
            json.dump(curve, f, indent=2)

        plot_score_hist(scores, labels, out_dir / f"score_hist_{name}.png", name)
        plot_pr_curve(curve, out_dir / f"pr_curve_{name}.png", name)

    macro_f1 /= max(len(label_names), 1)
    micro_p = safe_div(micro_tp, micro_tp + micro_fp)
    micro_r = safe_div(micro_tp, micro_tp + micro_fn)
    micro_f1 = safe_div(2 * micro_p * micro_r, micro_p + micro_r)

    thr_t = torch.tensor(thresholds, dtype=probs.dtype).view(1, -1)
    subset_acc = float(((probs >= thr_t).to(torch.int64) == gold_t).all(dim=1).float().mean().item())

    summary["global"] = {
        "subset_accuracy": subset_acc,
        "macro_f1": macro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
    }

    with open(out_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"wrote {predictions_out}")


if __name__ == "__main__":
    main()
