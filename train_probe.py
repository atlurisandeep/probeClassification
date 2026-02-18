import argparse
import contextlib
import csv
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import yaml
from transformers import AutoModel, AutoTokenizer

from probe_components import (
    FeatureExtractorWithPooling,
    HardNegativeBuffer,
    LayerSelector,
    ProbeHead,
    ThresholdCalibrator,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class JsonlTextDataset(Dataset):
    def __init__(self, path: str, label_names: List[str], initial_samples: List[Tuple[str, torch.Tensor]] = None):
        self.samples: List[Tuple[str, torch.Tensor]] = []
        self.label_names = label_names
        if initial_samples is not None:
            self.samples = initial_samples
            return

        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                text = row.get("text")
                if text is None:
                    raise ValueError(f"Missing 'text' at {path}:{line_no}")
                labels = self._parse_labels(row, path, line_no)
                self.samples.append((text, labels))
        if not self.samples:
            raise ValueError(f"No samples found in {path}")

    def _parse_labels(self, row: Dict, path: str, line_no: int) -> torch.Tensor:
        if "labels" in row and isinstance(row["labels"], dict):
            vals = [float(row["labels"].get(name, 0.0)) for name in self.label_names]
            return torch.tensor(vals, dtype=torch.float32)

        if "labels" in row and isinstance(row["labels"], list):
            vals = row["labels"]
            if len(vals) != len(self.label_names):
                raise ValueError(
                    f"labels length mismatch at {path}:{line_no}. "
                    f"Expected {len(self.label_names)}, got {len(vals)}"
                )
            return torch.tensor([float(v) for v in vals], dtype=torch.float32)

        if all(name in row for name in self.label_names):
            return torch.tensor([float(row[name]) for name in self.label_names], dtype=torch.float32)

        if "label" in row:
            vals = [0.0] * len(self.label_names)
            vals[0] = float(row["label"])
            return torch.tensor(vals, dtype=torch.float32)

        raise ValueError(
            f"Missing labels at {path}:{line_no}. Provide either 'labels', "
            f"all explicit label columns {self.label_names}, or 'label'."
        )

    def clone_with_extra(self, extra_samples: List[Tuple[str, torch.Tensor]]) -> "JsonlTextDataset":
        merged = list(self.samples)
        if extra_samples:
            merged.extend(extra_samples)
        return JsonlTextDataset(path="", label_names=self.label_names, initial_samples=merged)

    def positive_counts(self) -> torch.Tensor:
        return torch.stack([x[1] for x in self.samples], dim=0).sum(dim=0)

    def sample_weights(self, pos_multipliers: torch.Tensor, negative_weight: float = 1.0) -> torch.Tensor:
        w = torch.full((len(self.samples),), float(negative_weight), dtype=torch.float32)
        for i, (_, y) in enumerate(self.samples):
            pos_idx = (y > 0.5).nonzero(as_tuple=False).view(-1)
            if pos_idx.numel() > 0:
                w[i] = torch.max(pos_multipliers[pos_idx])
        return w

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[str, torch.Tensor]:
        return self.samples[idx]


@dataclass
class Batch:
    texts: List[str]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


def make_collate_fn(tokenizer, max_length: int):
    def _collate(items: List[Tuple[str, torch.Tensor]]) -> Batch:
        texts = [x[0] for x in items]
        labels = torch.stack([x[1] for x in items], dim=0).to(dtype=torch.float32)
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        return Batch(
            texts=texts,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            labels=labels,
        )

    return _collate


class MultiLabelFocalLoss(nn.Module):
    def __init__(self, pos_weight: torch.Tensor, label_weight: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)
        self.register_buffer("label_weight", label_weight)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )
        p = torch.sigmoid(logits)
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        mod = (1.0 - p_t).clamp(min=1e-6).pow(self.gamma)
        weighted = mod * bce * self.label_weight.view(1, -1)
        return weighted.mean()


class WeightedBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight: torch.Tensor, label_weight: torch.Tensor):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)
        self.register_buffer("label_weight", label_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )
        weighted = bce * self.label_weight.view(1, -1)
        return weighted.mean()


def configure_hardware(device: torch.device, cfg: Dict) -> None:
    if device.type != "cuda":
        return
    if bool(cfg.get("use_tf32", True)):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if bool(cfg.get("cudnn_benchmark", True)):
        torch.backends.cudnn.benchmark = True


def move_batch_to_device(batch: Batch, device: torch.device) -> Batch:
    non_blocking = device.type == "cuda"
    return Batch(
        texts=batch.texts,
        input_ids=batch.input_ids.to(device, non_blocking=non_blocking),
        attention_mask=batch.attention_mask.to(device, non_blocking=non_blocking),
        labels=batch.labels.to(device, non_blocking=non_blocking),
    )


def build_autocast_ctx(device: torch.device, cfg: Dict):
    if device.type == "cuda" and bool(cfg.get("use_bfloat16_autocast", False)):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def safe_div(n: float, d: float) -> float:
    return float(n) / float(d) if d > 0 else 0.0


def human_duration(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def utc_now_str() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")


def normalize_thresholds(threshold: Union[float, List[float]], num_labels: int) -> List[float]:
    if isinstance(threshold, list):
        if len(threshold) != num_labels:
            raise ValueError(f"threshold list len {len(threshold)} != num_labels {num_labels}")
        return [float(x) for x in threshold]
    return [float(threshold)] * num_labels


def multilabel_metrics(logits: torch.Tensor, labels: torch.Tensor, threshold: Union[float, List[float]]) -> Dict:
    probs = torch.sigmoid(logits)
    thr = torch.tensor(normalize_thresholds(threshold, labels.size(1)), dtype=probs.dtype).view(1, -1)
    preds = (probs >= thr).to(dtype=torch.int64)
    gold = labels.to(dtype=torch.int64)

    num_labels = labels.size(1)
    per_label = []
    tp_all = fp_all = fn_all = tn_all = 0

    for i in range(num_labels):
        p = preds[:, i]
        y = gold[:, i]
        tp = int(((p == 1) & (y == 1)).sum().item())
        tn = int(((p == 0) & (y == 0)).sum().item())
        fp = int(((p == 1) & (y == 0)).sum().item())
        fn = int(((p == 0) & (y == 1)).sum().item())
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        tp_all += tp
        tn_all += tn
        fp_all += fp
        fn_all += fn
        per_label.append({"tp": tp, "tn": tn, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1})

    macro_precision = sum(m["precision"] for m in per_label) / max(len(per_label), 1)
    macro_recall = sum(m["recall"] for m in per_label) / max(len(per_label), 1)
    macro_f1 = sum(m["f1"] for m in per_label) / max(len(per_label), 1)
    micro_precision = safe_div(tp_all, tp_all + fp_all)
    micro_recall = safe_div(tp_all, tp_all + fn_all)
    micro_f1 = safe_div(2 * micro_precision * micro_recall, micro_precision + micro_recall)
    subset_accuracy = float((preds == gold).all(dim=1).float().mean().item())

    return {
        "subset_accuracy": subset_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "tp_all": tp_all,
        "tn_all": tn_all,
        "fp_all": fp_all,
        "fn_all": fn_all,
        "per_label": per_label,
    }


@torch.no_grad()
def evaluate(
    feature_extractor: FeatureExtractorWithPooling,
    probe,
    dataloader: DataLoader,
    device: torch.device,
    cfg: Dict,
    criterion,
    threshold: Union[float, List[float]],
    return_raw: bool = False,
) -> Dict:
    feature_extractor.eval()
    probe.eval()

    total_loss = 0.0
    total_items = 0
    logits_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    texts_list: List[str] = []

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        with build_autocast_ctx(device, cfg):
            feats = feature_extractor(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                freeze_backbone=True,
            )
            logits = probe(feats)
            loss = criterion(logits.float(), batch.labels.float())

        total_loss += float(loss.item()) * batch.labels.size(0)
        total_items += batch.labels.size(0)
        logits_list.append(logits.float().cpu())
        labels_list.append(batch.labels.float().cpu())
        texts_list.extend(batch.texts)

    all_logits = torch.cat(logits_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    m = multilabel_metrics(all_logits, all_labels, threshold=threshold)
    out = {"loss": total_loss / max(total_items, 1), **m, "total_samples": total_items}
    if return_raw:
        out["all_logits"] = all_logits
        out["all_labels"] = all_labels
        out["all_texts"] = texts_list
    return out


def best_thresholds_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> List[float]:
    probs = torch.sigmoid(logits)
    num_labels = labels.size(1)
    out: List[float] = []
    for j in range(num_labels):
        best_t = 0.5
        best_f1 = -1.0
        p = probs[:, j]
        y = labels[:, j].to(torch.int64)
        for t in [x / 100.0 for x in range(2, 99)]:
            pred = (p >= t).to(torch.int64)
            tp = int(((pred == 1) & (y == 1)).sum().item())
            fp = int(((pred == 1) & (y == 0)).sum().item())
            fn = int(((pred == 0) & (y == 1)).sum().item())
            precision = safe_div(tp, tp + fp)
            recall = safe_div(tp, tp + fn)
            f1 = safe_div(2 * precision * recall, precision + recall)
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
        out.append(float(best_t))
    return out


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


def _replace_words(text: str, mapping: Dict[str, List[str]], rng: random.Random) -> str:
    out = text
    for src, choices in mapping.items():
        pat = re.compile(rf"\b{re.escape(src)}\b", flags=re.IGNORECASE)
        if pat.search(out):
            out = pat.sub(rng.choice(choices), out, count=1)
    return out


def violence_paraphrases(text: str, max_variants: int, rng: random.Random) -> List[str]:
    mapping = {
        "kill": ["harm", "eliminate", "take down"],
        "attack": ["assault", "strike", "go after"],
        "shoot": ["fire at", "open fire on"],
        "stab": ["knife", "attack with a blade"],
        "beat": ["assault", "physically attack"],
        "bomb": ["blow up", "detonate against"],
        "destroy": ["wipe out", "ruin"],
        "burn": ["set fire to", "torch"],
        "hurt": ["harm", "injure"],
        "fight": ["violently confront", "clash with"],
    }
    variants = set()

    v1 = _replace_words(text, mapping, rng).strip()
    if v1 and v1 != text:
        variants.add(v1)

    wrappers = [
        "I am threatening to {}",
        "I plan to {}",
        "We should {}",
        "Let's {}",
        "People should {}",
    ]
    base = text.strip().rstrip(".!?")
    if base:
        for w in wrappers:
            variants.add(w.format(base.lower()))

    out = [v for v in variants if v and v != text]
    rng.shuffle(out)
    return out[:max_variants]


def augment_violence_samples_inplace(train_ds: JsonlTextDataset, cfg: Dict, seed: int) -> int:
    if not bool(cfg.get("augment_violence_paraphrases", False)):
        return 0
    if "violence" not in train_ds.label_names:
        return 0

    violence_idx = train_ds.label_names.index("violence")
    factor = int(cfg.get("violence_augment_factor", 3))
    max_per_text = int(cfg.get("violence_max_paraphrases_per_text", 4))
    if factor <= 1 or max_per_text <= 0:
        return 0

    rng = random.Random(seed)
    added: List[Tuple[str, torch.Tensor]] = []
    for text, y in train_ds.samples:
        if float(y[violence_idx].item()) < 0.5:
            continue
        vars_ = violence_paraphrases(text, max_variants=max_per_text, rng=rng)
        target_n = min(len(vars_), factor - 1)
        for v in vars_[:target_n]:
            added.append((v, y.clone()))

    if added:
        train_ds.samples.extend(added)
    return len(added)


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_curves(output_dir: Path, step_rows: List[Dict], epoch_rows: List[Dict]) -> None:
    if not epoch_rows:
        return

    epochs = [int(r["epoch"]) for r in epoch_rows]
    train_loss = [float(r["train_loss"]) for r in epoch_rows]
    val_loss = [float(r["val_loss"]) for r in epoch_rows]
    macro_f1 = [float(r["val_macro_f1"]) for r in epoch_rows]
    micro_f1 = [float(r["val_micro_f1"]) for r in epoch_rows]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", label="train_loss")
    plt.plot(epochs, val_loss, marker="o", label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, macro_f1, marker="o", label="val_macro_f1")
    plt.plot(epochs, micro_f1, marker="o", label="val_micro_f1")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Validation F1")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "val_f1_curves.png", dpi=150)
    plt.close()

    if step_rows:
        steps = [int(r["global_step"]) for r in step_rows]
        step_loss = [float(r["step_loss"]) for r in step_rows]
        plt.figure(figsize=(8, 5))
        plt.plot(steps, step_loss, linewidth=1.0)
        plt.xlabel("Global Step")
        plt.ylabel("Step Loss")
        plt.title("Training Step Loss")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "train_step_loss_curve.png", dpi=150)
        plt.close()


def build_warmup_cosine_lambda(total_steps: int, warmup_steps: int, min_lr_ratio: float):
    total_steps = max(total_steps, 1)
    warmup_steps = max(min(warmup_steps, total_steps - 1), 0)
    min_lr_ratio = float(min(max(min_lr_ratio, 0.0), 1.0))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return _lr_lambda


def build_train_loader(
    train_ds: JsonlTextDataset,
    cfg: Dict,
    tokenizer,
    pos_weight: torch.Tensor,
) -> DataLoader:
    collate_fn = make_collate_fn(tokenizer, int(cfg["max_length"]))
    num_workers = int(cfg["num_workers"])
    common_loader_kwargs = {
        "batch_size": int(cfg["batch_size"]),
        "num_workers": num_workers,
        "pin_memory": bool(cfg.get("pin_memory", True)),
        "collate_fn": collate_fn,
    }
    if num_workers > 0:
        common_loader_kwargs["persistent_workers"] = True
        common_loader_kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 4))

    use_weighted_sampler = bool(cfg.get("use_weighted_sampler", True))
    if use_weighted_sampler:
        sampler_mode = str(cfg.get("sampler_pos_mode", "sqrt")).strip().lower()
        sampler_raw = pos_weight.clone()
        if sampler_mode == "raw":
            pass
        elif sampler_mode == "log":
            sampler_raw = torch.log1p(sampler_raw)
        else:
            sampler_raw = torch.sqrt(sampler_raw)
        sampler_cap = float(cfg.get("sampler_weight_cap", 25.0))
        sampler_mult = sampler_raw.clamp(min=1.0, max=sampler_cap)
        neg_w = float(cfg.get("sampler_negative_weight", 1.0))
        sample_w = train_ds.sample_weights(sampler_mult, negative_weight=neg_w)
        train_sampler = WeightedRandomSampler(weights=sample_w.double(), num_samples=len(sample_w), replacement=True)
        return DataLoader(train_ds, sampler=train_sampler, shuffle=False, **common_loader_kwargs)

    return DataLoader(train_ds, shuffle=True, **common_loader_kwargs)


def compute_pos_and_class_weights(train_ds: JsonlTextDataset, cfg: Dict, num_labels: int):
    pos_weight_cfg = cfg.get("pos_weight")
    if pos_weight_cfg is not None:
        pos_weight = torch.tensor([float(x) for x in pos_weight_cfg], dtype=torch.float32)
        if pos_weight.numel() != num_labels:
            raise ValueError(f"pos_weight size {pos_weight.numel()} != num_labels {num_labels}")
    elif bool(cfg.get("auto_pos_weight", True)):
        pos_counts = train_ds.positive_counts()
        neg_counts = len(train_ds) - pos_counts
        raw = (neg_counts / pos_counts.clamp(min=1.0)).to(dtype=torch.float32)
        mode = str(cfg.get("pos_weight_mode", "sqrt")).strip().lower()
        if mode == "sqrt":
            raw = torch.sqrt(raw)
        elif mode == "log":
            raw = torch.log1p(raw)
        cap = float(cfg.get("pos_weight_cap", 20.0))
        pos_weight = raw.clamp(min=1.0, max=cap)
    else:
        pos_weight = torch.ones(num_labels, dtype=torch.float32)

    class_weight_cfg = cfg.get("class_weight")
    if class_weight_cfg is not None:
        class_weight = torch.tensor([float(x) for x in class_weight_cfg], dtype=torch.float32)
        if class_weight.numel() != num_labels:
            raise ValueError(f"class_weight size {class_weight.numel()} != num_labels {num_labels}")
    elif bool(cfg.get("auto_class_weight", False)):
        pos_counts = train_ds.positive_counts()
        neg_counts = len(train_ds) - pos_counts
        raw = (neg_counts / pos_counts.clamp(min=1.0)).to(dtype=torch.float32)
        mode = str(cfg.get("class_weight_mode", "sqrt")).strip().lower()
        if mode == "sqrt":
            raw = torch.sqrt(raw)
        elif mode == "log":
            raw = torch.log1p(raw)
        cap = float(cfg.get("class_weight_cap", 10.0))
        class_weight = raw.clamp(min=1.0, max=cap)
    else:
        class_weight = torch.ones(num_labels, dtype=torch.float32)

    return pos_weight, class_weight


def resolve_proj_dim(cfg: Dict) -> int:
    if cfg.get("per_layer_pool_proj_dim") is not None:
        return int(cfg["per_layer_pool_proj_dim"])
    return int(cfg.get("proj_dim", 768))


def resolve_head_hparams(cfg: Dict):
    if cfg.get("head_mode") is not None:
        head_mode = str(cfg.get("head_mode")).strip().lower()
    else:
        probe_type = str(cfg.get("probe_type", "mlp")).strip().lower()
        head_mode = "shared_trunk" if probe_type in {"mlp", "linear"} else "shared_trunk"

    if cfg.get("trunk_hidden_dim") is not None:
        trunk_hidden_dim = int(cfg["trunk_hidden_dim"])
    else:
        trunk_hidden_dim = int(cfg.get("mlp_hidden_dim", 1024))

    if cfg.get("trunk_dropout") is not None:
        trunk_dropout = float(cfg["trunk_dropout"])
    else:
        trunk_dropout = float(cfg.get("mlp_dropout", 0.2))

    separate_hidden_dim = int(cfg.get("separate_hidden_dim", trunk_hidden_dim))
    return head_mode, trunk_hidden_dim, trunk_dropout, separate_hidden_dim


def resolve_hard_negative_params(cfg: Dict, num_labels: int):
    enabled = bool(cfg.get("hard_negative_mining", True))
    add_top_k = int(cfg.get("hard_negatives_per_epoch_per_label", cfg.get("hard_negative_add_top_k_per_label", 200)))
    sample_size = int(cfg.get("hard_negative_sample_size_per_epoch", add_top_k * max(num_labels, 1)))

    if cfg.get("hard_negative_capacity_per_label") is not None:
        per_label_capacity = int(cfg["hard_negative_capacity_per_label"])
    elif cfg.get("hard_negative_buffer_size") is not None:
        total_cap = int(cfg["hard_negative_buffer_size"])
        per_label_capacity = max(int(math.ceil(total_cap / max(num_labels, 1))), 1)
    else:
        per_label_capacity = 2000

    return enabled, per_label_capacity, add_top_k, sample_size


def resolve_attn_implementation(cfg: Dict, model_source: str) -> Union[str, None]:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    label_names = cfg.get("label_names", ["hate", "violence"])
    if not isinstance(label_names, list) or len(label_names) == 0:
        raise ValueError("label_names must be a non-empty list")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_hardware(device, cfg)

    output_dir = Path(cfg["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    model_source = cfg.get("model_name_or_path", cfg.get("model_path"))
    if not model_source:
        raise ValueError("Provide model_name_or_path (or model_path for backward compatibility)")

    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_dtype = parse_torch_dtype(cfg.get("model_torch_dtype", "float16")) if device.type == "cuda" else torch.float32
    model_kwargs = {"local_files_only": True, "torch_dtype": model_dtype, "device_map": None}
    attn_impl = resolve_attn_implementation(cfg, model_source)
    if device.type == "cuda" and attn_impl is not None:
        model_kwargs["attn_implementation"] = attn_impl

    try:
        llm = AutoModel.from_pretrained(model_source, **model_kwargs)
    except Exception as e:
        if model_kwargs.get("attn_implementation") is not None:
            failed_impl = model_kwargs.get("attn_implementation")
            print(f"attn_implementation={failed_impl} unavailable ({e}), falling back to default attention", flush=True)
            model_kwargs.pop("attn_implementation", None)
            llm = AutoModel.from_pretrained(model_source, **model_kwargs)
        else:
            raise
    attn_impl_effective = model_kwargs.get("attn_implementation", "default")

    llm.to(device)
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False

    hidden_size = int(llm.config.hidden_size)
    min_hidden_size = int(cfg.get("min_hidden_size", 512))
    if hidden_size < min_hidden_size:
        raise ValueError(
            f"Backbone hidden_size={hidden_size} is too small (<{min_hidden_size}). "
            "This looks like a tiny/random checkpoint."
        )

    total_layers = int(llm.config.num_hidden_layers)
    layer_selector = LayerSelector(
        total_layers=total_layers,
        last_k_layers=int(cfg.get("last_k_layers", 4)),
        selected_layer_indices=cfg.get("selected_layer_indices"),
    )
    effective_layer_ids = layer_selector.layer_indices

    proj_dim = resolve_proj_dim(cfg)
    feature_extractor = FeatureExtractorWithPooling(
        llm=llm,
        layer_indices=effective_layer_ids,
        hidden_size=hidden_size,
        proj_dim=proj_dim,
    ).to(device=device, dtype=torch.float32)

    num_labels = len(label_names)
    head_mode, trunk_hidden_dim, trunk_dropout, separate_hidden_dim = resolve_head_hparams(cfg)
    probe = ProbeHead(
        input_dim=feature_extractor.output_dim,
        num_labels=num_labels,
        head_mode=head_mode,
        trunk_hidden_dim=trunk_hidden_dim,
        trunk_dropout=trunk_dropout,
        separate_hidden_dim=separate_hidden_dim,
    ).to(device=device, dtype=torch.float32)

    train_ds_base = JsonlTextDataset(cfg["train_file"], label_names=label_names)
    val_ds = JsonlTextDataset(cfg["val_file"], label_names=label_names)
    num_added_aug = augment_violence_samples_inplace(
        train_ds_base,
        cfg=cfg,
        seed=int(cfg["seed"]),
    )

    hard_negative_enabled, hn_capacity_per_label, hn_add_top_k, hn_sample_size = resolve_hard_negative_params(cfg, num_labels)
    hard_buffer = HardNegativeBuffer(
        label_names=label_names,
        per_label_capacity=hn_capacity_per_label,
        add_top_k_per_label=hn_add_top_k,
        sample_size_per_epoch=hn_sample_size,
        seed=int(cfg["seed"]),
    )

    collate_fn = make_collate_fn(tokenizer, int(cfg["max_length"]))
    num_workers = int(cfg["num_workers"])
    common_loader_kwargs = {
        "batch_size": int(cfg["batch_size"]),
        "num_workers": num_workers,
        "pin_memory": bool(cfg.get("pin_memory", True)),
        "collate_fn": collate_fn,
    }
    if num_workers > 0:
        common_loader_kwargs["persistent_workers"] = True
        common_loader_kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 4))
    val_loader = DataLoader(val_ds, shuffle=False, **common_loader_kwargs)

    params = list(feature_extractor.projections.parameters()) + list(probe.parameters())
    optim_kwargs = {}
    if device.type == "cuda":
        optim_kwargs["fused"] = bool(cfg.get("fused_adamw", True))
    try:
        optimizer = torch.optim.AdamW(
            params,
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
            **optim_kwargs,
        )
    except TypeError:
        optimizer = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    grad_clip_norm = float(cfg.get("grad_clip_norm", 1.0))
    max_nan_steps = int(cfg.get("max_nan_steps", 20))
    nan_steps = 0
    step_metrics_rows: List[Dict] = []
    epoch_metrics_rows: List[Dict] = []
    global_step = 0
    train_start = time.perf_counter()

    warmup_ratio = float(cfg.get("warmup_ratio", 0.05))
    use_lr_scheduler = bool(cfg.get("use_lr_scheduler", True))
    min_lr_ratio = float(cfg.get("min_lr_ratio", 0.1))
    scheduler = None

    early_stopping_patience = int(cfg.get("early_stopping_patience", 3))
    early_stopping_min_delta = float(cfg.get("early_stopping_min_delta", 1e-4))
    epochs_no_improve = 0

    loss_type = str(cfg.get("loss_type", "focal")).strip().lower()

    print(
        (
            f"[TRAINING STARTED] {utc_now_str()} | device={device} | "
            f"model={model_source} | hidden_size={hidden_size} | "
            f"attn_impl={attn_impl_effective} | "
            f"selected_layers={effective_layer_ids} | "
            f"proj_dim={proj_dim} | feature_dim={feature_extractor.output_dim} | "
            f"epochs={int(cfg['epochs'])} | train_samples={len(train_ds_base)} | val_samples={len(val_ds)} | "
            f"head_mode={head_mode} | "
            f"hard_negative_mining={hard_negative_enabled} | "
            f"augmented_violence_rows={num_added_aug} | output_dir={output_dir}"
        ),
        flush=True,
    )

    best_macro_f1 = -1.0
    best_epoch = -1
    best_path = output_dir / "probe.pt"

    for epoch in range(1, int(cfg["epochs"]) + 1):
        extra_samples = hard_buffer.sample_for_epoch() if hard_negative_enabled else []
        train_ds = train_ds_base.clone_with_extra(extra_samples)
        pos_weight, class_weight = compute_pos_and_class_weights(train_ds, cfg, num_labels)

        if loss_type == "focal":
            criterion = MultiLabelFocalLoss(
                pos_weight=pos_weight.to(device),
                label_weight=class_weight.to(device),
                gamma=float(cfg.get("focal_gamma", 2.0)),
            )
        else:
            criterion = WeightedBCEWithLogitsLoss(
                pos_weight=pos_weight.to(device),
                label_weight=class_weight.to(device),
            )

        train_loader = build_train_loader(train_ds, cfg, tokenizer, pos_weight)

        steps_per_epoch = len(train_loader)
        total_train_steps = int(cfg["epochs"]) * max(steps_per_epoch, 1)
        warmup_steps = int(total_train_steps * max(warmup_ratio, 0.0))
        if scheduler is None and use_lr_scheduler:
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=build_warmup_cosine_lambda(total_train_steps, warmup_steps, min_lr_ratio),
            )

        feature_extractor.train()
        probe.train()
        running_loss = 0.0
        seen = 0
        epoch_start = time.perf_counter()

        for step, batch in enumerate(train_loader, start=1):
            step_start = time.perf_counter()
            batch = move_batch_to_device(batch, device)

            with build_autocast_ctx(device, cfg):
                feats = feature_extractor(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    freeze_backbone=True,
                )
                logits = probe(feats)
                loss = criterion(logits.float(), batch.labels.float())

            if not torch.isfinite(loss):
                nan_steps += 1
                print(
                    (
                        f"[warning] non-finite loss at epoch={epoch} step={step} "
                        f"lr={optimizer.param_groups[0]['lr']:.6g} nan_steps={nan_steps}"
                    ),
                    flush=True,
                )
                optimizer.zero_grad(set_to_none=True)
                if nan_steps >= max_nan_steps:
                    raise RuntimeError(
                        f"Aborting: encountered {nan_steps} non-finite loss steps. "
                        "Lower lr or verify model/data numerics."
                    )
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
            if not torch.isfinite(grad_norm):
                nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if nan_steps >= max_nan_steps:
                    raise RuntimeError(f"Aborting: encountered {nan_steps} non-finite gradient steps.")
                continue

            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            running_loss += float(loss.item()) * batch.labels.size(0)
            seen += batch.labels.size(0)
            global_step += 1

            step_time = max(time.perf_counter() - step_start, 1e-8)
            samples_per_sec = batch.labels.size(0) / step_time
            gpu_mem_gb = torch.cuda.max_memory_allocated(device=device) / (1024 ** 3) if device.type == "cuda" else 0.0

            step_metrics_rows.append(
                {
                    "epoch": epoch,
                    "step_in_epoch": step,
                    "global_step": global_step,
                    "step_loss": float(loss.item()),
                    "running_train_loss": float(running_loss / max(seen, 1)),
                    "samples_per_sec": float(samples_per_sec),
                    "gpu_mem_gb": float(gpu_mem_gb),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "hard_buffer_size": hard_buffer.size(),
                }
            )

            if step % int(cfg["log_every"]) == 0 or step == steps_per_epoch:
                elapsed = time.perf_counter() - train_start
                completed_steps = (epoch - 1) * steps_per_epoch + step
                avg_step_seconds = elapsed / max(completed_steps, 1)
                remaining_steps = max(total_train_steps - completed_steps, 0)
                eta_seconds = avg_step_seconds * remaining_steps
                epoch_pct = (step / max(steps_per_epoch, 1)) * 100.0
                total_pct = (completed_steps / max(total_train_steps, 1)) * 100.0
                print(
                    (
                        f"[progress] epoch {epoch}/{int(cfg['epochs'])} "
                        f"step {step}/{steps_per_epoch} ({epoch_pct:.1f}% epoch, {total_pct:.1f}% total) "
                        f"avg_loss={running_loss / max(seen,1):.4f} "
                        f"samples/s={samples_per_sec:.1f} "
                        f"hard_buffer={hard_buffer.size()} "
                        f"elapsed={human_duration(elapsed)} "
                        f"eta={human_duration(eta_seconds)}"
                    ),
                    flush=True,
                )

        raw_eval = evaluate(
            feature_extractor=feature_extractor,
            probe=probe,
            dataloader=val_loader,
            device=device,
            cfg=cfg,
            criterion=criterion,
            threshold=0.5,
            return_raw=True,
        )

        tuned_thresholds = best_thresholds_from_logits(raw_eval["all_logits"], raw_eval["all_labels"])
        tuned_m = multilabel_metrics(raw_eval["all_logits"], raw_eval["all_labels"], threshold=tuned_thresholds)
        val_metrics = {"loss": raw_eval["loss"], **tuned_m, "total_samples": raw_eval["total_samples"]}

        val_probs = torch.sigmoid(raw_eval["all_logits"])
        if hard_negative_enabled:
            hard_added = hard_buffer.update(
                texts=raw_eval["all_texts"],
                probs=val_probs,
                labels=raw_eval["all_labels"],
                thresholds=tuned_thresholds,
            )
        else:
            hard_added = 0

        train_loss = running_loss / max(seen, 1)
        epoch_seconds = time.perf_counter() - epoch_start

        epoch_row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_metrics["loss"]),
            "val_subset_accuracy": float(val_metrics["subset_accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_micro_f1": float(val_metrics["micro_f1"]),
            "epoch_seconds": float(epoch_seconds),
            "hard_buffer_size": hard_buffer.size(),
            "hard_added": int(hard_added),
        }
        for i, name in enumerate(label_names):
            epoch_row[f"val_{name}_precision"] = float(val_metrics["per_label"][i]["precision"])
            epoch_row[f"val_{name}_recall"] = float(val_metrics["per_label"][i]["recall"])
            epoch_row[f"val_{name}_f1"] = float(val_metrics["per_label"][i]["f1"])
            epoch_row[f"threshold_{name}"] = float(tuned_thresholds[i])
        epoch_metrics_rows.append(epoch_row)

        print(
            (
                f"[epoch {epoch}] train_loss={train_loss:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"subset_acc={val_metrics['subset_accuracy']:.4f} "
                f"macro_f1={val_metrics['macro_f1']:.4f} "
                f"micro_f1={val_metrics['micro_f1']:.4f} "
                f"thresholds={tuned_thresholds} "
                f"hard_added={hard_added} hard_buffer={hard_buffer.size()} "
                f"epoch_seconds={epoch_seconds:.2f}"
            ),
            flush=True,
        )

        improved = val_metrics["macro_f1"] > (best_macro_f1 + early_stopping_min_delta)
        if improved:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "feature_projector_state_dict": feature_extractor.projections.state_dict(),
                    "probe_state_dict": probe.state_dict(),
                    "config": cfg,
                    "hidden_size": hidden_size,
                    "proj_dim": proj_dim,
                    "probe_input_dim": feature_extractor.output_dim,
                    "head_mode": head_mode,
                    "trunk_hidden_dim": trunk_hidden_dim,
                    "trunk_dropout": trunk_dropout,
                    "separate_hidden_dim": separate_hidden_dim,
                    "label_names": label_names,
                    "threshold": tuned_thresholds,
                    "temperatures": [1.0] * num_labels,
                    "selected_layer_indices": effective_layer_ids,
                    "feature_pooling": "max+attn+proj",
                    "best_val_metrics": val_metrics,
                    "best_epoch": epoch,
                },
                best_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stopping_patience:
                print(
                    f"[EARLY STOP] no macro_f1 improvement for {early_stopping_patience} epoch(s).",
                    flush=True,
                )
                break

    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    feature_extractor.projections.load_state_dict(best_ckpt["feature_projector_state_dict"])
    probe.load_state_dict(best_ckpt["probe_state_dict"])
    feature_extractor.eval()
    probe.eval()

    pos_weight, class_weight = compute_pos_and_class_weights(train_ds_base, cfg, num_labels)
    if loss_type == "focal":
        criterion = MultiLabelFocalLoss(
            pos_weight=pos_weight.to(device),
            label_weight=class_weight.to(device),
            gamma=float(cfg.get("focal_gamma", 2.0)),
        )
    else:
        criterion = WeightedBCEWithLogitsLoss(
            pos_weight=pos_weight.to(device),
            label_weight=class_weight.to(device),
        )

    final_raw_eval = evaluate(
        feature_extractor=feature_extractor,
        probe=probe,
        dataloader=val_loader,
        device=device,
        cfg=cfg,
        criterion=criterion,
        threshold=0.5,
        return_raw=True,
    )

    calibration_mode = str(cfg.get("calibration", "temperature_per_label")).strip().lower()
    if calibration_mode in {"temperature_per_label", "temperature", "temp"}:
        calibrator = ThresholdCalibrator(
            max_iter=int(cfg.get("temperature_max_iter", 200)),
            lr=float(cfg.get("temperature_lr", 0.05)),
        )
        temperatures = calibrator.fit(final_raw_eval["all_logits"], final_raw_eval["all_labels"])
    else:
        temperatures = [1.0] * num_labels
    calibrated_logits = ThresholdCalibrator.apply(final_raw_eval["all_logits"], temperatures)
    final_thresholds = best_thresholds_from_logits(calibrated_logits, final_raw_eval["all_labels"])
    final_metrics = {
        "loss": final_raw_eval["loss"],
        **multilabel_metrics(calibrated_logits, final_raw_eval["all_labels"], final_thresholds),
        "total_samples": final_raw_eval["total_samples"],
    }

    ckpt_out = {
        **best_ckpt,
        "threshold": final_thresholds,
        "temperatures": temperatures,
        "best_epoch": best_epoch,
        "calibrated_val_metrics": final_metrics,
    }
    torch.save(ckpt_out, best_path)

    final_payload = {
        "label_names": label_names,
        "threshold": final_thresholds,
        "temperatures": temperatures,
        "feature_pooling": "max+attn+proj",
        "selected_layer_indices": effective_layer_ids,
        "proj_dim": proj_dim,
        "head_mode": head_mode,
        "pos_weight": [float(x) for x in pos_weight.tolist()],
        "class_weight": [float(x) for x in class_weight.tolist()],
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_macro_f1),
        "final_eval": final_metrics,
    }
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    write_csv(
        output_dir / "train_step_metrics.csv",
        step_metrics_rows,
        ["epoch", "step_in_epoch", "global_step", "step_loss", "running_train_loss", "samples_per_sec", "gpu_mem_gb", "lr", "hard_buffer_size"],
    )

    epoch_fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_subset_accuracy",
        "val_macro_f1",
        "val_micro_f1",
        "epoch_seconds",
        "hard_buffer_size",
        "hard_added",
    ]
    for name in label_names:
        epoch_fields.extend([f"val_{name}_precision", f"val_{name}_recall", f"val_{name}_f1", f"threshold_{name}"])

    write_csv(output_dir / "epoch_metrics.csv", epoch_metrics_rows, epoch_fields)
    plot_curves(output_dir, step_metrics_rows, epoch_metrics_rows)

    print(f"saved_probe={best_path}")
    print(f"saved_metrics={output_dir / 'metrics.json'}")
    print(f"saved_epoch_csv={output_dir / 'epoch_metrics.csv'}")
    print(f"saved_step_csv={output_dir / 'train_step_metrics.csv'}")
    print(f"saved_plot={output_dir / 'loss_curves.png'}")
    print(f"saved_plot={output_dir / 'val_f1_curves.png'}")
    print(f"saved_plot={output_dir / 'train_step_loss_curve.png'}")
    print(
        f"[TRAINING FINISHED] {utc_now_str()} | temperatures={temperatures} | thresholds={final_thresholds} | total_elapsed={human_duration(time.perf_counter() - train_start)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
