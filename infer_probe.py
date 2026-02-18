import argparse
import contextlib
import json
from pathlib import Path
from typing import Dict, List, Sequence, Union

import torch
import yaml
from transformers import AutoModel, AutoTokenizer

from probe_components import FeatureExtractorWithPooling, ProbeHead, ThresholdCalibrator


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


def resolve_thresholds(value: Union[float, List[float], str], num_labels: int) -> List[float]:
    if isinstance(value, list):
        return [float(x) for x in value]
    if isinstance(value, str):
        mode = value.strip().lower()
        if mode in {"per_label_from_val", "auto", "from_val"}:
            return [0.5] * num_labels
        return [float(mode)] * num_labels
    return [float(value)] * num_labels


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


def build_autocast_ctx(device: torch.device, enabled: bool):
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def read_texts(args) -> List[str]:
    texts: List[str] = []
    if args.text:
        texts.extend(args.text)
    if args.input_jsonl:
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "text" not in row:
                    raise ValueError(f"Missing text in input row: {row}")
                texts.append(str(row["text"]))
    if not texts:
        raise ValueError("Provide --text or --input-jsonl")
    return texts


@torch.no_grad()
def predict_batch(
    texts: List[str],
    tokenizer,
    feature_extractor: FeatureExtractorWithPooling,
    probe,
    device: torch.device,
    max_length: int,
    thresholds: Sequence[float],
    temperatures: Sequence[float],
    label_names: List[str],
    autocast_enabled: bool,
) -> List[Dict]:
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with build_autocast_ctx(device, autocast_enabled):
        feats = feature_extractor(
            input_ids=input_ids,
            attention_mask=attention_mask,
            freeze_backbone=True,
        )
        logits = probe(feats)

    calibrated = ThresholdCalibrator.apply(logits, temperatures)
    probs = torch.sigmoid(calibrated).float().cpu()

    out: List[Dict] = []
    for i, text in enumerate(texts):
        p = probs[i].tolist()
        labels = {label_names[j]: int(p[j] >= float(thresholds[j])) for j in range(len(label_names))}
        scores = {label_names[j]: float(p[j]) for j in range(len(label_names))}
        out.append(
            {
                "text": text,
                "scores": scores,
                "predictions": labels,
                "threshold": {label_names[j]: float(thresholds[j]) for j in range(len(label_names))},
                "temperature": {label_names[j]: float(temperatures[j]) for j in range(len(label_names))},
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/probe.yaml")
    parser.add_argument("--checkpoint", type=str, default="/workspace/out/probe.pt")
    parser.add_argument("--text", type=str, nargs="*", help="One or more texts")
    parser.add_argument("--input-jsonl", type=str, default="", help="JSONL with {'text': ...}")
    parser.add_argument("--output-jsonl", type=str, default="", help="Where to write predictions")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=None, help="Optional override for all labels")
    args = parser.parse_args()

    cfg = load_config(args.config)
    texts = read_texts(args)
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

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    label_names = ckpt.get("label_names", cfg.get("label_names", ["hate", "violence"]))
    selected_layer_indices = ckpt.get("selected_layer_indices", cfg.get("selected_layer_indices"))
    if selected_layer_indices is None or len(selected_layer_indices) == 0:
        raise ValueError("Checkpoint must contain selected_layer_indices")

    proj_dim = resolve_proj_dim(cfg, ckpt)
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

    ckpt_threshold = ckpt.get("threshold", cfg.get("threshold", [0.5] * len(label_names)))
    if args.threshold is not None:
        thresholds = [float(args.threshold)] * len(label_names)
    else:
        thresholds = resolve_thresholds(ckpt_threshold, len(label_names))

    ckpt_temps = ckpt.get("temperatures", [1.0] * len(label_names))
    temperatures = [float(x) for x in ckpt_temps]

    all_preds: List[Dict] = []
    bs = max(args.batch_size, 1)
    for i in range(0, len(texts), bs):
        chunk = texts[i : i + bs]
        all_preds.extend(
            predict_batch(
                texts=chunk,
                tokenizer=tokenizer,
                feature_extractor=feature_extractor,
                probe=probe,
                device=device,
                max_length=int(cfg["max_length"]),
                thresholds=thresholds,
                temperatures=temperatures,
                label_names=label_names,
                autocast_enabled=bool(cfg.get("use_bfloat16_autocast", False)),
            )
        )

    if args.output_jsonl:
        out_path = Path(args.output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in all_preds:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote_predictions={out_path}")

    for row in all_preds:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
