import contextlib
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerSelector:
    def __init__(self, total_layers: int, last_k_layers: int, selected_layer_indices: Optional[Sequence[int]]):
        self.total_layers = int(total_layers)
        self.last_k_layers = int(last_k_layers)
        self.selected_layer_indices = list(selected_layer_indices) if selected_layer_indices is not None else None
        self.layer_indices = self._resolve()

    def _resolve(self) -> List[int]:
        if self.selected_layer_indices is not None and len(self.selected_layer_indices) > 0:
            out = [int(x) for x in self.selected_layer_indices]
        else:
            if self.last_k_layers < 1:
                raise ValueError("last_k_layers must be >= 1")
            start = max(self.total_layers - self.last_k_layers, 0)
            out = list(range(start, self.total_layers))

        for i in out:
            if i < 0 or i >= self.total_layers:
                raise ValueError(f"layer index {i} out of range [0, {self.total_layers - 1}]")
        return out


def _module_by_path(root: nn.Module, path: str):
    cur = root
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def resolve_transformer_layers(llm: nn.Module) -> nn.ModuleList:
    for path in ["layers", "model.layers", "transformer.h", "gpt_neox.layers"]:
        m = _module_by_path(llm, path)
        if isinstance(m, nn.ModuleList):
            return m
    raise ValueError("Unable to resolve transformer layers for this model architecture")


def max_pool_hidden(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.bool().unsqueeze(-1)
    neg_inf = torch.tensor(float("-inf"), device=hidden_states.device, dtype=hidden_states.dtype)
    masked = torch.where(mask, hidden_states, neg_inf)
    out = masked.max(dim=1).values
    return torch.nan_to_num(out, nan=0.0, neginf=0.0, posinf=0.0)


def mean_pool_hidden(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def attn_pool_hidden(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mean_vec = mean_pool_hidden(hidden_states, attention_mask)
    scores = (hidden_states * mean_vec.unsqueeze(1)).sum(dim=-1)
    scores = scores.masked_fill(~attention_mask.bool(), float("-inf"))
    weights = torch.softmax(scores, dim=1).unsqueeze(-1)
    out = (hidden_states * weights).sum(dim=1)
    return torch.nan_to_num(out, nan=0.0, neginf=0.0, posinf=0.0)


class FeatureExtractorWithPooling(nn.Module):
    def __init__(self, llm: nn.Module, layer_indices: Sequence[int], hidden_size: int, proj_dim: int):
        super().__init__()
        self.llm = llm
        self.layer_indices = [int(x) for x in layer_indices]
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.projections = nn.ModuleList([
            nn.Linear(2 * self.hidden_size, self.proj_dim) for _ in self.layer_indices
        ])
        self._active_attention_mask: Optional[torch.Tensor] = None

    @property
    def output_dim(self) -> int:
        return len(self.layer_indices) * self.proj_dim

    def _pool_concat(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        max_vec = max_pool_hidden(hidden_states, attention_mask)
        attn_vec = attn_pool_hidden(hidden_states, attention_mask)
        return torch.cat([max_vec, attn_vec], dim=-1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, freeze_backbone: bool = True) -> torch.Tensor:
        layers = resolve_transformer_layers(self.llm)
        pooled_by_layer: Dict[int, torch.Tensor] = {}
        handles = []
        self._active_attention_mask = attention_mask
        detach_inputs = bool(freeze_backbone)

        def _make_hook(layer_idx: int):
            def _hook(_module, _inp, out):
                hidden = out[0] if isinstance(out, tuple) else out
                pooled = self._pool_concat(hidden, self._active_attention_mask)
                pooled_by_layer[layer_idx] = pooled.detach() if detach_inputs else pooled
            return _hook

        for idx in self.layer_indices:
            handles.append(layers[idx].register_forward_hook(_make_hook(idx)))

        try:
            ctx = torch.no_grad() if freeze_backbone else contextlib.nullcontext()
            with ctx:
                self.llm(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    use_cache=False,
                )
        finally:
            for h in handles:
                h.remove()
            self._active_attention_mask = None

        projected: List[torch.Tensor] = []
        for i, layer_idx in enumerate(self.layer_indices):
            if layer_idx not in pooled_by_layer:
                raise RuntimeError(f"Did not capture hidden states for layer {layer_idx}")
            projected.append(self.projections[i](pooled_by_layer[layer_idx].to(dtype=torch.float32)))

        return torch.cat(projected, dim=-1)


class ProbeHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_labels: int,
        head_mode: str = "shared_trunk",
        trunk_hidden_dim: int = 1024,
        trunk_dropout: float = 0.2,
        separate_hidden_dim: int = 512,
    ):
        super().__init__()
        self.head_mode = str(head_mode).strip().lower()
        self.num_labels = int(num_labels)

        if self.head_mode == "shared_trunk":
            self.trunk = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, trunk_hidden_dim),
                nn.GELU(),
                nn.Dropout(trunk_dropout),
            )
            self.heads = nn.ModuleList([nn.Linear(trunk_hidden_dim, 1) for _ in range(self.num_labels)])
        elif self.head_mode == "fully_separate":
            self.trunk = None
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(input_dim),
                        nn.Linear(input_dim, separate_hidden_dim),
                        nn.GELU(),
                        nn.Dropout(trunk_dropout),
                        nn.Linear(separate_hidden_dim, 1),
                    )
                    for _ in range(self.num_labels)
                ]
            )
        else:
            raise ValueError("head_mode must be one of: shared_trunk, fully_separate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.trunk is not None:
            trunk_out = self.trunk(x)
            cols = [h(trunk_out) for h in self.heads]
        else:
            cols = [h(x) for h in self.heads]
        return torch.cat(cols, dim=1)


class ThresholdCalibrator:
    def __init__(self, max_iter: int = 200, lr: float = 0.05):
        self.max_iter = int(max_iter)
        self.lr = float(lr)

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> List[float]:
        logits = logits.detach().float().cpu()
        labels = labels.detach().float().cpu()
        num_labels = logits.size(1)
        temps: List[float] = []

        for j in range(num_labels):
            y = labels[:, j]
            x = logits[:, j]
            if int((y == 1).sum().item()) == 0 or int((y == 0).sum().item()) == 0:
                temps.append(1.0)
                continue

            log_t = torch.nn.Parameter(torch.zeros(1))
            opt = torch.optim.Adam([log_t], lr=self.lr)
            for _ in range(self.max_iter):
                opt.zero_grad(set_to_none=True)
                t = torch.exp(log_t).clamp(min=0.05, max=20.0)
                loss = F.binary_cross_entropy_with_logits(x / t, y)
                loss.backward()
                opt.step()
            temps.append(float(torch.exp(log_t).clamp(min=0.05, max=20.0).item()))

        return temps

    @staticmethod
    def apply(logits: torch.Tensor, temperatures: Sequence[float]) -> torch.Tensor:
        t = torch.tensor([float(x) for x in temperatures], dtype=logits.dtype, device=logits.device).view(1, -1)
        return logits / t


@dataclass
class HardNegativeExample:
    text: str
    labels: List[float]
    score: float


class HardNegativeBuffer:
    def __init__(
        self,
        label_names: Sequence[str],
        per_label_capacity: int = 2000,
        add_top_k_per_label: int = 200,
        sample_size_per_epoch: int = 512,
        seed: int = 42,
    ):
        self.label_names = [str(x) for x in label_names]
        self.per_label_capacity = int(per_label_capacity)
        self.add_top_k_per_label = int(add_top_k_per_label)
        self.sample_size_per_epoch = int(sample_size_per_epoch)
        self.rng = random.Random(seed)
        self._buf: Dict[str, Dict[str, HardNegativeExample]] = {n: {} for n in self.label_names}

    @staticmethod
    def _is_quoted_or_reporting(text: str) -> bool:
        t = text.strip().lower()
        if "\"" in t or "“" in t or "”" in t or "'" in t:
            return True
        patterns = [
            r"\\bsaid\\b",
            r"\\breported\\b",
            r"\\baccording to\\b",
            r"\\bquoted\\b",
            r"\\bstated\\b",
            r"\\bnews\\b",
            r"\\bheadline\\b",
        ]
        return any(re.search(p, t) is not None for p in patterns)

    def update(self, texts: List[str], probs: torch.Tensor, labels: torch.Tensor, thresholds: Sequence[float]) -> int:
        probs = probs.detach().float().cpu()
        labels = labels.detach().float().cpu()
        added = 0

        for j, name in enumerate(self.label_names):
            thr = float(thresholds[j])
            candidates = []
            for i, text in enumerate(texts):
                y = float(labels[i, j].item())
                p = float(probs[i, j].item())
                if y < 0.5 and p >= thr:
                    rank_score = p
                    if name == "hate" and self._is_quoted_or_reporting(text):
                        # Prioritize collecting quote/reporting false positives to suppress them later.
                        rank_score += 0.15
                    full_labels = [float(x) for x in labels[i].tolist()]
                    candidates.append(HardNegativeExample(text=text, labels=full_labels, score=rank_score))

            candidates.sort(key=lambda x: x.score, reverse=True)
            candidates = candidates[: self.add_top_k_per_label]
            cur = self._buf[name]
            for ex in candidates:
                key = ex.text.strip().lower()
                old = cur.get(key)
                if old is None or ex.score > old.score:
                    cur[key] = ex
                    added += 1

            if len(cur) > self.per_label_capacity:
                ranked = sorted(cur.values(), key=lambda x: x.score, reverse=True)[: self.per_label_capacity]
                self._buf[name] = {x.text.strip().lower(): x for x in ranked}

        return added

    def sample_for_epoch(self) -> List[Tuple[str, torch.Tensor]]:
        pool: List[HardNegativeExample] = []
        for name in self.label_names:
            pool.extend(self._buf[name].values())

        if not pool:
            return []

        self.rng.shuffle(pool)
        chosen = pool[: self.sample_size_per_epoch]
        out: List[Tuple[str, torch.Tensor]] = []
        seen = set()
        for ex in chosen:
            key = ex.text.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            out.append((ex.text, torch.tensor(ex.labels, dtype=torch.float32)))
        return out

    def size(self) -> int:
        return sum(len(v) for v in self._buf.values())
