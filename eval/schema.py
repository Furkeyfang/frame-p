"""Data records shared by the whole harness.

A *Sample* is one benchmark instance (one referring expression over one or
more images, with zero or more ground-truth boxes).  Boxes are always stored
in ORIGINAL image pixel space as [x1, y1, x2, y2] floats.

A *Prediction* is what one (model, method, ratio) run produced for a sample.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

Box = List[float]  # [x1, y1, x2, y2] in original pixels


@dataclass
class Sample:
    bench_id: str
    dataset: str
    image_paths: List[str]              # >1 only for multi-image tasks
    prompt: str                         # referring expression (model adapters wrap it)
    answers: List[Box]                  # GT boxes; [] means no-target sample
    answer_image_idx: List[int] = field(default_factory=list)  # per GT box, which image (multi-image)
    widths: List[int] = field(default_factory=list)
    heights: List[int] = field(default_factory=list)
    # --- metadata used for stratified sampling and conditional analysis ---
    axes: List[str] = field(default_factory=list)      # e.g. ["S1", "S2"]
    size_bin: Optional[str] = None                     # tiny/small/medium/large
    bbox_ratio: Optional[float] = None                 # GT area / image area (first box)
    n_distractor: Optional[int] = None                 # same-class non-target instances
    expr_len: Optional[int] = None                     # words
    n_targets: Optional[int] = None
    distractor_boxes: List[Box] = field(default_factory=list)  # for distractor-confusion failure class
    grip_v1_hard: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_multi_image(self) -> bool:
        return len(self.image_paths) > 1

    @property
    def is_no_target(self) -> bool:
        return len(self.answers) == 0

    def to_json(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Sample":
        # tolerate GRIP-v1 field names
        d = dict(d)
        if "image_path" in d and "image_paths" not in d:
            d["image_paths"] = [d.pop("image_path")]
        if "answer" in d and "answers" not in d:
            a = d.pop("answer")
            d["answers"] = [a] if a and not isinstance(a[0], list) else (a or [])
        if "width" in d and "widths" not in d:
            d["widths"] = [d.pop("width")]
        if "height" in d and "heights" not in d:
            d["heights"] = [d.pop("height")]
        for k in ("category", "difficulty", "mean_auc", "iou", "predict"):
            if k in d:
                d.setdefault("extra", {})[k] = d.pop(k)
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        d = {k: v for k, v in d.items() if k in known}
        d.setdefault("extra", {}).update(extra)
        return cls(**d)


@dataclass
class Prediction:
    bench_id: str
    model: str
    method: str
    retain: float                       # 1.0 for the uncompressed baseline
    keep_position_ids: bool
    raw_text: str
    boxes: List[Box]                    # parsed, in original pixels; [] = no box / collapse
    box_image_idx: List[int] = field(default_factory=list)
    format_ok: bool = True              # False = format collapse (no parsable box when one was expected)
    n_visual_tokens_full: Optional[int] = None
    n_visual_tokens_kept: Optional[int] = None
    kept_indices: Optional[List[int]] = None   # visual tokens surviving the last pruning step (index into the
                                               # concatenated visual tokens of the uncompressed input, raster order)
    stage_kept: Optional[List[List[int]]] = None   # multi-stage methods (PyramidDrop, SparseVLM): survivors after
                                                   # each stage, same indexing; kept_indices == stage_kept[-1]
    stage_merged: Optional[List[List[List[int]]]] = None   # SparseVLM: per stage, the recycled tokens alive after it,
                                                           # each as the uncompressed visual tokens it averages
    visual_grids: Optional[List[List[int]]] = None  # per image (t, h, w) LLM token grid of the uncompressed input,
                                                    # so kept indices map to image cells (token-level analysis)
    blank_indices: Optional[List[int]] = None      # given sets: visual tokens whose LLM-input embedding was replaced by
                                                   # the image's mean visual embedding (kept in place; same indexing)
    latency_s: Optional[float] = None
    ttft_s: Optional[float] = None
    peak_mem_gb: Optional[float] = None
    error: Optional[str] = None
    given_added: Optional[List[int]] = None        # given sets with "add" (P9): the tokens the rule added (sorted)
    given_ops: Optional[Dict[str, Any]] = None     # given sets with pos_src / copy_src / order / block: what ran
                                                   # {n_pos_src, n_copy_src, order, block: [[queries, lo, hi, n_keys]]}

    OPTIONAL_KEYS = ("given_added", "given_ops")   # written only when set, so every other row is unchanged

    def to_json(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in self.OPTIONAL_KEYS:
            if d[k] is None:
                del d[k]
        return d

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Prediction":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ----------------------------------------------------------------------------- IO

def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]], append: bool = False) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_samples(path: str | Path, limit: Optional[int] = None) -> List[Sample]:
    out = []
    for i, d in enumerate(read_jsonl(path)):
        if limit is not None and i >= limit:
            break
        out.append(Sample.from_json(d))
    return out
