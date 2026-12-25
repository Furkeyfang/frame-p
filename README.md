# FRAME-P

Official repository for **FRAME-P**, a training-free visual token compression method that preserves visual grounding in vision-language models.

Paper: *Don't Lose the Reference: Preserving Visual Grounding under Token Compression* (link coming soon).

This repository contains

- **FRAME-P** (`eval/methods/frame.py`) for Qwen2.5-VL, Qwen3-VL, InternVL3.5, GLM-4.6V and MiMo-VL;
- the eleven compared training-free methods, each ported with its official code and configuration: FastV, PyramidDrop, SparseVLM, DART, IVC-Prune, S²Prune, VisionZip, VisPruner, DivPrune, CDPruner and Nüwa, plus the resize, random and grid baselines;
- the tools that build the **GRIP** grounding benchmark from ten public datasets (`data/`);
- the **origin attribution probe** and the controlled keep sets of the analysis (`scripts/make_*_sets.py`, `mech/`);
- the scripts that turn prediction files into the tables of the paper (`analysis/`).

Model weights, images and annotations are not redistributed; the converters read the public releases of each dataset.

## Installation

```bash
conda create -n framep python=3.11 -y && conda activate framep
pip install -r requirements.txt        # transformers is pinned to 4.57.1
pytest tests -q                        # CPU only; tiny random models, no download
```

The results in the paper were produced with PyTorch 2.11 (CUDA 12.8) and transformers 4.57.1 in `bfloat16`.

## Layout

```
eval/
  run.py            model x method x ratio x split -> preds/<model>/<method tag>/retain<r>.jsonl (resumable)
  models/           adapters: qwen25vl, qwen3vl, internvl, glm4v, mimovl (+ dummy for tests); coords.py parses boxes
  methods/          frame.py (FRAME-P) and the compared methods; given.py applies a keep set read from a file
  metrics/          IoU / Acc@0.5, multi-box F1 and no-target accuracy, prefill FLOPs
data/               GRIP: per-dataset converters, pool builder, stratified sampler, sample schema, data card
scripts/            split builders, calibration dumps, keep-set builders of the analysis, lane runners
mech/               position probe and the LoRA fine-tuning test of the origin channel
analysis/           summaries and tables; analysis/paper/ has one script per table of the paper
tests/              unit tests and end-to-end tests on tiny random models
```

## Running FRAME-P

```bash
# uncompressed model (run it first; the summaries need it)
python -m eval.run --model qwen2.5-vl-7b --method none --split data/v2_dev.jsonl --out preds/dev

# FRAME-P at 1/3, 2/9, 1/9 and 1/18 of the visual tokens (the default ratios)
python -m eval.run --model qwen2.5-vl-7b --method frame-r30-qd75 --kpid on --split data/v2_dev.jsonl --out preds/dev

# FRAME-P + resize: the input is reduced to sqrt(r) of its tokens, then sqrt(r) of them are kept
python -m eval.run --model qwen2.5-vl-7b --method hyb-frame-r30-qd75 --kpid on --split data/v2_dev.jsonl --out preds/dev
```

| Model (`--model`) | FRAME-P (`--method`) | Pruning layer K |
|---|---|---|
| `qwen2.5-vl-7b` | `frame-r30-qd75` | 16 |
| `qwen3-vl-8b` | `frame-r30-qd75` | 22 |
| `internvl3.5-8b` | `frame-r0-qd75` | 18 |
| `glm-4.6v-flash` | `frame-r0-qd75` | 23 |
| `mimo-vl-7b` | `frame-r0-qd75` | 22 |

The pruning layer K is not tuned: it is the layer at which IVC-Prune prunes. FRAME-base, the first row of the ablation (pruning at layer K with instruction attention alone, no frame and no pointer probe), is `frame-r0`.

`-r30` is the frame share ρ = 0.30 (row 0 of the token grid, at most half the row); `-r0` uses no explicit frame; `-qd75` scores the tokens with λ = 0.75 of the pointer probe's attention and 0.25 of the instruction's. `--kpid on` keeps the original position ids of the retained tokens. Every option is listed at the top of `eval/methods/frame.py`.

Notes on the models:

- Pass a local checkpoint with `--model-path`; otherwise the Hugging Face name in `eval/models/__init__.py` is used.
- InternVL3.5: run one process per GPU.
- GLM-4.6V-Flash is published for transformers 5; `python scripts/glm46v_tf457.py <src dir> <dst dir>` writes a view of the checkpoint that transformers 4.57.1 loads (weights are linked, not copied). Pass `<dst dir>` as `--model-path`.

## Compared methods

```bash
python -m eval.run --model qwen2.5-vl-7b --method ivcprune --kpid both --split data/v2_dev.jsonl --out preds/dev
python -m eval.run --model qwen2.5-vl-7b --method fastv --kpid both --attn-impl eager --split data/v2_dev.jsonl --out preds/dev
```

Method names: `fastv` `pdrop` `sparsevlm` `dart` `ivcprune` `s2prune` `visionzip` `vispruner` `divprune` `cdpruner` `nuwa` (Qwen2.5-VL only) and the baselines `resize` `random` `grid`. `fastv` needs `--attn-impl eager`; `fastv_rows` is the same criterion with its attention row recomputed, for models whose full attention maps do not fit in memory.

`--kpid both` writes two cells per method: `<method>` (retained tokens renumbered) and `<method>_kpid` (original position ids kept). `analysis/official.py` records which of the two is each method's official configuration; the tables use that one. The source file and commit each port follows are cited at the top of its module in `eval/methods/`. S²Prune on InternVL3.5 (tiled input) is our adaptation, since there is no official code for that model. Names ending in `_lite`, `_dom`, `_norm`, `_rand` and `pdrop1` are earlier simplified variants kept for the tests; no reported number uses them.

`scripts/chain_slurm4.sh <model> <model path> <split> <out dir> <tag> "<method>:<extra args>" ...` runs a list of methods one after another and logs to `$GRIP_ROOT/tmp/<tag>.log`.

## GRIP

GRIP has 4,597 referring expressions on eight capability axes (scale, crowded scenes and distractors, attributes and parts, relations, long expressions, no target, multiple targets, cross-domain grounding), drawn from RefCOCO, RefCOCO+, RefCOCOg, Ref-L4, gRefCOCO, CrowdHuman, VisDrone, DIOR-RSVG, Flickr30k Entities and PACO-LVIS (`data/DATA_CARD.md`, `data/schema.md`).

```bash
python -m data.convert_refcoco --raw data/refcoco_raw --split testA --out data/refcoco     # one converter per source
python -m data.build_pool --root data --out data/pool.jsonl                                # candidate pool
python -m data.sample --pool data/pool.jsonl --per-axis 600 --seed 0 --out data/v2         # data/v2_dev.jsonl, data/v2_test.jsonl
python -m scripts.make_tune_split --test data/v2_test.jsonl --out-dir data                 # v2_tune (600) + v2_test_rest (2,619)
python -m scripts.make_dev_subsets --data data                                             # v2_dev_singlebox (1,019), its 300-sample subset, v2_all
python -m scripts.make_stdref --name test --splits refcoco/refcoco_testA ...               # standard RefCOCO/+/g test file
```

Splits: dev (`v2_dev`, 1,378 expressions, 1,198 with a target) is the split results are reported on; tune (`v2_tune`, 600) is the split on which every design choice of FRAME-P is made; held-out (`v2_test_rest`, 2,619 expressions, 2,199 with a target) confirms the two lowest ratios. The splits share no expression, although images can recur with different expressions. `python scripts/make_smoke_set.py --out data/smoke --n 12` writes a synthetic set for checking the pipeline without any dataset. `python -m eval.run --model dummy --method random --split data/smoke/smoke.jsonl --out preds/smoke` then runs the pipeline on it without a GPU.

## Calibration

FRAME-P is training-free. The shared weight λ = 0.75 is selected on tune, and the frame share ρ ∈ {0, 0.20, 0.25, 0.30} is selected per model on tune by mean accuracy at 1/9 and 1/18 (`analysis/paper/frame_share_pairs.py`, `analysis/paper/shared_frame_share.py`). The pruning layer is not tuned. `scripts/dump_ptr_heads.py`, `scripts/dump_row_maps.py` and `scripts/locate_heads.py` dump the attention maps of the uncompressed model that the offline studies read (`analysis/row0_attention.py`, `analysis/frame_ptr_heads.py`); the head rankings in `eval/methods/frame_heads/` are used only by the `-ph` and `-eh` variants.

The pointer probe is the model's fixed answer prefix (`_answer_prefix_text` in the adapters). It is used only to score tokens and is removed before generation, so the answer is not constrained.

## Origin attribution probe and controlled keep sets

A keep set is a file with, per sample, the visual tokens to retain and optional operations on them (shift the position ids of a group of tokens, give tokens the ids or features of other tokens, block attention paths). `--method given-<set>` applies it; the directory is `$GRIP_SETS`.

```bash
# shift the row ids of the reference tokens (row 0), of the target, or of all kept tokens
python -m scripts.make_shift_sets --preds preds/dev --model qwen2.5-vl-7b --split data/v2_dev_singlebox.jsonl ...
GRIP_SETS=sets python -m eval.run --model qwen2.5-vl-7b --method given-<set> --kpid on --ratios 0.1111111111 ...
python -m analysis.shift_summary ...      # slope of the predicted box per row of offset
python -m analysis.origin_matrix ...      # the attribution matrix over the models
```

| Experiment | Builder | Summary |
|---|---|---|
| Position shifts (Qwen, GLM, MiMo / InternVL) | `make_shift_sets.py` / `make_shift_sets_ivl.py` | `analysis/shift_summary.py`, `shift_ivl.py`, `origin_matrix.py` |
| Target + row 0 against target + random, id / content / order swaps, attention blocking, row-0 removal from official keep sets | `make_role_sets.py`, `make_xarch_sets.py`, `mk_nor0.py` | `analysis/mech_summary.py`, `analysis/paper/row0_removal*.py` |
| InternVL thumbnail kept / swapped into official keep sets | `make_thumb_sets.py`, `make_thumbswap_sets.py` | `analysis/thumb_summary.py`, `thumbswap_summary.py` |
| Target completeness × reference at a fixed budget | `make_budget_sets.py` | `analysis/budget_summary.py` |
| Tokens before the target deleted | `make_seqcue_sets.py` | `analysis/seqcue_summary.py` |
| Every token kept, ids renumbered | `make_keepall_sets.py` | `analysis/keepall_check.py`, `analysis/paper/renumber_all.py` |
| Linear position probe on the visual features | `mech/pos_probe.py` | printed by the script |
| LoRA fine-tuning with row offsets on the reference or on the target | `mech/origin_lora.py` | `analysis/shift_summary.py` on the tuned model |

The builders that derive sets from a method's keep set read its prediction files, so the official cells are run first. Several builders also write lane files, lists of `scripts/chain_slurm*.sh` calls that run every cell of the experiment.

## Evaluation protocol

The protocol is that of the paper (supplement, *Model and Baseline Settings* and *Prompts, Decoding and Scoring*).

- **Budget.** The visual-token budget is B = ceil(rN), where N is the number of visual tokens at the original resolution. Configurations that exceed this budget by more than 2% on average are excluded from the ranking; the summaries print the measured budget use of every cell. SparseVLM uses its released budget settings, which have no 1/18 entry.
- **Position ids.** `--kpid both` runs a method twice: with the kept tokens renumbered (`<method>`) and with their original position ids (`<method>_kpid`). Each baseline is reported in its official configuration, recorded in `analysis/official.py`. When a baseline's official settings do not specify whether kept tokens retain their original position ids or are renumbered, both variants are run and the stronger one is reported.
- **Prompts.** Every model is queried with the grounding prompt of its official release and its chat template unchanged. Expressions with exactly one target use the single-target prompt; expressions with several targets or with none use the multi-target prompt where the model has one. MiMo-VL uses the prompt of Qwen2.5-VL, GLM-4.6V has a single prompt, and both run with thinking mode off.
- **Decoding.** All models decode greedily for at most 128 new tokens; the Qwen models keep the repetition penalty of their official generation configuration. The prompt, the decoding rule and the parser are the same for the uncompressed model and for every method.
- **Scores.** Acc@0.5 is the share of expressions with a target for which the first predicted box has an IoU of at least 0.5 with a target (the best-matching one when there are several); an answer with no box is a miss. mIoU averages the same IoU, with 0 for an answer with no box. N-acc is the share of no-target expressions answered with no box. Differences are assessed with paired bootstrap 95% confidence intervals and Holm correction.
- **Diagnostics.** The origin attribution probe and the controlled keep sets use ground-truth target regions offline. They are distinct from the answer-prefix pointer probe used during inference, and so are the options of FRAME-P that read the ground-truth box (`-oe`, `-ol`, `-og`, `-os`, `-or`) and the `+gtbox` / `+gtring` anchors; no reported FRAME-P number uses them.

## Tables

Usage lines are at the top of each script; run them from the repository root. In them, `$E` stands for the experiment root that holds `data/`, `preds/`, `sets/` and `models/`. The scripts in `analysis/paper/` run as `python -m analysis.paper.<name>`, read that root from `$GRIP_ROOT` (default: the current directory) and expect the prediction roots named in their docstrings.

| Result | Script |
|---|---|
| Main comparison, dev and held-out | `analysis/frame_summary.py`, `analysis/paper/main_tables.py` |
| Paired tests with Holm correction | `analysis/paper/multiple_comparisons.py`, `analysis/paired_tests.py` |
| Acc@0.75, mIoU and other box metrics | `analysis/paper/other_metrics.py` (`PER_METRIC=1` re-selects the reference for each metric) |
| By capability / by source dataset | `analysis/paper/by_capability.py`, `analysis/paper/by_source.py` |
| Multiple targets / no target | `analysis/paper/multi_target.py`, `analysis/paper/no_target.py` |
| GLM-4.6V and MiMo-VL | `analysis/newmodels_summary.py`, `analysis/paper/new_models_*.py` |
| RefCOCO / RefCOCO+ / RefCOCOg, by target size | `analysis/std_table.py`, `analysis/paper/std_by_size.py`, `acc_by_size.py` |
| Components, pruning layer, frame shapes, box offsets | `analysis/variant_summary.py`, `analysis/frame_bias.py`, `analysis/paper/component_ladder.py`, `pointer_frame_2x2.py` |
| Accuracy against prefill compute | `analysis/frame_flops.py` |
| Latency, TTFT and memory | `analysis/efficiency_table.py` |
| GRIP statistics and split overlap | `analysis/paper/grip_stats.py`, `split_overlap.py`, `disjoint_images_eval.py` |

The scripts expect these prediction roots under `$GRIP_ROOT/preds/` (the `--out` of `eval.run`):

| Root | Content |
|---|---|
| `v3` | compared methods and the uncompressed model on dev |
| `frame_dev`, `frame_tune`, `frame_test` | FRAME-P and its variants on dev, tune and held-out; `frame_test` also holds the reference methods run on held-out |
| `v3_roles`, `v2_roles` | controlled keep sets (`given-<set>`) |
| `v5_new` | GLM-4.6V and MiMo-VL |
| `stdref` | RefCOCO / RefCOCO+ / RefCOCOg test splits |
| `timing*` | latency runs |

Names in the code: the lane files `roles_p2` to `roles_p10` group the set families of `scripts/make_role_sets.py` (P2 to P10); `analysis/mech_summary.py` numbers its experiments E0 (coverage against location of the reference tokens), E1 (position ids, order, content), E2 (attention path), E3 (absorption depth), E7 (other models) and E8 (row 0 removed from official keep sets); in `scripts/make_shift_sets.py` and `analysis/origin_matrix.py`, E2 and E2b are the origin attribution probe and its band scan; N1 to N3 are the three parts of `analysis/newmodels_summary.py`; R2 and R4 are `mech/pos_probe.py` and `mech/origin_lora.py`.

Timing protocol: one process alone on its GPU, batch size 1, `GRIP_TTFT=1 python -m eval.run ... --limit 300` on the first rows of the standard test file (`--fixed-side 1344` for the high-resolution setting), then `python -m analysis.efficiency_table --root <out dir> --model <model> --warmup 10 --out <stem>`.

The general vision-language benchmarks of the paper (MMMU, ScienceQA, MME, MMBench, POPE) were run with a separate evaluation harness that is not part of this repository.

## License

The original code of this repository is released under the MIT License (see `LICENSE`). The ports of the compared methods follow their official implementations and remain under the upstream licences listed in `THIRD_PARTY_NOTICES.md`; note that DivPrune is CC BY-NC 4.0 and that the FastV and IVC-Prune repositories carry no licence file. The datasets that GRIP draws from and the model checkpoints keep their own licences.

## Citation

The BibTeX entry will be added with the paper link.
