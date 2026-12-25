# Third-party notices

The compared methods in `eval/methods/` are ports to this evaluation harness. Each port follows the method's official
code, cited at the top of the module with the repository and the commit it was checked against. Where a module or a
test says that a function is "transcribed", that function was adapted from the cited lines of the official code, with
the changes described there (budget arguments, several images, the harness interfaces). These portions remain under
the licence of their upstream project, listed below, and are not relicensed. The MIT License in `LICENSE` applies to
the rest of the repository. The upstream repositories are not required to run this code.

Licences below are as stated by each upstream repository in December 2026.

| Module | Method | Upstream repository | Upstream licence |
|---|---|---|---|
| `eval/methods/attention.py` (`FastV`, `FastVRows`) | FastV | `pkunlp-icler/FastV` | no licence file in the repository |
| `eval/methods/pdrop.py` | PyramidDrop | `Cooperx521/PyramidDrop` | MIT |
| `eval/methods/sparsevlm.py` | SparseVLM | `Gumpest/SparseVLMs` | Apache-2.0 |
| `eval/methods/dart.py` | DART | `ZichenWen1/DART` | Apache-2.0 |
| `eval/methods/ivcprune.py` | IVC-Prune | `FireRedTeam/IVC-Prune` | no licence file in the repository |
| `eval/methods/s2prune.py` | S2Prune | `yuanyuanjia71-spec/S2Prune` | MIT according to its README; no licence file in the repository |
| `eval/methods/visionzip.py` | VisionZip | `JIA-Lab-research/VisionZip` (formerly `dvlab-research/VisionZip`) | Apache-2.0 |
| `eval/methods/vispruner.py` | VisPruner | `Theia-4869/VisPruner` | Apache-2.0 |
| `eval/methods/diversity.py` (`DivPrune`) | DivPrune | `vbdi/divprune` | CC BY-NC 4.0 |
| `eval/methods/cdpruner.py` | CDPruner | `Theia-4869/CDPruner` | Apache-2.0 |
| `eval/methods/nuwa.py`, `eval/methods/nuwa_strip.py` | Nüwa | `Man-PaperRejected/Nuwa` | Apache-2.0 |

Preprocessing and prompts that follow the models' official code:

| Module | Follows | Upstream licence |
|---|---|---|
| `eval/models/internvl_preprocess.py` (dynamic tiling) | `OpenGVLab/InternVL` | MIT |
| `eval/models/coords.py` (`smart_resize_qwen`), the Qwen grounding prompts in `eval/models/qwen25vl.py` | `QwenLM/Qwen3-VL` (`qwen-vl-utils`, cookbooks) | Apache-2.0 |
| model classes used by every adapter | `huggingface/transformers` 4.57.1 | Apache-2.0 |

Model checkpoints and the datasets that GRIP draws from are not part of this repository and keep their own licences
(`data/DATA_CARD.md`).

If you maintain one of these projects and would like a notice changed or a module removed, please open an issue.
