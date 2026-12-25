# GRIP data card

GRIP is a visual grounding benchmark of 4,597 referring expressions drawn from ten public datasets. It was sampled once
with a fixed seed and without any model in the loop. Images and annotations are not redistributed here: each converter
reads the public release of its dataset and writes samples in the format of `schema.md`.

## Sources

| Dataset | Splits used | Capabilities | Annotation source | Images | Licence | Converter | Candidates |
|---|---|---|---|---|---|---|---|
| RefCOCO | testA, testB | S4 (relation words), P1 | `lmms-lab/RefCOCO` | COCO train2014 (embedded) | Apache-2.0 / COCO | `convert_refcoco.py` | 10.8k |
| RefCOCO+ | val, testA, testB | S3 | `lmms-lab/RefCOCOplus` | embedded | Apache-2.0 | `convert_refcoco.py --name refcocoplus` | 21.4k |
| RefCOCOg | val, test | L1 (8 words or more), S4 | `lmms-lab/RefCOCOg` | embedded | CC BY 4.0 | `convert_refcoco.py --name refcocog` | 23.6k |
| Ref-L4 | val | L1, S1 | `JierunChen/Ref-L4` | embedded (COCO + Objects365) | CC BY-NC 4.0 | `convert_refl4.py` | 13.4k |
| gRefCOCO | val, testA, testB | G1, L2, S2 | `KeepParallel/gRefCOCO` annotations | COCO train2014 | research use | `convert_grefcoco.py` | -- |
| CrowdHuman | val | S2, S1 | `sshao0516/CrowdHuman` | included | CC BY 4.0 | `convert_crowdhuman.py` (template expressions) | 8.4k |
| VisDrone2019-DET | val, test-dev | S1, S2 | official release | included | research use | `convert_visdrone.py` (template expressions) | 4.3k |
| DIOR-RSVG | val, test | D1, S1 | `LittleCollections/DIOR-RSVG` | included | research use | `convert_dior_rsvg.py` | 11.1k |
| Flickr30k Entities | -- | D1, S1 | BryanPlummer/flickr30k_entities annotations | `nlphuji/flickr30k` | non-commercial | `convert_flickr30k.py` | 54.9k |
| PACO-LVIS | val | S3, S1 | official release | COCO train2017 (2,410 images) | CC BY 4.0 | `convert_paco.py` (template expressions) | 3.3k |

Please follow the licence of each source dataset.

## Capability axes

| Axis | Meaning | Samples | Main sources |
|---|---|---|---|
| S1 | scale (small and large targets) | 1,443 | Ref-L4, PACO, DIOR-RSVG, VisDrone, CrowdHuman, Flickr30k |
| S2 | dense scenes, same-class distractors | 776 | CrowdHuman, gRefCOCO, VisDrone |
| S3 | attributes and parts | 656 | PACO, RefCOCO+ |
| S4 | spatial relations | 666 | RefCOCOg, RefCOCO |
| L1 | long expressions | 781 | Ref-L4, RefCOCOg |
| L2 | no target | 600 | gRefCOCO |
| G1 | multiple targets | 600 | gRefCOCO |
| D1 | other domains (remote sensing, scenes) | 684 | DIOR-RSVG, Flickr30k |
| P1 | precise localization (every single-target sample) | 3,397 | -- |

A sample can count for more than one axis.

By source: gRefCOCO 1,658, RefCOCOg 573, DIOR-RSVG 520, RefCOCO+ 399, Ref-L4 324, RefCOCO 305, PACO 257, VisDrone 238,
Flickr30k 164, CrowdHuman 159.
By target size (share of the image area): tiny (< 1%) 625, small (1-5%) 1,054, medium (5-20%) 1,218, large (> 20%) 1,100;
the 600 no-target samples have no size.

## Template expressions (CrowdHuman, VisDrone, PACO)

These datasets provide boxes but no referring expressions. `template_expr.py` tries, for each target, "leftmost /
rightmost / topmost / bottommost / largest / smallest", "the k-th from the left", "the k-th largest" and "closest to a
corner" (ordinals up to the third). A description is kept only if it identifies a single instance among all annotated
instances of the class; two instances whose values differ by less than 3% of the image size count as tied and the
description is rejected. Targets without a unique description are skipped. PACO part expressions are "the {part} of the
{object}", generated only when the object class occurs once in the image; colour expressions "the {color} {object}" only
when the colour is unique within the class.

## Sampling (`sample.py`)

For each axis, 600 samples are drawn round-robin over the cells dataset x size bin x distractor bin x expression-length
bin with a fixed seed (0); duplicates across axes are removed. The result is split 30% / 70% into dev and test,
stratified by (first axis, size bin). No model prediction is used.

| Split | File | Samples | Use |
|---|---|---|---|
| dev | `v2_dev.jsonl` | 1,378 | reported results |
| tune | `v2_tune.jsonl` | 600 | the settings of FRAME-P: frame share and λ (drawn from test, samples with a target; `scripts/make_tune_split.py`) |
| held-out | `v2_test_rest.jsonl` | 2,619 | final check, never used for a choice |

`scripts/make_dev_subsets.py` derives `v2_dev_singlebox.jsonl` (the 1,019 dev samples with exactly one box), its fixed
300-sample subset and `v2_all.jsonl` (dev followed by test), which the analysis scripts read. The splits share images
(`analysis/paper/split_overlap.py` counts them; `analysis/paper/disjoint_images_eval.py` repeats the main comparison on
the samples whose image is in neither the tune split nor the standard test splits).

## Metadata

See `schema.md`. `n_distractor` is exact only where every instance is annotated (CrowdHuman, VisDrone, gRefCOCO, PACO
colour expressions) and empty elsewhere.
