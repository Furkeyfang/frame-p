# GRIP data card

GRIP is a visual grounding benchmark of 4,597 referring expressions on about 3.8K images, drawn from ten public datasets. It was sampled once
with a fixed seed and without any model in the loop. Images and annotations are not redistributed here: each converter
reads the public release of its dataset and writes samples in the format of `schema.md`.

## Sources

| Dataset | Splits used | Samples in GRIP | Capability axes | Annotation source | Images | Licence | Converter |
|---|---|---|---|---|---|---|---|
| RefCOCO | testA, testB | 305 | scale, relations | `lmms-lab/RefCOCO` | COCO train2014 (embedded) | Apache-2.0 / COCO | `convert_refcoco.py` |
| RefCOCO+ | val, testA, testB | 399 | scale, attributes and parts | `lmms-lab/RefCOCOplus` | embedded | Apache-2.0 | `convert_refcoco.py --name refcocoplus` |
| RefCOCOg | val, test | 573 | scale, relations, long expressions | `lmms-lab/RefCOCOg` | embedded | CC BY 4.0 | `convert_refcoco.py --name refcocog` |
| gRefCOCO | val, testA, testB | 1,658 | scale, crowded scenes, multiple targets, no target | `KeepParallel/gRefCOCO` annotations | COCO train2014 | research use | `convert_grefcoco.py` |
| Ref-L4 | val | 324 | scale, long expressions | `JierunChen/Ref-L4` | embedded (COCO + Objects365) | CC BY-NC 4.0 | `convert_refl4.py` |
| PACO-LVIS | val | 257 | scale, attributes and parts | official release | COCO train2017 (2,410 images) | CC BY 4.0 | `convert_paco.py` (part templates) |
| CrowdHuman | val | 159 | scale, crowded scenes | `sshao0516/CrowdHuman` | included | CC BY 4.0 | `convert_crowdhuman.py` (positional templates) |
| VisDrone2019-DET | val, test-dev | 238 | scale, crowded scenes | official release | included | research use | `convert_visdrone.py` (positional templates) |
| DIOR-RSVG | val, test | 520 | scale, cross-domain | `LittleCollections/DIOR-RSVG` | included | research use | `convert_dior_rsvg.py` |
| Flickr30k Entities | -- | 164 | scale, cross-domain | BryanPlummer/flickr30k_entities annotations | `nlphuji/flickr30k` | non-commercial | `convert_flickr30k.py` |
| **Total** | | **4,597** | | | | | |

Please follow the licence of each source dataset.

## Capability axes

GRIP has eight capability axes. A sample can count for more than one axis.

| Axis | Code in the files | Samples | Sources |
|---|---|---|---|
| Scale | S1 | 1,443 | all ten sources |
| Crowded scenes and distractors | S2 | 776 | CrowdHuman, VisDrone, gRefCOCO |
| Attributes and parts | S3 | 656 | PACO, RefCOCO+ |
| Relations | S4 | 666 | RefCOCO, RefCOCOg |
| Long expressions | L1 | 781 | Ref-L4, RefCOCOg |
| No target | L2 | 600 | gRefCOCO |
| Multiple targets | G1 | 600 | gRefCOCO |
| Cross-domain grounding | D1 | 684 | DIOR-RSVG, Flickr30k Entities |

The files also carry the tag P1 on every single-target sample (3,397); it is not a capability axis.

By target size (share of the image area): 625 tiny (< 1%), 1,054 small (1-5%), 1,218 medium (5-20%) and 1,100 large
(> 20%) targets, plus 600 no-target expressions.

## Template expressions (CrowdHuman, VisDrone, PACO)

These datasets provide boxes but no referring expressions. `template_expr.py` tries, for each target, "leftmost /
rightmost / topmost / bottommost / largest / smallest", "the k-th from the left", "the k-th largest" and "closest to a
corner" (ordinals up to the third). A description is kept only if it identifies a single instance among all annotated
instances of the class; two instances whose values differ by less than 3% of the image size count as tied and the
description is rejected. Targets without a unique description are skipped. PACO part expressions are "the {part} of the
{object}", generated only when the object class occurs once in the image; colour expressions "the {color} {object}" only
when the colour is unique within the class.

## Sampling (`sample.py`)

Within each axis, a fixed-seed sampler draws round-robin over cells defined by dataset, target size, number of
distractors and expression length; duplicates across axes are removed, and no model
prediction is used during sampling. GRIP is split into dev and test, stratified by primary capability and object size;
600 tune expressions are then drawn from test and the remaining 2,619 are held out.

| Split | File | Samples | Use |
|---|---|---|---|
| dev | `v2_dev.jsonl` | 1,378 (1,198 with a target) | reported results |
| tune | `v2_tune.jsonl` | 600 | every design choice of FRAME-P (`scripts/make_tune_split.py`) |
| held-out | `v2_test_rest.jsonl` | 2,619 (2,199 with a target) | confirmation of the two lowest ratios |

`scripts/make_dev_subsets.py` derives `v2_dev_singlebox.jsonl` (the 1,019 dev samples with exactly one box), its fixed
300-sample subset and `v2_all.jsonl` (dev followed by test), which the analysis scripts read. The splits share no expression but
some images: 102 between tune and dev, 152 between tune and held-out, and 314 between dev and held-out
(`analysis/paper/split_overlap.py`). `analysis/paper/disjoint_images_eval.py` repeats the main comparison without the
images shared with tune or the standard test sets.

## Metadata

See `schema.md`. `n_distractor` is exact only where every instance is annotated (CrowdHuman, VisDrone, gRefCOCO, PACO
colour expressions) and empty elsewhere.
