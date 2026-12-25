# GRIP sample schema (jsonl, one object per line)

| field | type | notes |
|---|---|---|
| bench_id | str | unique; `<dataset>_<orig_id>` |
| dataset | str | source dataset name |
| image_paths | list[str] | relative to `data/images/`; >1 only for multi-image (G2) |
| prompt | str | referring expression (adapters wrap it in the official grounding prompt) |
| answers | list[[x1,y1,x2,y2]] | GT boxes in ORIGINAL pixels; `[]` = no-target sample |
| answer_image_idx | list[int] | per GT box, which image (multi-image) |
| widths / heights | list[int] | original image sizes |
| axes | list[str] | capability axes this sample contributes to: S1 S2 S3 S4 L1 L2 P1 G1 G2 D1 |
| size_bin | str | tiny (<1%) / small (1–5%) / medium (5–20%) / large (>20%) of image area |
| bbox_ratio | float | GT area / image area (first box) |
| n_distractor | int | same-class non-target instances (from full-instance annotations or a detector) |
| expr_len | int | words in prompt |
| n_targets | int | number of GT boxes |
| distractor_boxes | list[box] | boxes of same-class non-targets (enables the `distractor` failure class) |
| grip_v1_hard | bool | sample was in GRIP-v1's filtered set |
| extra | dict | anything else (v1 fields `category`, `difficulty`, `mean_auc` land here) |

GRIP-v1 jsonl loads directly: `Sample.from_json` maps `image_path/answer/width/height` to the new names.

Converters (`data/convert_<dataset>.py`) fill `axes`, `bbox_ratio`, `n_distractor`, `expr_len`,
`n_targets`, and `distractor_boxes` where full-instance annotation exists (COCO-based, CrowdHuman, VisDrone, HumanRef).
