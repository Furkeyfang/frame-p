"""GRIP-v2 evaluation harness.

Layout
------
eval.schema    : sample / prediction records, jsonl IO
eval.models    : one adapter per VLM family (prompt, preprocessing, coordinate space, compression hooks)
eval.methods   : token-compression plugins (select which visual tokens survive; keep_position_ids switch)
eval.metrics   : IoU / AUC / failure taxonomy / multi-box / efficiency
eval.run       : CLI driver: model x method x ratio x split -> preds/*.jsonl
"""
