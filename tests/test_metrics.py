import math

import numpy as np

from eval.metrics import (iou, best_iou, acc_at, auc_log_ratio, retention, classify, histogram,
                          prf1, n_acc, hallucinated_box_rate, prefill_flops, LLMCfg, center_error, scale_error)


def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert abs(iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-9


def test_auc_log_ratio_constant_is_identity():
    assert abs(auc_log_ratio({0.125: 0.6, 0.25: 0.6, 0.5: 0.6, 0.75: 0.6}) - 0.6) < 1e-9
    assert math.isnan(auc_log_ratio({0.25: 0.5}))


def test_auc_weights_low_retention_more():
    # linear in ln r: the mean over ln r should be the midpoint value
    rs = [0.125, 0.25, 0.5, 0.75]
    vals = {r: math.log(r) for r in rs}
    mid = (math.log(0.125) + math.log(0.75)) / 2
    assert abs(auc_log_ratio(vals) - mid) < 1e-9


def test_retention_nan_when_baseline_zero():
    assert math.isnan(retention(0.5, 0.0))
    assert retention(0.4, 0.8) == 0.5


def test_classify_all_classes():
    gt = [[100, 100, 200, 200]]
    assert classify([], gt)["cls"] == "collapse"
    assert classify([[100, 100, 200, 200]], gt)["cls"] == "success"
    assert classify([[100, 100, 190, 200]], gt)["cls"] == "success" or classify([[100, 100, 190, 200]], gt)["cls"] == "partial_precise"
    assert classify([[100, 100, 160, 200]], gt)["cls"] == "partial_precise"
    r = classify([[140, 140, 260, 260]], gt)     # IoU = 3600/20800 = 0.17
    assert r["cls"] == "imprecise" and "center_err" in r and "scale_err" in r
    assert classify([[150, 150, 300, 300]], gt)["cls"] == "wrong_location"   # IoU = 0.083
    assert classify([[500, 500, 600, 600]], gt)["cls"] == "wrong_location"
    assert classify([[500, 500, 600, 600]], gt, distractors=[[500, 500, 600, 600]])["cls"] == "distractor"
    assert classify([], [])["cls"] == "no_target_correct"
    assert classify([[1, 1, 2, 2]], [])["cls"] == "no_target_halluc"
    assert classify([[1, 1, 2, 2]], gt, pred_image_idx=[1], gt_image_idx=[0])["cls"] == "wrong_image"
    h = histogram(["success", "success", "collapse"])
    assert abs(h["success"] - 2 / 3) < 1e-9 and abs(sum(h.values()) - 1) < 1e-9


def test_center_and_scale_error():
    assert center_error([0, 0, 10, 10], [0, 0, 10, 10]) == 0.0
    assert abs(scale_error([0, 0, 20, 20], [0, 0, 10, 10]) - 2.0) < 1e-9


def test_multibox_prf1_and_no_target():
    gts = [[0, 0, 10, 10], [20, 20, 30, 30]]
    r = prf1([[0, 0, 10, 10], [50, 50, 60, 60]], gts)
    assert r["tp"] == 1 and abs(r["precision"] - 0.5) < 1e-9 and abs(r["recall"] - 0.5) < 1e-9
    recs = [prf1([], []), prf1([[1, 1, 2, 2]], []), prf1([[0, 0, 10, 10]], gts)]
    assert n_acc(recs) == 0.5 and hallucinated_box_rate(recs) == 0.5


def test_prefill_flops_monotone():
    cfg = LLMCfg(28, 3584, 18944, 28, 4)
    full = prefill_flops(2000, cfg)
    pruned = prefill_flops(2000, cfg, prune_layer=2, n_tokens_after=500)
    assert pruned < full and prefill_flops(500, cfg) < pruned
