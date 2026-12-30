#!/usr/bin/env python3
"""Evaluate Exp-C precommitted gate (mean point AUC >= 0.775, seg3 point AUC >= 0.68),
sharpness ratio vs GT, and max_char_run."""
import json, numpy as np
from pathlib import Path

OUT = Path("/disk/ssd1/scrollprize-bot/runs/exp_c")
pts = np.load("/disk/ssd1/scrollprize-bot/bench_0841/points_0841_9um.npz")
summary = {}
for tag in ["exp_c_reader_v3", "exp_c_reader_v3_fwd", "exp_c_reader_v3_rev"]:
    jp = OUT / f"{tag}.json"
    if not jp.exists():
        continue
    j = json.load(open(jp))
    segs = j.get("segments", {})
    aucs = [v["point_auc"] for v in segs.values()]
    bmax = [v["band_max_auc"] for v in segs.values()]
    runs = {s: v.get("max_char_run") for s, v in segs.items()}
    seg3 = "20260221022814-auto_grown_20260220174252405"
    seg3_auc = segs.get(seg3, {}).get("point_auc")
    pr = np.load(OUT / f"{tag}_preds.npz")
    sharps = {}
    for s in segs:
        m = pts[f"{s}__mask"].astype(bool)
        gt = pts[f"{s}__ink"].astype(np.float32)
        p0 = np.nan_to_num(pr[f"{s}__band"][4], nan=0.0)
        lo, hi = np.percentile(p0[m], [1, 99])
        pn = np.clip((p0 - lo) / max(hi - lo, 1e-6), 0, 1)
        gp = np.mean(np.diff(pn, axis=0)[m[:-1] & m[1:]] ** 2) + np.mean(np.diff(pn, axis=1)[m[:, :-1] & m[:, 1:]] ** 2)
        gg = np.mean(np.diff(gt, axis=0)[m[:-1] & m[1:]] ** 2) + np.mean(np.diff(gt, axis=1)[m[:, :-1] & m[:, 1:]] ** 2)
        sharps[s] = round(float(gp / max(gg, 1e-9)), 5)
    gate_pass = (float(np.mean(aucs)) >= 0.775) and (seg3_auc is not None and seg3_auc >= 0.68)
    summary[tag] = {
        "mean_point_auc": round(float(np.mean(aucs)), 5),
        "mean_band_max_auc": round(float(np.mean(bmax)), 5),
        "seg3_point_auc": round(float(seg3_auc), 5) if seg3_auc is not None else None,
        "max_char_run": runs,
        "sharpness_ratio": sharps,
        "gate_pass": gate_pass,
    }
    print(tag, json.dumps(summary[tag]))
json.dump(summary, open(OUT / "exp_c_gate_summary.json", "w"), indent=2)
