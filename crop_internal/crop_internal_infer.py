#!/usr/bin/env python3
"""Exp-C: Crop-internal structure-tensor surface alignment + 2.5D reader (patch depth 17)
with stride_w=2, D4 in-plane rotation+mirror TTA (logit average), narrower overlap weights,
and separate forward/reverse predictions.

Strictly compliant with 3D Ink Detection Prize:
- Input per crop: ONLY a single 3D CT crop of side <= 256 voxels.
- Zero external segmentation used during inference.
- Allowed official/organizer-named 2.5D ink reader checkpoints (reader-v3, reader-v4).
- Never trains on or uses the 13 holdout scrolls.
- Evaluated on PHerc0841 using exact same points_0841_9um.npz and eval_ink3d.py --mode pred-npz as Exp-B.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import zarr
from koine_machines.inference.infer import build_repo_training_model_bundle, load_checkpoint_payload

SEGMENTS_0841 = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
OFFSETS_9UM = (-4, -3, -2, -1, 0, 1, 2, 3, 4)

TTA_MODES: dict[str, list[tuple[int, bool]]] = {
    "none": [(0, False)],
    "rot4": [(0, False), (1, False), (2, False), (3, False)],
    "d4": [
        (0, False), (1, False), (2, False), (3, False),
        (0, True),  (1, True),  (2, True),  (3, True),
    ],
}


def tta_forward(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    if k % 4 != 0:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x


def tta_inverse(y: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if k % 4 != 0:
        y = torch.rot90(y, -k, dims=(-2, -1))
    if flip:
        y = torch.flip(y, dims=(-1,))
    return y


def normalize_robust_gpu(slabs: torch.Tensor) -> torch.Tensor:
    B = slabs.shape[0]
    flat = slabs.reshape(B, -1)
    sub = flat[:, ::16]
    lo = torch.quantile(sub, 0.01, dim=1, keepdim=True)
    hi = torch.quantile(sub, 0.99, dim=1, keepdim=True)
    clipped = torch.clamp(flat, lo, hi)
    sub_c = clipped[:, ::16]
    med = torch.median(sub_c, dim=1, keepdim=True).values
    mad = torch.median((sub_c - med).abs(), dim=1, keepdim=True).values
    scale = 1.4826 * mad
    std_pre = sub.std(dim=1, keepdim=True).clamp(min=1e-6)
    scale = torch.where(scale < 1e-6, std_pre, scale)
    out = (clipped - med) / scale
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape_as(slabs)


def read_crop_padded(vol, oz: int, oy: int, ox: int, side: int) -> np.ndarray:
    D, H, W = vol.shape
    z0, y0, x0 = max(0, oz), max(0, oy), max(0, ox)
    z1, y1, x1 = min(D, oz + side), min(H, oy + side), min(W, ox + side)
    out = np.zeros((side, side, side), dtype=np.float32)
    if z1 > z0 and y1 > y0 and x1 > x0:
        out[z0 - oz : z1 - oz, y0 - oy : y1 - oy, x0 - ox : x1 - ox] = np.asarray(
            vol[z0:z1, y0:y1, x0:x1], dtype=np.float32
        )
    return out


def interp_w_to_3d(probs_w: torch.Tensor, ws: list[int], S: int) -> torch.Tensor:
    ink_rot = torch.zeros((S, S, S), dtype=torch.float32, device=probs_w.device)
    ink_rot[: ws[0] + 1] = probs_w[0]
    ink_rot[ws[-1] :] = probs_w[-1]
    n_w = len(ws)
    for i in range(n_w - 1):
        w0, w1 = ws[i], ws[i + 1]
        span = float(w1 - w0)
        for w in range(w0, w1):
            alpha = (w - w0) / span
            ink_rot[w] = (1.0 - alpha) * probs_w[i] + alpha * probs_w[i + 1]
    return ink_rot


def predict_crop_3d(
    crop_zyx: np.ndarray,
    reader: torch.nn.Module,
    device: torch.device,
    *,
    stride_w: int = 2,
    batch_size: int = 16,
    tta_mode: str = "d4",
    g1_cache: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    S = crop_zyx.shape[0]
    crop_t = torch.from_numpy(crop_zyx)[None, None].to(device, non_blocking=True)

    ds = F.avg_pool3d(crop_t, kernel_size=3, stride=2, padding=1)
    ds = F.avg_pool3d(ds, kernel_size=3, stride=1, padding=1)[0, 0]
    sl = slice(8, -8)
    gz = 0.5 * (ds[2:, 1:-1, 1:-1] - ds[:-2, 1:-1, 1:-1])[sl, sl, sl]
    gy = 0.5 * (ds[1:-1, 2:, 1:-1] - ds[1:-1, :-2, 1:-1])[sl, sl, sl]
    gx = 0.5 * (ds[1:-1, 1:-1, 2:] - ds[1:-1, 1:-1, :-2])[sl, sl, sl]
    g = torch.stack([gz.reshape(-1), gy.reshape(-1), gx.reshape(-1)], dim=1)
    J = (g.T @ g) / max(g.shape[0], 1)
    _, eigvecs = torch.linalg.eigh(J)
    e_w = eigvecs[:, 2]
    if (e_w[0] < 0) or (e_w[0] == 0 and e_w[1] < 0) or (e_w[0] == 0 and e_w[1] == 0 and e_w[2] < 0):
        e_w = -e_w
    e_u = eigvecs[:, 1]
    e_v = torch.linalg.cross(e_w, e_u)
    e_v = e_v / e_v.norm().clamp(min=1e-8)
    e_u = torch.linalg.cross(e_v, e_w)

    if S not in g1_cache:
        half = (S - 1) / 2.0
        g1 = torch.arange(S, dtype=torch.float32, device=device) - half
        gw, gu, gv = torch.meshgrid(g1, g1, g1, indexing="ij")
        g1_cache[S] = (half, 2.0 / (S - 1), gw, gu, gv)
    half, norm_scale, gw, gu, gv = g1_cache[S]

    cz = half + gw * e_w[0] + gu * e_u[0] + gv * e_v[0]
    cy = half + gw * e_w[1] + gu * e_u[1] + gv * e_v[1]
    cx = half + gw * e_w[2] + gu * e_u[2] + gv * e_v[2]
    grid_fwd = torch.stack([cx * norm_scale - 1.0, cy * norm_scale - 1.0, cz * norm_scale - 1.0], dim=-1)[None]
    crop_rot = F.grid_sample(crop_t, grid_fwd, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

    ws = list(range(8, S - 8, stride_w))
    if ws[-1] != S - 9:
        ws.append(S - 9)
    n_w = len(ws)
    tta_ops = TTA_MODES[tta_mode]
    n_tta = float(len(tta_ops))

    probs_w_fwd = torch.zeros((n_w, S, S), dtype=torch.float32, device=device)
    probs_w_rev = torch.zeros((n_w, S, S), dtype=torch.float32, device=device)

    use_autocast = device.type == "cuda"
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
        for bi in range(0, n_w, batch_size):
            b_ws = ws[bi : bi + batch_size]
            slabs = torch.stack([crop_rot[w - 8 : w + 9] for w in b_ws], dim=0)
            slabs_n = normalize_robust_gpu(slabs)
            slabs_rev = slabs_n.flip(dims=[1])

            logit_f = torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
            logit_r = torch.zeros((len(b_ws), S, S), dtype=torch.float32, device=device)
            for k, flp in tta_ops:
                xf = tta_forward(slabs_n, k, flp)
                xr = tta_forward(slabs_rev, k, flp)
                yf = reader(xf[:, None]).float()[:, 0]
                yr = reader(xr[:, None]).float()[:, 0]
                logit_f += tta_inverse(yf, k, flp)
                logit_r += tta_inverse(yr, k, flp)

            probs_w_fwd[bi : bi + len(b_ws)] = torch.sigmoid(logit_f / n_tta)
            probs_w_rev[bi : bi + len(b_ws)] = torch.sigmoid(logit_r / n_tta)

    probs_w_max = torch.maximum(probs_w_fwd, probs_w_rev)

    pw = half + gw * e_w[0] + gu * e_w[1] + gv * e_w[2]
    pu = half + gw * e_u[0] + gu * e_u[1] + gv * e_u[2]
    pv = half + gw * e_v[0] + gu * e_v[1] + gv * e_v[2]
    grid_inv = torch.stack([pv * norm_scale - 1.0, pu * norm_scale - 1.0, pw * norm_scale - 1.0], dim=-1)[None]

    def inv_rot(pw_arr: torch.Tensor) -> torch.Tensor:
        rot3 = interp_w_to_3d(pw_arr, ws, S)
        return F.grid_sample(rot3[None, None], grid_inv, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]

    return inv_rot(probs_w_max), inv_rot(probs_w_fwd), inv_rot(probs_w_rev)


def infer_segment(
    vol,
    reader: torch.nn.Module,
    pts_zyx_P3: np.ndarray,
    *,
    side: int,
    step: int,
    stride_w: int,
    batch_size: int,
    tta_mode: str,
    sigma_div: float,
    device: torch.device,
    g1_cache: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    P = len(pts_zyx_P3)
    cells = np.unique(np.floor(pts_zyx_P3 / step).astype(np.int64), axis=0)
    max_back = (side - 1) // step
    wins = set()
    for c in cells:
        for dz in range(-max_back, 1):
            for dy in range(-max_back, 1):
                for dx in range(-max_back, 1):
                    wins.add((int(c[0] + dz), int(c[1] + dy), int(c[2] + dx)))
    active_wins = []
    for wz, wy, wx in sorted(wins):
        oz, oy, ox = wz * step, wy * step, wx * step
        inb = (
            (pts_zyx_P3[:, 0] >= oz) & (pts_zyx_P3[:, 0] <= oz + side - 1) &
            (pts_zyx_P3[:, 1] >= oy) & (pts_zyx_P3[:, 1] <= oy + side - 1) &
            (pts_zyx_P3[:, 2] >= ox) & (pts_zyx_P3[:, 2] <= ox + side - 1)
        )
        if inb.any():
            active_wins.append((oz, oy, ox, np.flatnonzero(inb)))

    sigma = side / sigma_div
    print(f"  Active windows (side={side}, step={step}, stride_w={stride_w}, tta={tta_mode}, sigma={sigma:.2f}): {len(active_wins)}", flush=True)
    tot_max = np.zeros(P, dtype=np.float64)
    tot_fwd = np.zeros(P, dtype=np.float64)
    tot_rev = np.zeros(P, dtype=np.float64)
    weight_P = np.zeros(P, dtype=np.float64)
    half = (side - 1) / 2.0
    norm_scale = 2.0 / (side - 1)

    t0 = time.time()
    for wi, (oz, oy, ox, idxs) in enumerate(active_wins):
        crop = read_crop_padded(vol, oz, oy, ox, side)
        ink_max, ink_fwd, ink_rev = predict_crop_3d(
            crop, reader, device, stride_w=stride_w, batch_size=batch_size, tta_mode=tta_mode, g1_cache=g1_cache
        )
        vox = pts_zyx_P3[idxs] - np.array([oz, oy, ox], dtype=np.float64)
        vox_t = torch.from_numpy(vox.astype(np.float32)).to(device)
        g_pts = torch.stack([
            vox_t[:, 2] * norm_scale - 1.0,
            vox_t[:, 1] * norm_scale - 1.0,
            vox_t[:, 0] * norm_scale - 1.0,
        ], dim=-1).view(1, 1, 1, -1, 3)

        def samp(vol_t: torch.Tensor) -> np.ndarray:
            return F.grid_sample(vol_t[None, None], g_pts, mode="bilinear", padding_mode="border", align_corners=True).view(-1).cpu().numpy().astype(np.float64)

        gauss = np.exp(-((vox - half) ** 2) / (2.0 * sigma ** 2)).prod(axis=-1)
        tot_max[idxs] += gauss * samp(ink_max)
        tot_fwd[idxs] += gauss * samp(ink_fwd)
        tot_rev[idxs] += gauss * samp(ink_rev)
        weight_P[idxs] += gauss

        if (wi + 1) % 25 == 0 or (wi + 1) == len(active_wins):
            el = time.time() - t0
            rate = (wi + 1) / max(el, 1e-6)
            eta = (len(active_wins) - wi - 1) / max(rate, 1e-6)
            print(f"    win {wi+1}/{len(active_wins)} ({el:.1f}s elapsed, {el/(wi+1):.2f}s/win, ETA {eta:.0f}s)", flush=True)

    seen = weight_P > 0
    outs = []
    for tot in (tot_max, tot_fwd, tot_rev):
        o = np.full(P, np.nan, dtype=np.float32)
        o[seen] = (tot[seen] / weight_P[seen]).astype(np.float32)
        outs.append(o)
    return outs[0], outs[1], outs[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-preds", type=Path, required=True)
    p.add_argument("--out-preds-fwd", type=Path, default=None)
    p.add_argument("--out-preds-rev", type=Path, default=None)
    p.add_argument("--points-npz", type=Path, default=Path("/disk/ssd1/scrollprize-bot/bench_0841/points_0841_9um.npz"))
    p.add_argument("--vol9", type=str, default="/disk/ssd1/scrollprize-bot/bench_0841/vol9.zarr/0")
    p.add_argument("--side", type=int, default=256)
    p.add_argument("--step", type=int, default=160)
    p.add_argument("--stride-w", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--tta-mode", choices=tuple(TTA_MODES.keys()), default="d4")
    p.add_argument("--sigma-div", type=float, default=12.0)
    args = p.parse_args()

    out_fwd = args.out_preds_fwd or args.out_preds.with_name(args.out_preds.stem + "_fwd.npz")
    out_rev = args.out_preds_rev or args.out_preds.with_name(args.out_preds.stem + "_rev.npz")

    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    print(f"Exp-C start: ckpt={args.checkpoint} side={args.side} step={args.step} stride_w={args.stride_w} tta={args.tta_mode} sigma_div={args.sigma_div} gpu={torch.cuda.get_device_name(0)}", flush=True)

    payload = load_checkpoint_payload(args.checkpoint)
    cm = build_repo_training_model_bundle(payload, args.checkpoint)
    reader = cm.model.to(device).eval()

    vol = zarr.open(args.vol9, mode="r")
    pts_data = np.load(args.points_npz)
    g1_cache: dict = {}
    preds_max: dict[str, np.ndarray] = {}
    preds_fwd: dict[str, np.ndarray] = {}
    preds_rev: dict[str, np.ndarray] = {}

    t_all = time.time()
    for seg in SEGMENTS_0841:
        print(f"=== Segment {seg} ===", flush=True)
        xyz = pts_data[f"{seg}__xyz9"].astype(np.float64)
        n9 = pts_data[f"{seg}__n9"].astype(np.float64)
        mask = pts_data[f"{seg}__mask"].astype(bool)
        H, W = mask.shape
        ys, xs = np.where(mask)
        P = len(ys)
        base_xyz = xyz[ys, xs]
        base_n = n9[ys, xs]
        all_zyx = np.concatenate([(base_xyz + o * base_n)[:, ::-1] for o in OFFSETS_9UM], axis=0)
        p_max, p_fwd, p_rev = infer_segment(
            vol, reader, all_zyx,
            side=args.side, step=args.step, stride_w=args.stride_w, batch_size=args.batch_size,
            tta_mode=args.tta_mode, sigma_div=args.sigma_div, device=device, g1_cache=g1_cache,
        )
        for store, arr in ((preds_max, p_max), (preds_fwd, p_fwd), (preds_rev, p_rev)):
            band = np.full((len(OFFSETS_9UM), H, W), np.nan, dtype=np.float32)
            for oi in range(len(OFFSETS_9UM)):
                band[oi, ys, xs] = arr[oi * P : (oi + 1) * P]
            store[f"{seg}__band"] = band

    for path, store in ((args.out_preds, preds_max), (out_fwd, preds_fwd), (out_rev, preds_rev)):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **store)
        print(f"Saved {path}", flush=True)
    print(f"Exp-C total elapsed: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
