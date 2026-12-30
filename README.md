# v2 UPDATE (Dec 30, 2026) 鈥?crop-internal surface alignment + official reader-v3

**This is now the default method for the 3D Ink Detection Prize.** It supersedes the v1
3D U-Net below (PHerc0009B holdout AUC 0.563). The submission form is locked to one response,
so this repository update + an email to the organizers serve as the method update.

- Fully crop-internal: input is ONLY a single <=2.5 mm CT crop (256^3 @ 9 um). No segmentation,
  mesh or winding data. Surface normal from the crop's own gradient structure tensor.
- Official `reader-v3` checkpoint, **unmodified**. **Zero training** (training-region list: none).
- Measured on the public PHerc0841 bench (official `eval_ink3d.py`):
  reader-v3 alone 0.764 band-max AUC -> **crop-internal + stride 2 + D4 TTA (reverse): 0.792**
  (point AUC 0.785, best Dice 0.615). Forward-only direction 0.574 (both directions are fused).
- Code: `crop_internal/crop_internal_infer.py`; gate eval: `crop_internal/eval_exp_c_gate.py`;
  results: `crop_internal/exp_c_results.json`.
- Honest status: the readability gate (>=10 continuous letters) is not yet met; submitted as a
  measured contribution, repository updated in place before the Jan 11 deadline.

---
# Ink scores from raw Herculaneum CT
> ## ⚠️ UPDATE — 2026-12-30: improved pipeline submitted for evaluation
>
> This original entry (CPU sparse baseline, ROC AUC 0.563) is superseded by a **stronger, fully compliant** pipeline:
>
> **https://github.com/Kaymue-commits/vesuvius-3dink**
>
> Crop-internal structure-tensor surface alignment + official reader-v3 (D4 TTA, stride_w=2),
> inference-only (no training, no holdout data, same weights across all scrolls).
> On the PHerc0841 public bench (3 segments, official evaluation): **band-max AUC 0.792**
> (reversed depth), point AUC 0.785. Readability gate not yet passed — submitted as an honest baseline.
>
> Please evaluate the updated repository above. This repository is kept intact as the original submission record.


Kan Jin 路 Vesuvius Challenge 3D Ink Detection Prize entry

This CPU baseline predicts a three-dimensional ink score directly from an unflattened CT crop. One frozen model runs on every scroll. On 5,502 labeled points from PHerc0009B, a scroll held out from fitting, its ROC AUC was 0.563. At the fixed threshold of 0.5 it marked 86.1% of labeled negative points positive. No legible passage or accurate localization to a single sheet has been demonstrated.

## Run the model

The tested environment was 64-bit Python 3.14 on Windows. The pipeline uses NumPy and SciPy on CPU. Use a local copy of an unsegmented 8-bit Zarr v2 array with axes in z, y, x order. For an OME-Zarr group, pass a resolution directory such as `scan.zarr/0`. Supply the isotropic physical voxel pitch of that array in micrometers. Each run writes to a new destination.

```sh
python -m pip install -r requirements.txt
python infer.py scan.zarr/0 whole-scores.zarr --voxel-um 8.64
python infer.py scan.zarr/0 range-scores.zarr --voxel-um 8.64 --z 12400 12600
```

The second command includes z=12400 and stops before z=12600. Output axes follow the input. The output attribute `source_origin_zyx` maps index zero back to the source. Divide output bytes by 255 for scores on a 0鈥? scale. The software uses at most 128 voxels per side, rejects pitches for which this exceeds 2.5 mm, and processes 96-voxel output tiles with a 16-voxel halo. It uses only raw voxels inside each input crop.

## Reproduce the experiments

All 36 input cubes, their exact floating-point sample coordinates and their binary supervision are included in the three ZIP files. Run these commands from the repository root. They require about 200 MB of free disk space in addition to installed dependencies. The first command verifies all cube hashes and compares the whole-volume and z-range entry points on an actual CT cube.

```sh
python verify.py cubes
python train.py cubes rebuilt
```

To independently reconstruct the samples from the original data service, run `python prepare.py fresh-cubes` and then `python train.py fresh-cubes rebuilt-from-source`. This route downloads the source meshes, labels and CT blocks. `sources.json` identifies exact scans and segments. `regions.json` records each CT URL and hash, source hashes for annotations, physical pitch, role and half-open bounds in original level-zero voxel coordinates. The three archives contain all fitting and evaluation data. No pretrained weights, teachers, pseudo-labels or reserved-scroll data entered fitting.

## Method and results

Fifteen local intensity, gradient and curvature measurements summarize each raw voxel and its neighborhood at Gaussian scales of one, two and four voxels. A regularized logistic classifier combines the standardized features and their squares. Its fit weights each cube equally and balances classes within each fitting cube. Training uses published surface geometry to locate the sparse ink annotations in the native scan. Inference requires only a CT array and the supplied weights. No random sampling is used.

| Role | Scroll | Cubes | Labeled points | ROC AUC | False-positive rate at 0.5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Fit | PHercParis4 | 9 | 7,316 | 0.718 | 32.0% |
| Spatial validation | PHercParis4 | 3 | 2,010 | 0.595 | 23.0% |
| Fit | PHerc0841 | 9 | 3,983 | 0.647 | 51.4% |
| Spatial validation | PHerc0841 | 3 | 982 | 0.617 | 63.6% |
| Held-out scroll | PHerc0009B | 12 | 5,502 | 0.563 | 86.1% |

Candidate cubes were selected for annotation coverage and the presence of both classes. Coordinates are sparse, clustered along annotated surfaces and therefore do not measure volumetric specificity or character legibility. Each split uses physically separate cubes. The fitted weights, including feature scaling, were fixed before evaluating PHerc0009B. See [all per-cube results](evaluation.json) and [all regions](regions.json).

## Credits and licenses

Original code and the released model weights are available under the [MIT license](LICENSE). The public CT scans, meshes and ink annotations were provided by the Vesuvius Challenge and its data contributors. The three data archives are redistributed with cropping, downsampling at the supplied source level and aligned labels under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Each record preserves the source link and the scan, segment and annotation identifiers. See the [official dataset attribution](https://scrollprize.org/data#how-to-cite) and [source catalog](https://github.com/ScrollPrize/open-data).
