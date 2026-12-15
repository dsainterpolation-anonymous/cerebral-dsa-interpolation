# Physics-Informed Neural Representation for Sparse Cerebral DSA Interpolation

### Example 1: ISLES'24, lateral view, every other frame held out

![Example 1: interpolation of a lateral ISLES'24 sequence with every other frame held out](assets/heldout_example1.gif)

### Example 2: ISLES'24, frontal view, every other frame held out

![Example 2: interpolation of a frontal ISLES'24 sequence with every other frame held out](assets/heldout_example2.gif)

Every other acquired frame is removed, and each method sees only the remaining input frames. Each
method's output is then sampled every 0.05 s. The ground truth (top left) is shown beside:
- four interpolation models with their released weights: GaraMoSt, GenDSA-V2, RIFE and EMA-VFI;
- EMA-VFI fine-tuned on ISLES'24, labelled (ft);
- NeRV without the physics loss;
- our method.

The videos play at half speed. Larger MP4 versions: [example 1](assets/heldout_example1.mp4),
[example 2](assets/heldout_example2.mp4).

Two more examples, in which every acquired frame is given to each method and none are held out: [example 3](assets/dense_example1.mp4), [example 4](assets/dense_example2.mp4).

## Overview

DSA is acquired at low frame rates to limit radiation, so contrast arrival times are known only to
within the frame interval. Existing interpolation methods model pixel motion, so between frames they
blend the neighbouring frames instead of showing contrast advancing through the vessels. We
interpolate DSA by modelling how contrast travels along the vessels. The model is fitted to each
sequence on its own and needs no training data.

1. **Arterial tree.** The arteries are segmented in each arterial-phase frame with nnU-Net,
   skeletonized, and reduced to a tree rooted where the injected artery enters the field of view.
   Shortest paths with cost length / radius keep paths on the wider arteries where vessels cross.
   Every centerline point gets a path length from the root.
2. **Contrast transport model.** One shared contrast profile (a smooth rise, a plateau and a fall)
   enters the tree at the root. The *arterial component* gives each artery pixel this profile,
   delayed by the arrival time of its centerline point and dispersed with travel time. Arrival times
   are ordered along the tree by construction. The *capillary-venous component* gives each pixel the
   root profile convolved with a box residue function (delay, MTT, CBF). The model is fitted to the
   frames in three stages: arrival times, then the profile, then the residue parameters.
3. **Physics-informed NeRV.** A NeRV maps a time *t* to a frame. It is fitted with a data loss
   L_data (L1 + SSIM) on the acquired frames and a physics loss L_phys, which matches its rate of
   change between frames to that of the transport model. A residual *e*, interpolated linearly between
   frames, absorbs the model's error at the frames. The fitted NeRV can be sampled at any time.

**Evaluation.** Every other frame is held out, using both offsets so that each interior frame is
predicted once. Held-out frames are scored with PSNR, SSIM and artery PSNR. Three propagation
metrics are computed on the ground-truth arterial tree:
- **front index**: 1 when contrast advances as a front, 0 when all vessels that fill in an interval
  change together (sampled every 0.1 s);
- **arrival order ρ**: Spearman correlation between arrival time and path length from the root;
- **fill F1**: which vessels are filled at the held-out frames, compared with the truth.

## Install

```bash
conda create -n dsa python=3.11
conda activate dsa
pip install -r requirements.txt
```

The code uses PyTorch and runs on a CUDA GPU if available.

## Data

We evaluate on two clinical datasets, ISLES'24 and TAIR. For each sequence we require
the subtracted DSA frames, an artery segmentation of each frame, and the acquisition time of each
frame.

### ISLES'24

Biplane DSA of acute ischemic stroke patients, acquired before and after thrombectomy. Each subject
has up to four views (`a`–`d`), each a separate sequence of 3–24 frames taken 0.5–2 s apart, at
1024 × 1024. `splits.txt` lists our training, validation and test subjects.

### TAIR

Screen recordings of the angiography monitor, used as an external test set. Each acquisition has a
lateral (`a`) and a frontal (`b`) view, each a separate sequence of 13–39 frames at up to
3.75 frames/s, at 480 × 480.

## Data layout

```
data/ISLES24/
  DSATr/<subject>_<view>_0000.nii.gz        DSA sequence
  DSA_arteriesTr/<subject>_<view>.nii.gz    per-frame artery masks
  frame_times.csv                           frame times
  splits.txt                                data splits
data/TAIR/
  DSATr/<subject>_<view>_0000.nii.gz        DSA sequence
  DSA_arteriesTr/<subject>_<view>.nii.gz    per-frame artery masks
  frame_times.csv                           frame times
```

Two example TAIR sequences are included in `data/TAIR`.

## Run

Each command fits one sequence under one of two protocols:
- `dense` (default): the model is fitted to every frame, with none held out.
- `heldout` (`--protocol heldout`): every other frame is held out and the model is fitted to the
  remaining frames. This is done twice, once per offset, so that every interior frame is predicted
  once.

The config's `output` section sets what is written (`save_weights`, `metrics`, `video`). Each can
also be set with `--[no-]save-weights`, `--[no-]metrics` or `--[no-]video`.

```bash
# every other frame held out (both offsets), NeRV + physics
python run.py --config configs/isles.yaml --subject sub-stroke0001 --view a --protocol heldout
# every frame fitted (no held-out frames)
python run.py --config configs/isles.yaml --subject sub-stroke0001 --view a
# plain NeRV (the ablation)
python run.py --config configs/isles.yaml --subject sub-stroke0001 --view a --protocol heldout --physics-weight 0
# TAIR (the included example)
python run.py --config configs/tair.yaml --subject tair-00011 --view a
```

Each run writes to its own folder under `output/`:

```
output/<dataset>/<protocol>/<method>/<sequence>/[o<offset>/]
  weights.pt      model weights and config
  metrics.json    on the 0.1 s sampling grid:
                    summary: front index, arrival order; heldout also PSNR, SSIM, artery PSNR and
                             fill F1 over the held-out frames from the arrival frame on
                    intervals: front index and arrival order per interval between fitted frames
                    held_out_frames: heldout, one entry per held-out frame
  video.mp4       interpolated sequence (every 0.05 s) beside the ground truth
```

## Code overview

```
run.py                command line: fits one sequence under one protocol
configs/              settings for each dataset (isles.yaml, tair.yaml)
assets/               example videos from ISLES'24
src/
  runner.py           runs one sequence: builds the tree, fits the models, writes the outputs
  data.py             data loading and preprocessing
  phases.py           finds the arterial phase: the frame contrast arrives and the capillary blush
  artery_maps.py      artery mask and each pixel's fill time; finds the injected artery
  arterial_tree.py    builds the arterial tree from the injected artery and maps each pixel to it
  transport.py        contrast transport model: predicts each pixel's contrast curve over time
  transport_fit.py    fits the transport model to the input frames
  model.py            NeRV: maps a time to a frame
  train.py            fits NeRV to the input frames with the data and physics losses
  evaluation.py       scores the held-out frames (PSNR, SSIM, artery PSNR, fill F1)
  metrics.py          scores how contrast fills between frames (front index, arrival order)
  video.py            writes the interpolated video beside the ground truth
```

## Datasets

If you use the data, please cite the original sources:

- **ISLES'24**: Riedel et al., *The Ischemic Stroke Lesion Segmentation Challenge (ISLES)'24
  dataset*, Radiology: Artificial Intelligence, 2026; de la Rosa et al., *ISLES'24: Final infarct
  prediction with multimodal imaging and clinical data*, arXiv:2408.10966, 2024.
- **TAIR**: Lee et al., *TAIR: Multimodal imaging dataset for cerebrovascular disease*, AWS Registry
  of Open Data, 2026, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example sequences in `data/TAIR`
  are derived from the TAIR X-ray fluoroscopy videos: we averaged the repeated copies of each
  acquired frame, cropped the image area, resampled it to square pixels, padded the images to
  480 × 480, converted them to NIfTI, and added artery masks from a segmentation model.
