# DPA3-MACEOFF-forwardhooker

Train the **reliability classifier** or the **continuous error regressor** from
this branch. Both accept `--embedding-dim N` to select the atomic embedding width
with training-only PCA. The existing `--pca-dim N` spelling is an equivalent alias.
Omit the option to use full-dimensional embeddings.

See [DPA3 continuous error regression](DPA3_REGRESSION.md) for the regression
targets, data format, cache and inference details.

## Select the atomic embedding dimension

| Training option (both scripts) | Input to the prediction network |
|-------------------------------|---------------------------------|
| Omit `--embedding-dim` | Full raw DPA3 embedding |
| `--embedding-dim 8` | 8 PCA components per atom |
| `--embedding-dim 16` | 16 PCA components per atom |
| `--embedding-dim 32` | 32 PCA components per atom |
| `--embedding-dim 64` | 64 PCA components per atom |

Any positive integer up to the raw embedding width is supported. This controls
the PCA input to the atom encoder; `atom_encoder_output_dim` controls the separate
internal hidden width. Train a new model in a separate output directory for
each dimension.

```bash
# Classifier using 32 components per atom
python train_dpa3_multitask.py \
  --model /path/to/DPA3-L6.pt --train-xyz /path/to/train.xyz \
  --embedding-dim 32 --output-dir ./classifier_pca32 --device cuda

# Regressor using 64 components per atom
python train_dpa3_regression.py \
  --model /path/to/DPA3-L6.pt --train-xyz /path/to/train.xyz \
  --embedding-dim 64 --output-dir ./regressor_pca64 --device cuda
```

Both inference scripts restore the saved dimension, architecture and PCA basis
from the checkpoint automatically. No dimension option is needed at inference;
resume also restores the saved dimension when omitted. Changing the dimension
while resuming is rejected.

PCA is fitted on training atoms only. To give both models the same PCA coordinates,
pass the same DPA3 training-only artifact with `--pca-model /path/to/pca.pt` and
`--embedding-dim N`. Raw DPA3 caches stay full-dimensional. The classifier's
numbered cache and the regressor's geometry-addressed cache use different formats;
use separate cache directories. These entry points take XYZ structures and raw
DPA3 embeddings, rather than preprojected `.npy` arrays.

PROBE-style **multitask reliability classifier** on frozen
**[DPA3-SPICE-MACE-OFF](https://www.aissquare.com/models/detail?pageType=models&name=DPA3-SPICE-MACE-OFF&id=388)**
atomic embeddings (checkpoint **DPA3-L6**).

Same idea as PROBE-multitask + MACE-OFF23, but the backbone is **DPA3**
(DeePMD-kit). Last-layer *atomic* embeddings are captured with a
**PyTorch forward hook** (analogous to MACE `products[-1]`).

## What you get

| Script | Role |
|--------|------|
| `save_atomic_dpa3.py` | Same as MACE `save_atomic_092.py`: dump last-layer feats to one `.npz` (GMM/KDE) |
| `cache_dpa3_embeddings.py` | **One-pass** DPA3 forward; save `{structure_idx}.pt` embeddings (cache once) |
| `predict_dpa3.py` | Single-point DPA3 energy/forces on a concatenated `.xyz` |
| `train_dpa3_multitask.py` | Train PROBE heads (energy + Fa + Fs) on frozen DPA3 feats |
| `infer_dpa3_multitask.py` | Test / metrics; optional embedding cache |
| `train_dpa3_regression.py` | Train continuous energy and force error predictions |
| `infer_dpa3_regression.py` | Export continuous predicted errors; references optional |

Cache file (`{idx}.pt`) contents (full training mode):

```text
node_feats     # [n_atoms, D]  last-layer atomic embedding (hook)
pred_energy    # scalar
pred_forces    # [n_atoms, 3]  (optional)
```

With `--embeddings-only` only `node_feats` is stored.

## Install

DPA3 **does support GPU acceleration** through DeePMD-kit’s PyTorch + CUDA
backend. Use the B200 recipe below on HyperGator B200 nodes.

### B200 / GPU install (recommended)

Blackwell (B200, `sm_100`) needs **CUDA ≥ 12.8**, a matching **PyTorch CUDA
wheel**, and DeePMD built with:

```bash
export DP_VARIANT=cuda
export DP_ENABLE_PYTORCH=1
```

On HyperGator:

```bash
module load cuda/12.8.0   # or newest >=12.8 on the cluster
# optional: module load gcc/... if the deepmd build needs it

cd DPA3-MACEOFF-forwardhooker-
bash scripts/install_b200.sh
conda activate dpa3_probe_b200
```

Sanity check:

```bash
python - <<'PY'
import torch, deepmd
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("deepmd", deepmd.__version__)
PY
```

Manual alternative (same stack):

```bash
conda env create -f environment_b200.yml
conda activate dpa3_probe_b200

# PyTorch for CUDA 12.8 (change cu128 → cu129 if needed)
pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu128

export DP_VARIANT=cuda DP_ENABLE_PYTORCH=1
export CUDAToolkit_ROOT=$CUDA_HOME CUDA_PATH=$CUDA_HOME
pip install "deepmd-kit[torch]>=3.1.0"
# If GPU ops fail on B200, build from source:
#   pip install -e "git+https://github.com/deepmodeling/deepmd-kit.git#egg=deepmd-kit[torch]"
```

Files:

| File | When to use |
|------|-------------|
| `environment_b200.yml` + `scripts/install_b200.sh` | **B200 / CUDA GPU** |
| `environment.yml` | CPU / quick smoke test only |

### CPU / generic (not for B200)

```bash
conda env create -f environment.yml
conda activate dpa3_probe
```

Download **DPA3-SPICE-MACE-OFF** from
[AIS Square](https://www.aissquare.com/models/detail?pageType=models&name=DPA3-SPICE-MACE-OFF&id=388)
and use the **DPA3-L6** checkpoint file (`.pt` / `.pth`).

Always pass `--device cuda` (or set `CONFIG["device"]="cuda"`) when running on GPU.

### HPC tip: `No package metadata was found for mpich`

If `load_dpa3` fails with that message, DeePMD is choking on MPI packaging
(not on your `.pt` file). Fix inside the conda env:

```bash
module unload mpich openmpi 2>/dev/null || true
conda activate dpa3_probe_b200
conda install -y -c conda-forge mpich mpi4py
# then retry save_atomic_dpa3.py / train_dpa3_multitask.py
```

## 1) Cache atomic embeddings (once)

```bash
python cache_dpa3_embeddings.py \
  --model /path/to/DPA3-L6.pt \
  --xyz /path/to/train.xyz \
  --cache-dir ./dpa3_cache_train \
  --device cuda
```

Embeddings only:

```bash
python cache_dpa3_embeddings.py \
  --model /path/to/DPA3-L6.pt \
  --xyz /path/to/test.xyz \
  --cache-dir ./dpa3_cache_test \
  --embeddings-only
```

Inspect a cache entry:

```python
import torch
x = torch.load("dpa3_cache_train/0.pt", weights_only=False)
print(x["node_feats"].shape)  # [n_atoms, feat_dim]
```

Optional: pin the hooked module if auto-detect is wrong:

```bash
python cache_dpa3_embeddings.py ... --hook-module descriptor.repflows.5
```

List module names:

```python
from probe.backends.dpa3 import load_dpa3
ext = load_dpa3("/path/to/DPA3-L6.pt", device="cpu")
for n, _ in ext.model.named_modules():
    if n:
        print(n)
```

## 2) Train multitask PROBE

```bash
python train_dpa3_multitask.py \
  --model /path/to/DPA3-L6.pt \
  --train-xyz /path/to/train.xyz \
  --output-dir ./probe_dpa3_outputs \
  --cache-dir ./dpa3_cache_train \
  --lambda-energy 1.0 \
  --lambda-force-atom 1.0 \
  --lambda-force-mol 0.3
```

- First epoch / boundary scan runs DPA3 and **fills the cache**.
- Later epochs read embeddings from RAM/disk (no DPA3 recompute).

Resume:

```bash
python train_dpa3_multitask.py --resume --cache-dir ./dpa3_cache_train ...
```

## 3) Single-point energy / forces

Run frozen DPA3 on a concatenated multi-frame XYZ (geometry-only is fine):

```bash
python predict_dpa3.py \
  --model /path/to/DPA3-L6.pt \
  --xyz /path/to/concat.xyz \
  --output-dir ./dpa3_single_point \
  --device cuda
```

Writes:

- `predictions.xyz` — same frames, `energy=` / `forces` = DPA3 predictions (eV, eV/Å)
- `predictions_energy.csv` — per-structure energy
- `predictions_forces.csv` — per-atom forces
- `predictions.npz`, `summary.json` — MAE vs reference labels when present

`--energy-only` skips force files. Reference `energy=` / `fx fy fz` in the input are optional and copied as `REF_energy` / `true_*` for error stats.

## 4) Infer

```bash
python infer_dpa3_multitask.py \
  --model /path/to/DPA3-L6.pt \
  --checkpoint ./probe_dpa3_outputs/best_multitask_model_*.pt \
  --test-xyz /path/to/test.xyz \
  --output-dir ./probe_dpa3_inference \
  --cache-dir ./dpa3_cache_test
```

Cache embeddings only (no classifier):

```bash
python infer_dpa3_multitask.py \
  --model /path/to/DPA3-L6.pt \
  --test-xyz /path/to/test.xyz \
  --cache-only \
  --cache-dir ./dpa3_cache_test \
  --embeddings-only
```

Prefer `cache_dpa3_embeddings.py` for a dedicated cache job.

## Architecture (PROBE side, unchanged)

```
Frozen DPA3 (forward hook → h_i)
        │
        ▼  atom feats [B, N, D]
  Atom encoder + self-attention
        ├─ energy reliability [B, 2]
        ├─ force-atom reliability [B, N, 2]
        └─ force-structure = mean-agg atom logits [B, 2]
```

## Input data

Extended XYZ with reference energy + forces (same as PROBE):

```
natoms
Lattice="..." Properties=... energy=...
C x y z fx fy fz
...
```

Geometry-only XYZ (`species x y z`, no force columns) is accepted by
`save_atomic_dpa3.py` / embedding cache. Reference `energy=` on the
comment line is optional there; force-reliability training still needs
`fx fy fz` and an energy label.

## Notes

- Units: DeePMD/DPA3 energy **eV**, forces **eV/Å** (PROBE labels use the same).
- Energy reliability errors for the boundary are reported in kcal/mol using `ev_to_kcalmol=23.06` (PROBE convention); bins are stored in eV.
- Model card: [DPA3-SPICE-MACE-OFF](https://www.aissquare.com/models/detail?pageType=models&name=DPA3-SPICE-MACE-OFF&id=388).
- DPA3 paper / DeePMD-kit ≥ 3.1: [deepmd-kit DPA3 docs](https://docs.deepmodeling.com/projects/deepmd/en/latest/model/dpa3.html).

## License

MIT — see [LICENSE](LICENSE). PROBE classifier code adapted from
[PROBE](https://github.com/isayevlab/PROBE) / multitask PROBE-forces.
DPA3 weights are under their AIS Square / publishers’ license (LGPL-3.0 on card).

## PCA for the DPA3 multitask classifier

Full-dimensional training remains the default. To train the energy and force
reliability classifier using reduced atomic embeddings:

```bash
python train_dpa3_multitask.py \
  --model /path/to/DPA3-L6.pt --train-xyz /path/to/train.xyz \
  --embedding-dim 32 --output-dir ./dpa3_classifier_pca32 \
  --cache-dir ./dpa3_classifier_train_cache --device cuda
```

Use 8, 32, 64 or another positive width no greater than the raw embedding width.
Each dimension needs a new training run. PCA fits only valid training atoms,
excluding padding/nonfinite embeddings; validation/test data never fit the basis.
`--pca-max-atoms 1000000` caps fitting to the first training atoms encountered,
not a random sample. The float64 covariance fit requires more atoms than retained
components. Raw DPA3 caches remain full-dimensional and reusable across PCA widths.
Use a cache dedicated to the same backbone, extraction settings and dataset/order;
the existing numbered cache format does not validate those automatically.

A trusted prefit torch artifact (`mean`, `components`) or sklearn PCA
`.joblib`/`.pkl` artifact can be supplied with `--pca-model` and `--pca-dim`.
Sklearn artifact loading requires joblib. Use a DPA3 basis fitted only on allowed
training data; a MACE projection is not interchangeable.

Best, last and periodic checkpoints include the architecture, original width,
PCA mean/components and dimension. Inference restores these automatically:

```bash
python infer_dpa3_multitask.py \
  --model /path/to/DPA3-L6.pt \
  --checkpoint /path/to/dpa3_classifier_pca32/best_multitask_model_TIMESTAMP.pt \
  --test-xyz /path/to/test.xyz --output-dir ./dpa3_classifier_predictions \
  --device cuda
```

Use the same DPA3 backbone and extraction settings as training. No PCA argument
or external PCA file is needed at inference. Legacy checkpoints without saved
architecture still use the existing inference architecture flags.

Resume using the same data, backbone, extraction settings and loss weights:

```bash
python train_dpa3_multitask.py \
  --model /path/to/DPA3-L6.pt --train-xyz /path/to/train.xyz \
  --output-dir ./dpa3_classifier_pca32 --resume \
  --cache-dir ./dpa3_classifier_train_cache --device cuda
```

Resume uses the saved PCA without refitting. `--pca-dim` may be omitted or must
match the checkpoint. Omit `--pca-model` and `--pca-max-atoms` on resume.
Legacy full-dimensional checkpoints remain resumable with their matching CONFIG
architecture. Existing classifier outputs and loss definitions are unchanged.

CPU tests use a simulated DPA3 processor to cover full/PCA training, all checkpoint
variants, legacy resume, unchanged PCA buffers and inference export. Real DPA3/GPU
execution requires your pretrained model and dataset.
