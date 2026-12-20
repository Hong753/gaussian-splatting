#!/usr/bin/env bash
# Local RGB-only Graphdeco training for the FastSfM reconstruction.
# Activate conda environment 3dgs first. Requires Hong753/gaussian-splatting,
# branch experiment/my-3dgs-changes. This script leaves that checkout unchanged.
# Optional overrides: REPO, SCENE, GPU, RESOLUTION=1|2|4|8, STEPS, OUT, SPARSE, DENSIFY_UNTIL.
# Use a fresh output path for each run. The default uses every registered view.
set -euo pipefail
repo=${REPO:-"$HOME/gaussian-splatting"}
scene=${SCENE:-/data/colmap_scenes/orange_4f_fastsfm}
gpu=${GPU:-0}
resolution=${RESOLUTION:-1}
steps=${STEPS:-30000}
until_step=${DENSIFY_UNTIL:-15000}
[[ "$until_step" =~ ^[1-9][0-9]*$ ]] || { echo 'Check DENSIFY_UNTIL.' >&2; exit 1; }
suffix=""
if [[ "$until_step" != 15000 ]]; then suffix="_densify${until_step}"; fi
out=${OUT:-"/data/3dgs_outputs/orange4f/3dgs_finetuning/fastsfm_legacy_r${resolution}_${steps}${suffix}"}
[[ "$steps" =~ ^[1-9][0-9]*$ && "$resolution" =~ ^[1248]$ ]] || { echo 'Check STEPS and RESOLUTION.' >&2; exit 1; }
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo 'GPU must be a single GPU index.' >&2; exit 1; }
[[ "$out" = /* && "$scene" = /* && ! -L "$out" ]] || { echo 'Use absolute SCENE and OUT paths and a fresh OUT.' >&2; exit 1; }
scene=$(realpath -e "$scene")
out=$(realpath -m "$out")
images=$(realpath -e "$scene/images")
[[ "$out/" != "$scene/"* && "$out/" != "$images/"* && ! -e "$out" ]] || { echo "Choose a fresh OUT outside the scene. Current OUT is $out" >&2; exit 1; }
cd "$repo"
for f in train.py scripts/render.py scripts/eval_all_frames.py utils/training_previews.py; do
    [[ -f "$f" ]] || { echo "Missing $f. Use experiment/my-3dgs-changes in $repo." >&2; exit 1; }
done
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
# Select the largest internally registered model. Never combine separate frames of reference.
sparse=$(python - "$scene" "${SPARSE:-}" <<'PY'
from pathlib import Path
import sqlite3, struct, sys
root = Path(sys.argv[1])
candidates = [Path(sys.argv[2]).resolve()] if sys.argv[2] else sorted((root/'sparse').glob('*')) + [root/'sparse']
def count(p):
    with p.open('rb') as f:
        return struct.unpack('<Q', f.read(8))[0]
models = {}
for d in candidates:
    if all((d / name).is_file() for name in ('images.bin', 'cameras.bin', 'points3D.bin')):
        n, m = count(d/'images.bin'), count(d/'points3D.bin')
        print(f"{d}   {n:,} registered views, {m:,} points", file=sys.stderr)
        if n >= 2 and m >= 4:
            models[d] = n
if not models:
    raise SystemExit('No complete sparse model. Finish FastSfM verification and mapping first.')
d = max(models, key=models.get)
db = root/'database.db'
if db.is_file():
    with sqlite3.connect(db.as_uri()+'?mode=ro', uri=True) as con:
        total = con.execute('SELECT count(*) FROM images').fetchone()[0]
    print(f"Training coverage {models[d]:,}/{total:,} database images in {d}", file=sys.stderr)
    if total != models[d]:
        print('Only views registered in this model have usable poses. Other views are excluded.', file=sys.stderr)
print(d)
PY
)
python - <<'PY'
import torch, simple_knn._C, diff_gaussian_rasterization
from utils import camera_utils, training_previews
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable in the 3dgs environment.')
free, total = torch.cuda.mem_get_info()
print(f'{torch.cuda.get_device_name(0)}   {free/2**30:.2f} GiB free of {total/2**30:.2f} GiB')
PY
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
# Use a private sparse directory for the native loader's generated points3D.ply.
src="$out/input_scene"
mkdir -p "$src/sparse/0"
ln -sT "$images" "$src/images"
for name in cameras.bin images.bin points3D.bin; do
    ln -sT "$sparse/$name" "$src/sparse/0/$name"
done
exec > >(tee -a "$out/training.log") 2>&1
echo "Selected model $sparse"
echo "Densification cutoff $until_step, training steps $steps"
echo "Output $out"
echo "All registered images at 1/$resolution resolution. No test split, AA, exposure correction or depth supervision."
# The native training loop samples an image without replacement until an epoch is exhausted.
# Replace the camera factory for this process only. The original loader handles resolution,
# poses, RGB conversion and alpha. The trainer transfers the current RGB and mask to CUDA.
python -u - -s "$src" -m "$out" -r "$resolution" --data_device cpu --iterations "$steps" \
    --densify_until_iter "$until_step" --disable_viewer --test_iterations -1 --save_iterations 7000 15000 \
    --checkpoint_iterations 7000 15000 <<'PY'
from functools import lru_cache
import runpy
import torch
from utils import camera_utils as cu, training_previews as previews

native_load = cu.loadCam
class OnDemandCamera:
    def __init__(self, args, id, cam_info, resolution_scale, is_nerf_synthetic, is_test_dataset):
        self.image_name = cam_info.image_name
        self.args = (args, id, cam_info, resolution_scale, is_nerf_synthetic, is_test_dataset)

    @lru_cache(maxsize=1)
    def camera(self):
        return native_load(*self.args)

    def __getattr__(self, name):
        return getattr(self.camera(), name)

cu.loadCam = OnDemandCamera
native_capture = previews.TrainingPreviewer.capture
def capture(self, iteration, model, *args, **kwargs):
    result = native_capture(self, iteration, model, *args, **kwargs)
    print(f"\n[step {iteration}] {model.get_xyz.shape[0]:,} Gaussians | "
          f"PyTorch peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | "
          f"peak reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)
    return result
previews.TrainingPreviewer.capture = capture
runpy.run_path("train.py", run_name="__main__")
PY
# Native report and evaluation workers already read one view at a time.
python -u scripts/render.py --split both --model "$out" --iteration "$steps" \
    --gpu "$gpu" --max-views 32 --no-antialiasing
python -u scripts/eval_all_frames.py --source "$src" --model "$out" \
    --iteration "$steps" --no-antialiasing
echo "All registered frames were used in training. PSNR is a training metric."

