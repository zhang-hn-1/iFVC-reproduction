#!/usr/bin/env bash
# AutoDL image: Python 3.10.8, PyTorch 2.1.2+cu118, torchvision 0.16.2+cu118.
set -euo pipefail
cd "$(dirname "$0")/.."
work="$(cd .. && pwd)"
base="${BASE_PYTHON:-/root/miniconda3/bin/python}"
"$base" -m venv --system-site-packages "$work/env"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$work/env/bin:$(dirname "$base"):$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"
nvcc --version
python -c 'import torch; assert torch.__version__=="2.1.2+cu118" and torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python -m pip install ninja==1.11.1.1 plyfile==0.8.1 colorama==0.4.6 einops==0.6.1 torchac==0.9.3 wandb==0.16.4 opencv-python-headless==4.8.1.78
python -m pip install --no-deps 'torch-scatter==2.1.2+pt21cu118' --no-index -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
for part in diff-gaussian-rasterization simple-knn gridencoder; do
    unzip -oq "submodules/$part.zip" "$part/*" -d submodules
    if [[ "$part" == gridencoder ]]; then
        sed -i 's/-std=c++14/-std=c++17/g' submodules/gridencoder/setup.py
    fi
    python -m pip install -v --no-build-isolation "./submodules/$part"
done
python -c 'import torch, _gridencoder, simple_knn._C, diff_gaussian_rasterization._C, torch_scatter, torchac; import train_videos; print("iFVC imports OK")'

