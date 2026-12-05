# 前言

- **论文**：*Compressing Streamable Free-Viewpoint Videos to 0.1 MB per Frame*（AAAI 2025）· [论文地址](https://ojs.aaai.org/index.php/AAAI/article/view/32780)
- **官方代码**：[Pomelomm/iFVC（固定 commit）](https://github.com/Pomelomm/iFVC/tree/7fa3de2281c271b3f1e305aef8fb48e9b3ba2b10)
- **本复现仓库与代码包**：[https://github.com/zhang-hn-1/iFVC-reproduction](https://github.com/zhang-hn-1/iFVC-reproduction)（内含完整源码、`iFVC-复现代码.zip`、实测图表、预览视频与汇总结果，克隆或解压即可直接跑，不用把项目装成 pip 包，改完代码立马生效）
- **实测机器**：Ubuntu 22.04.1，NVIDIA vGPU 32 GB（算力 8.9），CUDA 11.8，GCC 11.3.0，Python 3.10

### 先定一下路径（换机器时改成你自己的路径）

原始数据集和评估用的预训练权重不要放个人 runspace 里，免得清环境时丢掉还要重下。这里统一用公共目录，通过环境变量传给后面的命令：

```bash
export CODE_DIR=/path/to/runspace/iFVC/code       # 解压后的代码目录（里面有 train_videos.py）
export DATA_ROOT=/path/to/researchdata/N3DV       # 公共数据集目录（放原始视频和标定）
export CKPT_ROOT=/path/to/param_ckpt/iFVC         # 公共权重目录（放 VGG16 和 LPIPS 权重）
export OUT_ROOT=/path/to/runspace/iFVC/outputs    # 实验输出目录
export SCRATCH_ROOT=/dev/shm/ifvc-inputs          # 临时抽帧目录（放内存盘，跑完一帧自动删）
```

如果机器的 `/dev/shm` 不够大（比如小于 10 GB），把 `SCRATCH_ROOT` 换成普通硬盘目录就行。

---

# 一、环境安装

这里建两个独立的 Conda 环境：
- `ifvc`：负责训练、编解码、渲染和评测（GPU）
- `ifvc-prep`：负责视频抽帧、COLMAP 标定和去畸变（CPU）

不要把 `pycolmap` 和新版 `numpy` 装进 `ifvc`，不然容易把 PyTorch 2.1 的依赖搞崩。

## 1. 先配国内镜像源（一定要做）

默认官方源在国内机器上很慢，先把 `~/.pip/pip.conf` 和 `~/.condarc` 全部切到国内镜像，把默认源删干净：

```bash
mkdir -p ~/.pip
cat > ~/.pip/pip.conf << 'EOF'
[global]
index-url = https://mirrors.aliyun.com/pypi/simple/
extra-index-url =
    https://pypi.tuna.tsinghua.edu.cn/simple
    https://pypi.mirrors.ustc.edu.cn/simple
    https://repo.huaweicloud.com/repository/pypi/simple
trusted-host =
    mirrors.aliyun.com
    pypi.tuna.tsinghua.edu.cn
    pypi.mirrors.ustc.edu.cn
    repo.huaweicloud.com
timeout = 120
EOF
rm -f ~/.config/pip/pip.conf

cat > ~/.condarc << 'EOF'
channels:
  - https://mirrors.nju.edu.cn/anaconda/cloud/conda-forge/
  - https://mirrors.nju.edu.cn/anaconda/pkgs/main/
  - https://mirrors.nju.edu.cn/anaconda/pkgs/free/
  - https://mirrors.nju.edu.cn/anaconda/cloud/pytorch/
show_channel_urls: true
auto_activate_base: false
EOF
```

装完跑一下 `conda config --show channels` 和 `python -m pip config list -v`，看到全是国内源、没有 `defaults` 就算配好了。

## 2. 装训练环境（`ifvc`）

### (1) 建环境 + 装 PyTorch 2.1.2+cu118（走阿里云 PyTorch 镜像）

```bash
conda create -n ifvc python=3.10 -y
conda activate ifvc

PIP_CONFIG_FILE=/dev/null pip install -v \
  torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
  --find-links https://mirrors.aliyun.com/pytorch-wheels/cu118/ \
  -i https://mirrors.aliyun.com/pypi/simple/ \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://pypi.mirrors.ustc.edu.cn/simple \
  --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple \
  --prefer-binary \
  --trusted-host mirrors.aliyun.com \
  --trusted-host pypi.tuna.tsinghua.edu.cn \
  --trusted-host pypi.mirrors.ustc.edu.cn \
  --trusted-host repo.huaweicloud.com \
  --timeout 120 --retries 10
```

> 如果你的镜像本来就自带 `torch==2.1.2+cu118`（比如 AutoDL 对应镜像），可以直接跳过上面这步，解压代码后进 `$CODE_DIR` 跑 `bash scripts/install_gpu.sh` 一键复用镜像的 PyTorch。

### (2) 装常用依赖（走阿里云主源 + 清华/中科大/华为云备用）

```bash
PIP_CONFIG_FILE=/dev/null pip install --no-cache-dir \
  ninja==1.11.1.1 plyfile==0.8.1 colorama==0.4.6 einops==0.6.1 \
  torchac==0.9.3 wandb==0.16.4 opencv-python-headless==4.8.1.78 \
  -i https://mirrors.aliyun.com/pypi/simple/ \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://pypi.mirrors.ustc.edu.cn/simple \
  --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple \
  --prefer-binary \
  --trusted-host mirrors.aliyun.com \
  --trusted-host pypi.tuna.tsinghua.edu.cn \
  --trusted-host pypi.mirrors.ustc.edu.cn \
  --trusted-host repo.huaweicloud.com \
  --timeout 120 --retries 10
```

### (3) 装 `torch-scatter`

国内源一般缺 PyG 的预编译包，有离线 `.whl` 就直接本地装；没有的话这个包单独走 PyG 官方 wheel 索引：

```bash
# 有离线包优先用这条（最稳）
pip install --no-deps /path/to/torch_scatter-2.1.2+pt21cu118-cp310-cp310-linux_x86_64.whl

# 没有离线包再在线装
pip install --no-deps 'torch-scatter==2.1.2+pt21cu118' --no-index \
  -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
```

### (4) 编译仓库里自带的 3 个 CUDA 扩展

解压 `iFVC-复现代码.zip` 后进入 `$CODE_DIR`。原版 `gridencoder` 写死了 `-std=c++14`，在 PyTorch 2.1 下会编不过，下面命令会顺手改成 `-std=c++17` 再编译：

```bash
cd "$CODE_DIR"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=4

for part in diff-gaussian-rasterization simple-knn gridencoder; do
  unzip -oq "submodules/$part.zip" "$part/*" -d submodules
  if [ "$part" = "gridencoder" ]; then
    sed -i 's/-std=c++14/-std=c++17/g' submodules/gridencoder/setup.py
  fi
  pip install -v --no-build-isolation "./submodules/$part"
done
```

### (5) 验证训练环境有没有装好

```bash
cd "$CODE_DIR"
python - << 'PY'
import torch, _gridencoder, simple_knn._C, diff_gaussian_rasterization._C, torch_scatter, torchac, train_videos
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("iFVC training environment OK")
PY
```

终端打出来 `cuda: True` 和 `iFVC training environment OK` 就说明装成了。

## 3. 装预处理环境（`ifvc-prep`）

单独建一个干净的环境放 `ffmpeg` 和 `pycolmap`：

```bash
conda create -y -n ifvc-prep python=3.10 ffmpeg=7.1
conda activate ifvc-prep

PIP_CONFIG_FILE=/dev/null pip install --no-cache-dir \
  pycolmap==3.13.0 pillow==12.1.1 numpy==2.2.6 \
  -i https://mirrors.aliyun.com/pypi/simple/ \
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://pypi.mirrors.ustc.edu.cn/simple \
  --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple \
  --prefer-binary \
  --trusted-host mirrors.aliyun.com \
  --trusted-host pypi.tuna.tsinghua.edu.cn \
  --trusted-host pypi.mirrors.ustc.edu.cn \
  --trusted-host repo.huaweicloud.com \
  --timeout 120 --retries 10
```

验证一下：

```bash
python -c 'import pycolmap, PIL, numpy; print("Prep OK:", pycolmap.__version__)'
ffmpeg -version | head -n 1
```

---

# 二、准备评估权重

算 LPIPS 指标要用到 VGG16（528 MB）和 LPIPS v0.1（7 KB）两个权重。提前下到公共目录 `$CKPT_ROOT/hub/checkpoints/`，免得训练完第 0 帧准备评测时因为连不上网直接挂掉：

```bash
mkdir -p "$CKPT_ROOT/hub/checkpoints"
cd "$CKPT_ROOT/hub/checkpoints"

curl -fL --retry 3 https://download.pytorch.org/models/vgg16-397923af.pth -o vgg16-397923af.pth
curl -fL --retry 3 https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth -o vgg.pth
```

服务器拉不动 GitHub 的话，本地挂梯子下好传上去就行。验一下大小和哈希确认没下坏：
- `vgg16-397923af.pth`：`553,433,881` 字节，`sha256sum` 以 `397923af8e79cdbb` 开头
- `vgg.pth`：`7,289` 字节

---

# 三、准备 N3DV 数据并做首帧标定

## 1. 下载 6 个场景的原始视频

从 [N3DV v1.0 发布页](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) 把 6 个场景下到 `$DATA_ROOT/raw/`。其中 `flame_salmon_1` 官方切成了 4 个分卷，下齐后要用 `zip -F` 合成一个包再校验：

```bash
mkdir -p "$DATA_ROOT/raw" "$DATA_ROOT/calibration"
cd "$DATA_ROOT/raw"

for s in flame_steak coffee_martini sear_steak cook_spinach cut_roasted_beef; do
  curl -fL --retry 3 -C - -o "${s}.zip" \
    "https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/${s}.zip"
done

for f in flame_salmon_1_split.zip flame_salmon_1_split.z01 flame_salmon_1_split.z02 flame_salmon_1_split.z03; do
  curl -fL --retry 3 -C - -o "$f" \
    "https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/${f}"
done
zip -F flame_salmon_1_split.zip --out flame_salmon_1.zip
python -m zipfile -t flame_salmon_1.zip
```

## 2. 跑首帧 COLMAP 标定

iFVC 第 0 帧需要相机位姿和初始稀疏点云。直接跑仓库里的 `scripts/calibrate_n3dv.py`，它会自动抽每个场景的第 0 帧跑 COLMAP 重建（`flame_steak` 也可以直接用 3DGStream 公开的首帧标定）。按文件名排第一的 `cam00` 固定留出来当测试视角，其余相机全用来训练：

```bash
conda activate ifvc-prep
cd "$CODE_DIR"

for SCENE in flame_steak coffee_martini sear_steak cook_spinach cut_roasted_beef flame_salmon_1; do
  python scripts/calibrate_n3dv.py \
    --zip "$DATA_ROOT/raw/${SCENE}.zip" \
    --output "$DATA_ROOT/calibration/${SCENE}"
done
```

每个场景跑完最后一行会打出 `Registered N cameras, M sparse points`，同时目录里出现 `cameras.bin`、`images.bin`、`points3D.bin` 就对了。本次 6 个场景的实际结果：

| 场景 | 注册相机数（训练 / 测试） | 初始稀疏点数 |
|---|---:|---:|
| `flame_steak` | 21（20 / `cam00`） | 7,298 |
| `coffee_martini` | 18（17 / `cam00`） | 6,783 |
| `sear_steak` | 21（20 / `cam00`） | 6,875 |
| `cook_spinach` | 21（20 / `cam00`） | 7,113 |
| `cut_roasted_beef` | 20（19 / `cam00`） | 6,396 |
| `flame_salmon_1` | 19（18 / `cam00`） | 8,647 |

## 3. 抽两帧检查一下数据加载

正式开训前先拿前 2 帧测一下去畸变和读取脚本，没报错再往下走：

```bash
conda activate ifvc-prep
cd "$CODE_DIR"
python scripts/prepare_flame.py \
  --zip "$DATA_ROOT/raw/flame_steak.zip" \
  --calibration "$DATA_ROOT/calibration/flame_steak" \
  --scene-dir "$SCRATCH_ROOT/check/flame_steak" --start 0 --end 1

conda activate ifvc
python scripts/configure_flame.py \
  --scene flame_steak \
  --data-root "$SCRATCH_ROOT/check" \
  --output-root "$OUT_ROOT/check" \
  --config "$OUT_ROOT/check/flame.json" --end 1
```

终端打出来 `frame000000: 21 views (20 train, cam00 test), 7298 sparse points, images_2 [(1345, 1008)]` 就说明数据格式完全没问题。

---

# 四、训练与运行

每个场景的配置都在 `$CODE_DIR/configs/N3DV/<scene>/<scene>_0.004_1.0.json`，不用手改（首帧训 15000 步，后续每帧训 300 步，`lmbda=0.004`、`P_lmbda=1.0`，BTC 三平面分辨率 `[512, 1024, 2048, 4096]`）。注意官方原文件默认 `frame_start=1`，用下面脚本跑会自动改成 `0`。

## 1. 先跑 6 帧试水（可选，推荐）

第一次在新机器上跑，建议先用 `flame_steak` 跑 0–5 帧（大概 15–20 分钟），确认训练、编解码、渲染和 LPIPS 都没问题再上完整 300 帧。把上面抽帧和 `configure_flame.py` 的 `--end 1` 改成 `--end 5` 后执行：

```bash
conda activate ifvc
export TORCH_HOME="$CKPT_ROOT" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$CODE_DIR"

python -u train_videos.py --config_path "$OUT_ROOT/check/flame.json" 2>&1 | tee "$OUT_ROOT/check/train-6f.log"
```

这次 6 帧试跑下来，第 0 帧 PSNR `31.84 dB`（`1.89 MiB`），后面 5 个 P 帧平均 `32.70 dB`（`0.0987 MiB/帧`）。

## 2. 跑完整 300 帧（防爆盘一键脚本）

直接平铺跑 300 帧非常占硬盘——单个场景抽出来的去畸变图就要 21 GB，加上 300 帧未压缩的点云又有 16–23 GB，50 GB 的数据盘塞不下几个场景。

所以我们包了一个 `scripts/run_n3dv_bounded.py`：它会把抽帧缓存放进 `/dev/shm`（最多只提前缓冲 24 帧），训练每跑完并评测完一帧，就顺手删掉用过的临时图和不再被后续帧引用的中间 P 帧 `point_cloud`（首帧、末帧模型和全部 300 帧的码流、日志、指标都会保留）。这样跑完一个 300 帧场景只占 1.1–1.4 GB 硬盘，中途断了重跑同一条命令还能断点续跑，全部跑完后会自动做汇总并打包 `evidence-300.tgz`。

另外训练时默认加了 `--no-tensorboard --skip-train-diagnostics`，只是关掉 TensorBoard 写图和训练视角的额外诊断图，15000 / 300 步训练、编解码和测试视角评测都按原论文跑。

```bash
conda activate ifvc
export TORCH_HOME="$CKPT_ROOT" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PREP_PYTHON="$(conda info --base)/envs/ifvc-prep/bin/python"

cd "$CODE_DIR"
export SCENE=sear_steak   # 换成其他场景名即可

python -u scripts/run_n3dv_bounded.py \
  --scene "$SCENE" \
  --archive "$DATA_ROOT/raw/${SCENE}.zip" \
  --calibration "$DATA_ROOT/calibration/${SCENE}" \
  --prep-python "$PREP_PYTHON" \
  --work "$OUT_ROOT" \
  --scratch-root "$SCRATCH_ROOT"
```

## 3. 多场景并发跑

实测单个场景只占 2.5–3.5 GB 显存，32 GB 的卡只跑 1–2 个场景会有点空。后四个场景（`sear_steak`、`cook_spinach`、`cut_roasted_beef`、`flame_salmon_1`）我们直接开了 4 个并发一起跑，显存稳在 10–13 GB，GPU 利用率能吃满，大概 6.5 小时就把剩下 4 个 300 帧场景全跑完了。

## 4. 跑完之后的输出目录

结果都在 `$OUT_ROOT/$SCENE/outputs/$SCENE/0.004_1.0/` 里（首帧迭代号是 `15000`，后续 P 帧是 `300`）：

```text
outputs/<scene>/0.004_1.0/
├── frame000000/
│   ├── outputs.log                   # 训练、编解码耗时、码率、FPS 日志
│   ├── results.json                  # 当前帧 PSNR / SSIM / LPIPS
│   ├── per_view.json                 # 单视角指标
│   ├── iteration_15000/bitstreams/   # 熵编码写盘码流
│   ├── point_cloud/iteration_15000/  # 解码重建后的点云与参数
│   └── test/ours_15000/              # cam00 测试视角 renders / gt / errors
├── frame000001/ ... frame000299/     # 同上（iteration_300）
├── metrics_0.004_1.0.txt             # 逐帧及均值汇总表
├── summary_000-299.json              # 逐帧核验重算的均值（含 I / P 分项）
├── per_frame_000-299.csv             # 300 帧明细
└── frames_0_0_299.mp4                # cam00 留出视角 300 帧渲染视频
```

看到 `$OUT_ROOT/$SCENE/evidence-300.tgz` 生成、且 `summary_000-299.json` 里 `"frames": 300` 没有 `NaN`，这个场景就算跑完了。

---

# 五、评测与实验结果

## 1. 手动复算命令

`run_n3dv_bounded.py` 结束时会自动跑评测；如果要手动重算，进 `$CODE_DIR` 执行：

```bash
conda activate ifvc
cd "$CODE_DIR"

python eval_frames.py -m -v --path "$OUT_ROOT/$SCENE/outputs/$SCENE" --start 0 --end 299
python scripts/summarize_run.py --config "$OUT_ROOT/$SCENE/full.json" --start 0 --end 299
```

## 2. N3DV 6 场景结果（对比论文 Table 1）

六个场景各 300 帧（共 1,800 帧）全部跑完并核对过码流与逐帧结果，汇总文件见 [n3dv-6scene-summary.json](results/n3dv-6scene-summary.json)：

| 场景 | 帧数 | PSNR (dB) | SSIM | LPIPS | 日志大小 (MiB/帧) | 写盘码流 (B/帧) | 编码 (s) | 解码 (s) | 训练耗时 (s/帧) | 渲染 (FPS) | 跑法 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `flame_steak` | 300 | 32.20 | 0.9568 | 0.1269 | 0.0903 | 44,384 | 0.28 | 0.27 | 11.74 (0.20m) | 131.01 | 单跑 |
| `coffee_martini` | 300 | 27.96 | 0.9197 | 0.1478 | 0.0985 | 54,226 | 0.33 | 0.30 | 12.59 (0.21m) | 108.48 | 单跑 |
| `sear_steak` | 300 | 34.21 | 0.9654 | 0.1246 | 0.0815 | 35,232 | 0.25 | 0.25 | 35.27 (0.59m) | 70.22 | 4 并发 |
| `cook_spinach` | 300 | 33.27 | 0.9570 | 0.1383 | 0.0896 | 44,171 | 0.46 | 0.50 | 38.88 (0.65m) | 52.91 | 4 并发 |
| `cut_roasted_beef` | 300 | 33.26 | 0.9552 | 0.1352 | 0.0910 | 45,394 | 0.49 | 0.47 | 36.58 (0.61m) | 61.10 | 4 并发 |
| `flame_salmon_1` | 300 | 28.73 | 0.9308 | 0.1356 | 0.1005 | 56,559 | 0.45 | 0.38 | 34.77 (0.58m) | 61.01 | 4 并发 |
| **6 场景均值** | **1,800** | **31.61** | **0.9475** | **0.1348** | **0.0919** | **46,661** | **0.38** | **0.36** | **单跑均值 0.20m** | **单跑均值 119.75** | — |
| **论文 Table 1** | 1,800 | **32.32** | — | — | **0.09 MB** | — | — | — | **0.22 m** | **126** | 单跑 |

![N3DV 6 场景 PSNR 与存储对比](figures/fig1_n3dv_table1_comparison.png)

## 3. I 帧和 P 帧拆开看

| 场景 | I 帧 PSNR | I 帧大小 (MiB) | I 帧写盘 (B) | P 帧均值 PSNR | P 帧均值 SSIM | P 帧均值 LPIPS | P 帧均值大小 (MiB) | P 帧写盘 (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flame_steak` | 31.84 | 1.8913 | 2,425,232 | 32.20 | 0.9568 | 0.1269 | 0.0842 | 36,421 |
| `coffee_martini` | 27.70 | 3.4199 | 4,378,966 | 27.96 | 0.9197 | 0.1478 | 0.0874 | 39,762 |
| `sear_steak` | 34.04 | 1.9061 | 2,452,676 | 34.21 | 0.9654 | 0.1246 | 0.0754 | 27,147 |
| `cook_spinach` | 33.65 | 2.5271 | 3,253,424 | 33.27 | 0.9570 | 0.1384 | 0.0814 | 33,438 |
| `cut_roasted_beef` | 33.11 | 2.2172 | 2,839,588 | 33.26 | 0.9552 | 0.1352 | 0.0839 | 36,049 |
| `flame_salmon_1` | 28.60 | 3.4448 | 4,499,975 | 28.73 | 0.9308 | 0.1356 | 0.0893 | 41,698 |
| **6 场景均值** | **31.49** | **2.5677** | **3,308,310** | **31.61** | **0.9475** | **0.1348** | **0.0836** | **35,753** |

## 4. 逐帧曲线、效果图和渲染视频

300 帧跑下来各场景的 PSNR 基本是一条平线，没有越往后越糊的问题；P 帧大小从第 2 帧开始就稳在 0.07–0.10 MiB 左右：

![6 场景 300 帧逐帧 PSNR 与 P 帧存储曲线](figures/fig2_per_frame_curves.png)

第 149 帧（留出视角 `cam00`）的真值、渲染图和误差热力图对比如下（原版 `errors/00000.png` 没做缩放几乎是全黑的，这里用 `inferno` 映射到 `[0, 0.15]`，能看出误差主要集中在火焰、手部运动和窗外过曝区域）：

![第 149 帧真值、iFVC 渲染图与误差热力图对比](figures/fig3_visual_comparison_frame149.png)

6 个场景完整的 300 帧渲染视频在 `figures/videos/` 下，可直接预览或上传语雀：
- [flame_steak_0_299.mp4](figures/videos/flame_steak_0_299.mp4)（3.13 MB）
- [coffee_martini_0_299.mp4](figures/videos/coffee_martini_0_299.mp4)（3.78 MB）
- [sear_steak_0_299.mp4](figures/videos/sear_steak_0_299.mp4)（2.95 MB）
- [cook_spinach_0_299.mp4](figures/videos/cook_spinach_0_299.mp4)（3.31 MB）
- [cut_roasted_beef_0_299.mp4](figures/videos/cut_roasted_beef_0_299.mp4)（3.45 MB）
- [flame_salmon_1_0_299.mp4](figures/videos/flame_salmon_1_0_299.mp4)（3.84 MB）

## 5. 和论文数据的对比说明

- **体积**：6 场景均值 `0.0919 MiB/帧`，基本就是论文里的 `0.09 MB`。顺带记一下口径：日志里的 `Total` 是按 1024×1024 换算的，还把部分按位数估算的 MLP 参数算了进去，并且编解码在同进程里传了一点辅助信息；纯看写到硬盘上的码流文件，均值大约 `46.7 KB/帧`（P 帧 `35.8 KB/帧`）。
- **PSNR**：实测均值 `31.61 dB`，比论文的 `32.32 dB` 低了 `0.71 dB`。`sear_steak`（34.21）、`cook_spinach`（33.27）、`cut_roasted_beef`（33.26）、`flame_steak`（32.20）几个场景都挺高，主要是 `coffee_martini`（27.96）和 `flame_salmon_1`（28.73）拉低了均值——除了 `flame_steak` 用了 3DGStream 的现成标定，另外 5 个场景都是自己拿第 0 帧跑 COLMAP 重新建的稀疏点云，初始点云和作者用的不一样，有点差距很正常。
- **耗时和 FPS**：按官方 `eval_frames.py` 跳过前 5 帧的算法，单跑的两个场景平均 `0.20 min/帧`、`119.75 FPS`，跟论文的 `0.22 min`、`126 FPS` 差不多。后面 4 个场景因为同卡 4 路并发抢 GPU 和 12 核 CPU，挂钟时间拉长到了 35–39 秒、帧率降到 53–70 FPS，不过这只影响计时，不影响画质和码率。

---

# 六、踩坑速查

| 报错 / 现象 | 怎么解决 |
|---|---|
| 编译 `gridencoder` 报 `C++17 required` | PyTorch 2.1 需要 C++17，按一.2.(4) 把 `submodules/gridencoder/setup.py` 里的 `-std=c++14` 改成 `-std=c++17` 重编。 |
| `torch_scatter` 报 `undefined symbol` | 版本没对上，重装 `torch_scatter-2.1.2+pt21cu118-cp310-cp310-linux_x86_64.whl`。 |
| 报 `FileNotFoundError: frame000000/point_cloud` | 原版配置默认 `frame_start: 1`，用 `run_n3dv_bounded.py` 或把配置里的 `frame_start` 改成 `0`。 |
| 硬盘满或者 FFmpeg 报 `fps_mode` 不识别 | 用 `run_n3dv_bounded.py --scratch-root /dev/shm/...` 边跑边删缓存；预处理环境里的 FFmpeg 升级到 7.1+。 |

---

# 七、交付文件清单（含 SHA-256）

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| [iFVC-复现代码.zip](iFVC-复现代码.zip) | 6.18 MB | `289ef03f004c1a37db952e786bf68f4c5ae5ec8052707bbcc3db36251ac56b0a` |
| `flame-steak-300.tgz`（离线完整交付包内） | 25.22 MB | `96c673a208eb3959a6a4b479ba0c7783ef2e2ac05929ac6e34c5dae37461c9a8` |
| `coffee-martini-300.tgz`（离线完整交付包内） | 19.81 MB | `bba397fe765ea633f6ac748c3e8a22c0015586ec00d66a132898ed422bdb67fd` |
| `sear-steak-300.tgz`（离线完整交付包内） | 24.81 MB | `09230346e86976f92ea8181fc5710484c21eaf4c473ac18a3dd04a28e539d3fc` |
| `cook-spinach-300.tgz`（离线完整交付包内） | 27.82 MB | `9c365e42c2c9f1caa1e2e03b1fc08f04c627b09a0d4d7cf560f99bdfb5ebedba` |
| `cut-roasted-beef-300.tgz`（离线完整交付包内） | 28.28 MB | `4b29d661ccf9e9ae2130c078cf5832d3669a2620699291fc916f926ed758bb41` |
| `flame-salmon-1-300.tgz`（离线完整交付包内） | 34.62 MB | `1d85441098fcaacd5703fcd5f7333ee38fe9b0e0b0265aebc5b15c3e8af70fc5` |
| [n3dv-6scene-summary.json](results/n3dv-6scene-summary.json) | 7.6 KB | 6 场景 1,800 帧汇总统计 |
| [calibration-logs/](results/calibration-logs) | 85 KB | 新增 4 场景 COLMAP 标定日志 |
| [figures/](figures/) | 25.4 MB | 3 张实测图 + 6 段 300 帧渲染视频 |
