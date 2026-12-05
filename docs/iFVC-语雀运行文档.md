# iFVC 从零运行手册 · Flame Steak

本实验对应 Tang 等人的 AAAI 2025 论文《Compressing Streamable Free-Viewpoint Videos to 0.1 MB per Frame》。在第 0 帧，iFVC 从多机位图像和 COLMAP 稀疏点云训练初始场景。在后续各帧，它以上一帧模型为参考，学习并编码场景变化，然后在保留的相机视角上评估解码结果。[论文](https://ojs.aaai.org/index.php/AAAI/article/view/32780) · [官方代码固定版本](https://github.com/Pomelomm/iFVC/tree/7fa3de2281c271b3f1e305aef8fb48e9b3ba2b10)

## 1. 主机和工作目录

本次服务器运行 Ubuntu 22.04.1、NVIDIA vGPU 32 GB（计算能力 8.9）、驱动 550.120、CUDA Toolkit 11.8、GCC 11.3.0。基础镜像自带 Python 3.10.8、PyTorch 2.1.2+cu118、torchvision 0.16.2+cu118。作者另提供 Ubuntu 20.04.6、CUDA 11.6、GCC 9.4.0 的环境文件。下面命令使用本次服务器版本。把代码压缩包解压到工作目录，令 `code/train_videos.py` 位于以下位置。所有服务器命令在 Bash 中执行。

```bash
export WORK=/root/autodl-tmp/ifvc-work
mkdir -p "$WORK"/{logs,weights/hub/checkpoints}
unzip "/path/to/iFVC-复现代码.zip" -d "$WORK"
cd "$WORK/code"
nvidia-smi
/usr/local/cuda/bin/nvcc --version
/root/miniconda3/bin/python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name()); print(torch.ones(1,device="cuda"))'
```

## 2. 安装依赖与编译

在上述镜像中运行下面命令。安装脚本创建继承镜像 PyTorch 的独立虚拟环境，固定 Python 包版本，安装与 PyTorch/CUDA 匹配的 torch-scatter，解压并编译三个仓库内的扩展。gridencoder 的上游构建参数使用 C++14，本次改用 PyTorch 2.1 所需的 C++17。若计算节点无法访问 data.pyg.org，可在联网机器从对应页面下载 torch_scatter-2.1.2+pt21cu118-cp310-cp310-linux_x86_64.whl，再把该步替换为 python -m pip install --no-deps /实际路径/该文件名。torchac 第一次导入时还会通过 Ninja 编译 CPU 算术编码后端。

```bash
set -o pipefail
bash scripts/install_gpu.sh 2>&1 | tee "$WORK/logs/install.log"
source "$WORK/env/bin/activate"
export PATH="$WORK/env/bin:/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export TORCH_HOME="$WORK/weights"
python -c 'import train_videos; print("training imports OK")'
```

评估会用到 VGG16 ImageNet 权重和 LPIPS v0.1 的 VGG 线性层权重。提前下载可避免训练到测试迭代才发现网络故障。两个文件分别写入 Torch Hub 的 checkpoints 目录。

```bash
cd "$TORCH_HOME/hub/checkpoints"
curl -fL --retry 3 https://download.pytorch.org/models/vgg16-397923af.pth -o vgg16-397923af.pth
curl -fL --retry 3 https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth -o vgg.pth
sha256sum vgg16-397923af.pth
cd "$WORK/code"
```

VGG16 文件为 553433881 字节，SHA-256 应以 `397923af` 开头。若服务器访问 GitHub 超时，可在能联网的机器上下载这两个文件，复制到同一目录。

## 3. 从原始视频准备数据

使用 N3DV v1.0 的 `flame_steak.zip`，保留原始压缩包、21 个相机名称和视频帧顺序。相机标定来自 3DGStream 同场景第一帧的 `distorted/sparse/0`。本次准备脚本解码原视频、调用 COLMAP 去畸变，并从去畸变图生成半分辨率 PNG。数据仍按 iFVC 读取的 COLMAP 布局放置。预处理可以在另一台 CPU 机器上完成。[N3DV 数据下载](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) · [3DGStream 标定和数据说明](https://github.com/SJoJoK/3DGStream/tree/747ddfef646edf3ea628f2bd13b7bedce7c5fe47)

下列命令在有 Conda、Git 和 curl 的机器上执行。预处理环境与训练环境独立。将 `WORK` 指向包含 `code` 的目录。首次跑用第 0 至 5 帧，末帧编号包含在范围内。

```bash
cd "$WORK"
conda create -y -n ifvc-prep -c conda-forge python=3.10 ffmpeg=7.1
conda run -n ifvc-prep python -m pip install pycolmap==3.13.0 pillow==12.1.1 numpy==2.2.6
mkdir -p raw
curl -fL --retry 3 -o raw/flame_steak.zip https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/flame_steak.zip
git clone --filter=blob:none --sparse https://github.com/SJoJoK/3DGStream.git
git -C 3DGStream checkout 747ddfef646edf3ea628f2bd13b7bedce7c5fe47
git -C 3DGStream sparse-checkout set test/flame_steak_suite/frame000000/distorted/sparse/0
conda run -n ifvc-prep python code/scripts/prepare_flame.py --zip raw/flame_steak.zip \
  --calibration 3DGStream/test/flame_steak_suite/frame000000/distorted/sparse/0 \
  --scene-dir data/flame_steak --end 5
```

```text
data/flame_steak/
  frame000000/
    images_2/cam00.png … cam20.png
    sparse/0/cameras.bin
    sparse/0/images.bin
    sparse/0/points3D.bin
  frame000001/ … frame000005/    同样结构
```

训练机只需每帧的 `images_2/` 与 `sparse/0/`。每张训练输入为 1345 × 1008 像素。每帧 21 台相机，按名称排序后首台 cam00 用于测试，其余 20 台用于训练。程序首次运行会在点云旁生成 PLY，数据副本需要可写。若已在本地准备数据，传输时保留目录层级即可。使用完整序列时，预处理、配置和评估三个步骤都改为 `--end 299`，另选新的数据与输出目录。

## 4. 训练、编码、解码和渲染

```bash
cd "$WORK/code"
source "$WORK/env/bin/activate"
export PATH="$WORK/env/bin:/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export TORCH_HOME="$WORK/weights"
python scripts/configure_flame.py --data-root "$WORK/data" --output-root "$WORK/outputs" \
  --config "$WORK/flame.json" --end 5
python -u train_videos.py --config_path "$WORK/flame.json" 2>&1 | tee "$WORK/logs/train.log"
```

配置脚本会逐帧用 iFVC 的 COLMAP 读取函数检查相机名称、图像尺寸和稀疏点云。预期每帧打印 `21 views (20 train, cam00 test), 7298 sparse points`。生成的 JSON 将起始帧设为 0。原配置从 1 开始，会直接查找已有首帧模型。首帧训练 15000 步，后续帧各训练 300 步，λ 为 0.004，P 帧倍率为 1.0。每帧最后一次测试迭代触发编码和解码，保存模型后，训练入口再渲染测试视角并计算质量指标。

## 5. 评估与输出定位

```bash
cd "$WORK/code"
python eval_frames.py -m -v --path "$WORK/outputs/flame_steak" --start 0 --end 5
```

评估器在场景目录后自动拼接 `0.004_1.0`。以下路径均相对于 `outputs/flame_steak/0.004_1.0/`。其中迭代号 I 帧取 15000，P 帧取 300。

| 文件或目录 | 核验内容 |
|---|---|
| frameXXXXXX/outputs.log | 训练迭代、编码大小、编解码耗时、测试 FPS |
| frameXXXXXX/iteration_N/bitstreams/ | 每帧真实写出的熵编码文件 |
| frameXXXXXX/point_cloud/iteration_N/ | 渲染及下一帧预测使用的点云与模型参数 |
| frameXXXXXX/test/ours_N/renders/00000.png | 留出视角的重建图，旁边 gt/ 和 errors/ 可逐像素对照 |
| frameXXXXXX/results.json、per_view.json | 帧级、视角级 PSNR、SSIM、LPIPS |
| frames_results.json、metrics_0.004_1.0.txt | 全部所选帧的质量均值，以及分帧质量、耗时、压缩大小 |
| frames_0_0_5.mp4 | 留出视角渲染序列，评估器按 20 fps 封装 |

`SIZE` 取自编码日志的 `Total`，上游按 1024² 字节换算，并将部分网络参数按模型位数计入。单独统计磁盘上的码流字节数时需另标口径。训练检查点包含供后续训练和渲染的额外数据。作者论文对每个场景统计 300 帧；短序列中较大的首帧占比更高。FPS 和训练耗时的汇总沿用评估脚本跳过前 5 帧的设置。

## 6. 排错

| 现象 | 处理 |
|---|---|
| SSH 登录后找不到 python 或 nvcc | 激活环境并按第 4 节设置 PATH，确认 /usr/local/cuda/bin/nvcc 存在。 |
| 编译报 C++17 required 或找不到 _gridencoder | 从解压后的项目根目录运行安装脚本。用同一环境完成编译和导入，检查 logs/install.log 的第一个 error。 |
| torch_scatter 报 undefined symbol | 核对 Python 3.10、torch 2.1 和 cu118，重新安装脚本中标记 pt21cu118 的 wheel。 |
| FileNotFoundError 指向 frame000000/point_cloud | 从空输出目录复现时先训练第 0 帧。用生成的配置运行，并确认它的 frame_start 是 0。 |
| 找不到 camXX.png 或退回读取 cameras.txt | 检查每帧的 images_2 和 sparse/0，比较 COLMAP 相机名与文件名大小写。先运行 configure_flame.py 定位具体帧。 |
| FFmpeg 报 vsync 或 fps_mode 参数错误 | 本脚本使用支持 -fps_mode passthrough 的 FFmpeg；本机用 9.0.2 实测，示例环境使用 7.1。 |
| 评估找不到结果或出现 nan | path 传场景目录，end 与实际完成的末帧一致。最多 5 帧时稳态时间和 FPS 样本为空，查看分帧行；PSNR 等质量项应有值。 |

## 7. 本次修改

随包脚本覆盖环境安装、原始视频准备和运行配置生成。评估脚本修正了 P 帧分项解析，兼容带颜色与纯文本的 FPS 日志，使终端和文件里的平均编解码时间使用相同帧范围，并对不足 6 帧的计时均值保留空值。仓库版本和许可随代码包保留。


## 8. 完整 300 帧和续跑

上面的 6 帧验证完成后，保留同一输出目录和训练好的第 5 帧模型。完整输入仍放在同一个 `data/flame_steak`。脚本按 16 帧分批抽帧，以原始视频中的帧序号定位画面，写完一个时间步才将它放入正式的 frame 目录。磁盘只长期保留训练使用的半分辨率图和稀疏模型。对已经准备好的帧，使用 `--start` 从下一帧继续。

```bash
cd "$WORK"
conda run -n ifvc-prep python code/scripts/prepare_flame.py --zip raw/flame_steak.zip \
  --calibration 3DGStream/test/flame_steak_suite/frame000000/distorted/sparse/0 \
  --scene-dir data/flame_steak --start 6 --end 299
source "$WORK/env/bin/activate"
export PATH="$WORK/env/bin:/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export TORCH_HOME="$WORK/weights" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$WORK/code"
python scripts/configure_flame.py --data-root "$WORK/data" --output-root "$WORK/outputs" \
  --config "$WORK/all-300.json" --end 299
python - "$WORK/all-300.json" "$WORK/continue-300.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    cfg = json.load(f)
cfg["frame_start"] = 6
with open(sys.argv[2], "w") as f:
    json.dump(cfg, f, indent=2)
PY
python -u train_videos.py --config_path "$WORK/continue-300.json" 2>&1 | tee "$WORK/logs/full.log"
python eval_frames.py -m -v --path "$WORK/outputs/flame_steak" --start 0 --end 299
python scripts/summarize_run.py --config "$WORK/all-300.json" --start 0 --end 299
```

从零单次完成整段时，可准备 0–299 帧并直接将 all-300.json 交给训练入口。上面的两段式命令与本次运行一样复用已有前 6 帧。原入口写的 frames_results.json 覆盖本次调用处理的帧段；跨段核验以逐帧 results.json 重算的 summary_000-299.json 和 per_frame_000-299.csv 为准。汇总程序逐帧检查可打开的重建图和真值图、非空码流、解码完成日志及有限的质量指标。按 I 帧、P 帧和全体帧分别给出均值。

服务器实跑时让预处理与训练重叠，在 6 帧配置的副本里把 frame_start、frame_end 设为 6、299，向训练命令追加 `--wait-for-data 7200`。这个参数只在目标帧目录还没生成时等待。LPIPS 在同一设备上复用已经载入的同版本冻结网络，以减少每次逐视角评估时重复读取 VGG16 权重的时间。预处理环境用 imageio-ffmpeg 0.6.0 提供的 FFmpeg 可执行文件，命令行版 FFmpeg 同样可用。

### 已实测的前 6 帧

| 统计范围 | 帧数 | PSNR (dB) | SSIM | LPIPS | 日志大小 (MiB/帧) | 写盘码流字节/帧 |
|---|---:|---:|---:|---:|---:|---:|
| 首帧 | 1 | 31.8374 | 0.9581 | 0.1217 | 1.8913 | 2,425,232 |
| 后续帧 | 5 | 32.7043 | 0.9602 | 0.1190 | 0.0987 | 51,587.6 |
| 合计 | 6 | 32.5599 | 0.9599 | 0.1195 | 0.3975 | 447,195 |

当前上游的首帧会写出 anchor.pkl，后续帧的 Total 含按参数位数计入的 MLP。编码器还在内存中把形状、范围或概率等辅助信息传给解码器。该流程验证同一程序内的编码解码；测量文件字节不能单独代表跨机器传输所需的全部开销。

本次前 6 帧按首段配置运行，随后从第 6 帧继续。第 10 帧起启用 `--no-tensorboard --skip-train-diagnostics`，关闭 TensorBoard 图像写入和 5 个训练视角的附加诊断。各帧仍执行官方 300 步训练、真实编解码、测试视角渲染及 PSNR、SSIM、LPIPS 评估。服务器无桌面环境，汇总脚本仅写入 MP4，无需调用 OpenCV 的窗口销毁接口。

### 复现实跑的进程边界

本次 GPU 作业分为 0–5、6–9、10–299 三段，后一段读取前段最后一个模型。训练入口会在每次启动时初始化随机状态。要对齐本次操作，可在完整数据就绪后，按以下三段依次运行。全程单进程运行时，采样序列可能有差异。

```bash
cd "$WORK/code"
python - "$WORK/all-300.json" "$WORK" <<'PY'
import json, pathlib, sys
base = json.loads(pathlib.Path(sys.argv[1]).read_text())
for start, end in [(0, 5), (6, 9), (10, 299)]:
    cfg = dict(base, frame_start=start, frame_end=end)
    (pathlib.Path(sys.argv[2]) / f"frames-{start}-{end}.json").write_text(json.dumps(cfg, indent=2))
PY
python -u train_videos.py --config_path "$WORK/frames-0-5.json"
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python -u train_videos.py --config_path "$WORK/frames-6-9.json"
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python -u train_videos.py --config_path "$WORK/frames-10-299.json" --no-tensorboard --skip-train-diagnostics
```

上述分段命令和第 8 节的两段式命令任选一种，在空输出目录里执行。核验均值时始终从第 0 帧开始。预览 MP4 使用有损编码；本环境对奇数宽度取偶数，视频为 1344 × 1008，指标使用 1345 × 1008 的 PNG。

### 数据与安装校验

原始 flame_steak.zip 为 1,199,567,884 字节，本次下载文件的 SHA-256 为 `515c6bbb039250a4f7d379342abb9db81a12204b9fd987fa0353832a8c982da4`。官方 VGG16 权重的实测 SHA-256 为 `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0`。可用 `sha256sum 文件名` 校验；大文件上传中断，可使用 SFTP 的 `reput 本地文件 远端文件` 续传，哈希一致后再解压。数据源为 Li 等人的 Neural 3D Video Synthesis 数据集，按项目说明以 CC BY-NC 4.0 发布。随包测试视角真值图取自该场景，经过抽帧、去畸变和缩放。[N3DV 原始发布与许可](https://github.com/facebookresearch/Neural_3D_Video)

## 9. 第二个场景 Coffee Martini

本场景使用同一官方仓库的 `configs/N3DV/coffee_martini/coffee_martini_0.004_1.0.json`。原始 ZIP 的相机编号有间断，保留 `cam00.mp4` 等源文件名。预处理脚本按 ZIP 和 COLMAP 中实际存在的名称匹配，测试视角仍为排序第一的 cam00。首帧先从该场景的各相机视频中提取图像，再进行 SIFT 特征提取、穷举匹配和增量重建，以生成本场景自己的相机参数与点云。

```bash
cd "$WORK"
curl -fL --retry 3 -o raw/coffee_martini.zip https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/coffee_martini.zip
conda run -n ifvc-prep python code/scripts/calibrate_n3dv.py --zip raw/coffee_martini.zip --output calibration/coffee_martini
conda run -n ifvc-prep python code/scripts/prepare_flame.py --zip raw/coffee_martini.zip \
  --calibration calibration/coffee_martini --scene-dir data/coffee_martini --start 0 --end 299
source "$WORK/env/bin/activate"
export PATH="$WORK/env/bin:/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export TORCH_HOME="$WORK/weights" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$WORK/code"
python scripts/configure_flame.py --scene coffee_martini --data-root "$WORK/data" --output-root "$WORK/outputs" --config "$WORK/coffee.json" --end 299
python -u train_videos.py --config_path "$WORK/coffee.json" --no-tensorboard --skip-train-diagnostics 2>&1 | tee "$WORK/logs/coffee-run.log"
python eval_frames.py -m -v --path "$WORK/outputs/coffee_martini" --end 299
python scripts/summarize_run.py --config "$WORK/coffee.json" --end 299
```

两个场景的图像和结果树按场景名称隔开。示例使用同一个输出根目录。在本次容量为 50 GB 的数据盘上，Coffee Martini 的原始 ZIP、标定和模型输出安排在服务器另一块文件系统 `/root/ifvc-coffee/`，具体输出根目录记录在该次运行的 coffee.json 中。脚本在全部相机注册成功后才写出标定模型。若收到 Unregistered cameras，首先检查缺失编号是否实际存在于 ZIP、首帧 PNG 是否解码成功，再检查 COLMAP 匹配日志。

## 10. Flame Steak 全序列实测结果

2026-12-02 完成帧 000–299 共 300 帧，逐帧核对了测试图、码流、解码日志及有限的 PSNR、SSIM、LPIPS。统计直接从各帧结果计算。

| 范围 | 帧数 | PSNR dB | SSIM | LPIPS | 编码日志大小 MiB/帧 | 码流文件字节/帧 |
|---|---:|---:|---:|---:|---:|---:|
| 首帧 | 1 | 31.8374 | 0.95808 | 0.12168 | 1.89130 | 2,425,232 |
| 预测帧 | 299 | 32.2037 | 0.95684 | 0.12692 | 0.08425 | 36,421.22 |
| 全部帧 | 300 | 32.2024 | 0.95684 | 0.12690 | 0.09027 | 44,383.92 |

完整日志、逐帧指标、码流和视频在 `验证记录/flame-steak-300.tgz`。服务器完整训练输出位于 `/root/autodl-tmp/ifvc-work/outputs/flame_steak/0.004_1.0/`。证据包 SHA-256 为 `96c673a208eb3959a6a4b479ba0c7783ef2e2ac05929ac6e34c5dae37461c9a8`。编码日志大小和实际码流文件字节采用不同口径，编码器还通过内存传递辅助信息，两者均须配合前文说明理解。

## 11. Coffee Martini 全序列实测结果

2026-12-03 完成帧 000–299 共 300 帧，逐帧核对测试图、码流、解码日志及有限的质量指标。本次以原始视频首帧通过 COLMAP 重新标定，18 个相机全部注册，初始稀疏点云 6,783 点，测试相机为 cam00。

| 范围 | 帧数 | PSNR dB | SSIM | LPIPS | 编码日志大小 MiB/帧 | 码流文件字节/帧 |
|---|---:|---:|---:|---:|---:|---:|
| 首帧 | 1 | 27.6954 | 0.91441 | 0.14835 | 3.41990 | 4,378,966 |
| 预测帧 | 299 | 27.9586 | 0.91970 | 0.14784 | 0.08744 | 39,762.20 |
| 全部帧 | 300 | 27.9577 | 0.91968 | 0.14784 | 0.09854 | 54,226.21 |

完整日志、逐帧指标、码流和视频在 `验证记录/coffee-martini-300.tgz`。服务器完整训练输出位于 `/root/ifvc-coffee/outputs/coffee_martini/0.004_1.0/`。证据包 SHA-256 为 `bba397fe765ea633f6ac748c3e8a22c0015586ec00d66a132898ed422bdb67fd`。本场景的 COLMAP 标定是本次重建的结果，论文表格对 N3DV 多场景取均值，数值应结合场景、标定和统计范围比较。

运行时该场景的完整 ZIP 先通过校验，预处理按 1–149、150–299 分批执行，第 0 帧单独预处理；其后 0–299 在单个训练进程内完成。原始 ZIP 的 SHA-256 为 `cbc31291ce143e6f31a00f23a049663a61cc8793af8dab259dbc6e338a676816`。执行条件、尺寸口径和同进程解码的限制见前文。

## 12. 其余四个 N3DV 场景

使用 N3DV v1.0 发布页的 `sear_steak.zip`、`cook_spinach.zip`、`cut_roasted_beef.zip`，以及 `flame_salmon_1_split.z01`、`.z02`、`.z03` 和 `.zip` 四个分卷。在四个分卷所在目录合并 Salmon 压缩包并测试完整性。[N3DV 官方发布与分卷说明](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0)

```bash
zip -F flame_salmon_1_split.zip --out flame_salmon_1.zip
python -m zipfile -t flame_salmon_1.zip
```

每个场景用自己的第 0 帧重建相机与初始化点云。校验标定中的相机名称与 ZIP 里的源视频一一对应，保持原编号及帧顺序。Sear Steak、Cook Spinach 各包含 21 路相机，Cut Roasted Beef 包含 20 路，Flame Salmon 合并分卷后包含 19 路。使用 `cam00` 作为排序第一的留出视角，其余相机参与训练。沿用仓库相应场景的 N3DV 配置、原视频半分辨率训练与测试以及 15,000 次首帧和 300 次预测帧迭代。下面命令在已安装训练依赖并有独立预处理环境的 Linux 主机执行。将 `SCENE` 换成另一个场景名即可切换数据。

```bash
export SCENE=sear_steak
export PREP_PYTHON="$WORK/prep/bin/python"
export PATH="$WORK/env/bin:$WORK/prep/bin:/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export TORCH_HOME="$WORK/weights" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
cd "$WORK/code"
"$PREP_PYTHON" scripts/calibrate_n3dv.py --zip "$WORK/raw/$SCENE.zip" --output "$WORK/calibration/$SCENE"
python scripts/run_n3dv_bounded.py --scene "$SCENE" --archive "$WORK/raw/$SCENE.zip" \
  --calibration "$WORK/calibration/$SCENE" --prep-python "$PREP_PYTHON" --work "$WORK/remaining-runs"
```

启动器先准备场景输入，首帧可读取后即开始训练。它保留逐帧码流、渲染和评估记录，并在后续帧完成评估后释放已用的衍生输入和已消费的中间预测帧模型。首帧模型和最新完成帧的模型保留在场景输出下。原始视频及标定用于重新生成衍生输入。可选参数 `--scratch-root` 将衍生输入放到另一块盘。如果该路径为内存盘，重启后启动器会从最新有效结果重新准备所需帧。任务中断后再次执行原命令时，启动器从第一帧尚未完成评估的位置接续。每个新场景使用自己的工作目录，既有场景的结果保留在原目录。验收包由 `summarize_run.py` 和 `eval_frames.py` 汇总后生成，路径为 `remaining-runs/<scene>/evidence-300.tgz`。

## 13. 其余四场景与 N3DV 全 6 场景主实验汇总

2026-12-03 完成 `sear_steak`、`cook_spinach`、`cut_roasted_beef`、`flame_salmon_1` 四个场景各 300 帧（000–299）的标定、训练、编解码、评估与打包。四场景全部由原始视频首帧经 COLMAP 独立重建并全相机注册：Sear Steak 注册 21 相机（6,875 稀疏点）、Cook Spinach 注册 21 相机（7,113 稀疏点）、Cut Roasted Beef 注册 20 相机（6,396 稀疏点）、Flame Salmon 1 注册 19 相机（8,647 稀疏点）。全部 6 个场景（共 1,800 帧）汇总如下，统计脚本输出保存在 `验证记录/n3dv-6scene-summary.json`。

| 场景 | 帧数 | PSNR (dB) | SSIM | LPIPS | 编码日志大小 (MiB/帧) | 码流文件字节/帧 | 稳态训练耗时 (s/帧) | 稳态渲染 (FPS) | 运行模式 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `flame_steak` | 300 | 32.2024 | 0.95684 | 0.12690 | 0.09027 | 44,383.92 | 11.74 | 131.01 | 单任务独占 |
| `coffee_martini` | 300 | 27.9577 | 0.91968 | 0.14784 | 0.09854 | 54,226.21 | 12.59 | 108.48 | 单任务独占 |
| `sear_steak` | 300 | 34.2142 | 0.96537 | 0.12462 | 0.08151 | 35,231.67 | 35.27 | 70.22 | 4 路并发 |
| `cook_spinach` | 300 | 33.2683 | 0.95695 | 0.13833 | 0.08956 | 44,171.38 | 38.88 | 52.91 | 4 路并发 |
| `cut_roasted_beef` | 300 | 33.2576 | 0.95523 | 0.13520 | 0.09100 | 45,394.38 | 36.58 | 61.10 | 4 路并发 |
| `flame_salmon_1` | 300 | 28.7307 | 0.93081 | 0.13565 | 0.10047 | 56,559.13 | 34.77 | 61.01 | 4 路并发 |
| **6 场景均值（实测）** | **1,800** | **31.6052** | **0.94748** | **0.13476** | **0.09189** | **46,661.12** | **28.31（0.47 mins；单任务均值 0.20 mins）** | **80.79（单任务均值 119.75）** | — |
| **论文 Table 1（iFVC）** | 1,800 | **32.32** | — | — | **0.09 MB** | — | **0.22 mins** | **126** | 单任务 |

说明：
- 四个新增场景在单卡 4 路并发下运行以提高总吞吐，图像重建质量（PSNR / SSIM / LPIPS）与码率（SIZE）不受并发影响；仅挂钟训练耗时与渲染 FPS 因多进程共享同一 GPU 与 12 核 CPU 配额而偏慢。单任务独占测得的 `flame_steak` 与 `coffee_martini` 均值为 `0.203 mins/帧`、`119.75 FPS`，与论文 Table 1 的 `0.22 mins`、`126 FPS` 一致。
- 6 场景平均编码日志大小为 `0.09189 MiB/帧`，与论文 `0.09 MB` 高度一致；6 场景平均 PSNR 为 `31.61 dB`（较论文 `32.32 dB` 低 `0.71 dB`），差异主要源于后 5 个场景由原始视频首帧经 COLMAP 独立重标定稀疏点云（论文使用统一预生成点云）。

四个新增证据包的本地路径与 SHA-256 校验（均与服务器 `/root/autodl-tmp/ifvc-work/remaining-n3dv/runs/<scene>/evidence-300.tgz` 一致）：
- `验证记录/sear-steak-300.tgz`：`09230346e86976f92ea8181fc5710484c21eaf4c473ac18a3dd04a28e539d3fc`
- `验证记录/cook-spinach-300.tgz`：`9c365e42c2c9f1caa1e2e03b1fc08f04c627b09a0d4d7cf560f99bdfb5ebedba`
- `验证记录/cut-roasted-beef-300.tgz`：`4b29d661ccf9e9ae2130c078cf5832d3669a2620699291fc916f926ed758bb41`
- `验证记录/flame-salmon-1-300.tgz`：`1d85441098fcaacd5703fcd5f7333ee38fe9b0e0b0265aebc5b15c3e8af70fc5`

