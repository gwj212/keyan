# VGGT 多数据集 WebDataset 与集群训练使用说明

本文档目标是参考 AnySplat 的九类数据域与数据量，构建本项目自己的大规模训练池；**不要求复现 AnySplat 完全相同的场景清单、31.2M 帧、Objaverse UID 或训练权重**。

本次改动增加原始数据适配、WebDataset 读取和集群启动能力。训练仍采用原方法：无 GT Gaussian、原损失函数、原冻结策略，并在每个场景窗口中随机抽取 5 张图训练。

## 1. 九个数据集、版本和下载顺序

| 顺序 | 数据集 | 官方入口 | 数据类型 | 公开名义容量 |
|---:|---|---|---|---:|
| 1 | BlendedMVS/BlendedMVG | [官方仓库与 Releases](https://github.com/YoYo000/BlendedMVS) | 混合渲染；场景与物体；室外为主 | 原版包 27.5 GB；扩展后三个 low-res 包合计约 189 GB |
| 2 | ScanNet++ | [官方主页](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | 真实数据；场景；室内 | 约 371 GB |
| 3 | UnrealStereo4K | [官方代码/下载入口](https://github.com/fabiotosi92/SMD-Nets) | 合成数据；双目场景；室内与室外 | 九个全分辨率压缩归档合计约 599 GB |
| 4 | ARKitScenes | [官方仓库](https://github.com/apple/ARKitScenes) | 真实 RGB-D；场景；室内 | 完整 3DOD 子集 623.4 GB；按所选 raw assets 另计 |
| 5 | DL3DV-10K | [480P 官方数据页](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) | 真实视频；场景；室内与室外 | 约 730 GB |
| 6 | Hypersim | [官方仓库](https://github.com/apple/ml-hypersim) | 合成数据；场景；室内 | 完整约 1.9 TB |
| 7 | WildRGB-D | [官方仓库](https://github.com/wildrgbd/wildrgbd) | 真实 RGB-D；物体；杂乱现实背景 | 压缩约 3.37 TB |
| 8 | CO3Dv2 | [官方仓库](https://github.com/facebookresearch/co3d) | 真实视频；物体；室内与室外 | 完整约 5.5 TB |
| 9 | Objaverse 1.0 | [官方主页与 API](https://objaverse.allenai.org/objaverse-1.0/) | 3D 资产；物体为主；无固定环境 | GLB 约 8.89 TB，另加渲染结果 |

### 1.1 三个容易混淆的容量口径

#### BlendedMVS/BlendedMVG 的“扩展大小”

BlendedMVS 是最初的 113 个场景、17,818 张图。BlendedMVG 是它的超集，沿用相同的图像融合方法，再加入 389 个原先出现在 GL3D 中的场景，因此完整集合约为 502 个场景、超过 110K 张图。官方为了 MVS 训练把低分辨率版本拆成三个下载包：

| 官方 low-res 包 | 分辨率 | 容量 |
|---|---:|---:|
| BlendedMVS | 768×576 | 27.5 GB |
| BlendedMVS+ | 768×576 | 81.5 GB |
| BlendedMVS++ | 768×576 | 80.0 GB |
| **合计** |  | **189.0 GB** |

所以文档中的“扩展约 189 GB”应理解为：**扩展后的 BlendedMVG 三个 low-res 包全部下载约 189 GB**，不是在原版 27.5 GB 之外再增加 189 GB。两个新增包本身合计 161.5 GB。当前模型会缩放输入，优先下载这三个 low-res 包即可，不必下载原始 BlendedMVS 的 156 GB high-res 包。

#### UnrealStereo4K 的“全分辨率大小”

“全分辨率”指官方原始发布的 3840×2160 双目数据，包括左右 RGB、与左右视图逐像素对齐的 GT disparity 以及相机位姿。官方共有 8 个训练场景归档和 1 个 200 对图像的域外测试场景归档，九包标称大小分别约为 74、73、74、73、72、74、67、76、16 GB，**压缩下载量合计约 599 GB**。这不是单个场景大小，也不是解压后的磁盘占用。

官方还提供 960×540 的 quarter-resolution 版本。对于最长边约 448 的训练，quarter-resolution 通常已经够用；是否允许和如何获取仍以官方页面的条款与入口为准。

#### ARKitScenes 的“选定资产更小”

ARKitScenes 官方将数据分为 `3dod`、`upsampling` 和 `raw` 三套逻辑数据：

- **623.4 GB** 是完整 `3dod` 子集的官方总量，覆盖 5,047 次采集，包含低分辨率 RGB、低分辨率 depth 和 3D 目标标签。
- `raw` 是资产全集，下载脚本允许逐项选择 `mov`、`mesh`、`highres_depth`、`lowres_depth`、`lowres_wide`、内参、轨迹等资产。
- 本项目当前只选 `lowres_wide`、`lowres_wide_intrinsics` 和 `lowres_wide.traj`，即 RGB、内参和相机轨迹；没有下载原始视频、深度、置信度、网格、标注、超广角和 VGA 流。

因此“选定资产更小”是指**只下载训练实际需要的 raw 资产，而不是完整 raw 数据或完整 3DOD 模态**。官方没有为这个三资产组合公布固定总量，不能把 623.4 GB 当成它的精确容量；下载后应以 `du -sh` 和文件清单为准。如果后续训练确定要使用深度，再把 `lowres_depth` 加入下载清单，但这会改变训练输入与监督设计，需要单独确认。

### 1.2 九个数据集包含什么、属于什么场景、官方如何构造

| 数据集 | 真实/合成 | 核心对象与环境 | 主要数据形式 | 官方构造方式 |
|---|---|---|---|---|
| [BlendedMVS/BlendedMVG](https://github.com/YoYo000/BlendedMVS) | 真实照片重建后再渲染、融合 | 建筑、街景、城市、雕塑和小物体；室外为主，也包含物体级数据 | 每场景多视图 RGB、相机参数、`pair.txt`、渲染 depth，部分 textured mesh | 先从真实多视图照片恢复高质量纹理网格，再从网格渲染颜色和精确 depth；将渲染图的高频纹理与真实输入图的低频光照融合。BlendedMVG 再加入 389 个 GL3D 场景 |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | 真实 | 完整室内空间，如住宅、办公室和公共室内环境；场景级 | 33MP/2MP DSLR RGB、iPhone RGB-D、相机内外参、激光点云、mesh、语义标注和官方 split | 对同一室内场景使用高精度激光扫描仪、DSLR 和 iPhone 采集，再进行跨设备配准、表面重建和语义标注 |
| [UnrealStereo4K](https://github.com/fabiotosi92/SMD-Nets) | 合成 | Unreal 静态室内与室外场景；双目序列级 | 4K 左右 RGB、左右 GT disparity、相机位姿；另有 quarter-resolution 版本 | 使用 Unreal Engine 与 UnrealCV 放置虚拟双目相机并渲染，因此图像、disparity 和相机参数能够精确对应 |
| [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) | 真实 | 住宅等室内空间；移动设备采集级/场景级 | RGB、LiDAR depth、置信度、内参、轨迹、ARKit mesh、FARO 点云、3D 目标框，具体字段取决于所选资产 | 使用带 LiDAR 的 iPad Pro 在室内移动采集；部分场景另用高精度激光扫描仪获取参考几何，并制作家具等物体的 3D 框标注 |
| [DL3DV-10K](https://dl3dv-10k.github.io/DL3DV-10K/) | 真实 | 室内和室外完整场景，含有界/无界空间、反射、透明和复杂光照；场景视频级 | 4K/60 FPS 视频或多档抽帧 RGB、校准相机位姿、COLMAP cache、POI 与复杂度标签 | 按统一采集规范使用消费级移动设备和部分无人机拍摄 10,510 段场景视频；人工标注 POI/复杂属性，并通过 SfM/COLMAP 类流程标定相机与重建稀疏几何 |
| [WildRGB-D](https://wildrgbd.github.io/) | 真实 | 46 类日常物体，杂乱室内/现实背景；物体级 | RGB、depth、object mask、米制相机位姿、聚合点云和 split | 使用 iPhone 围绕物体约 360° 拍摄；包含单物体、多物体和带静止手三种设置，再生成 mask、相机轨迹和聚合点云 |
| [CO3Dv2](https://github.com/facebookresearch/co3d) | 真实 | 50 个 MS-COCO 常见类别；物体级，背景和拍摄条件自然多变 | 视频帧 RGB、前景 mask、depth/depth mask、相机参数、稠密点云、frame/sequence annotation 和 split | 通过众包让拍摄者把目标放在表面上并绕行一周、始终保持目标可见；再用 COLMAP 估计相机并重建点云，配合前景分割形成标注 |
| [Hypersim](https://github.com/apple/ml-hypersim) | 合成 | 专业美术师制作的完整室内空间；场景/相机轨迹级 | 1024×768 RGB、米制 depth、normal、albedo、材质分解、光流、语义/实例、相机和完整几何 | 从 Evermotion Archinteriors 资产中筛除孤立物体、许可不合格或渲染有问题的场景；导出网格、相机和 V-Ray 场景，采样室内轨迹并渲染像素级真值 |
| [Objaverse 1.0](https://objaverse.allenai.org/objaverse-1.0/) | 混合来源的 3D 数字资产/扫描，不是现成图片集 | 约 800K 个独立 3D 对象，也夹有少量房间或场景资产；以物体级为主 | 标准化 GLB、UID、名称、描述、标签、动画和逐对象来源/许可证元数据；**不直接提供本项目所需的多视图 RGB/camera** | 从 Sketchfab 汇集可下载的 Creative Commons 3D 模型并标准化为 GLB、保存元数据；使用者需固定 UID、筛选许可和坏模型，再用 Blender 等自行渲染多视图图像及相机参数 |

从训练域角度可将它们分成四组：

- **真实场景级**：ARKitScenes、ScanNet++、DL3DV-10K。
- **真实物体级**：CO3Dv2、WildRGB-D。
- **合成或混合渲染**：UnrealStereo4K、Hypersim、BlendedMVS/BlendedMVG。
- **需要自行渲染的 3D 资产库**：Objaverse 1.0。

本项目当前训练仍只消费每个场景窗口中的 RGB 图像，并随机抽取 5 张；表中的 depth、mask、mesh、语义等字段用于说明官方数据内容和后续可扩展性，不会因为打包成 WebDataset 就自动变成新的监督信号。

机器可读清单位于 `configs/datasets.yaml`。

### 下载原则

- 当前训练只必需 RGB 和场景/序列边界；相机文件建议保留以便追溯，但不会加入新监督。
- 适配器会识别路径中的 `train/val/test`，但不会猜测保存在外部 JSON/CSV 中的官方 split。正式打包时应把 `--raw-root` 指向训练子集，或先按官方 split 整理出只含训练序列的只读视图，避免测试序列进入训练池。
- 不优先下载 ScanNet++ 33MP、mesh、语义等当前训练不用的大包。
- DL3DV 优先 480P；模型训练会把最长边限制到配置值，下载 2K/4K 性价比较低。
- Objaverse 不是现成的 AnySplat 8M 图片，需要固定 UID、保留逐对象许可证并在集群渲染。本项目不要求 AnySplat 的精确 199K UID。
- 每个数据集先下载一个场景、一个类别或一个分卷，通过 smoke 后再全量下载。

### 常见官方下载命令示例

```bash
# ARKitScenes：示意，只取低分辨率 RGB、内参和轨迹
git clone https://github.com/apple/ARKitScenes.git
cd ARKitScenes
python3 download_data.py raw \
  --video_id_csv raw/raw_train_val_splits.csv \
  --download_dir /shared/datasets/anysplat-inspired/raw/arkitscenes \
  --raw_dataset_assets lowres_wide lowres_wide_intrinsics lowres_wide.traj
```

```bash
# DL3DV 480P：先在 Hugging Face 页面接受条款
hf auth login
huggingface-cli download DL3DV/DL3DV-ALL-480P \
  --repo-type dataset \
  --local-dir /shared/datasets/anysplat-inspired/raw/dl3dv
```

```bash
# CO3Dv2：正式全量前可先用 single-sequence subset 验证
git clone https://github.com/facebookresearch/co3d.git
cd co3d
python ./co3d/download_dataset.py \
  --download_folder /shared/datasets/anysplat-inspired/raw/co3dv2 \
  --single_sequence_subset
```

```bash
# WildRGB-D：先下载一个类别
git clone https://github.com/wildrgbd/wildrgbd.git
cd wildrgbd
python download.py --cat bottle
```

BlendedMVS、ScanNet++、UnrealStereo4K 和 Hypersim 请使用各官方页面提供的分卷/脚本。不要把 ScanNet++ token、Hugging Face token 或其他凭证写进本仓库。

## 2. 集群目录结构

建议所有节点看到相同的共享路径：

```text
/shared/datasets/anysplat-inspired/
├── downloads/                  # 压缩包；校验并确认后可按管理员策略清理
├── raw/                        # 官方原始数据，只读
│   ├── blendedmvs/
│   ├── scannetpp/
│   ├── unreal4k/
│   ├── arkitscenes/
│   ├── dl3dv/
│   ├── hypersim/
│   ├── wildrgbd/
│   ├── co3dv2/
│   └── objaverse/
└── webdataset/
    ├── smoke/<dataset>/
    ├── small/<dataset>/
    ├── medium/<dataset>/
    └── full/<dataset>/
        ├── manifest.jsonl
        ├── preparation_report.json
        ├── reports/
        └── shards/
            ├── <dataset>-train-000000.tar
            ├── dataset.json
            ├── manifest.jsonl
            ├── sha256sums.txt
            └── shards.txt
```

原始数据不会被程序修改。不同 profile 必须使用不同输出目录；程序发现非空输出目录会停止，避免覆盖已有 shards。

## 3. 环境安装

```bash
git clone https://github.com/gwj212/vggt_large.git
cd vggt_large

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda env create -f conda/environment.yml
conda activate vggt-reconstruction
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
```

数据整理只需要 Python、Pillow 和本仓库；正式训练还需要 PyTorch、CUDA、NCCL、VGGT 权重及 `gsplat`。

## 4. 每个程序的用途

| 程序/配置 | 用途 |
|---|---|
| `configs/datasets.yaml` | 官方链接、推荐版本、模态、容量和顺序 |
| `configs/scales/*.yaml` | smoke/small/medium/full 的窗口和数量上限 |
| `configs/multi_dataset.yaml` | 多数据集路径及采样权重示例 |
| `vggt/data/adapters/*.py` | 九种原始目录到统一场景序列的薄适配器 |
| `scripts/inspect_raw_dataset.py` | 查找场景、统计图片、抽样解码 |
| `scripts/build_manifest.py` | 把长序列切成最多 20 张图的训练窗口 |
| `scripts/pack_webdataset.py` | 把 manifest 封装成无压缩 tar shards |
| `scripts/validate_webdataset.py` | 检查哈希、重复 key、视图数和图片解码 |
| `scripts/validate_distributed_webdataset.py` | 用 `torchrun` 检查 rank/worker 之间是否重复读样本 |
| `scripts/prepare_dataset.py` | 串联检查、manifest、打包和验证的一键入口 |
| `scripts/run_cluster.sh` | 统一集群 smoke 与正式训练入口 |
| `train_nogt.py` | 原无 GT Gaussian 训练入口；新增可选 WDS 后端 |

## 5. 单数据集 smoke 处理

建议每种数据第一次下载后先运行 smoke。下面以 BlendedMVS 为例：

```bash
cd /shared/code/vggt_large
python scripts/prepare_dataset.py \
  --dataset blendedmvs \
  --raw-root /shared/datasets/anysplat-inspired/raw/blendedmvs \
  --output-root /shared/datasets/anysplat-inspired/webdataset/smoke/blendedmvs \
  --profile smoke
```

smoke 默认最多处理 32 个窗口、每窗口 5～8 张图，并尽量生成一窗口一 shard，方便检查多进程分配。它只验证流程，不用于衡量模型效果。

九个合法的 `--dataset` 名称是：

```text
blendedmvs scannetpp unreal4k arkitscenes dl3dv
hypersim wildrgbd co3dv2 objaverse
```

## 6. 单数据集全量处理

smoke 通过后再换新输出目录运行 full：

```bash
python scripts/prepare_dataset.py \
  --dataset blendedmvs \
  --raw-root /shared/datasets/anysplat-inspired/raw/blendedmvs \
  --output-root /shared/datasets/anysplat-inspired/webdataset/full/blendedmvs \
  --profile full
```

程序按约 1 GB 生成不压缩 tar。JPEG/PNG 本身已经压缩，无压缩 tar 更适合共享存储顺序读取。

## 7. 单独验证已有 WebDataset

```bash
python scripts/validate_webdataset.py \
  --shards /shared/datasets/anysplat-inspired/webdataset/full/blendedmvs/shards \
  --expected-dataset blendedmvs \
  --min-views 5 \
  --max-views 20 \
  --decode-samples 200 \
  --verify-sha256 \
  --report /shared/datasets/anysplat-inspired/webdataset/full/blendedmvs/reports/recheck.json
```

训练可以把 `TRAIN_SHARDS` 指向 `shards/` 目录、通配符或 `shards.txt`。

单独检查数据分片时，可运行：

```bash
torchrun --nnodes="$NNODES" --nproc_per_node="$GPUS_PER_NODE" \
  --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  scripts/validate_distributed_webdataset.py \
  --shards /shared/datasets/anysplat-inspired/webdataset/smoke/blendedmvs/shards \
  --workers 1
```

## 8. 多数据集训练配置

复制示例并删除尚未准备完成的数据源：

```bash
cp configs/multi_dataset.yaml /shared/configs/vggt_mix.yaml
export WDS_ROOT=/shared/datasets/anysplat-inspired/webdataset/medium
```

默认参考 AnySplat 的域平衡思想：ARKitScenes、ScanNet++、DL3DV 权重为 2，其余为 1。这只是本项目默认值，可以按实际数据和实验结果调整。

配置中的 `samples_per_epoch` 是所有 rank 合计的名义场景窗口数。正式训练也可设置 `WDS_STEPS_PER_EPOCH` 覆盖它。

## 9. 统一集群验证与训练

不区分多套启动脚本，所有节点均使用 `scripts/run_cluster.sh`。先复制环境模板到集群私有位置：

```bash
cp configs/cluster.env.example /shared/configs/vggt_run01.env
```

编辑其中的共享数据、模型、输出路径和拓扑。在每个节点运行相同命令，只让 `NODE_RANK` 分别为 `0,1,...`：

先检查配置而不启动训练：

```bash
CLUSTER_ENV_FILE=/shared/configs/vggt_run01.env \
bash scripts/run_cluster.sh --profile smoke --dry-run
```

然后正式运行 smoke：

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate vggt-reconstruction
cd /shared/code/vggt_large

CLUSTER_ENV_FILE=/shared/configs/vggt_run01.env \
bash scripts/run_cluster.sh --profile smoke
```

如果调度器为 Slurm，脚本会读取 `SLURM_NNODES` 和 `SLURM_NODEID`，但仍需提供 `GPUS_PER_NODE` 和可路由的 `MASTER_ADDR`。老师可按集群调度规范用 `srun` 在每节点启动一次上述脚本。

smoke 通过后，用相同入口启动正式配置：

```bash
CLUSTER_ENV_FILE=/shared/configs/vggt_run01.env \
bash scripts/run_cluster.sh --profile medium
```

`STEP_BUDGET_MODE=updates` 表示 `HARD_STOP_STEP` 是每个 rank 同步执行的优化更新次数，不会因 GPU 数量增加而自动除以 world size。若要精确复现历史多卡预算换算，可显式设置 `STEP_BUDGET_MODE=global_scenes`。

## 10. smoke → small → medium → full

| Profile | 每数据集上限 | 候选图规模上限（九类均充足时） | 用途 |
|---|---:|---:|---|
| smoke | 32 个窗口，每窗口最多 8 图 | 约 2,304 图 | 格式、解码、DDP、前后向和 checkpoint |
| small | 5,000 个窗口，每窗口最多 20 图 | 约 90 万图 | 第一次多域集群实验 |
| medium | 25,000 个窗口，每窗口最多 20 图 | 约 450 万图 | 推荐论文主实验规模 |
| full | 不设上限 | 取决于全部下载数据 | 仅在 medium 仍有明确收益时使用 |

推荐推进条件：

1. 单数据集 smoke 报告通过；
2. 集群 smoke 完成 2 个同步优化步骤；
3. small 跑 50～100 步，无 OOM、无 rank 卡死、能保存和恢复 checkpoint；
4. small 的 held-out/跨域指标相对原模型确有收益；
5. 再扩大到 medium；
6. 只有 medium 仍在稳定提升时才使用 full。

训练规模、数据集组合、权重、GPU 数和步数最终由集群负责人根据资源决定。

## 11. 如何判断验证成功

每个数据输出根目录包含 `preparation_report.json`。必须满足：

```json
{
  "status": "pass",
  "samples": 32,
  "images": 256,
  "shards": 32
}
```

同时检查：

- `reports/inspection.json` 的 `status` 为 `pass`；
- `reports/manifest.json` 的 `samples` 大于 0；
- `reports/webdataset.json` 的 `status` 为 `pass`；
- `shards/dataset.json` 中样本数、图片数与报告一致；
- `--verify-sha256` 没有报错；
- 集群 smoke 日志出现所有 rank，且优化更新数一致；
- `OUTPUT_DIR` 中产生训练日志，smoke 正常退出。

任一步失败都会返回非零退出码。不要在失败后继续全量下载/训练。

## 12. 常见错误

### `No scene directories` 或 `samples: 0`

先确认 `--raw-root` 指向真正的数据根目录，而不是压缩包目录。若官方版本改变了目录层级，把以下内容发给代码维护者：数据集名称、错误报告以及根目录前 2～3 层结构；不要发送受限原始数据。

### `Need at least N shards`

单数据集读取默认会给每个 rank/worker 分配独立 shard。先使用 smoke 的一窗口一 shard，或降低 `WDS_NUM_WORKERS`。正式数据应生成足够多 shards。

### SHA-256 不一致

停止训练，检查共享存储、下载完整性和文件是否被修改。不要直接关闭哈希验证来掩盖损坏。

### 图片解码失败

查看报告中的原始路径，重新下载对应分卷或在 manifest 阶段排除损坏样本。原始目录保持只读。

### OOM

依次尝试：把 `MAX_IMG_SIDE` 设为 448/392、确认每步仍是 5 视图、启用 `LOW_VRAM_MODE=1`。不要为了通过正式实验把视图数从 5 改成 1；1 视图只适合接口诊断。

### NCCL/rendezvous 超时

确认 `MASTER_ADDR` 是 node 0 的可路由地址，所有节点的 `MASTER_PORT`、`NNODES`、代码提交和环境一致，`NODE_RANK` 唯一。按集群管理员要求设置 `NCCL_SOCKET_IFNAME`。

## 13. Token、许可证和数据分发

- ScanNet++、DL3DV 等门控数据由下载者本人注册、接受条款并保存 token。
- token 只能放在私有凭证存储或用户环境中，不能写入 `.env` 后提交 GitHub。
- 原始数据和 WebDataset shards 都可能受原许可证限制；未经许可不得上传 GitHub、网盘或公开镜像。
- Objaverse 必须保留 UID、来源、作者和逐对象许可证；需要商业使用时应单独过滤 NC 资产。
- BlendedMVS 等要求署名的数据应在论文和项目中保留引用。
- 本说明是工程建议，最终以各数据集官方条款为准。

## 14. Checkpoint 恢复和日志

环境模板中的：

```bash
OUTPUT_DIR=/shared/outputs/vggt_cluster_run01
RESUME=
```

从指定 checkpoint 恢复：

```bash
RESUME=/shared/outputs/vggt_cluster_run01/gaussian_head_step_010000.pth
```

自动寻找 `OUTPUT_DIR` 下最新 step checkpoint：

```bash
RESUME=auto
```

训练会恢复模型、优化器、`global_step` 和最佳指标。日志位于：

```text
$OUTPUT_DIR/nogt.log
$OUTPUT_DIR/nogt_rank1.log
$OUTPUT_DIR/nogt_rank2.log
...
```

每次启动以 `RUN START` 分隔并追加日志，不覆盖以前的运行。checkpoint 和日志不要提交 GitHub。

## 15. 交付边界

代码提供自动检查和失败报告，但没有下载到的八类真实数据只能按照官方结构做接口测试。每种真实数据第一次落盘后必须先运行 smoke。若 smoke 失败，保存以下四项即可定位：

```text
数据集名称
完整执行命令
preparation_report.json 和 reports/prepare.log
原始目录前 2～3 层结构
```
