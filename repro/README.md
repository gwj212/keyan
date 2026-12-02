# 复现输入

建议把仓库检出到 Linux 上的 `/root/genvggt360`，或从项目目录运行 `python3 repro/configure_paths.py --vggt-root /绝对路径/VGGT-G --dataset-root /绝对路径/datasets`，把代码中的默认路径替换成当前工作区。路径配置建议在干净的单独检出中执行。运行 bootstrap 时用同一个 VGGT-G 路径。

| 输入 | 默认位置 / 说明 |
| --- | --- |
| VGGT-1B | `/root/vggt/ckpts/models--facebook--VGGT-1B/snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9/` |
| VGGT-G 重建头 | `/root/vggt/ckpts/ckpt.pth`，原实验 checkpoint step 35999 |
| Stage2A | `outputs/stage2a_full_v4/best.pt`，SHA-256 `52704314e0373d5ec60cf3a23a26d336ff34b463914eb12f3c787ac18d9aebd3` |
| AdaPoinTr 通用权重 | `third_party/PoinTr/pretrained/AdaPoinTr_ShapeNet55.pth` |
| AdaPoinTr Teacher 适配权重 | `outputs/uco3d_adapointr_teacher_center300_imageonly_canonical_v2/best.pt` |
| Teacher N1 初始化（正式训练） | `outputs/uco3d_teacher_surface_token_flow300_n1_v1/best.pt` |
| uCO3D 原始数据 | `/root/datasets/uco3d/full/`，含原始图像/视频、相机和 Teacher Gaussian 所需资源 |
| uCO3D 拆分和采样记录 | `/root/datasets/uco3d/vggt360_v1/`，按原实验提供 train、validation、blind-test 协议 |

权重及原始数据由使用者从训练档案或相应发布方准备。这些权重包括本项目训练的适配器，无法仅通过公共基础模型下载命令获得。单场景入口自带原实验场景选择清单 `selected_protocol_records.json`。如果执行原正式启动脚本，请将该清单放到它所指定的 selection-run 目录。环境安装需要 PyTorch/cu121 支持和 Python 3.10 的 venv。编译扩展前让 `CUDA_HOME` 指向本机 Toolkit；默认构建 A40 的 SM 8.6，可通过 `TORCH_CUDA_ARCH_LIST` 改成目标架构。

嵌入的 uCO3D、PoinTr、Point-MAE 和 Pointnet2 源码各自保留上游许可。VGGT-G 按锁定提交检出并叠加 A40 版本的源代码变动。
