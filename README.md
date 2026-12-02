# GenVGGT360 | uCO3D Teacher Gaussian 物体补全

从少量真实输入视图构建原生高斯，再用 uCO3D Teacher Gaussians 监督可见区域之外的补全。训练代码保留相机坐标变换、可见高斯约束、输入视角与目标视角的渲染损失，以及分条件视角数的验证门槛。

## 复现

需要 Linux、支持 CUDA 的 NVIDIA GPU、Python 3.10 和 CUDA 编译工具链。A40 验证使用 PyTorch 2.3.1+cu121，另编译了 PointNet2 和 Chamfer 扩展。

```bash
bash repro/bootstrap.sh /root/vggt
bash repro/install_envs.sh
```

按 [环境和数据准备](repro/README.md) 提供 uCO3D 数据、Stage2A 重建权重及 AdaPoinTr 权重。对齐本地输入路径后，用下列入口进行单场景验证：

```bash
bash repro/smoke.sh outputs/local_check
```

该入口执行真实样本准备、一次优化更新并写出 `summary.json` 和 `last.pt`。正式训练入口是 `scripts/run_full_gaussian_completion_300_to_7700_v2.sh`，300 场景验证门槛通过后才进入 7700 场景阶段。迁移前的正式门槛未通过，单场景验证只确认执行路径。

## 布局

- `src/`：Teacher Gaussian、补全模型、训练及评估。
- `scripts/`、`configs/`、`tests/`：运行入口、实验配置和测试。
- `vendor/`、`third_party/`：依赖源码及对应许可。
- `repro/`：VGGT 补丁、环境锁定和场景选择清单。

`outputs/` 保存运行产物、最佳权重和最近检查点。仓库不包含数据、权重、缓存或既有实验输出。
