#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python310=${PYTHON310:-python3.10}
vg_prefix=${VGGT_ENV_PREFIX:-/root/miniconda3/envs/vggt}
export PIP_DISABLE_PIP_VERSION_CHECK=1

create() {
    if [[ ! -x "$1/bin/python" ]]; then "$python310" -m venv "$1"; fi
}

index_packages() {
    local python=$1 lock=$2
    "$python" -m pip install --no-deps -r <(
        grep -Ei '^[a-z0-9_.-]+==' "$lock" |
            grep -Eiv '^(torch|torchvision|torchaudio|gsplat|chamfer|torch_(cluster|scatter|sparse|spline_conv)|xformers|deepspeed)=='
    )
}

install_vggt() {
    local py="$vg_prefix/bin/python"
    local lock="$root/repro/vggt.pip.txt"
    create "$vg_prefix"
    "$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu121 +        torch==2.2.0+cu121 torchvision==0.17.0+cu121
    index_packages "$py" "$lock"
    "$py" -m pip install --no-deps --no-index --find-links 'https://data.pyg.org/whl/torch-2.2.0+cu121.html' +        -r <(grep -E '^torch_(cluster|scatter|sparse|spline_conv)==' "$lock")
    "$py" -m pip install --no-deps --find-links https://docs.gsplat.studio/whl/gsplat/ 'gsplat==1.4.0+pt22cu121' xformers==0.0.24
    if grep -q '^-e git+' "$lock"; then
        "$py" -m pip install --no-deps -r <(grep '^-e git+' "$lock")
    fi
}

if [[ -f "$root/repro/mvgen-commit.txt" ]]; then
    create "$root/env"
    py="$root/env/bin/python"
    "$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu124 +        torch==2.5.1+cu124 torchvision==0.20.1+cu124
    index_packages "$py" "$root/config/mvgen-environment.txt"
    install_vggt
else
    create "$root/env"
    py="$root/env/bin/python"
    "$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu121 +        torch==2.3.1+cu121 torchvision==0.18.1+cu121
    index_packages "$py" "$root/repro/genvggt360.pip.txt"
    "$py" -m pip install --no-deps --find-links https://docs.gsplat.studio/whl/gsplat/ 'gsplat==1.5.3+pt23cu121'
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6}
    export MAX_JOBS=${MAX_JOBS:-2}
    export PATH="$root/env/bin:$CUDA_HOME/bin:$PATH"
    "$py" -m pip install --no-build-isolation --no-deps +        "$root/third_party/Pointnet2_PyTorch/pointnet2_ops_lib" +        "$root/third_party/PoinTr/extensions/chamfer_dist"
fi
