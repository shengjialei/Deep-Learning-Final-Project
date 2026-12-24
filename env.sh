# 从项目根目录 source env.sh，仅修改当前进程
umask 077
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export HOME="$ROOT/.runtime" XDG_CACHE_HOME="$ROOT/.cache" TMPDIR="$ROOT/tmp" MPLCONFIGDIR="$ROOT/.cache/mpl" CUDA_CACHE_PATH="$ROOT/.cache/cuda" TORCH_HOME="$ROOT/.cache/torch" PIP_CACHE_DIR="$ROOT/.cache/pip" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PATH="$ROOT/.venv/bin:/usr/bin:/bin"
unset PYTHONPATH PYTHONHOME http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd "$ROOT"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME"/{mpl,cuda,torch} runs
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=""
