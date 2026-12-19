#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ROOT=$(pwd -P)
if [[ -d /root/autodl-tmp && "$ROOT/" != /root/autodl-tmp/* ]]; then
    printf '\n⚠ AutoDL：当前目录 %s 不在数据盘，模型、缓存、素材可能撑满 30 GB 系统盘！\n建议将仓库放在 /root/autodl-tmp/ 下。\n\n' "$ROOT" >&2
fi

venv_python="$ROOT/.venv/bin/python"
if [[ -x "$venv_python" ]]; then
    PYTHON="$venv_python"
elif command -v python >/dev/null 2>&1; then
    PYTHON=python
elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
else
    echo '请先选择预装 Python 和 CUDA PyTorch 的 GPU 镜像。' >&2
    exit 1
fi

is_overseas_notebook=0
if [[ -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" || -n "${KAGGLE_KERNEL_RUN_TYPE:-}" ||
      -d /kaggle/input || -d /content/sample_data ]]; then
    is_overseas_notebook=1
fi

for argument in "$@"; do
    case "$argument" in
        --check|--what-if|--help|-h) exec "$PYTHON" download_models.py "$@" ;;
    esac
done

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
    if ! command -v apt-get >/dev/null 2>&1; then
        echo '请用系统包管理器安装 ffmpeg（含 ffprobe）后重试。' >&2
        exit 1
    fi
    privilege=()
    if (( EUID != 0 )); then
        if ! command -v sudo >/dev/null 2>&1; then
            echo '请让管理员安装 ffmpeg（含 ffprobe），或在有 sudo 权限的环境运行。' >&2
            exit 1
        fi
        privilege=(sudo)
    fi
    "${privilege[@]}" apt-get update
    "${privilege[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg
    command -v ffmpeg && command -v ffprobe
fi

pypi=https://pypi.org/simple
tuna=https://pypi.tuna.tsinghua.edu.cn/simple
primary=$tuna fallback=$pypi message='清华源安装失败，切换到官方 PyPI。'
if (( is_overseas_notebook )); then
    primary=$pypi fallback=$tuna message='官方 PyPI 安装失败，切换到清华源。'
fi

pip_with_fallback() {
    local cmd=("$PYTHON" -m pip install --disable-pip-version-check --no-cache-dir)
    if ! "${cmd[@]}" -i "$primary" "$@"; then
        echo "$message" >&2
        "${cmd[@]}" -i "$fallback" "$@"
    fi
}

torch_pending="$ROOT/.venv/.torch_pending"
needs_venv_setup() {
    if [[ "$PYTHON" == "$venv_python" ]]; then
        # 只续装上次中断的自建环境，保留用户已有的 PyTorch。
        [[ -f "$torch_pending" ]]
    else
        "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] < (3, 13))'
    fi
}

if needs_venv_setup; then
    if [[ ! -x "$venv_python" ]]; then
        echo '检测到系统 Python 3.13+（当前依赖要求 Python 3.10–3.12），正在用 uv 自动准备隔离的 Python 3.11 环境 (.venv)…'
    fi
    python_bin=$(dirname -- "$(command -v "$PYTHON")")
    if command -v uv >/dev/null 2>&1; then
        uv_cmd=(uv)
    elif [[ -x "$python_bin/uv" ]]; then
        uv_cmd=("$python_bin/uv")
    elif [[ -n "${HOME:-}" && -x "$HOME/.local/bin/uv" ]]; then
        uv_cmd=("$HOME/.local/bin/uv")
    else
        pip_with_fallback -q uv
        uv_cmd=("$PYTHON" -m uv)
    fi

    if [[ ! -x "$venv_python" ]]; then
        UV_DEFAULT_INDEX="$primary" "${uv_cmd[@]}" venv --python 3.11 --seed "$ROOT/.venv"
        touch "$torch_pending"
    fi

    venv_cu=cu124
    venv_torch=2.6.0
    if gpu_caps=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null); then
        while IFS=' .' read -r gpu_major _; do
            if [[ "$gpu_major" =~ ^[0-9]+$ ]] && (( 10#$gpu_major >= 12 )); then
                venv_cu=cu128
                venv_torch=2.8.0
                break
            fi
        done <<< "$gpu_caps"
    fi

    if ! "$venv_python" - "${venv_torch}+${venv_cu}" <<'PY'
from importlib.metadata import PackageNotFoundError, version
import sys

try:
    sys.exit(not (version('torch') == version('torchaudio') == sys.argv[1]))
except PackageNotFoundError:
    sys.exit(1)
PY
    then
        "${uv_cmd[@]}" pip install --python "$venv_python" --no-cache \
            --index-url "https://download.pytorch.org/whl/$venv_cu" \
            --extra-index-url "$primary" --index-strategy unsafe-best-match \
            "torch==${venv_torch}+${venv_cu}" "torchaudio==${venv_torch}+${venv_cu}"
    fi
    rm -f -- "$torch_pending"
    PYTHON="$venv_python"
fi

constraints=$(mktemp)
trap 'rm -f -- "$constraints"' EXIT
profile=$("$PYTHON" - <<'PY'
import ctypes
from importlib.metadata import version
import sys

if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    raise SystemExit("请选择 Python 3.10–3.12 的 CUDA PyTorch 镜像（推荐 3.11）。")
try:
    import torch
except (ImportError, OSError, RuntimeError) as exc:
    raise SystemExit(f"无法导入 torch，请先选择预装 CUDA PyTorch 的镜像：{exc}")
cuda = torch.version.cuda
if not cuda or cuda.split('.')[0] not in ('11', '12'):
    raise SystemExit(f"需预装 CUDA 11 或 12 的 PyTorch，当前为 {cuda or 'CPU'}；不会替换容器的 torch。")
major, minor = map(int, cuda.split('.')[:2])
cudnn = torch.backends.cudnn.version() or 0
cudnn_major = cudnn // (10000 if cudnn >= 90000 else 1000)
if cudnn_major not in (8, 9):
    raise SystemExit(f"无法使用 cuDNN {cudnn}，请选配套 cuDNN 8 或 9 的镜像。")
print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | "
      f"CUDA {cuda} | cuDNN {cudnn}", file=sys.stderr)
if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability(0)
    arch = f"sm_{capability[0]}{capability[1]}"
    print(f"GPU: {torch.cuda.get_device_name(0)} ({arch})", file=sys.stderr)
    if capability >= (12, 0) and ((major, minor) < (12, 8) or not
            {'sm_120', 'compute_120'}.intersection(torch.cuda.get_arch_list())):
        raise SystemExit("RTX 50 系列需要支持 sm_120 的 PyTorch，请切换到 CUDA 12.8 或更新的 12.x 镜像。")
    if major == 11:
        driver = ctypes.c_int()
        if ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(driver)) or driver.value < 12000:
            raise SystemExit("faster-whisper 1.1.1 需要支持 CUDA 12 的 NVIDIA 驱动，请换用较新的 GPU 主机。")
else:
    print("警告：未检测到可见 GPU。可继续准备镜像；正式提取前请使用有卡模式。", file=sys.stderr)
print(major, minor, cudnn_major, sys.version_info.minor, version('torch'))
PY
)
read -r cuda_major cuda_minor cudnn_major python_minor torch_ver <<< "$profile"
cuda_tag="cu${cuda_major}${cuda_minor}"

pip_install() {
    pip_with_fallback -c "$constraints" "$@"
}

check_torchaudio() {
    "$PYTHON" - "$torch_ver" "$cuda_tag" "$constraints" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

torch_ver, cuda_tag, constraints = sys.argv[1:]
try:
    import torchaudio
    audio_ver = version('torchaudio')
except (ImportError, OSError, RuntimeError) as exc:
    raise SystemExit(f"无法加载 torchaudio：{exc}")
expected = {torch_ver}
if '+' not in torch_ver:
    expected.add(f"{torch_ver}+{cuda_tag}")
if audio_ver not in expected or torchaudio.__version__ not in expected:
    raise SystemExit(f"torchaudio {torchaudio.__version__}（包版本 {audio_ver}）与 torch {torch_ver} / {cuda_tag} 不匹配。")
Path(constraints).write_text(
    f"torch=={torch_ver}\ntorchaudio=={audio_ver}\nnumpy<2\nrotary-embedding-torch==0.6.4\n",
    encoding="utf-8",
)
print(f"torchaudio {torchaudio.__version__}")
PY
}

ensure_torchaudio() {
    if check_torchaudio; then
        return 0
    fi
    local args=(--no-deps --force-reinstall "torchaudio==$torch_ver")
    if [[ "$torch_ver" != *+* ]]; then
        if pip_install "${args[@]}" && check_torchaudio; then
            return 0
        fi
        echo 'PyPI 版 torchaudio 安装或校验失败，切换到 PyTorch CUDA 源。' >&2
    elif [[ "$torch_ver" != *+"$cuda_tag" ]]; then
        echo "无法为 torch $torch_ver / $cuda_tag 自动匹配 torchaudio，请检查镜像。" >&2
        return 1
    fi
    "$PYTHON" -m pip install --disable-pip-version-check --no-cache-dir \
        -i "https://download.pytorch.org/whl/$cuda_tag" "${args[@]}"
    check_torchaudio
}

ensure_torchaudio

ct2='ctranslate2==4.9.1'
ort_index=''
if (( cuda_major == 11 )); then
    ort='onnxruntime-gpu==1.18.1'
    ct2='ctranslate2==4.6.3'
    compat=('nvidia-cublas-cu12==12.8.4.1')
    if (( cudnn_major == 9 )); then
        compat+=('nvidia-cudnn-cu11==8.9.6.50')
    fi
    echo '单独安装 CTranslate2 4.x 所需的 cuBLAS 12；不替换 PyTorch 的 CUDA 11 运行库。'
    pip_install --no-deps --upgrade --target "$ROOT/.cuda11" "${compat[@]}"
elif (( cudnn_major == 8 )); then
    ort='onnxruntime-gpu==1.18.0'
    ort_index='https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/'
elif (( cuda_minor < 8 )); then
    ort='onnxruntime-gpu==1.20.0'
elif (( python_minor == 10 )); then
    ort='onnxruntime-gpu==1.23.2'
else
    ort='onnxruntime-gpu==1.26.0'
fi

echo "使用 $ct2、$ort；锁定现有 torch 和 torchaudio。"
pip_install -r requirements.txt "$ct2" coloredlogs flatbuffers packaging protobuf sympy
if "$PYTHON" -m pip show onnxruntime >/dev/null 2>&1; then
    echo '移除 faster-whisper 拉取的 CPU 版 onnxruntime，恢复 GPU 版共享模块。'
    "$PYTHON" -m pip uninstall -y onnxruntime
fi
if [[ -n "$ort_index" ]]; then
    echo 'CUDA 12 + cuDNN 8 需要 Microsoft 独立发行的 GPU wheel。'
    "$PYTHON" -m pip install -c "$constraints" --no-cache-dir --force-reinstall --no-deps -i "$ort_index" "$ort"
else
    pip_install --no-deps --force-reinstall "$ort"
fi

"$PYTHON" - <<'PY'
import sys

import torch
import torchaudio
import onnxruntime

if sys.platform == "linux" and (torch.version.cuda or "").startswith("12."):
    import ctypes
    from pathlib import Path
    import site

    try:
        preload = getattr(onnxruntime, "preload_dlls", None)
        if callable(preload):
            preload()
    except Exception:
        pass

    try:
        import nvidia
    except ImportError:
        nvidia = None
    roots = [Path(path) for path in getattr(nvidia, "__path__", ())]
    roots.extend(Path(path) / "nvidia" for path in (*sys.path, *site.getsitepackages()))
    lib_dirs = [root / package / "lib" for root in dict.fromkeys(roots)
                for package in ("cuda_runtime", "cublas", "cudnn", "cufft")]
    for name in ("libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12",
                 "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"):
        for directory in lib_dirs:
            path = directory / name
            try:
                if path.is_file():
                    ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                    break
            except OSError:
                continue

import ctranslate2

if 'CUDAExecutionProvider' not in onnxruntime.get_available_providers():
    raise SystemExit('ONNX Runtime 未提供 CUDAExecutionProvider，请检查镜像内的 CUDA 和 cuDNN 版本。')
print(f"GPU 运行库：ONNX Runtime {onnxruntime.__version__}，CTranslate2 {ctranslate2.__version__}")
PY

"$PYTHON" download_models.py "$@"
printf '\n已完成安装和模型校验。\n1. 将音视频放入 audio/（参考放 ref/，排除放 negative/）。\n2. 运行 %s run.py（非默认模型需指定 --asr-model；未装 ASR 请加 --no-stt）。\n3. 下载 output/*.zip，在本地桌面版解压审听。\n' "$PYTHON"
