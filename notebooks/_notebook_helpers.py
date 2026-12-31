"""Colab 和 Kaggle 各步骤共用的运行环境与工作区配置。"""

from __future__ import annotations

import json
import os
import site
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Thread


INPUT_NAMES = ("audio", "ref", "negative")
DRIVE_ROOT = Path("/content/drive")
COLAB_STATE_FILE = ".git/voice_extractor_colab.json"
KAGGLE_STATE_FILE = ".git/voice_extractor_kaggle.json"


def runtime_python(repo_dir: Path) -> str:
    venv_py = repo_dir / ".venv/bin/python"
    return str(venv_py) if venv_py.is_file() else sys.executable


def runtime_env(repo_dir: Path, work_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("VOICE_EXTRACT_ASR_API_KEY", None)
    env.pop("VOICE_EXTRACT_LLM_API_KEY", None)
    env["PYTHONUNBUFFERED"] = "1"
    env["VOICE_EXTRACT_WORK_ROOT"] = str(work_root)
    python = Path(runtime_python(repo_dir))
    env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", os.defpath)
    if python == repo_dir / ".venv/bin/python":
        # .venv/bin/python 通常是符号链接，解析它会跳到系统解释器。
        sites = sorted((python.parent.parent / "lib").glob("python*/site-packages"))
    else:
        sites = [Path(path) for path in site.getsitepackages()]
    lib_dirs = [
        str(directory.resolve())
        for base in sites
        for directory in sorted(base.glob("nvidia/*/lib"))
        if any(path.is_file() for path in directory.glob("*.so*"))
    ]
    if lib_dirs:
        if env.get("LD_LIBRARY_PATH"):
            lib_dirs.extend(env["LD_LIBRARY_PATH"].split(os.pathsep))
        env["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(lib_dirs))
    return env


def run_live(command: list[str], repo_dir: Path, env: dict[str, str]) -> None:
    read_fd, write_fd = os.pipe()

    def stream_logs():
        with os.fdopen(read_fd, encoding="utf-8", errors="replace") as logs:
            for line in logs:
                print(line, end="", flush=True)

    reader = Thread(target=stream_logs, daemon=True)
    reader.start()
    try:
        with os.fdopen(write_fd, "wb") as output:
            subprocess.run(command, cwd=repo_dir, env=env, stdout=output,
                           stderr=subprocess.STDOUT, check=True)
    finally:
        reader.join()


def _save_state(path: Path, state: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 内核可能在写入途中重启，完整写完后才替换上次成功的配置。
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staged = Path(temp.name)
    try:
        with temp:
            json.dump(state, temp, ensure_ascii=False)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _load_state(path: Path, hint: str) -> dict | None:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"无法读取 {path.name}。{hint}") from exc
    if not isinstance(state, dict):
        raise RuntimeError(f"{path.name} 格式错误。{hint}")
    return state


def save_colab_workspace(repo_dir: Path, *, use_google_drive: bool, drive_workspace: str) -> None:
    _save_state(repo_dir / COLAB_STATE_FILE, {
        "use_google_drive": use_google_drive,
        "drive_workspace": drive_workspace,
    })


def load_colab_workspace(repo_dir: Path) -> tuple[bool, str]:
    hint = "请重跑步骤 1 · 安装环境与模型，重新设置工作区。"
    state = _load_state(repo_dir / COLAB_STATE_FILE, hint)
    if state is None:
        raise RuntimeError(f"尚未记录 Colab 工作区配置。{hint}")
    enabled = state.get("use_google_drive")
    workspace = state.get("drive_workspace")
    if not isinstance(enabled, bool) or not isinstance(workspace, str):
        raise RuntimeError(f"Colab 工作区配置无效。{hint}")
    return enabled, workspace


def colab_workspace_dirs(
    repo_dir: Path, *, use_google_drive: bool | None = None, drive_workspace: str | None = None,
) -> dict[str, Path]:
    if use_google_drive is None or drive_workspace is None:
        saved_enabled, saved_workspace = load_colab_workspace(repo_dir)
        if use_google_drive is None:
            use_google_drive = saved_enabled
        if drive_workspace is None:
            drive_workspace = saved_workspace

    root = repo_dir
    if use_google_drive:
        my_drive = DRIVE_ROOT / "MyDrive"
        hint = "Google Drive 未挂载或已断开。请重跑步骤 1 重新挂载，防止结果写到临时磁盘。"
        try:
            if not my_drive.is_dir():
                raise RuntimeError(hint)
            root = (my_drive / Path(drive_workspace.strip()).expanduser()).resolve()
        except OSError as exc:
            raise RuntimeError(hint) from exc
        if not drive_workspace.strip() or DRIVE_ROOT not in root.parents:
            raise ValueError("请指定 /content/drive/ 下的工作目录，例如 /content/drive/MyDrive/VoiceExtractor。")

    folders = {}
    for name in (*INPUT_NAMES, "output"):
        folder = (root / name).resolve()
        if folder != root / name:
            raise ValueError(f"工作目录存在越界链接：{root / name}")
        folder.mkdir(parents=True, exist_ok=True)
        folders[name] = folder
    return folders


def save_kaggle_inputs(
    repo_dir: Path, *, dataset_root: Path, audio_dir: Path, ref_dir: Path | None, negative_dir: Path | None,
) -> None:
    _save_state(repo_dir / KAGGLE_STATE_FILE, {
        "dataset_root": str(dataset_root),
        "audio_dir": str(audio_dir),
        "ref_dir": str(ref_dir) if ref_dir is not None else None,
        "negative_dir": str(negative_dir) if negative_dir is not None else None,
    })


def load_kaggle_inputs(repo_dir: Path) -> dict[str, Path | None]:
    hint = "请先运行步骤 2 · 自动发现素材。"
    state = _load_state(repo_dir / KAGGLE_STATE_FILE, hint)
    if state is None:
        raise RuntimeError(f"尚未记录 Kaggle 素材目录。{hint}")
    inputs = {}
    for name in ("dataset_root", "audio_dir", "ref_dir", "negative_dir"):
        value = state.get(name, "")
        if value is None and name in ("ref_dir", "negative_dir"):
            inputs[name] = None
        elif isinstance(value, str) and value.strip() and Path(value).is_dir():
            inputs[name] = Path(value)
        else:
            raise RuntimeError(f"素材目录 {name} 无效或已卸载。请检查 Dataset 挂载。{hint}")
    return inputs


def zip_archives(output_dir: Path) -> list[Path]:
    return sorted(
        (path for path in output_dir.glob("*.zip") if path.is_file()),
        key=lambda path: path.stat().st_mtime_ns, reverse=True,
    )
