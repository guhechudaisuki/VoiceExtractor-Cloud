"""Refresh only the desktop sources and packaged assets needed by the headless CLI."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import stat


ROOT = Path(__file__).resolve().parents[1]
MANAGED = ("extractor", "vendor", "dependencies")
CLOUD_FILES = {Path("extractor/asr_backend.py"), Path("extractor/config.py")}
SKIP = {"__pycache__", "webui.py", "whisper_vulkan.py", "asr_backend.py", ".git"}
WEIGHT_SUFFIXES = {".pt", ".onnx", ".pth", ".ckpt", ".safetensors", ".bin"}
PACKAGED = ("models/anime_t3/classifier_v2.pt", "models/panns/class_labels_indices.csv")
RESOLVER = '''def _resolve_binary(env_name: str, name: str) -> Path:
    configured = _configured_path(env_name)
    if configured is not None:
        return configured
    bundled = ASSET_ROOT / "tools" / (f"{name}.exe" if os.name == "nt" else name)
    if bundled.is_file():
        return bundled
    system = shutil.which(name)
    return Path(system).resolve() if system else bundled


'''


def replace_once(source: str, before: str, after: str) -> str:
    if source.count(before) != 1:
        raise ValueError(f"桌面端接口已变化，需人工检查同步适配：{before!r}")
    return source.replace(before, after, 1)


def adapt_config(source: str) -> str:
    source = replace_once(source, "import os\n", "import os\nimport shutil\n")
    source = replace_once(source, "def _asset_root()", RESOLVER + "def _asset_root()")
    for name in ("ffmpeg", "ffprobe"):
        env = f"VOICE_EXTRACT_{name.upper()}"
        source = replace_once(
            source,
            f'{name.upper()} = _configured_path("{env}") or ASSET_ROOT / "tools" / "{name}.exe"',
            f'{name.upper()} = _resolve_binary("{env}", "{name}")',
        )
    source = replace_once(source, '''WHISPER_VULKAN_BIN = (
    _configured_path("VOICE_EXTRACT_WHISPER_VULKAN_BIN")
    or ASSET_ROOT / "tools" / "whisper-vulkan" / "whisper-server.exe"
)
''', "")
    source = replace_once(source, '''WHISPER_TURBO_GGML = (
    _configured_path("VOICE_EXTRACT_WHISPER_TURBO_GGML")
    or MODEL_ROOT / "stt" / "whisper-ggml" / "ggml-large-v3-turbo-q5_0.bin"
)
''', "")
    return replace_once(
        source,
        'options.asr_engine in ("openai_api", "whisper_vulkan")\n                        or options.asr_model',
        'options.asr_engine == "openai_api" or options.asr_model',
    )


def adapt_probe(source: str) -> str:
    source = replace_once(source, "import os\n", "import os\nimport shutil\n")
    source = replace_once(source, '    candidates.extend([\n',
                          '    name = "ffprobe.exe" if os.name == "nt" else "ffprobe"\n    candidates.extend([\n')
    source = source.replace('/ "tools" / "ffprobe.exe"', '/ "tools" / name')
    return replace_once(source, '    return Path("ffprobe")',
                        '    return Path(shutil.which("ffprobe") or "ffprobe")')


def is_link(path: Path) -> bool:
    # Python 3.9–3.11 的 is_symlink() 不识别 Windows 目录联接。
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def is_weight(path: Path) -> bool:
    return path.name.lower() == "uvr5_weights" or path.suffix.lower() in WEIGHT_SUFFIXES


def source_files(directory: Path, *, vendor: bool):
    for path in directory.iterdir():
        name = path.name.lower()
        if name in SKIP or is_weight(path) or path.suffix.lower() in {".pyc", ".pyo"} or is_link(path):
            continue
        if vendor and (name.endswith(".exe") or (name == "bin" and path.is_dir())):
            continue
        if path.is_dir():
            yield from source_files(path, vendor=vendor)
        elif path.is_file():
            yield path


def managed_entries(directory: Path):
    # 先检查整个目标树，避免复制或裁剪时沿链接写到同步范围外。
    if not directory.exists() and not directory.is_symlink():
        return
    if is_link(directory) or not directory.is_dir():
        raise ValueError(f"同步目标必须是普通目录：{directory}")
    for path in directory.iterdir():
        if path.name.lower() == ".git" or is_weight(path):
            continue
        if is_link(path):
            raise ValueError(f"同步目标含符号链接或目录联接，请先移走：{path}")
        if path.is_dir():
            yield from managed_entries(path)
        yield path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desktop", type=Path, default=ROOT.parent / "repo")
    parser.add_argument("--dependencies", type=Path, default=ROOT.parent.parent / "resource/dependencies")
    args = parser.parse_args()
    desktop = args.desktop.resolve(strict=True)
    deps = args.dependencies.resolve(strict=True)
    trees = {
        "extractor": desktop / "extractor",
        "vendor": desktop / "vendor",
        "dependencies/uvr5": deps / "uvr5",
        "dependencies/eres2net": deps / "eres2net",
    }
    files = {Path("LICENSE"): desktop / "LICENSE", Path("dependencies/LICENSE.GPT-SoVITS"): deps / "LICENSE.GPT-SoVITS"}
    for name in PACKAGED:
        source = desktop / name
        if not 0 < source.stat().st_size < 1024 * 1024:
            raise ValueError(f"非预期的小模型文件大小：{source}")
        files[Path(name)] = source
    adapted = {
        Path("extractor/config.py"): adapt_config((desktop / "extractor/config.py").read_text(encoding="utf-8")),
        Path("launcher/media_probe.py"): adapt_probe((desktop / "launcher/media_probe.py").read_text(encoding="utf-8")),
    }
    for name, source in trees.items():
        for path in source_files(source, vendor=name == "vendor"):
            relative = Path(name) / path.relative_to(source)
            if relative not in CLOUD_FILES:
                files[relative] = path

    keep = files.keys() | adapted.keys() | CLOUD_FILES
    existing = [path for name in MANAGED for path in managed_entries(ROOT / name)]
    for path in existing:
        if path.relative_to(ROOT) in keep and path.is_dir():
            raise ValueError(f"同步目标文件被同名目录占用：{path}")
    for name, source in files.items():
        destination = ROOT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    for name, content in adapted.items():
        destination = ROOT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content.encode("utf-8"))
    # 所有源文件和云端适配都写入成功后，再按子目录优先的顺序清理。
    for path in existing:
        if path.relative_to(ROOT) in keep:
            continue
        if path.is_dir():
            if not any(path.iterdir()):
                path.rmdir()
        else:
            path.unlink()
    print(f"已同步同源提取核心、媒体探测、依赖和随仓资源：{ROOT}")


if __name__ == "__main__":
    main()
