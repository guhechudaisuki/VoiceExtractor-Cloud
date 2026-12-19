"""Refresh only the desktop sources and packaged assets needed by the headless CLI."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SKIP = {"__pycache__", "uvr5_weights", "webui.py", "whisper_vulkan.py", "asr_backend.py", ".git"}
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
    return source


def adapt_probe(source: str) -> str:
    source = replace_once(source, "import os\n", "import os\nimport shutil\n")
    source = replace_once(source, '    candidates.extend([\n',
                          '    name = "ffprobe.exe" if os.name == "nt" else "ffprobe"\n    candidates.extend([\n')
    source = source.replace('/ "tools" / "ffprobe.exe"', '/ "tools" / name')
    return replace_once(source, '    return Path("ffprobe")',
                        '    return Path(shutil.which("ffprobe") or "ffprobe")')


def ignore(directory: str, names: list[str]) -> list[str]:
    return [name for name in names if name.lower() in SKIP
            or Path(name).suffix.lower() in WEIGHT_SUFFIXES | {".pyc", ".pyo"}
            or (Path(directory) / name).is_symlink()]


def ignore_vendor(directory: str, names: list[str]) -> set[str]:
    return set(ignore(directory, names)) | {
        name for name in names
        if name.lower().endswith(".exe")
        or (name.lower() == "bin" and (Path(directory) / name).is_dir())
    }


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
    files = {"LICENSE": desktop / "LICENSE", "dependencies/LICENSE.GPT-SoVITS": deps / "LICENSE.GPT-SoVITS"}
    for name in PACKAGED:
        source = desktop / name
        if not 0 < source.stat().st_size < 1024 * 1024:
            raise ValueError(f"非预期的小模型文件大小：{source}")
        files[name] = source
    adapted = {
        "extractor/config.py": adapt_config((desktop / "extractor/config.py").read_text(encoding="utf-8")),
        "launcher/media_probe.py": adapt_probe((desktop / "launcher/media_probe.py").read_text(encoding="utf-8")),
    }
    for name, source in trees.items():
        exclude = ignore_vendor if name == "vendor" else ignore
        shutil.copytree(source, ROOT / name, ignore=exclude, dirs_exist_ok=True)
    for name, source in files.items():
        destination = ROOT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    for name, content in adapted.items():
        destination = ROOT / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content.encode("utf-8"))
    print(f"已同步同源提取核心、媒体探测、依赖和随仓资源：{ROOT}")


if __name__ == "__main__":
    main()
