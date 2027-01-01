"""Headless batch extraction for the VoiceExtractor desktop review workspace."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parent
for extra in (ROOT / "vendor", ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

AUTODL_DATA = Path("/root/autodl-tmp")
KAGGLE_TEMP = Path("/kaggle/temp")
if (
    sys.platform == "linux"
    and "VOICE_EXTRACT_WORK_ROOT" not in os.environ
    and AUTODL_DATA.is_dir()
    and not ROOT.is_relative_to(AUTODL_DATA.resolve())
):
    os.environ["VOICE_EXTRACT_WORK_ROOT"] = str(AUTODL_DATA / "voice_extractor_work")
elif (
    sys.platform == "linux"
    and "VOICE_EXTRACT_WORK_ROOT" not in os.environ
    and KAGGLE_TEMP.is_dir()
    and not ROOT.is_relative_to(KAGGLE_TEMP.resolve())
):
    os.environ["VOICE_EXTRACT_WORK_ROOT"] = str(KAGGLE_TEMP / "voice_extractor_work")

from extractor.asr_backend import ASR_ENGINES, ASR_PRESETS, detect_local_asr_engine, validate_asr_api_config
from extractor.languages import normalize_stt_language
from extractor.llm_correction import normalize_chat_completions_url
from extractor.stages.s07_export import (
    archive_ready, load_batch_checkpoint, recover_batch_checkpoint, remote_fingerprints, resume_archive,
    validate_batch_fingerprints,
)
from extractor.subtitles import discover_subtitle_for_target, validate_subtitle_bindings
from extractor.types import new_batch_id
from media_integrity import check_media_files


AUDIO = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".aac"}
EMBEDDED = {".mp4", ".mkv", ".mov", ".m4v", ".webm"}
MEDIA = AUDIO | EMBEDDED | {".avi", ".ts", ".m2ts", ".vob", ".mpg", ".mpeg"}
SAMPLE_RATES = (16000, 24000, 32000, 44100, 48000)
ROFORMER_PRESETS = ("bs_roformer_resurrection", "mel_band_roformer_kim")


@dataclass
class Inputs:
    targets: list[Path]
    roles: list[dict]
    negative: list[list[Path]]
    subtitles: dict[Path, Path]
    disabled: list[Path]
    single: bool
    export_all: bool
    audio_tracks: dict | None = None
    subtitle_tracks: dict | None = None
    archive_checkpoint: tuple[dict, dict] | None = None
    remote_fingerprints: dict | None = None


def cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="云端提取 → 下载 ZIP → 桌面零模型审听", allow_abbrev=False)
    inputs = parser.add_argument_group("素材（相对路径以当前目录为准）")
    for directory, option, description in (
        ("audio", "target", "待提取音视频"), ("ref", "ref", "同一目标角色的参考音频"),
        ("negative", "exclude-role", "同一排除角色的一组音频"),
    ):
        group = inputs.add_mutually_exclusive_group()
        group.add_argument(f"--{directory}-dir", type=Path, help=f"改用其他 {directory}/ 目录")
        group.add_argument(f"--{option}", type=Path, action="append", nargs="+" if option == "exclude-role" else None,
                           metavar="FILE", help=f"指定{description}，可重复，替代目录扫描")
    inputs.add_argument("--subtitle", type=Path, nargs=2, action="append", metavar=("TARGET", "SUB"),
                        help="绑定外挂字幕，优先于同名/内封字幕，可重复")
    inputs.add_argument("--no-subtitles", action="store_true", help="关闭自动字幕，仅保留显式绑定")
    inputs.add_argument("--allow-incomplete-media", action="store_true",
                        help="跳过上传截断/完整性拦截并继续运行（仍会打印告警）")
    extraction = parser.add_argument_group("切分与提取")
    extraction.add_argument("--no-diarize", action="store_true", help="仅识别语音，不区分角色")
    extraction.add_argument("--all-speakers", action="store_true", help="有参考时也导出其他角色")
    extraction.add_argument("--all-sentences", action="store_true", help="额外导出干净单句供复核")
    extraction.add_argument("--branch-validation", action="store_true", help=argparse.SUPPRESS)
    extraction.add_argument("--no-overlap", action="store_true", help="关闭多人重叠检测")
    extraction.add_argument("--no-singing", action="store_true", help="关闭歌声检测")
    extraction.add_argument("--vocal-separator", choices=("uvr_hp2", *ROFORMER_PRESETS, "custom"),
                            default="uvr_hp2", help="人声分离模型，默认 UVR5 HP2，可选 Roformer 预设或本地自定义模型")
    extraction.add_argument("--vocal-separator-path", default="",
                            help="本地自定义人声分离权重路径（.pth / .ckpt / .safetensors），填写后优先于预设")
    extraction.add_argument("--vocal-separator-config", default="",
                            help="本地自定义 Roformer 配置文件路径（.yaml / .yml），留空自动匹配同目录")
    extraction.add_argument("--vocal-overlap", type=int, choices=(2, 4), default=2,
                            help="Roformer 滑窗重叠倍率（2 或 4，默认 2）")
    extraction.add_argument("--threshold", type=float, default=0.68, help="声纹阈值 0.50–0.90，默认 0.68")
    extraction.add_argument("--silence-min", type=float, default=0.20, help="静音合并下限（秒），默认 0.20")
    extraction.add_argument("--silence-max", type=float, default=0.85, help="静音切分上限（秒），默认 0.85")
    speech = parser.add_argument_group("台词识别与纠偏（密钥仅从环境变量读取）")
    speech.add_argument("--no-stt", action="store_true", help="只切分，不转写")
    speech.add_argument("--language", type=normalize_stt_language, default="auto", help="auto 或 Whisper 语种码，如 ja、zh、yue")
    speech.add_argument("--asr-engine", choices=ASR_ENGINES, default="auto")
    speech.add_argument("--asr-model", choices=(*ASR_PRESETS, "custom"))
    speech.add_argument("--asr-model-path", default="", help="本地自定义模型目录，优先于预设")
    speech.add_argument("--asr-api-base-url", default="", help="兼容 OpenAI 的 ASR 服务地址")
    speech.add_argument("--asr-api-model", default="", help="远程 ASR 模型名")
    speech.add_argument("--llm-correct", action="store_true", help="启用 LLM 文本纠偏")
    speech.add_argument("--llm-base-url", default="", help="兼容 OpenAI 的 LLM 服务地址")
    speech.add_argument("--llm-model", default="", help="远程 LLM 模型名")
    output = parser.add_argument_group("输出与续跑")
    output.add_argument("--sample-rate", type=int, choices=SAMPLE_RATES, default=16000, help="导出采样率，默认 16000")
    output.add_argument("--video-clips", action="store_true", help="额外导出对应视频片段")
    output.add_argument("--keep-work", action="store_true", help="保留中间工作目录")
    batch = output.add_mutually_exclusive_group()
    batch.add_argument("--batch-id", type=new_batch_id, help="自定义编号，格式 20261218_120000_batch_abcdef")
    batch.add_argument("--resume", type=Path, metavar="BATCH_DIR", help="从原批次目录恢复，不是 ZIP")
    output.add_argument("--output-dir", type=Path, help="输出目录，默认 output/ 或 VOICE_EXTRACT_OUTPUT_ROOT")
    output.add_argument("--dry-run", action="store_true", help="检查素材完整性、选项和本地资源，不启动推理")
    return parser


def natural_key(path: Path) -> tuple:
    chunks = re.split(r"(\d+)", str(path).casefold())
    return tuple(int(chunk) if index % 2 else chunk for index, chunk in enumerate(chunks)), str(path)


def visible(path: Path) -> bool:
    return not path.name.startswith(".") and not (
        os.name == "nt" and path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN
    )


def files_in(directory: Path, suffixes: set[str], *, optional: bool = False) -> list[Path]:
    directory = directory.expanduser().resolve()
    if optional and not directory.exists():
        return []
    if not directory.is_dir():
        raise ValueError(f"目录不存在：{directory}")
    return sorted((item for item in directory.iterdir()
                   if visible(item) and item.suffix.lower() in suffixes and item.is_file()), key=natural_key)


def checked_files(paths, suffixes: set[str]) -> list[Path]:
    resolved = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() not in suffixes or not visible(path):
            raise ValueError(f"文件不存在、已隐藏或媒体类型不支持：{path}")
        if path in resolved:
            raise ValueError(f"请勿重复指定同一文件：{path}")
        resolved.append(path)
    return resolved


def group_directory(directory: Path, optional: bool) -> tuple[list[Path], list[dict]]:
    directory = directory.expanduser().resolve()
    top = files_in(directory, AUDIO, optional=optional)
    groups = []
    if directory.is_dir():
        for folder in sorted(directory.iterdir(), key=natural_key):
            if visible(folder) and folder.is_dir():
                refs = files_in(folder, AUDIO)
                if refs:
                    groups.append(dict(name=folder.name, references=refs))
    return top, groups


def bind_subtitles(targets: list[Path], pairs) -> dict[Path, Path]:
    bindings = {}
    by_name = {target.name: target for target in targets}
    for media, subtitle in pairs or ():
        target = media.expanduser().resolve()
        if target not in targets and media.parent == Path("."):
            target = by_name.get(media.name, target)
        if target in bindings:
            raise ValueError(f"同一目标只能绑定一份字幕：{target}")
        subtitle = subtitle.expanduser()
        if not subtitle.is_file() and not subtitle.is_absolute():
            subtitle = target.parent / subtitle
        if not subtitle.is_file():
            raise ValueError(f"找不到外挂字幕：{subtitle}")
        bindings[target] = subtitle.resolve()
    return validate_subtitle_bindings(targets, bindings)


def scan(args: argparse.Namespace) -> Inputs:
    directory = args.audio_dir or ROOT / "audio"
    targets = checked_files(args.target, MEDIA) if args.target else files_in(directory, MEDIA, optional=True)
    if not targets:
        raise ValueError(f"未找到待提取音视频（{directory}）。请把音视频放入 audio/ 目录后再执行 python run.py。")
    if len({target.name.casefold() for target in targets}) != len(targets):
        raise ValueError("同批素材文件名不能重复（包括大小写差异），请先重命名以免桌面端错配来源。")
    roles, negative = [], []
    single = False
    if args.no_diarize:
        if args.ref or args.ref_dir or args.negative_dir or args.exclude_role or args.all_speakers:
            raise ValueError("--no-diarize 不能指定角色参考、排除组或 --all-speakers")
    else:
        if args.ref:
            top = checked_files(args.ref, AUDIO)
        else:
            top, roles = group_directory(args.ref_dir or ROOT / "ref", args.ref_dir is None)
        if top:
            if roles:
                print("提示：ref/ 顶层散放的音频合并为「主角色」。")
            single = not roles and not args.all_speakers
            roles.insert(0, dict(name="主角色" if roles else "target", references=top))
        if args.exclude_role:
            negative = [checked_files(group, AUDIO) for group in args.exclude_role]
        else:
            loose, groups = group_directory(args.negative_dir or ROOT / "negative", args.negative_dir is None)
            negative = ([loose] if loose else []) + [group["references"] for group in groups]
    subtitles = bind_subtitles(targets, args.subtitle)
    disabled = [target for target in targets if args.no_subtitles and target not in subtitles]
    return Inputs(targets, roles, negative, subtitles, disabled, single,
                  not args.no_diarize and (not roles or args.all_speakers))


def resume_checkpoint(directory: Path, *, dry_run: bool = False) -> tuple[dict, dict]:
    """Settle interrupted publication before deciding whether any remote work remains."""
    new_batch_id(directory.name)
    if not dry_run:
        return recover_batch_checkpoint(directory)
    staging = directory / "_reorg_staging"
    if staging.exists() or staging.is_symlink():
        print("存在未完成的人物重整事务，仅检查当前断点，实际续跑时将恢复。")
    return load_batch_checkpoint(directory)


def resume(args: argparse.Namespace) -> tuple[Inputs, dict]:
    directory = args.resume.expanduser().resolve()
    args.resume = directory
    allowed = {"--resume", "--output-dir", "--dry-run", "--allow-incomplete-media", "--branch-validation",
               "--asr-api-base-url", "--asr-api-model", "--llm-base-url", "--llm-model"}
    overrides = [arg.split("=", 1)[0] for arg in sys.argv[1:] if arg.startswith("--") and arg.split("=", 1)[0] not in allowed]
    if overrides:
        raise ValueError(f"--resume 自动恢复原输入和提取选项，请移除：{'、'.join(overrides)}")
    state, manifest = resume_checkpoint(directory, dry_run=args.dry_run)
    targets = checked_files(state["targets"], MEDIA)
    single = (state.get("mode") or "single") == "single"
    specs = [{"name": "target", "references": state["references"]}] if single else state["target_roles"]
    roles = [dict(name=role["name"], references=checked_files(role["references"], AUDIO)) for role in specs]
    negative = [checked_files(group, AUDIO) for group in state["negative_groups"]]
    subtitles = bind_subtitles(targets, [(Path(key), Path(value)) for key, value in state["subtitles"].items()])
    disabled = [Path(name) for name in state.get("disabled_subtitles", [])]
    if args.dry_run:
        validate_batch_fingerprints(state)
    options = dict(state["options"])
    options.pop("branch_validation", None)
    return Inputs(targets, roles, negative, subtitles, disabled, single, bool(state.get("export_all_speakers")),
                  state.get("audio_tracks"), state.get("subtitle_tracks"),
                  (state, manifest) if archive_ready(state) else None, state.get("remote_fingerprints")), options


def local_model_path(value: str) -> str:
    return str(Path(value).expanduser().resolve()) if value else ""


def options_for(args: argparse.Namespace, inputs: Inputs) -> dict:
    if not 0.50 <= args.threshold <= 0.90:
        raise ValueError("--threshold 必须在 0.50 到 0.90 之间")
    if not 0 <= args.silence_min <= args.silence_max < math.inf:
        raise ValueError("静音范围必须满足 0 ≤ --silence-min ≤ --silence-max，且为有限值")
    if args.no_stt and (args.no_diarize or args.llm_correct):
        raise ValueError("--no-stt 不能与 --no-diarize 或 --llm-correct 同用")
    engine = args.asr_engine
    model = args.asr_model or next(
        (name for name, preset in ASR_PRESETS.items() if preset["engine"] == engine),
        "whisper_turbo" if engine == "auto" else "custom",
    )
    path = local_model_path(args.asr_model_path)
    if not path and model in ASR_PRESETS and engine not in ("auto", ASR_PRESETS[model]["engine"]):
        raise ValueError(f"--asr-engine {engine} 与 --asr-model {model} 不匹配，该预设需要 {ASR_PRESETS[model]['engine']}")
    if engine == "openai_api":
        if path or args.no_stt:
            raise ValueError("远程 ASR 不能与 --asr-model-path 或 --no-stt 同用")
        model = "custom"
    elif args.asr_api_base_url or args.asr_api_model:
        raise ValueError("使用 ASR 接口请指定 --asr-engine openai_api")
    elif path:
        model = "custom"
        if engine == "auto" and not args.no_stt:
            engine = detect_local_asr_engine(path)
    elif model == "custom" or engine == "transformers":
        raise ValueError("本地自定义模型需要 --asr-model-path")
    elif engine == "auto":
        engine = ASR_PRESETS[model]["engine"]
    return dict(
        use_diarization=not args.no_diarize, use_target_extract=bool(inputs.roles or inputs.negative),
        vocal_separator_model="custom" if args.vocal_separator_path else args.vocal_separator,
        vocal_separator_path=local_model_path(args.vocal_separator_path),
        vocal_separator_config_path=local_model_path(args.vocal_separator_config),
        vocal_separator_overlap=args.vocal_overlap,
        use_stt=not args.no_stt, stt_language=normalize_stt_language(args.language, engine=engine),
        asr_engine=engine, asr_model=model, asr_model_path=path,
        use_llm_correction=args.llm_correct, speaker_threshold=args.threshold, silence_min_seconds=args.silence_min,
        silence_max_seconds=args.silence_max, export_sample_rate=args.sample_rate, export_video_clips=args.video_clips,
        export_all_sentences=args.all_sentences,
        use_overlap_detector=not args.no_overlap, use_singing_detector=not args.no_singing,
        cleanup_work=not args.keep_work,
    )


def api_settings(args: argparse.Namespace, options: dict, secrets: dict) -> tuple[dict, dict]:
    asr, llm = {}, {}
    if options["use_stt"] and options["asr_engine"] == "openai_api":
        if not secrets["asr"]:
            raise ValueError("请设置环境变量 VOICE_EXTRACT_ASR_API_KEY")
        asr = validate_asr_api_config(dict(base_url=args.asr_api_base_url, model=args.asr_api_model, api_key=secrets["asr"]))
    if options["use_llm_correction"]:
        key = secrets["llm"]
        if not key or not key.isascii() or not key.isprintable() or not args.llm_model.strip():
            raise ValueError("纠偏需要 --llm-base-url、--llm-model 和环境变量 VOICE_EXTRACT_LLM_API_KEY")
        url = normalize_chat_completions_url(args.llm_base_url)
        if key in unquote(url) or key in args.llm_model:
            raise ValueError("LLM 地址和模型名不能包含密钥")
        llm = dict(base_url=url, model=args.llm_model.strip(), api_key=key)
    return asr, llm


def resources(inputs: Inputs, options: dict) -> list[str]:
    from download_models import DIARIZE, TARGET_EXTRACT, VAD, asr_assets, verify
    from extractor import config
    from extractor.asr_backend import resolve_asr_model
    from extractor.vocal_separator import ensure_vocal_separator_assets

    problems = []
    for tool in (config.FFMPEG, config.FFPROBE):
        if not tool.is_file() or not os.access(tool, os.X_OK):
            problems.append(f"不可执行：{tool}（请安装系统 ffmpeg）")
    assets = []
    skip = set()
    separator = options.get("vocal_separator_model", "uvr_hp2")
    separator_path = options.get("vocal_separator_path", "")
    if (options["use_diarization"] or not options["use_stt"]) and (separator != "uvr_hp2" or separator_path):
        skip.add(config.UVR_MODEL)
        try:
            ensure_vocal_separator_assets(
                separator, separator_path, options.get("vocal_separator_config_path", ""),
                options.get("vocal_separator_overlap", 2),
            )
        except (OSError, ValueError) as exc:
            problems.append(str(exc))
    if options["use_diarization"]:
        if not options["use_overlap_detector"]:
            skip.add(config.OVERLAP_MODEL)
        if not options["use_singing_detector"]:
            skip.update((config.PANNS_MODEL, config.PANNS_LABELS))
        assets.extend(item for item in DIARIZE if item.path not in skip)
        if any(role["references"] for role in inputs.roles):
            assets.extend(TARGET_EXTRACT)
    if options["use_diarization"] or (options["asr_model"] != "custom" and options["use_stt"]):
        assets.append(VAD)
    if options["use_stt"] and options["asr_engine"] != "openai_api":
        if options["asr_model_path"]:
            try:
                resolve_asr_model(options["asr_engine"], options["asr_model"], options["asr_model_path"])
            except (OSError, ValueError) as exc:
                problems.append(str(exc))
        else:
            assets.extend(asr_assets(options["asr_model"]))
    for asset in assets:
        try:
            verify(asset, quick=True)
        except (OSError, ValueError) as exc:
            problems.append(str(exc))
    return problems


def show_inputs(inputs: Inputs, options: dict, dry_run: bool) -> None:
    from extractor.config import FFMPEG, FFPROBE, OUTPUT_ROOT, WORK_ROOT
    from launcher.media_probe import probe_media_streams, select_best_embedded_subtitle

    if not options["use_diarization"]:
        mode = "仅语音识别（不区分人物）"
    elif not inputs.roles:
        mode = "全角色自动声纹切分"
    else:
        mode = "单角色定向提取" if inputs.single or (len(inputs.roles) == 1 and inputs.roles[0]["name"] == "target") else "多角色定向提取"
        if inputs.export_all:
            mode += " + 其他角色"
    print(f"模式：{mode} | 素材：{len(inputs.targets)} | 输出：{OUTPUT_ROOT}")
    for target in inputs.targets:
        label = "自动"
        if target in inputs.disabled:
            label = "已禁用"
        elif target in inputs.subtitles:
            label = f"指定 {inputs.subtitles[target]}"
        elif dry_run:
            external = discover_subtitle_for_target(target)
            label = str(external) if external else "无外挂字幕"
            if not external and target.suffix.lower() in EMBEDDED:
                label = "内封待探测"
                if FFPROBE.is_file():
                    streams = probe_media_streams(target, ffprobe_path=FFPROBE)
                    chosen = select_best_embedded_subtitle(streams["subtitles"])
                    label = f"内封 #{chosen['stream_index']}" if chosen else "未探测到可用内封字幕"
        print(f"  {target} | 字幕：{label}")
    for role in inputs.roles:
        print(f"  目标「{role['name']}」：" + "、".join(map(str, role["references"])))
    for index, group in enumerate(inputs.negative, 1):
        print(f"  排除组 {index}：" + "、".join(map(str, group)))
    if dry_run:
        print(f"中间缓存（WORK_ROOT）：{WORK_ROOT}")
        print(f"FFmpeg：{FFMPEG} | FFprobe：{FFPROBE}")
        print("提取选项：" + json.dumps(options, ensure_ascii=False, indent=2))


def verify_media_integrity(inputs: Inputs, args: argparse.Namespace, ffprobe_path: Path) -> bool:
    paths = list(inputs.targets)
    paths.extend(path for role in inputs.roles for path in role["references"])
    paths.extend(path for group in inputs.negative for path in group)
    print("正在检查媒体完整性与上传状态…", flush=True)
    report = check_media_files(paths, ffprobe_path=ffprobe_path, check_duration_outliers=True,
                               outlier_paths=inputs.targets)
    if report.has_warnings:
        print("⚠️ 媒体完整性告警（请核对，告警不会阻止运行）：", file=sys.stderr)
        for warning in report.warnings:
            print(f"  {warning}", file=sys.stderr)
    if not report.has_errors:
        print(f"媒体完整性检查完成（{len(report.results)} 个文件）。", flush=True)
        return True
    if args.allow_incomplete_media:
        print("⚠️ 已启用 --allow-incomplete-media，忽略以下媒体完整性错误并强行继续：", file=sys.stderr)
    else:
        print("❌ 媒体完整性检查未通过，已停止运行：", file=sys.stderr)
    for error in report.errors:
        print(f"  {error}", file=sys.stderr)
    if args.allow_incomplete_media:
        return True
    print("请核对原文件的体积和时长。如通过 Colab 左侧「文件」栏上传，请确认上传进度圆圈已全部消失。"
          "建议删除残缺文件后改用 Google Drive 上传，再运行 --dry-run 复查。\n"
          "如确认需强行处理，可附加 --allow-incomplete-media。", file=sys.stderr)
    return False


def _preload_linux_cuda_libs(torch_mod, *, use_whisper: bool) -> None:
    if sys.platform != "linux":
        return

    import ctypes

    cuda = torch_mod.version.cuda or ""
    if cuda.startswith("11."):
        compat = ROOT / ".cuda11/nvidia"
        cudnn_version = torch_mod.backends.cudnn.version()
        if cudnn_version and cudnn_version >= 90000:
            ctypes.CDLL(str(compat / "cudnn/lib/libcudnn.so.8"))
        if use_whisper:
            ctypes.CDLL(str(compat / "cublas/lib/libcublasLt.so.12"))
            ctypes.CDLL(str(compat / "cublas/lib/libcublas.so.12"))
        return
    if not cuda.startswith("12."):
        return

    import site

    try:
        import nvidia
    except ImportError:
        nvidia = None
    candidates = [Path(path) / "nvidia" for path in site.getsitepackages()]
    candidates.extend(Path(path) for path in getattr(nvidia, "__path__", ()))
    candidates.extend(Path(path) / "nvidia" for path in sys.path if path)
    prefix = Path(sys.prefix).resolve()
    unique_roots = dict.fromkeys(root.resolve() for root in candidates if root.is_dir())
    roots = sorted(unique_roots, key=lambda root: not root.is_relative_to(prefix))

    libraries = {
        "cuda_runtime": ("libcudart.so.12",),
        "cublas": ("libcublasLt.so.12", "libcublas.so.12"),
        "cufft": ("libcufft.so.11",),
        "cudnn": (
            "libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn_adv.so.9",
            "libcudnn_graph.so.9", "libcudnn_heuristic.so.9", "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
        ),
    }
    selected = set()
    for package, names in libraries.items():
        for root in roots:
            directory = root / package / "lib"
            if not (directory / names[0]).is_file():
                continue
            # 主库一旦选定，即使部分子库缺失或加载失败，也不能从另一版本补齐。
            selected.add(package)
            paths = [directory / name for name in names]
            if package == "cudnn":
                paths.extend(sorted(directory.glob("libcudnn*.so.9")))
            for path in dict.fromkeys(paths):
                try:
                    if path.is_file():
                        ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    continue
            break

    # ORT 只能按 CUDA / cuDNN 整组查找，不能让它再从其他目录加载已选中的包。
    need_cuda = selected.isdisjoint(("cuda_runtime", "cublas", "cufft"))
    need_cudnn = "cudnn" not in selected
    if not (need_cuda or need_cudnn):
        return
    try:
        import onnxruntime

        preload = getattr(onnxruntime, "preload_dlls", None)
        if callable(preload):
            if selected:
                preload(cuda=need_cuda, cudnn=need_cudnn)
            else:
                preload()
    except Exception:
        pass


def execute(args: argparse.Namespace, inputs: Inputs, options: dict, asr: dict, llm: dict, redact) -> None:
    import torch

    _preload_linux_cuda_libs(torch, use_whisper=options["use_stt"] and options["asr_engine"] == "whisper")
    from extractor.pipeline import ExtractionPipeline, PipelineOptions

    pipeline = ExtractionPipeline(PipelineOptions(**options), asr_api_config=asr, llm_config=llm)
    print(f"运行设备：{pipeline.device}", flush=True)

    def progress(value: float, message: str) -> None:
        print(f"[{value * 100:5.1f}%] {redact(message)}", flush=True)

    kwargs = dict(negative_references=inputs.negative, progress=progress, subtitles=inputs.subtitles,
                  audio_tracks=inputs.audio_tracks, subtitle_tracks=inputs.subtitle_tracks,
                  disabled_subtitles=inputs.disabled, resume_batch_dir=args.resume, reserved_batch_id=args.batch_id)
    if inputs.single:
        batch = pipeline.run_many(inputs.roles[0]["references"], inputs.targets, **kwargs)
    else:
        batch = pipeline.run_multi_many(inputs.roles, inputs.targets, export_all_speakers=inputs.export_all, **kwargs)
    report_completion(batch)


def report_completion(batch) -> None:
    archive = Path(batch.archive_path)
    if not archive.is_file() or archive.stat().st_size == 0:
        raise RuntimeError(f"批次未生成有效 ZIP，请保留批次目录检查磁盘空间：{archive}")
    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    print(f"提取完成：保留 {manifest['accepted_count']} 句，舍弃 {manifest['rejected_count']} 句。")
    print(f"批次目录：{batch.output_dir}\nZIP：{archive}（{archive.stat().st_size / 1_000_000:.2f} MB）")
    print(f"下载 .zip，解压到本地桌面版 output/{batch.batch_id}/，即可在零模型工作台审听导出。")


def main() -> int:
    parser = cli()
    args = parser.parse_args()
    if args.branch_validation:
        print("--branch-validation 已废弃，已忽略该参数。", file=sys.stderr)
    secrets = {name: os.environ.pop(f"VOICE_EXTRACT_{name.upper()}_API_KEY", "").strip() for name in ("asr", "llm")}

    def redact(value) -> str:
        text = str(value)
        for secret in secrets.values():
            if secret:
                text = text.replace(secret, "[已隐藏]")
        return text

    if args.output_dir:
        os.environ["VOICE_EXTRACT_OUTPUT_ROOT"] = str(args.output_dir.expanduser().resolve())
    elif args.resume and not os.environ.get("VOICE_EXTRACT_OUTPUT_ROOT"):
        os.environ["VOICE_EXTRACT_OUTPUT_ROOT"] = str(args.resume.expanduser().resolve().parent)
    from extractor.config import FFPROBE, OUTPUT_ROOT

    try:
        if args.resume:
            inputs, options = resume(args)
            if OUTPUT_ROOT != args.resume.parent and (OUTPUT_ROOT / f"{args.resume.name}.zip").exists():
                raise ValueError("新的输出目录已存在同名 ZIP，拒绝覆盖其他批次。")
        else:
            inputs = scan(args)
            options = options_for(args, inputs)
            if not args.dry_run:
                args.batch_id = new_batch_id(args.batch_id)
        if args.batch_id and ((OUTPUT_ROOT / args.batch_id).exists() or (OUTPUT_ROOT / f"{args.batch_id}.zip").exists()):
            raise ValueError("批次编号已存在，请更换编号或用 --resume 指定原批次目录。")
        if not inputs.archive_checkpoint:
            asr, llm = api_settings(args, options, secrets)
            if inputs.remote_fingerprints is not None:
                remote_fingerprints(options, asr, llm, previous=inputs.remote_fingerprints)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"输入错误：{redact(exc)}", file=sys.stderr)
        return 2
    try:
        if inputs.archive_checkpoint:
            if args.dry_run:
                print(f"批次已完成分集处理和清单提交，仅需补写 ZIP：{args.resume}")
            else:
                report_completion(resume_archive(args.resume, OUTPUT_ROOT, *inputs.archive_checkpoint))
            return 0
        show_inputs(inputs, options, args.dry_run)
        if not verify_media_integrity(inputs, args, FFPROBE):
            return 2
        missing = resources(inputs, options)
        if missing:
            raise FileNotFoundError("资源检查未通过：\n  " + "\n  ".join(missing))
        print("本地资源检查通过（路径及非空检查）。", flush=True)
        if not args.dry_run:
            print(f"批次目录：{args.resume or OUTPUT_ROOT / args.batch_id}", flush=True)
            execute(args, inputs, options, asr, llm, redact)
        return 0
    except FileNotFoundError as exc:
        model = options["asr_model"] if options["use_stt"] and options["asr_model"] in ASR_PRESETS else "none"
        suffix = "" if model == "whisper_turbo" else f" --asr {model}"
        separator = options.get("vocal_separator_model", "uvr_hp2")
        if options["use_diarization"] and separator in ROFORMER_PRESETS:
            suffix += f" --vocal-separator {separator}"
        print(redact(exc), file=sys.stderr)
        print(f"缺少模型请执行 python download_models.py{suffix}；首次部署请执行 bash setup.sh{suffix}。", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"运行依赖不可用：{redact(exc)}。请先执行 bash setup.sh。", file=sys.stderr)
    except Exception as exc:
        print(f"提取失败（{type(exc).__name__}）：{redact(exc)}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("已中断。若已有 batch_state.json，可用 --resume 原批次目录 继续。", file=sys.stderr)
        raise SystemExit(130)
