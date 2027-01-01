"""Install and verify the local VoiceExtractor model set without a desktop runtime."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from extractor import config
from extractor.asr_backend import ASR_PRESETS, resolve_whisper_snapshot


HF = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
RELEASE = "https://github.com/guhechudaisuki/-Voice-Extractor/releases/download/v1.0"
WAVLM = f"{HF}/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
BS_ROFORMER_RESURRECTION = f"{HF}/pcunwa/BS-Roformer-Resurrection/resolve/8fc1a62f765e3e738db8394d7e87e379acc4c675"
MEL_ROFORMER_KIM = f"{HF}/KimberleyJSN/melbandroformer/resolve/ac9b0614ab3cd7f77219e18ba494dfd93956c348"
SENSEVOICE = f"{HF}/{ASR_PRESETS['sensevoice_small']['model_id']}/resolve/main"
WHISPER_FILES = (
    "config.json", "generation_config.json", "preprocessor_config.json", "model.safetensors",
    "model.bin", "vocabulary.json", "vocabulary.txt", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "normalizer.json", "special_tokens_map.json", "added_tokens.json",
)
WHISPER_RELEASES = {
    "whisper_turbo": ("41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
                      "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"),
    "whisper_large_v3": ("06f233fe06e710322aca913c1bc4249a0d71fce1",
                         "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95"),
    "whisper_small": ("973afd24965f72e36ca33b3055d56a652f456b4d",
                      "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"),
    "anime_whisper": ("22e2008a8182b357da3922a6308d095008f72973",
                      "15c672f0bf687b1c67aa14325f9c382c6919f1fce976f990513618b464a3c626"),
    "kotoba_whisper_v2": ("f44edd35eaeb2274e85ac7b31fb2c6f59ff1c4bc",
                          "60d2bc2e33de9d43f2745be09caefe1161acab670f6796d4a750d8d848382b36"),
}


@dataclass(frozen=True)
class Asset:
    path: Path
    sha256: str
    url: str = ""


@dataclass(frozen=True)
class Snapshot:
    path: Path
    model_id: str
    sha256: str
    required: tuple[str, ...]
    whisper: str = ""


DIARIZE = (
    Asset(config.UVR_MODEL, "39796caa5db18d7f9382d8ac997ac967bfd85f7761014bb807d2543cc844ef05",
          f"{HF}/lj1995/VoiceConversionWebUI/resolve/main/uvr5_weights/HP2_all_vocals.pth?download=true"),
    Asset(config.SV_MODEL, "4f5a0bf73c61eb41b174e1bb54e7ee3c83233892be8e0af1f187024e8e581a35",
          f"{HF}/lj1995/GPT-SoVITS/resolve/main/sv/pretrained_eres2netv2w24s4ep4.ckpt?download=true"),
    Asset(config.CAMPLUS_MODEL, "5b1a88b6f8d85826fabef804779c3372b42f3af21457fa48bd5c097c0686b2de",
          "https://modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k/resolve/master/campplus_voxceleb.bin"),
    Asset(config.OVERLAP_MODEL, "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
          f"{HF}/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx?download=true"),
    Asset(config.PANNS_MODEL, "e4070d02ca53ec7a1df83bbf779a0e70bc2bbc0a9bacde6330e1dc37c990b215",
          f"{HF}/mispeech/ced-mini/resolve/main/model.safetensors?download=true"),
    Asset(config.PANNS_LABELS, "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429"),
    Asset(config.ASSET_ROOT / "models/anime-speaker-char/anime_speaker_char_ecapa.onnx",
          "d4e0ce7d55501fbb1a71d18ae7d3146d6fbd2d5aee8369d3171a82418f44d3a8",
          f"{RELEASE}/anime_speaker_char_ecapa.onnx"),
    Asset(config.ASSET_ROOT / "models/anime-speaker-va/anime_speaker_va_ecapa.onnx",
          "9d2d285e55cb5eb4ba09fe703119cfec4ae715ba3ba4df89a97cfec606e3d986",
          f"{RELEASE}/anime_speaker_va_ecapa.onnx"),
)
VOCAL_SEPARATOR_ASSETS = {
    "bs_roformer_resurrection": (
        Asset(config.BS_ROFORMER_RESURRECTION_DIR / "BS-Roformer-Resurrection.ckpt",
              "9dbfe5cb572e4ed32a15ec727d7bd06c8d7aba97509e6fda5bc008bb1e0b2dd5",
              f"{BS_ROFORMER_RESURRECTION}/BS-Roformer-Resurrection.ckpt?download=true"),
        Asset(config.BS_ROFORMER_RESURRECTION_DIR / "BS-Roformer-Resurrection-Config.yaml",
              "79c65b6158c8e9236c9f02247cbb2fb6eb0007c42c47799e9de8e86f474556c6",
              f"{BS_ROFORMER_RESURRECTION}/BS-Roformer-Resurrection-Config.yaml?download=true"),
    ),
    "mel_band_roformer_kim": (
        Asset(config.MEL_ROFORMER_KIM_DIR / "MelBandRoformer.ckpt",
              "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
              f"{MEL_ROFORMER_KIM}/MelBandRoformer.ckpt?download=true"),
    ),
}
TARGET_EXTRACT = (
    Asset(config.CLASSIFIER_V2_MODEL, "a43ed3b3d0285d61b72d52b102ab5b0aae388e5e3e2dc88a26c0f56a108747a4"),
    Asset(config.WAVLM_SV_MODEL / "config.json", "c6ac8c0ce55b18d4612677931036fe5ce78093e87361c552a173f00a0bb07514",
          f"{WAVLM}/config.json?download=true"),
    Asset(config.WAVLM_SV_MODEL / "preprocessor_config.json",
          "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
          f"{WAVLM}/preprocessor_config.json?download=true"),
    Asset(config.WAVLM_SV_MODEL / "pytorch_model.bin",
          "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad",
          f"{WAVLM}/pytorch_model.bin?download=true"),
    Asset(config.WESPEAKER_MODEL, "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb",
          f"{HF}/onnx-community/wespeaker-voxceleb-resnet34-LM/resolve/6a61a1833ff2583aabeba044f5c8221f00b67ceb/onnx/model.onnx?download=true"),
)
SENSEVOICE_FILES = (
    Asset(config.SENSEVOICE_MODEL / "model.int8.onnx",
          "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
          f"{SENSEVOICE}/model.int8.onnx?download=true"),
    Asset(config.SENSEVOICE_MODEL / "tokens.txt", "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
          f"{SENSEVOICE}/tokens.txt?download=true"),
)
VAD = Snapshot(config.VAD_MODEL, "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
               "b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5",
               ("model.pt", "config.yaml", "configuration.json", "am.mvn"))
PARAFORMER = (
    Snapshot(config.PARAFORMER_MODEL, ASR_PRESETS["funasr_paraformer"]["model_id"],
             "5bba782a5e9196166233b9ab12ba04cadff9ef9212b4ff6153ed9290ff679025",
             ("model.pt", "config.yaml", "configuration.json", "am.mvn", "tokens.json", "seg_dict")),
    Snapshot(config.PUNC_MODEL, "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
             "a5818bb9d933805a916eebe41eb41648f7f9caad30b4bd59d56f3ca135421916",
             ("model.pt", "config.yaml", "configuration.json", "tokens.json")),
)


def asr_assets(name: str) -> tuple[Asset | Snapshot, ...]:
    if name == "none":
        return ()
    if name == "sensevoice_small":
        return SENSEVOICE_FILES
    if name == "funasr_paraformer":
        return PARAFORMER
    model_id = ASR_PRESETS[name]["model_id"]
    cache = Path(os.environ.get(f"VOICE_EXTRACT_{name.upper()}_CACHE") or config.WHISPER_CACHE_ROOT)
    directory = cache / ("models--" + model_id.replace("/", "--"))
    required = ("config.json", "preprocessor_config.json")
    if name == "kotoba_whisper_v2":
        required += ("tokenizer.json", "vocabulary.json")
    elif name == "anime_whisper":
        required += ("vocab.json", "merges.txt", "tokenizer_config.json")
    else:
        required += ("tokenizer.json",)
    return (Snapshot(directory, model_id, WHISPER_RELEASES[name][1], required, name),)


def verify(asset: Asset | Snapshot, *, quick: bool = False) -> None:
    weight = asset.path
    if isinstance(asset, Snapshot):
        root = resolve_whisper_snapshot(asset.whisper) if asset.whisper else asset.path
        if asset.whisper:
            weight = root / ("model.bin" if asset.whisper == "kotoba_whisper_v2" else "model.safetensors")
        else:
            weight = root / "model.pt"
        for name in asset.required:
            path = root / name
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"快照不完整：{path}")
            if not quick and path.suffix == ".json":
                try:
                    json.loads(path.read_text(encoding="utf-8-sig"))
                except ValueError as exc:
                    raise ValueError(f"无效 JSON：{path}") from exc
    if not weight.is_file() or weight.stat().st_size == 0:
        raise FileNotFoundError(f"文件不存在或为空：{weight}")
    if not quick:
        digest = hashlib.sha256()
        with weight.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != asset.sha256:
            raise ValueError(f"SHA-256 不匹配：{weight}")


def download_once(asset: Asset, url: str) -> None:
    destination = asset.path
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with urlopen(Request(url, headers={"User-Agent": "VoiceExtractor-Cloud/1"}), timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        last_report = time.monotonic()
        temporary = tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name + ".",
                                                suffix=".part", delete=False)
        part = Path(temporary.name)
        try:
            with temporary:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    temporary.write(block)
                    digest.update(block)
                    received += len(block)
                    if time.monotonic() - last_report >= 5:
                        percent = f" ({received / total:.0%})" if total else ""
                        print(f"  {destination.name}: {received / 2**20:.1f} MiB{percent}", flush=True)
                        last_report = time.monotonic()
            if total and total != received:
                raise OSError(f"传输不完整：{received}/{total} 字节")
            if digest.hexdigest() != asset.sha256:
                raise ValueError(f"SHA-256 不匹配：{destination.name}")
            part.replace(destination)
        finally:
            part.unlink(missing_ok=True)


def download_direct(asset: Asset, endpoints: tuple[str, ...]) -> None:
    if not asset.url:
        raise ValueError(f"随仓文件缺失或损坏，请从原仓库恢复：{asset.path}")
    urls = [host + asset.url[len(HF):] for host in endpoints] if asset.url.startswith(HF + "/") else [asset.url]
    for attempt in range(3):
        url = urls[min(attempt, len(urls) - 1)]
        try:
            download_once(asset, url)
            return
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise
            print(f"[重试] {urlsplit(url).hostname}: {exc}", file=sys.stderr)
            time.sleep(2 ** attempt)


def download_snapshot(asset: Snapshot, endpoints: tuple[str, ...]) -> None:
    if not asset.whisper:
        os.environ.setdefault("MODELSCOPE_CACHE", str(config.MODEL_ROOT / "modelscope_cache"))
        from modelscope import snapshot_download

        asset.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=asset.path.parent, prefix=asset.path.name + ".") as temporary:
            staging = Path(temporary)
            snapshot_download(asset.model_id, local_dir=str(staging), allow_patterns=list(asset.required))
            verify(replace(asset, path=staging))
            asset.path.mkdir(parents=True, exist_ok=True)
            for name in asset.required:
                (staging / name).replace(asset.path / name)
        return

    from huggingface_hub import snapshot_download

    for host in endpoints:
        try:
            snapshot_download(asset.model_id, cache_dir=str(asset.path.parent), endpoint=host,
                              revision=WHISPER_RELEASES[asset.whisper][0],
                              allow_patterns=list(WHISPER_FILES), token=False,
                              force_download=(asset.path / "snapshots").is_dir())
            verify(asset)
            return
        except Exception as exc:
            if host == endpoints[-1]:
                raise
            failed, retry = ("官方源", "镜像") if host == HF else ("镜像", "官方源")
            print(f"[回退] {asset.model_id} {failed}失败（{type(exc).__name__}），重试{retry}。", file=sys.stderr)


def is_overseas_notebook() -> bool:
    return bool(
        os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU")
        or os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or Path("/kaggle/input").is_dir()
        or Path("/content/sample_data").is_dir()
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="下载并校验声纹切人、目标提取和所选 ASR 模型")
    parser.add_argument("--asr", choices=(*WHISPER_RELEASES, "sensevoice_small", "funasr_paraformer", "none"),
                        default="whisper_turbo", help="默认 whisper_turbo，none 仅安装提取模型")
    parser.add_argument("--vocal-separator", choices=("uvr_hp2", *VOCAL_SEPARATOR_ASSETS, "all"),
                        default="uvr_hp2", help="默认下载 UVR5 HP2，可按需加装一个 Roformer 预设或用 all 下载全部")
    parser.add_argument("--no-target-extract", action="store_true", help="不安装定向提取模型")
    overseas = is_overseas_notebook()
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT") or (HF if overseas else HF_MIRROR))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="仅离线校验，不下载")
    modes.add_argument("--what-if", action="store_true", help="仅列出待补齐的模型和路径，不联网、不写盘")
    args = parser.parse_args()
    endpoint = args.hf_endpoint.rstrip("/")
    if not args.check and not args.what_if:
        parts = urlsplit(endpoint)
        if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.query or parts.fragment:
            parser.error("--hf-endpoint 应为不含凭据或查询参数的 HTTP(S) 地址")
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("HF_ENDPOINT", None)
    endpoints = (HF, HF_MIRROR) if overseas and endpoint == HF else tuple(dict.fromkeys((endpoint, HF)))
    assets = [*DIARIZE, VAD]
    for name, preset_assets in VOCAL_SEPARATOR_ASSETS.items():
        if args.vocal_separator in (name, "all"):
            assets.extend(preset_assets)
    if not args.no_target_extract:
        assets.extend(TARGET_EXTRACT)
    assets.extend(asr_assets(args.asr))
    failed = 0
    for asset in assets:
        source = asset.model_id if isinstance(asset, Snapshot) else asset.url or "随仓校验"
        try:
            try:
                verify(asset)
            except (OSError, ValueError):
                if args.what_if:
                    print(f"{source} -> {asset.path}")
                    continue
                if args.check:
                    raise
                print(f"[准备] {source} -> {asset.path}", flush=True)
                if isinstance(asset, Snapshot):
                    download_snapshot(asset, endpoints)
                else:
                    download_direct(asset, endpoints)
            if not args.what_if:
                print(f"[OK] {asset.path}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[失败] {asset.path}: {exc}", file=sys.stderr, flush=True)
    if failed:
        print(f"{failed} 项未通过，修复后重新运行即可跳过已校验文件。", file=sys.stderr)
        return 1
    if not args.what_if:
        print("所选模型均已通过完整性检查。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
