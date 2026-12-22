"""Quick local media checks shared by run.py and the cloud notebooks."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
from statistics import median
import subprocess
import time
from typing import BinaryIO, Sequence


@dataclass
class MediaCheckResult:
    path: Path
    size: int = 0
    duration: float | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class BatchCheckReport:
    results: list[MediaCheckResult]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for result in self.results:
            label = _media_label(result)
            self.errors.extend(f"{label}  {reason}" for reason in result.errors)
            self.warnings.extend(f"{label}  {reason}" for reason in result.warnings)

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)

    @property
    def by_path(self) -> dict[Path, MediaCheckResult]:
        return {result.path: result for result in self.results}


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "未知"
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    prefix = f"{hours:02d}:" if hours else ""
    return f"{prefix}{minutes:02d}:{seconds:02d}"


def _media_label(result: MediaCheckResult, name: str | Path | None = None) -> str:
    size = f"{result.size / 2**20:.2f} MiB" if result.size >= 1024**2 else f"{result.size:,} B"
    return f"{name or result.path}  {size}  时长 {format_duration(result.duration)}"


def format_media_result(result: MediaCheckResult, name: str | Path | None = None) -> str:
    """Render a notebook list entry, keeping each issue below the affected file."""
    lines = [f"  {_media_label(result, name)}"]
    lines.extend(f"    ❌ {reason}" for reason in result.errors)
    lines.extend(f"    ⚠️ {reason}" for reason in result.warnings)
    return "\n".join(lines)


def _snapshot(path: Path) -> tuple[int, int] | OSError:
    try:
        info = path.stat()
    except OSError as exc:
        return exc
    if not stat.S_ISREG(info.st_mode):
        return OSError("不是普通文件")
    return info.st_size, info.st_mtime_ns


_OGG_WINDOW = 131072  # Two maximum-size pages (65,307 bytes each) plus trailing tags.
_BOX_TYPES = {b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"pnot", b"uuid",
              b"styp", b"sidx", b"moof"}
_MAX_BLOCKS = 65536


def _ogg_page_at(tail: bytes, pos: int) -> tuple[int, int] | None:
    """Return the flags and exclusive end of a complete page at this offset."""
    if pos + 27 > len(tail) or not tail.startswith(b"OggS\x00", pos):
        return None
    flags = tail[pos + 5]
    if flags & 0xF8:
        return None
    body = pos + 27 + tail[pos + 26]
    if body > len(tail):
        return None
    end = body + sum(tail[pos + 27:body])
    return (flags, end) if end <= len(tail) else None


def _ogg_has_eos(stream: BinaryIO, size: int) -> bool:
    start = max(0, size - _OGG_WINDOW)
    stream.seek(start)
    tail = stream.read(size - start)
    aligned = start == 0
    pos = 0 if aligned else tail.find(b"OggS")
    while pos >= 0:
        page = _ogg_page_at(tail, pos)
        if page is not None:
            flags, end = page
            if len(tail) - end <= 256 and flags & 0x04:
                trailing = tail[end:]
                if len(trailing) >= 128 and trailing[-128:-125] == b"TAG":
                    trailing = trailing[:-128]  # ID3v1 text can itself contain "OggS".
                if b"OggS" not in trailing:
                    return True
            # Once aligned, the next page must start exactly at the current end.
            if aligned or tail.startswith(b"OggS\x00", end):
                aligned = True
                pos = end
                continue
        if aligned:
            return False
        # A window starting inside a packet can contain spurious capture patterns.
        pos = tail.find(b"OggS", pos + 1)
    return False


def _check_boxes(stream: BinaryIO, result: MediaCheckResult) -> None:
    offset = 0
    has_moov = False
    for _ in range(_MAX_BLOCKS):
        if offset == result.size:
            break
        stream.seek(offset)
        header = stream.read(8)
        if len(header) != 8:
            result.warnings.append("MP4/MOV 文件末尾不足一个 box 头，请核对文件是否完整")
            break
        length = int.from_bytes(header[:4], "big")
        kind = header[4:8]
        label = kind.decode("ascii", errors="replace")
        header_size = 8
        if length == 1:
            large = stream.read(8)
            if len(large) != 8:
                result.errors.append(f"MP4/MOV 的 {label!r} box 扩展长度字段残缺，文件疑似上传截断")
                return
            length = int.from_bytes(large, "big")
            header_size = 16
        elif length == 0:
            length = result.size - offset
        if length < header_size:
            result.errors.append(f"MP4/MOV 的 {label!r} box 长度 {length} 小于头部长度 {header_size}")
            return
        offset += length
        if offset > result.size:
            result.errors.append(
                f"MP4/MOV 的 {label!r} box 疑似上传截断，预期结束偏移 {offset:,} B，实际文件 {result.size:,} B"
            )
            return
        if kind == b"moov":
            has_moov = True
    else:
        if offset < result.size:
            result.warnings.append("MP4/MOV 顶层 box 过多，未能检查全部容器结构")
            return
    if not has_moov:
        result.errors.append("MP4/MOV 缺少 moov 索引头，文件疑似上传截断或未写完")


def _check_flac(stream: BinaryIO, result: MediaCheckResult) -> None:
    offset = 4
    has_streaminfo = False
    for _ in range(_MAX_BLOCKS):
        stream.seek(offset)
        header = stream.read(4)
        if len(header) != 4:
            result.errors.append("FLAC 元数据块头残缺，文件疑似上传截断")
            return
        length = int.from_bytes(header[1:], "big")
        offset += 4 + length
        if offset > result.size:
            result.errors.append(f"FLAC 元数据块越界，预期结束偏移 {offset:,} B，实际文件 {result.size:,} B")
            return
        if header[0] & 0x7F == 0 and length == 34:
            has_streaminfo = True
        if header[0] & 0x80:
            if not has_streaminfo:
                result.errors.append("FLAC 缺少有效的 STREAMINFO 元数据块（34 字节）")
            return
    result.warnings.append("FLAC 元数据块过多，未能检查全部元数据")


def _check_container(stream: BinaryIO, header: bytes, result: MediaCheckResult) -> None:
    if header.startswith(b"OggS"):
        if not _ogg_has_eos(stream, result.size):
            result.errors.append("Ogg/Opus 流缺少结束标记（EOS）或尾页残缺，文件疑似上传截断")
    elif header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        length = int.from_bytes(header[4:8], "little")
        if 0 < length < 0xFFFFFFFF and result.size < length + 8 - 4096:
            result.errors.append(f"WAV 头声明 {length + 8:,} B，实际 {result.size:,} B，文件疑似上传截断")
    elif header.startswith(b"fLaC"):
        _check_flac(stream, result)
    elif header[4:8] in _BOX_TYPES:
        _check_boxes(stream, result)


def _ffprobe_binary(explicit: str | Path | None) -> Path | None:
    candidates = [explicit, os.environ.get("VOICE_EXTRACT_FFPROBE")]
    ffmpeg = os.environ.get("VOICE_EXTRACT_FFMPEG")
    if ffmpeg:
        sibling = "ffprobe.exe" if os.name == "nt" or ffmpeg.lower().endswith(".exe") else "ffprobe"
        candidates.append(Path(ffmpeg).parent / sibling)
    for candidate in candidates:
        if candidate:
            path = Path(candidate).expanduser()
            if path.is_file() and os.access(path, os.X_OK):
                return path.absolute()
    system = shutil.which("ffprobe")
    return Path(system) if system else None


def _cli_path(path: Path) -> str:
    raw = os.path.abspath(path)
    if os.name != "nt" or len(raw) < 240 or raw.startswith(("\\\\?\\", "\\\\.\\")):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw[2:]
    return "\\\\?\\" + raw


_DAMAGE = re.compile(r"truncat|corrupt|invalid data|premature|end of file|\beof\b|incomplete|partial file", re.I)


def _positive_duration(value) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if seconds > 0 and math.isfinite(seconds) else None


def _probe(binary: Path, result: MediaCheckResult, header: bytes) -> None:
    path = _cli_path(result.path)
    try:
        proc = subprocess.run(
            [_cli_path(binary), "-v", "error", "-show_entries",
             "format=duration,size,format_name:stream=codec_type,duration", "-of", "json", path],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except subprocess.TimeoutExpired:
        result.errors.append("ffprobe 探测超时（10 秒），请检查文件是否可读或复制到本地后重试")
        return
    except OSError as exc:
        result.errors.append(f"无法运行 ffprobe：{exc}")
        return
    stderr = " ".join(proc.stderr.replace(path, "").split())
    detail = f"（ffprobe：{stderr[:240]}）" if stderr else ""
    if proc.returncode:
        reason = f"ffprobe 无法读取媒体（退出码 {proc.returncode}）"
        if result.path.suffix.lower() in {".mkv", ".webm"} and not header.startswith(b"\x1a\x45\xdf\xa3"):
            reason += "，Matroska/WebM 文件缺少 EBML 头"
        result.errors.append(reason + detail)
        return
    if _DAMAGE.search(stderr):
        result.warnings.append("ffprobe 提示文件可能截断或损坏，请核对" + detail)
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        result.errors.append("无法解析 ffprobe 返回的 JSON" + detail)
        return
    if not isinstance(data, dict) or not isinstance(data.get("streams", []), list):
        result.errors.append("ffprobe 返回的媒体信息格式异常" + detail)
        return
    audio = [s for s in data.get("streams", []) if isinstance(s, dict) and s.get("codec_type") == "audio"]
    container = data.get("format")
    if isinstance(container, dict):
        result.duration = _positive_duration(container.get("duration"))
    if not audio:
        result.errors.append("未检测到音频流，请确认文件包含音轨" + detail)
        return
    if result.duration is None:
        durations = (_positive_duration(s.get("duration")) for s in audio)
        result.duration = max((duration for duration in durations if duration is not None), default=None)
    if result.duration is None:
        result.errors.append("ffprobe 无法获取有效的媒体或音轨时长，文件可能未写完" + detail)


def _warn_short_media(results: list[MediaCheckResult], outlier_paths: Sequence[str | Path] | None) -> None:
    selected = {Path(p) for p in outlier_paths} if outlier_paths is not None else None
    group = [r for r in results if not r.errors and r.duration is not None
             and (selected is None or r.path in selected)]
    if len(group) < 3:
        return
    typical = median(r.duration for r in group)
    if typical < 120:
        return
    for result in group:
        if result.duration < typical * 0.60:
            result.warnings.append(
                f"时长 {format_duration(result.duration)} 显著短于同批中位数 {format_duration(typical)}，"
                "疑似上传截断或仅为片段，请核对"
            )


def check_media_files(
    paths: Sequence[Path], *, ffprobe_path: str | Path | None = None, check_stability: bool = True,
    stability_wait_seconds: float = 1.5, check_duration_outliers: bool = False,
    outlier_paths: Sequence[str | Path] | None = None,
) -> BatchCheckReport:
    """Check each distinct file once. Limit duration comparisons to outlier_paths when supplied."""
    results = [MediaCheckResult(path) for path in dict.fromkeys(map(Path, paths))]
    if not results:
        return BatchCheckReport(results)
    before = {r.path: _snapshot(r.path) for r in results}
    if check_stability:
        time.sleep(stability_wait_seconds)
        after = {r.path: _snapshot(r.path) for r in results}
    else:
        after = before
    binary = _ffprobe_binary(ffprobe_path)
    for result in results:
        path = result.path
        old, new = before[path], after[path]
        if not isinstance(new, OSError):
            result.size = new[0]
        if isinstance(old, OSError):
            result.errors.append(f"文件不存在或无法访问：{old}")
            continue
        if isinstance(new, OSError) or old != new:
            current = f"文件消失或无法访问（{new}）" if isinstance(new, OSError) else f"{new[0]:,} B"
            result.errors.append(
                f"文件仍在写入/上传中，请等待上传彻底完成后再运行（{old[0]:,} B → {current}，体积或修改时间变化）"
            )
            continue
        if result.size == 0:
            result.errors.append("空文件，疑似尚未写入或上传失败")
            continue
        try:
            with path.open("rb") as stream:
                header = stream.read(12)
                _check_container(stream, header, result)
        except OSError as exc:
            result.errors.append(f"无法读取文件：{exc}")
            continue
        if binary:
            _probe(binary, result, header)
        else:
            result.warnings.append("未找到可执行的 ffprobe，已跳过音轨与时长探测")
    if check_duration_outliers:
        _warn_short_media(results, outlier_paths)
    return BatchCheckReport(results)
