# VoiceExtractor-Cloud · AutoDL 使用指南

> 返回总览：[README.md](README.md)

**AutoDL 一键云端镜像**：[AutoDL.Art / VoiceExtractor-Cloud](https://www.autodl.art/i/guhechudaisuki/VoiceExtractor-Cloud/VoiceExtractor-Cloud)（或在 AutoDL 创建实例 →「社区镜像」直接搜索 `VoiceExtractor-Cloud`）

镜像内已预装 Python 环境、全部声纹切分/提取依赖及默认 `whisper_turbo` 模型，开机即跑。

## 1. 快速开始

```bash
cd /root/VoiceExtractor-Cloud
git pull --ff-only || true   # 自动拉取最新代码与 Bug 修复（保留预装模型）

# 1. 把待提取音视频上传到 audio/（多集大素材建议传到 /root/autodl-tmp/audio/）
# 2. 运行提取：
python run.py

# 多集大素材放在数据盘时：
python run.py --audio-dir /root/autodl-tmp/audio --output-dir /root/autodl-tmp/output
```

> 从系统盘镜像运行时，临时中间缓存会自动重定向到 `/root/autodl-tmp/voice_extractor_work`，避免撑满 30 GB 系统盘。

## 2. 目录放法

| 目录 / 文件 | 说明 |
| --- | --- |
| `audio/` | 待提取音视频（支持 mp4/mkv/wav/flac/opus/mp3/m4a 等，按自然顺序处理） |
| `ref/` | 留空 = 切分所有人物；直接放音频 = 提取该角色；按子目录分人（如 `ref/甲/`、`ref/乙/`）= 同时提取多角色 |
| `negative/` | 需排除的干扰角色音频（同样支持按子目录分人） |
| 字幕（可选） | 在 `audio/` 放同名或同前缀的 `.ass`/`.srt`/`.vtt` 会自动匹配；无外挂时自动读取 MKV/MP4 内封字幕 |

## 3. 常用命令

```bash
python run.py --dry-run                                        # 预览输入与配置，不推理
python run.py --language ja                                    # 指定语种（auto/ja/zh/en/yue 等）
python run.py --no-stt                                         # 只切分，不转写
python run.py --no-diarize --language ja                       # 不分角色，直接切句转写
python run.py --all-speakers --sample-rate 48000               # 导出所有角色 + 48kHz 母带导出
python run.py --resume output/20261218_120000_batch_abcdef     # 断点续跑
python run.py --help                                           # 查看全部参数
```

## 4. 切换识别模型（可选）

默认已预装 `whisper_turbo`。如需其他模型，先下载再通过 `--asr-model` 指定：

```bash
python download_models.py --asr whisper_large_v3
python run.py --asr-model whisper_large_v3
```

可选值：`whisper_turbo`（默认）、`whisper_large_v3`、`whisper_small`、`anime_whisper`、`kotoba_whisper_v2`、`sensevoice_small`、`funasr_paraformer`。

## 5. LLM 台词纠偏（可选）

```bash
export VOICE_EXTRACT_LLM_API_KEY="你的密钥"
python run.py --llm-correct --llm-base-url https://api.openai.com/v1 --llm-model gpt-4o-mini
```

## 6. 下载回本地审听

1. 下载终端最后提示的 `output/<批次名>.zip` 后即可关机停止计费。
2. 在本地 [VoiceExtractor 桌面版](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 的 `output/` 下新建同名文件夹并将 ZIP **解压到该目录内**（确保目录内直接是 `batch_manifest.json`），打开桌面版审听导出。
