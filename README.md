# VoiceExtractor-Cloud

把 GPU 时间花在提取上，不花在听音上。云端用一条命令完成人声分离、声纹切人、目标角色提取和转写，不启动 WebUI。下载 `output/<批次名>.zip` 后即可关机，在 Windows 的 [VoiceExtractor 桌面零模型审听工作台](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 慢慢审听、精修、导出，本地不用装模型或继续付 GPU 租金。短素材可能几分钟就能跑完，实际耗时取决于片长、显卡和所选功能。

## 使用社区/分享镜像开机后（10 秒即用）

在终端执行 `cd /root/VoiceExtractor-Cloud`，把素材上传到项目的 `audio/`，然后运行 `python run.py`。无需重新安装或复制约 3 GB 的预装模型。

中间 WAV 缓存默认写入数据盘 `/root/autodl-tmp/voice_extractor_work`，可用 `python run.py --dry-run` 查看实际路径。多集番剧建议把素材也上传到 `/root/autodl-tmp/audio/`，改用以下命令，让输出和 ZIP 一起放到数据盘：

```bash
python run.py --audio-dir /root/autodl-tmp/audio --output-dir /root/autodl-tmp/output
```

## AutoDL 自行部署（三步上手）

**1. 部署。** 选择预装匹配的 PyTorch、torchaudio 和 CUDA 11/12 的 Linux GPU 镜像，推荐 Python 3.11、CUDA 12.8；RTX 50 系列必须选支持 `sm_120` 的镜像。打开终端粘贴：

```bash
cd /root/autodl-tmp && git clone https://github.com/guhechudaisuki/VoiceExtractor-Cloud.git && cd VoiceExtractor-Cloud && bash setup.sh
```

脚本保留预装 PyTorch，安装 FFmpeg、适配的 GPU 运行库和默认模型，下载时校验完整性。首次部署可以用无卡模式，正式提取要有卡。请把仓库放在数据盘，预留素材、缓存和 ZIP 的空间。CUDA 11 镜像的 Whisper 还需要支持 CUDA 12 的宿主机驱动；脚本将兼容库单独安装在 `.cuda11/`。

**2. 上传并提取。** 把素材上传到 `/root/autodl-tmp/VoiceExtractor-Cloud/audio/`。不准备参考音频也能跑。仍在上一步的终端执行：

```bash
python run.py
```

**3. 下载再关机。** 下载终端最后显示的 `output/<批次名>.zip`。在本地桌面版的 `output/` 中新建同名文件夹，**解压到该文件夹内**，例如 `output/20261218_120000_batch_abcdef/batch_manifest.json`。不要多套一层文件夹。确认 ZIP 已下载完整再关机；若需回看源视频，请保留原素材，ZIP 不含整集原片或训练缓存。

## 目录怎么放

| 放法 | 结果 |
| --- | --- |
| `audio/第2集.mkv`、`audio/第10集.mp4`、`audio/访谈.wav` | 只扫描顶层，按自然顺序处理，忽略隐藏文件和非媒体文件 |
| `ref/` 留空 | 自动切分并导出所有人物 |
| `ref/01.wav`、`ref/02.flac` | 当作同一人物的多段参考，只提取此人 |
| `ref/甲/01.wav`、`ref/乙/01.wav` | 每个有音频的一级子目录对应一人；顶层散放音频另归为「主角色」 |
| `negative/路人甲/1.wav`、`negative/路人乙/2.wav` | 每个目录排除一人；顶层音频合并为另一组 |
| `audio/第2集.ass`、`audio/第10集.ja.srt` | 自动匹配同名或同前缀的 ASS、SSA、SRT、VTT；没有外挂时尝试 MKV、MP4 等内封文本字幕 |

参考音频尽量选只有一个人、背景安静的清晰对白。加 `--all-speakers` 可在提取指定角色的同时保留其他人。`--target`、`--ref`、`--exclude-role` 都可重复，分别替代对应目录的扫描；同一次 `--exclude-role` 后面的文件属于同一人。`--no-subtitles` 只关自动匹配，手动绑定仍有效。

## 常用命令

以下命令在仓库目录运行，每行是一个独立示例。首次使用可先看预览，确认输入和角色组，再正式提取。

```bash
python run.py --dry-run
python run.py --language ja
python run.py --language zh
python run.py --language yue
python run.py --no-stt
python run.py --no-diarize --language ja
python run.py --sample-rate 48000 --video-clips
python run.py --all-speakers --all-sentences --branch-validation
python run.py --target audio/第2集.mkv --ref ref/01.wav --subtitle audio/第2集.mkv audio/译文.srt
python run.py --resume output/20261218_120000_batch_abcdef
python run.py --help
```

`--no-stt` 不转写，`--no-diarize` 不区分人物。默认导出 16 kHz；高采样率按母带路径导出片段，不会凭空恢复源文件已丢失的频率。默认清理中间工作文件，`--keep-work` 可保留。`--resume` 指定云端含 `batch_state.json` 的原批次目录，自动沿用原有输入、顺序和提取选项，从未完成的素材继续；不要移动或替换原文件。使用 API 的批次需再次提供接口地址、模型和密钥。自定义 `--batch-id` 必须使用 `YYYYMMDD_HHMMSS_batch_` 加 6 位小写十六进制字符。

## 模型与接口

默认安装 **UVR5 + FSMN-VAD + 声纹切人和重叠/歌声检测 + 定向提取 + Whisper large-v3-turbo**。Whisper 支持自动检测和 100 种语种码。首次运行会把 Whisper 转为本地 CTranslate2 缓存，后续复用。运行时默认离线；安装脚本优先使用 HF 镜像，失败后尝试官方源。

```bash
python download_models.py --what-if
python download_models.py --check
python download_models.py --asr whisper_small
python run.py --asr-model whisper_small
```

`--asr` 和 `--asr-model` 可选 `whisper_turbo`（默认）、`whisper_large_v3`、`whisper_small`、`anime_whisper`、`kotoba_whisper_v2`、`sensevoice_small`、`funasr_paraformer`。下载其他模型不会改变运行默认值。`--check` 只在本地校验，缺项时返回非零；校验非默认套装请带上相同下载选项。网络受限时可用 `--hf-endpoint` 或 `HF_ENDPOINT` 指定镜像。若只做全角色切分，可用 `bash setup.sh --asr none --no-target-extract` 并运行 `python run.py --no-stt`。

**可选：兼容 OpenAI 的 ASR / LLM。** 下列示例在 Bash 中隐藏输入密钥，不写进命令历史。请按服务商实际地址和模型名替换；远程 ASR 会上传语音片段，LLM 纠偏会发送文本和相关字幕上下文，仅使用你信任的服务。

```bash
read -rsp 'ASR Key: ' VOICE_EXTRACT_ASR_API_KEY; echo; export VOICE_EXTRACT_ASR_API_KEY
python run.py --asr-engine openai_api --asr-api-base-url https://api.openai.com/v1 --asr-api-model whisper-1
unset VOICE_EXTRACT_ASR_API_KEY
```

```bash
read -rsp 'LLM Key: ' VOICE_EXTRACT_LLM_API_KEY; echo; export VOICE_EXTRACT_LLM_API_KEY
python run.py --llm-correct --llm-base-url https://api.openai.com/v1 --llm-model gpt-4o-mini
unset VOICE_EXTRACT_LLM_API_KEY
```

## 制作 AutoDL 社区镜像

[保存镜像](https://api.autodl.com/docs/image/) 只保存系统盘，**不会打包 `/root/autodl-tmp` 数据盘**。请用干净实例，确认系统盘空间足够、模型许可允许再分发，并确保没有私有素材、密钥或登录凭据。仅制作镜像时有意安装到系统盘，此时脚本的空间提醒是预期行为：

```bash
cd /root && git clone https://github.com/guhechudaisuki/VoiceExtractor-Cloud.git
cd /root/VoiceExtractor-Cloud && bash setup.sh
du -sh /root/VoiceExtractor-Cloud && df -h /root
```

安装成功后关机，在控制台选择「更多操作 → 保存镜像」。在镜像页按平台权限共享或提交社区发布，发布后再分发开机链接。新实例开机后按文首的社区镜像指引直接运行即可。

维护者：`python scripts/sync_from_desktop.py` 从相邻 `../repo` 与 `../../resource/dependencies` 单向同步同源代码和两个小文件，自动重新应用跨平台探测适配；不下载权重，不触碰用户目录。
