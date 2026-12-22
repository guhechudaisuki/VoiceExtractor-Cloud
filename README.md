# VoiceExtractor-Cloud

云端语音提取工具。跑完下载 `<批次名>.zip` 即可关机 / 释放算力，在本地 [VoiceExtractor 桌面版](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 解压审听导出。

## 选择你的云端平台

| 平台 | 适用场景 | 快捷入口 | 详细文档 |
| --- | --- | --- | --- |
| **AutoDL（国内推荐）** | 国内直连高速、按小时计费、模型已预装开机即跑 | [AutoDL.Art 一键镜像](https://www.autodl.art/i/guhechudaisuki/VoiceExtractor-Cloud/VoiceExtractor-Cloud) | [README_AutoDL.md](README_AutoDL.md) |
| **Google Colab** | 免费 T4 GPU、表单勾选免改代码、支持 Google Drive | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guhechudaisuki/VoiceExtractor-Cloud/blob/main/notebooks/colab.ipynb) | [README_Colab.md](README_Colab.md) |
| **Kaggle** | 每周免费 30 小时 GPU T4 x2、适合挂载私有 Dataset 批跑 | [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb) | [README_Kaggle.md](README_Kaggle.md) |

## 目录放法（三平台通用）

| 目录 / 文件 | 说明 |
| --- | --- |
| `audio/` | 待提取音视频（支持 mp4/mkv/wav/flac/opus/mp3/m4a 等，按自然顺序处理） |
| `ref/` | 留空 = 切分所有人物；直接放音频 = 提取该角色；按子目录分人（如 `ref/甲/`、`ref/乙/`）= 同时提取多角色 |
| `negative/` | 需排除的干扰角色音频（同样支持按子目录分人） |
| 字幕（可选） | 在 `audio/` 放同名或同前缀的 `.ass`/`.srt`/`.vtt` 会自动匹配；无外挂时自动读取 MKV/MP4 内封字幕 |

## 提取前检查素材

运行 `python run.py --dry-run` 可在启动推理前检查素材和资源。预检、正式提取和 `--resume` 都会检查主素材、参考和排除音频是否仍在写入、容器结构是否完整、能否读到音轨和有效时长。媒体错误会列出文件和原因，并以退出码 `2` 停止。主素材时长明显偏短只会告警。

检查可识别常见的 Ogg/Opus、WAV、MP4/M4A、FLAC 结构异常，无法发现所有截断。请对照原文件核对体积和时长。确认要处理有问题的文件时，可在本次命令中追加 `--allow-incomplete-media`，仍会打印问题。

## 下载回本地桌面版审听

1. 下载云端最终生成的 `<批次名>.zip` 后即可关机或释放运行时。
2. 在本地 [VoiceExtractor 桌面版](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 的 `output/` 下新建同名文件夹，将 ZIP **解压到该目录内**（确保目录内直接是 `batch_manifest.json`），打开桌面版即可零模型审听与导出。
