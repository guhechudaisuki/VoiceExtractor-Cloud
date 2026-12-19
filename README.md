# VoiceExtractor-Cloud

云端语音提取工具。跑完下载 `output/<批次名>.zip` 即可关机，在本地 [VoiceExtractor 桌面版](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 解压审听。

## 平台入口（三选一）

| 平台 | 适用场景 | 入口 |
| --- | --- | --- |
| **AutoDL（国内推荐）** | 国内直连高速、按小时计费、模型已预装开机即跑 | [AutoDL.Art 一键镜像](https://www.autodl.art/i/guhechudaisuki/VoiceExtractor-Cloud/VoiceExtractor-Cloud)（或社区镜像搜索 `VoiceExtractor-Cloud`） |
| **Google Colab** | 免费 T4 GPU、表单勾选免改代码、支持 Google Drive 持久化 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guhechudaisuki/VoiceExtractor-Cloud/blob/main/notebooks/colab.ipynb) |
| **Kaggle** | 每周免费 30 小时 GPU T4 x2、适合挂载私有 Dataset 批量跑 | [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb)（在 Kaggle 内通过 GitHub 导入） |

---

## 1. AutoDL 使用方法

```bash
cd /root/VoiceExtractor-Cloud
git pull --ff-only || true   # 自动拉取最新代码与 Bug 修复（保留预装模型）

# 1. 把待提取音视频上传到 audio/（多集大素材建议传到 /root/autodl-tmp/audio/）
# 2. 运行提取：
python run.py

# 多集大素材放在数据盘时：
python run.py --audio-dir /root/autodl-tmp/audio --output-dir /root/autodl-tmp/output
```

---

## 2. Google Colab 使用方法

1. 点击上方 **Open In Colab** 徽章直接打开 [`notebooks/colab.ipynb`](notebooks/colab.ipynb)。
2. 确认菜单「**代码执行程序 → 更改运行时类型 → 硬件加速器**」为 **T4 GPU**（笔记本已默认申请 GPU）。
3. 依次点击 4 个步骤左侧的 **▶** 运行按钮（勿直接点「全部运行」）：
   - **步骤 1**：自动拉取最新代码、创建隔离 Python 3.11 环境并下载所选模型（勾选 `use_google_drive` 可读写 Google Drive 并防止断连丢结果）。
   - **步骤 2**：通过浏览器上传素材（已放进 Google Drive 可跳过，或勾选 `skip_upload_only_list` 检查文件体积与时长）。
   - **步骤 3**：在表单中选择语种、模型等参数并开始提取。
   - **步骤 4**：一键下载生成的批次 ZIP。

> **大素材上传提速提示**：Colab 浏览器直传仅建议用于 **50 MB 以内**文件；整集 200+ MB 未压缩 WAV 不仅上传极慢，还可能被浏览器静默截断。强烈建议先在本地转为 `.opus` / `.m4a` / `.mp3`（128 kbps 立体声每集仅约 **20 MB**，缩小 12 倍且不影响分离/识别效果），或拖入左侧「文件」面板 / 使用 Google Drive。

---

## 3. Kaggle 使用方法

1. 在 [Kaggle Code](https://www.kaggle.com/code) 点击 **New Notebook** → 顶部菜单 **File → Import Notebook → GitHub**，输入 `guhechudaisuki/VoiceExtractor-Cloud` 导入 [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb)。
2. 在右侧面板确认 3 项配置：
   - **Settings → Accelerator**：选择 **`GPU T4 x2`**（推荐；避免选 P100 以免 Whisper FP16 回退）。
   - **Settings → Internet**：设为 **`On`**。
   - **Input → Add Input / Upload**：挂载包含素材的私有 Dataset（推荐放进 `audio/` + 可选 `ref/`、`negative/`，也支持直接在 Dataset 根目录平铺音视频）。
3. 按顺序运行 4 步即可：仓库、预装模型和中间缓存均存放在 `/kaggle/temp`，**不占用 `/kaggle/working` 的 20 GB 空间**，跑完后自动将最终 `<批次名>.zip` 导出到 `/kaggle/working/` 并生成下载链接。

---

## 下载回本地审听

1. 下载最后生成的 `<批次名>.zip` 后即可关机 / 释放运行时。
2. 在本地桌面版 `output/` 下新建同名文件夹并将 ZIP **解压到该目录内**（确保目录内直接是 `batch_manifest.json`），打开桌面版审听导出。

## 目录放法（三平台通用）

| 目录 / 文件 | 说明 |
| --- | --- |
| `audio/` | 待提取音视频（支持 mp4/mkv/wav/flac/opus/mp3/m4a 等，按自然顺序处理） |
| `ref/` | 留空 = 切分所有人物；直接放音频 = 提取该角色；按子目录分人（如 `ref/甲/`、`ref/乙/`）= 同时提取多角色 |
| `negative/` | 需排除的干扰角色音频（同样支持按子目录分人） |
| 字幕（可选） | 在 `audio/` 放同名或同前缀的 `.ass`/`.srt`/`.vtt` 会自动匹配；无外挂时自动读取 MKV/MP4 内封字幕 |

## 常用 CLI 命令（AutoDL / 终端）

```bash
python run.py --dry-run                                        # 预览输入与配置，不推理
python run.py --language ja                                    # 指定语种（auto/ja/zh/en/yue 等）
python run.py --no-stt                                         # 只切分，不转写
python run.py --no-diarize --language ja                       # 不分角色，直接切句转写
python run.py --all-speakers --sample-rate 48000               # 导出所有角色 + 48kHz 母带导出
python run.py --resume output/20261218_120000_batch_abcdef     # 断点续跑
python run.py --help                                           # 查看全部参数
```

### 切换识别模型（可选）

AutoDL 镜像默认已预装 `whisper_turbo`。如需其他模型，先下载再通过 `--asr-model` 指定（Colab / Kaggle 直接在步骤 1 与步骤 3 选择即可）：

```bash
python download_models.py --asr whisper_large_v3
python run.py --asr-model whisper_large_v3
```

可选值：`whisper_turbo`（默认）、`whisper_large_v3`、`whisper_small`、`anime_whisper`、`kotoba_whisper_v2`、`sensevoice_small`、`funasr_paraformer`。

### LLM 台词纠偏（可选）

```bash
export VOICE_EXTRACT_LLM_API_KEY="你的密钥"
python run.py --llm-correct --llm-base-url https://api.openai.com/v1 --llm-model gpt-4o-mini
```

（Colab 请在左侧「密钥」、Kaggle 请在 `Add-ons → Secrets` 中配置 `VOICE_EXTRACT_LLM_API_KEY`，勿在代码中写明文。）
