# VoiceExtractor-Cloud · Kaggle 使用指南

> 返回总览：[README.md](README.md)

Kaggle 绑定手机号验证后每周提供 **30 小时免费 GPU（T4 x2）**，单次会话最长可连续运行 12 小时，适合通过私有 Dataset 批量挂载多集素材提取。

## 1. 导入 Notebook

1. 打开 [Kaggle Code](https://www.kaggle.com/code)，点击 **New Notebook**。
2. 点击顶部菜单 **File → Import Notebook → GitHub**，输入仓库地址 `guhechudaisuki/VoiceExtractor-Cloud`，选择并导入 [`notebooks/kaggle.ipynb`](notebooks/kaggle.ipynb)（或先下载仓库里的 `notebooks/kaggle.ipynb` 后通过 Upload 导入）。

## 2. 运行前必开 3 项设置（右侧面板）

1. **Settings → Accelerator**：选择 **`GPU T4 x2`**（推荐；避免选择 P100，P100 不支持 Whisper FP16 加速可能导致回退）。
2. **Settings → Internet**：必须设为 **`On`**（否则无法克隆代码、安装依赖和下载模型）。
3. **Input → Add Input / Upload**：挂载包含待提取音视频的私有 Dataset。

### Dataset 目录放法

支持以下两种常见结构（步骤 2 会自动识别，也兼容新版 `/kaggle/input/datasets/<用户名>/<数据集名>` 路径）：

- **标准结构（推荐）**：Dataset 内建 `audio/`（放音视频及可选同名字幕），可选 `ref/`（角色参考音频，支持子目录分角色）、`negative/`（排除音频）。
- **平铺结构**：直接在 Dataset 根目录放音视频文件（步骤 2 自动识别为 `audio_dir`，并自动探测同级 `ref/`、`negative/`）。

> **上传提速提示**：建议先将整集无损 WAV 转为 **`.opus` / `.m4a` / `.mp3`（128 kbps 立体声）** 再建私有 Dataset，每集体积可从 260 MB 降至约 **20 MB**（13 集总计仅约 280 MB），上传快 10 倍以上且不影响分离/识别效果。

## 3. 三步操作流程

> **过夜挂机**建议先配置好三步，设置 `RUN_MODE = "extract_and_download"` 和 `DRY_RUN = False`，再点右上角 **Save Version → Save & Run All**。Kaggle 会在新会话中从头执行整个 Notebook，成功后可直接从该版本的 **Output** 下载 ZIP。请在开始提取前提交后台任务，以免重复运行。

1. **步骤 1 · 准备环境与模型**
   - 按需修改顶部 `ASR_MODEL`（默认 `whisper_turbo`），运行本步。
   - 仓库、约 3.9 GB 默认模型与中间缓存全部自动安装在 **`/kaggle/temp`**（不可用时回退 `/tmp`），**不占用 `/kaggle/working` 的 20 GB 输出配额**。
2. **步骤 2 · 自动发现素材**
   - 默认留空 `DATASET_DIR` 自动扫描 `/kaggle/input`；同时挂载了多个 Dataset 时，将 `DATASET_DIR` 改为目标路径（如 `"/kaggle/input/my-anime"`），也可分别覆盖 `AUDIO_DIR` / `REF_DIR` / `NEGATIVE_DIR`。
   - 核对打印出来的音视频、参考音频、排除音频与外挂字幕清单。
3. **步骤 3 · 提取并生成下载链接**
   - 按需修改顶部参数（`LANGUAGE`、`ASR_MODEL`、`SAMPLE_RATE`、`THRESHOLD`、`ALL_SPEAKERS`、`NO_STT` 等）。
   - 如需开启 LLM 台词纠偏：在顶部菜单 **Add-ons → Secrets** 新增 `VOICE_EXTRACT_LLM_API_KEY` 并授权给当前 Notebook，再设 `LLM_CORRECT = True` 并填好 `LLM_BASE_URL`、`LLM_MODEL`。
   - 首次可在默认模式下设 `DRY_RUN = True` 检查素材和资源，此时不会生成 ZIP。正式提取前改回 `False`。
   - 默认使用 `RUN_MODE = "extract_and_download"`。提取完成后，Notebook 会将本次 ZIP 复制到 `/kaggle/working/`，校验大小后再改为正式文件名。步骤 3 随即列出全部 ZIP 的下载链接，最新在前，**【本次】**标出刚导出的文件。可直接点击链接，也可从右侧 **Output → `/kaggle/working`** 下载。
   - 若需重新显示链接，在同一会话中设 `RUN_MODE = "download_only"` 并重跑步骤 3。此时只列出已导出的 ZIP，跳过提取。再次提取前请改回 `RUN_MODE = "extract_and_download"`。
   - 使用交互会话时，下载完成后点击右上角电源图标 **Stop Session** 停止会话，避免空耗每周 GPU 额度。

## 4. 下载回本地审听

在本地 [VoiceExtractor 桌面版](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 的 `output/` 下新建同名文件夹，将下载的 `<批次名>.zip` **解压到该目录内**（确保目录内直接是 `batch_manifest.json`），打开桌面版即可零模型审听导出。
