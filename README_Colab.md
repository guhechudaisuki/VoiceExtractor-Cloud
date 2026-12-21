# VoiceExtractor-Cloud · Google Colab 使用指南

> 返回总览：[README.md](README.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/guhechudaisuki/VoiceExtractor-Cloud/blob/main/notebooks/colab.ipynb)

点击上方按钮直接打开 [`notebooks/colab.ipynb`](notebooks/colab.ipynb)，全程表单勾选操作，无需手改代码。

## 1. 运行前检查

1. 确认顶部菜单「**代码执行程序 → 更改运行时类型 → 硬件加速器**」已设为 **T4 GPU**（或 L4/A100，笔记本已默认配置自动申请 GPU）。
2. **不要点「全部运行」**，依次点击步骤 1 至 3 左侧的 **▶** 按钮，按需单独运行步骤 4（弹窗提示「并非由 Google 编写」时点「仍然运行」）。

> **过夜挂机**建议在步骤 1 保持勾选 `use_google_drive` 并完成授权。已写入 Drive 的 ZIP 在运行时回收后仍可下载。若还想自动保存到本地，请允许 Colab 自动下载，关闭浏览器的「下载前询问保存位置」，并保持页面连接。浏览器断连或拦截下载时，仍可从 Drive 取回已生成的 ZIP。

## 2. 四步操作流程

1. **步骤 1 · 安装环境与模型**
   - 选择需要的识别模型（默认 `whisper_turbo`，只切分不转写可选 `none`）。
   - 默认勾选 `use_google_drive`，挂载后会在 `MyDrive/VoiceExtractor/` 自动建立 `audio/`、`ref/`、`negative/`、`output/`。取消勾选后使用临时磁盘，务必等下载完成再断开运行时。
   - 首次运行会自动用 `uv` 建立隔离的 Python 3.11 环境（兼容 Colab 的 Python 3.13 运行时）并高速拉取官方源模型，约需 1.5~2.5 分钟；同一运行时内重跑会自动跳过依赖重装。
2. **步骤 2 · 上传 / 检查素材**
   - 已通过 Google Drive 放好素材时，直接勾选 `skip_upload_only_list` 运行即可核对已就绪文件清单（含实际体积、时长及 WAV 截断自动告警）。
   - 使用浏览器直传时，按 `upload_target`（`audio` / `ref` / `negative`）分别上传。**注意：`role_subdir` 不是文件名**，上传 `audio` 时必须留空；仅在上传 `ref` 或 `negative` 且按多角色分子目录时填写角色名（如 `主角A`）。
3. **步骤 3 · 配置并开始提取**
   - `asr_model` 保持与步骤 1 一致，按需设置 `language`、`sample_rate`、`threshold`、`all_speakers`、`no_stt` 等参数，点 ▶ 运行。**无需单独选择推理引擎**，程序会按所选模型自动匹配对应引擎（如 `whisper_*` → Whisper CTranslate2、`sensevoice_small` → SenseVoice ONNX、`funasr_paraformer` → FunASR、`anime_whisper` → Transformers）。
   - 如需开启 LLM 台词纠偏：在 Colab 左侧边栏「**密钥**（钥匙图标）」新建 `VOICE_EXTRACT_LLM_API_KEY` 并授权给当前笔记本，再勾选 `llm_correct` 并填写 `llm_base_url` 与 `llm_model`（请勿在代码里写明文密钥）。
   - 首次可勾选 `dry_run` 检查素材和资源。检查时不会打包或下载，正式提取前记得取消勾选。
   - `auto_download` 默认勾选。提取成功后会显示 ZIP 的路径和大小，并调用与步骤 4 相同的浏览器下载功能（`files.download`），立即下载**本次生成的 ZIP**。取消勾选只会关闭自动下载，ZIP 仍保存在 `output/`。
4. **步骤 4 · 列出结果并下载最新 ZIP**
   - 随时单独运行本步即可列出 `output/` 下的全部 ZIP，并下载最近修改的一份。若自动下载被拦截或中断，直接重跑本步即可补下，无需重新提取。
   - 需要其他批次时，可从左侧「文件」面板下载。启用 Google Drive 后，也可直接从 Drive 工作区的 `output/` 下载。

## 3. 常见问题与避坑（重要）

- **免费版弹窗「这是免费层级禁止执行的代码」并断开连接**：
  - Google Colab 免费层级（尤其是新账号或共享代理 IP）会对包含语音模型仓库名称的日志触发自动风控误杀（误判为 WebUI / 内网穿透）。
  - 本工具是纯命令行批处理，不包含 WebUI 或内网穿透：遇到时可点击弹窗内的「**提出申诉**」，或直接改用无此风控限制的 [**Kaggle 免费 GPU（每周 30 小时 T4 x2）**](README_Kaggle.md) / [**AutoDL 社区镜像**](README_AutoDL.md)。
- **大文件上传提速与防截断**：
  - Colab 浏览器直传（`files.upload()`）仅建议用于 **50 MB 以内**的文件；整集 200+ MB 无损 WAV 不仅上传极慢，还可能被浏览器静默截断（步骤 2 会自动检测并标红告警）。
  - **推荐做法**：上传前先将整集音视频转为 **`.opus` / `.m4a` / `.mp3`（128 kbps 立体声）**，24 分钟一集体积可从 **260 MB 降至约 20 MB（缩小 12 倍）**，通常 1 分钟内即可传完，且不影响人声分离、声纹切人或字幕识别效果。
  - 多集大素材也可以直接拖进 Colab 左侧「文件」面板的 `/content/VoiceExtractor-Cloud/audio/`，或通过 Google Drive 同步。

## 4. 下载回本地审听

在本地 [VoiceExtractor 桌面版](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 的 `output/` 下新建同名文件夹，将下载的 `<批次名>.zip` **解压到该目录内**（确保目录内直接是 `batch_manifest.json`），打开桌面版即可零模型审听导出。
