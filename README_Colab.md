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
   - 主素材请平铺在 `audio/` 根目录，子目录内的文件不会参与提取。`ref/` 和 `negative/` 只读取根目录及下一级角色目录中的音频。
   - 已通过 Google Drive 放好素材时，勾选 `skip_upload_only_list` 运行即可。清单会显示主素材、参考和排除音频的体积、时长，并标出 ❌ 错误和 ⚠️ 告警。请与原文件核对。
   - 步骤 2 和 3 都会检查文件是否仍在写入、音轨和时长能否读取，以及常见容器结构异常，包括 `.opus` / `.ogg` 缺少结束页、`.wav` 实际体积小于头部声明值、`.mp4` / `.m4a` 数据块截断或缺少索引、`.flac` 元数据残缺。检查不能覆盖所有截断。
   - 至少有 3 个通过检查的主素材、且时长中位数达到 2 分钟时，短于中位数 60% 的文件只会告警。参考和排除音频不参与比较。
   - 使用浏览器直传时，按 `upload_target`（`audio` / `ref` / `negative`）分别上传。**注意：`role_subdir` 不是文件名**，上传 `audio` 时必须留空；仅在上传 `ref` 或 `negative` 且按多角色分子目录时填写角色名（如 `主角A`）。
3. **步骤 3 · 配置并开始提取**
   - `asr_model` 保持与步骤 1 一致，按需设置 `language`、`sample_rate`、`threshold`、`all_speakers`、`no_stt` 等参数，点 ▶ 运行。**预设模型会自动匹配推理引擎**，如 `whisper_*` → Faster-Whisper、`sensevoice_small` → SenseVoice ONNX、`funasr_paraformer` → FunASR、`anime_whisper` → Faster-Whisper（自动转换 CTranslate2）。Transformers 仅用于自定义的本地非 Whisper Hugging Face 模型目录。
   - 如需开启 LLM 台词纠偏：在 Colab 左侧边栏「**密钥**（钥匙图标）」新建 `VOICE_EXTRACT_LLM_API_KEY` 并授权给当前笔记本，再勾选 `llm_correct` 并填写 `llm_base_url` 与 `llm_model`（请勿在代码里写明文密钥）。
   - 续跑时在 `resume_batch_dir` 填写原批次目录或批次名。原批次启用纠偏时无需重新勾选，只需填写原服务地址、模型名并授权密钥。原批次使用远程 ASR 时，在 `extra_args` 填写 `--asr-api-base-url 服务地址 --asr-api-model 模型名`，并在「密钥」中授权 `VOICE_EXTRACT_ASR_API_KEY`。
   - 首次可勾选 `dry_run` 检查素材和资源，不会打包或下载。缺少 FFmpeg 或模型时预检返回退出码 `1`。预检、正式提取和续跑遇到 ❌ 媒体错误都会在推理前停止（退出码 `2`）。确认要处理有问题的文件时，可在 `extra_args` 填写 `--allow-incomplete-media`，仍会打印问题。正式提取前记得取消勾选 `dry_run`。
   - `auto_download` 默认勾选。提取成功后会显示 ZIP 的路径和大小，并调用与步骤 4 相同的浏览器下载功能（`files.download`），立即下载**本次生成的 ZIP**。取消勾选只会关闭自动下载，ZIP 仍保存在 `output/`。
4. **步骤 4 · 列出结果并下载最新 ZIP**
   - 随时单独运行本步即可列出 `output/` 下的全部 ZIP，并下载最近修改的一份。若自动下载被拦截或中断，直接重跑本步即可补下，无需重新提取。
   - 需要其他批次时，可从左侧「文件」面板下载。启用 Google Drive 后，也可直接从 Drive 工作区的 `output/` 下载。

## 3. 常见问题与避坑（重要）

- **免费版弹窗「这是免费层级禁止执行的代码」并断开连接**：
  - Google Colab 免费层级（尤其是新账号或共享代理 IP）会对包含语音模型仓库名称的日志触发自动风控误杀（误判为 WebUI / 内网穿透）。
  - 本工具是纯命令行批处理，不包含 WebUI 或内网穿透：遇到时可点击弹窗内的「**提出申诉**」，或直接改用无此风控限制的 [**Kaggle 免费 GPU（每周 30 小时 T4 x2）**](README_Kaggle.md) / [**AutoDL 一键部署**](README_AutoDL.md)。
- **大文件上传提速与防截断**：
  - **单文件超过 50 MB 或一次上传多集，强烈建议优先使用 Google Drive。** 在步骤 1 保持勾选 `use_google_drive`，将文件上传到 Drive 工作区的对应目录，等同步完成后再运行步骤 2。
  - Colab 左侧「文件」面板并发上传多集时容易在后台静默断流。即使文件名已经出现、开头能播放，后半段也可能缺失。**务必等所有上传进度圆圈彻底消失**，再运行步骤 2 核对体积和时长，确认无误后运行步骤 3。
  - 发现截断时，先确认本地原件完整，删除云端残缺副本后通过 Google Drive 重传。需要节省带宽时，可先转为 `.opus` / `.m4a` / `.mp3`（128 kbps 立体声，24 分钟约 23 MB）。

## 4. 下载回本地审听

在本地 [VoiceExtractor 桌面版](https://github.com/guhechudaisuki/-Voice-Extractor/releases/latest) 的 `output/` 下新建同名文件夹，将下载的 `<批次名>.zip` **解压到该目录内**（确保目录内直接是 `batch_manifest.json`），打开桌面版即可零模型审听导出。
