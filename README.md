# Lecture2PDF

把课程录播整理成可复习的 PDF。工具从本地视频提取课件页，保留原尺寸 PNG 和录像时间戳。南邮智慧课堂入口支持边下载边转换，并按实际授课时间自动生成分课 PDF 和带书签的整门课 PDF。

## 安装

Windows 需要 [Python 3.11 或 3.12](https://www.python.org/downloads/)。从 Releases 下载 ZIP 并解压，在解压目录打开 PowerShell，运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
```

脚本在当前项目创建 `.venv` 并安装依赖。使用 `-LocalOnly` 可跳过南邮下载依赖，使用 `-WithOCR` 可安装 RapidOCR，使用 `-RunTests` 可在安装后执行测试。如果有多个 Python，可用 `-Python "D:\path\to\python.exe"` 指定创建环境时使用的版本。

本地转换也可手动安装。在 Linux 上将后续命令里的 `.\.venv\Scripts\python.exe` 改成 `.venv/bin/python`。本版的安装脚本和课程整理在 Windows 上验证。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 转换本地录像

```powershell
.\.venv\Scripts\python.exe main.py .\recording.mp4 --output .\outputs\lesson --baselines B --auto-slides --config .\config\review-sensitive-stable-content.json
```

也可以传入录像目录批处理，使用 `--jobs 3` 并行转换。已生成的单节成果包括 `B/slides.pdf`、`B/images/` 和 `B/timestamps.csv`。课件证据不足时，保留候选页和状态供审核。短暂翻过的页面可能漏掉。合成录像可用 `--crop X Y W H` 传入视频源像素坐标。默认的 Baseline B 使用 CPU。

## 南邮智慧课堂

安装 [Google Chrome](https://www.google.com/chrome/)。运行下列命令后，在弹出的 Chrome 窗口正常登录，筛选一门课，然后回到终端确认。使用你有权限访问的课程录播。

```powershell
.\.venv\Scripts\python.exe njupt.py --pipeline --jobs 3 --output .\outputs\my-course
```

每门课使用独立输出目录。程序默认下载教师录屏，下载校验通过后进入转换队列。终端同时显示下载和 PDF 处理进度。已有完整录像和符合签名的转换成果可以复用。需要同时保留摄像头画面时加 `--include-camera`。

自动 PDF 由明确的课件页提供准入依据。课上切换窗口或短时展示桌面时，确认的课件仍可导出。有教学价值但暂时无法确认的页面也会保留，并通过 `pdf-quality.json` 与课程审核清单标记为 `needs_review`。PDF 已生成与页面待审核是两个独立状态。只有无法找到足够课件证据的录播才会保留候选页等候审核。

| 任务 | 命令选项 |
| --- | --- |
| 边下载边转换 | `--pipeline --jobs 3` |
| 只重试失败下载并继续转换 | `--pipeline --retry-failed` |
| 只转换现有录像 | `--convert-only --jobs 3` |
| 只整理已有成果 | `--organize-only` |

这些选项都配合同一门课的原 `--output` 使用。迁移过的批次可以先运行 `--organize-only`，它只读取既有转换产物，并可按已有帧号从本地录像补齐审核用 PNG。若需要补充旧版课次录制时间，可加 `--recordings-metadata <旧版 recordings.json>`。移动录像后，基于原绝对路径的转换签名可能需要重建。

### 审核文件夹

课程汇总位于所选输出目录的 `course-output` 下。每节课转换完成后会刷新总 PDF，合并时直接复制现有 PDF 的图像流。

| 文件或文件夹 | 内容 |
| --- | --- |
| `审核图片/` | 按课次、页序和时间命名的最终 PNG |
| `剔除候选/` | 去重、质检或稳定性筛选剔除的帧 |
| `待审核候选/` | 课件尚未确认的候选页 |
| `分课PDF/` | 按授课日期和开始时间排序的 PDF |
| `整门课程.pdf` | 按课次合并，每节课都有书签 |
| `图片与录像对应.csv` | 图片的源录像、帧号、时间戳及页面质量状态 |
| `课次目录.csv`、`未生成PDF.csv` | 总 PDF 起始页和未生成 PDF 的原因 |

缺课保留原课次编号。只有教室摄像头的课次默认跳过自动 PDF。待审核或失败原因可以从 CSV 查到。

## 开发和测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe main.py --help
.\.venv\Scripts\python.exe njupt.py --help
```

配置在 `config/`。默认只使用视觉筛选。A 使用 SSIM 和像素差，B 增加稳定性筛选和去重，C 可选 OCR。Windows 本机 OCR 需要安装对应识别语言，RapidOCR 可通过 `--ocr rapidocr` 选择。选帧和视频解码使用 CPU。

源码按 [MIT License](LICENSE) 发布。
