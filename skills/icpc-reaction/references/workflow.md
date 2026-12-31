# 从录像到角色版 Reaction

下列命令在技能目录运行。这里的 `work` 和 `runs` 可以换为工作区绝对路径。已安装技能时从项目目录调用脚本的绝对路径，不把个人素材写入技能安装位置。

## 选路线

| 现有输入 | 接下来做什么 | 是否需要推理 |
|---|---|---|
| 只想看上海站 | 打开仓库里的 `examples/Shanghai-Case/final.mp4` | 否 |
| 摄像头镜头已经选定 | 直接看末节，把镜头贴回整片 | 否 |
| 有原片、身份图和已出结果 | `prepare` 后用 `replay` 回测 | 否 |
| 自己的录像和角色图 | 准备身份图或框选人物，短片审查后再生成 | 跟踪或生成需要 |
| 缺角色图或显卡 | 整理分镜，先完成母版和输入清单 | 以上准备不需要 |

## 运行环境

本地工具用 Python 3.10+、NumPy、OpenCV 及包含 libx264、FFV1、AAC 的 FFmpeg。使用独立 Python 环境。如果 PowerShell 管道中的中文乱码，设置 `$env:PYTHONIOENCODING="utf-8"`。安装 FFmpeg 并加到 PATH，或将环境变量 `FFMPEG` 设为可执行文件的完整路径。无桌面环境可只安装 numpy 和 opencv-python-headless，使用手填框或预制掩码。避免同时装两种 OpenCV。

```bash
python -m pip install -r scripts/requirements.txt
python scripts/reaction.py --help
python scripts/reaction.py probe work/shot.mp4
```

生成时另备 [ComfyUI 0.48.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0) 或已核对兼容的服务、PyTorch GPU 环境及[权重](models.md)。把文件放到服务能读到的模型目录，按该版本安装说明配置依赖。从 ComfyUI 根目录启动 `python main.py --listen 127.0.0.1 --port 8188`。下面的 `/path/to/ComfyUI` 换成同机根目录。API 工具与服务使用同一份 input、output 目录。只做离线回放无需安装 ComfyUI、PyTorch 或权重。

## 选片并整理输入

先用一小段有动作的固定机位片段。建议同时有简单姿态和一次难点，如抬手或半身入场。先定母版时间线，记录 AC 提示音和动作的对应时刻。若原片帧率可变，先导出恒定帧率的剪辑母版，再标时间和掩码。例片是 1080×1920 的 30 fps 竖屏，只处理摄像头框。直接把整幅竖屏缩成 16:9 会扭曲人物和字幕。

将 `assets/shot.json` 复制到工作目录 `work/`。同目录放入 `shot.mp4` 和单人参考图。示例假设双人，按实况增删，支持 1 到 3 人。模板的路径和数值仅作占位。明确角色素材的使用范围，特别是含真人、屏幕或现场声音的画面。

| 字段 | 填写与检查 |
|---|---|
| source / start / frames | 路径相对 JSON，start 和 frames 按 15 fps 计，起点从 0 数。普通任务 5–150 帧。整秒乘 15，原版 30 fps 每两帧取一帧。 |
| roi / width / height | ROI 是母版像素 [左,上,宽,高]，四项为偶数。推理宽高取 64–2048 的 32 倍数，比例相差不超过 4%。例片 [40,194,1000,562] 对应 1024×576。 |
| actors | 每人使用唯一 id 和 slot。slot 是红绿蓝三个身份通道之一。color 写角色实际色值如 #F5CE55，仅用于检查。小 layer 画在后，大 layer 画在前。 |
| reference / ref_crop | 单人 8 位透明 PNG 或黑底图。多人设定表用像素 [左,上,宽,高] 裁一人。先检查轮廓、眼神、姿态和手的完整性。黑底深色角色优先改用透明图。 |
| mask / mask_start | 15 fps 身份视频，与 ROI 同比例。白底不同人用纯红、绿、蓝，建议 FFV1 无损。mask_start 默认等于 start。仅包含本次片段的掩码从 0 取。 |
| anchor / box | 未提供 mask 时，anchor 是选段内所有人清晰可见的一帧。box 是相对 ROI 的归一化 [左,上,宽,高]。角色从未同框就拆镜或单独制作身份图。 |
| prompt / description / events | 公共提示写镜头和场景，个人描述写位置、造型和朝向。特殊动作写进片内事件，结束帧不包含在内。 |
| steps / seed | 推荐先用 6 步、9216。第一次对比只改变一项，保留种子与失败样本。 |

参考提示可改成自己的角色设定。

> Fixed competition webcam. Preserve the room, monitors and bystanders. Match each marked person's position, gesture timing and gaze. Soft overhead light, contact shadows. A small blue character sits at the far left. A golden character sits at center-right facing the monitor.

若角色在第 115–137 帧抬手，在配置顶层加入如下字段。事件把动作文字加到相交的生成窗口，无法精确指定每一帧。

```json
{"events": [{"start": 115, "end": 138, "text": "The golden character touches its head once and lowers its hand."}]}
```

## 准备和审查

**路径 A，已经有身份掩码。** 使用 `assets/with-mask.json`，替换输入路径、每人的槽位和时间。框选步骤可省略。准备阶段不联系模型服务。

```bash
python scripts/reaction.py prepare work/with-mask.json -o runs/test01
```

**路径 B，只有人物框。** 桌面选框时依次框住演员，回车或空格确认。也可手填修改好的 JSON。示例 35 对应选段内第 36 帧。执行第二行会启动 SAM 3.1 跟踪，需同机服务。自动选框后的跟踪流程仍需在你的实际机器上验证。

```bash
python scripts/reaction.py boxes work/shot.json -o work/boxed.json --anchor 35
python scripts/reaction.py prepare work/boxed.json -o runs/test01 --comfy /path/to/ComfyUI
```

以上二选一。任务目录必须为新路径。打开 `runs/test01/review.html` 和 `tracks.mp4`，确认参考图与人物的 ID 一致。看开头、中间、结尾及交叉处。检查头身大小、被挡住的半张脸、手臂归属、牌子和路人。错位先改配置或身份图。预审生成的 `prompt.json` 是 API 图的预览，不能直接当成带连线的 ComfyUI 界面模板使用。图形界面基线见[原始模板](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan21_scail2_character_replacement_int8.json)。

## 推理与回贴

先检查节点和权重名称。经费和环境允许时执行 render。不要在任务超时后立即再次提交。可先检查 `submission.json`、ComfyUI 队列和输出。已有成品可用 `import` 接回。

```bash
python scripts/reaction.py check runs/test01 --comfy /path/to/ComfyUI
python scripts/reaction.py render runs/test01 --comfy /path/to/ComfyUI
python scripts/reaction.py audit runs/test01
python scripts/reaction.py finish runs/test01 --source work/shot.mp4
```

`check` 只读服务。生成得到 `result.mp4`、`quality.json` 和更新的审片页。换窗任务可追加 `audit runs/test01 --joins`。肉眼检查通过后，finish 按输入文件哈希复核原片，输出所选时间段的 `final.mp4`。截取音频会转为 AAC。回贴画面需要重编码，区域外沿用原片内容。可只把任务目录交给有权处理该素材的 GPU 主机，完成后带回本地回贴。任务内含真实的摄像头画面。

如果已有相同画幅、相同时间轴的 15 fps 镜头，准备后用 `python scripts/reaction.py replay runs/test01 work/camera.mp4 --offset 0 --source work/shot.mp4` 代替生成。offset 从待导入视频算。已回放的任务不能再用于首次生成，另起目录。

## 合成整片

用 `assets/assembly.json` 作起点，把母版和全部摄像头镜头放在计划文件所在目录或其子目录。按播放顺序填写文件名和帧数，仅放 15 fps 的摄像头画面。母版必须是 30 fps 恒定帧率、带可复制到 MP4 的音轨，摄像头位置固定。所有片段帧数之和乘 2 应等于母版帧数。末尾无淡出设 0，有淡出时让它与母版对齐。

```bash
python scripts/assemble.py work/assembly.json --check
python scripts/assemble.py work/assembly.json -o runs/final.mp4
```

合成器依解码帧号重排时间戳，按 ROI 缩放贴回，复制第一条音轨和章节，最后全片解码，检查帧数、分辨率、帧率及编码音轨哈希。它要求摄像头片段覆盖完整时间线，没有编辑空档。机位变化应分开合成再剪辑。特别长的片单建议按完整章节分批。

若使用根目录所附上海站案例，按[案例说明](shanghai.md)从仓库根目录执行命令。
