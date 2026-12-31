# 上海站复盘 · 五次 AC，12 段交付

[完整案例目录](https://github.com/carboxylBase/icpc-reaction-skill/tree/main/examples)和技能目录并列。下文 `C/` 指 `examples/Shanghai-Case/`，`R/` 指 `examples/Character-Refs/`。视频有真实画面和现场原声。三人参考图的固定顺序不能套在所有机位上。

## 三个不用租卡的练习

从**完整仓库根目录**运行。先装工具依赖，确保 FFmpeg 可用。输入文件保留原名。输出目录使用新路径。

**1. 从 5 段原始录像重剪母版。** 复用片头、动态过题进度和字幕的 25 层 PNG，按 `titles/graph.txt` 剪画面和混音。文件名校验基准为 `master.mp4`。

```bash
python -m pip install -r skills/icpc-reaction/scripts/requirements.txt
python examples/Shanghai-Case/rebuild_master.py -o runs/master.mp4
```

**2. 用第 11 段末尾 41 帧试回放。** 读取已有的 ID 和摄像头结果。第一行只准备，先看 `runs/entry/review.html`。第二行回放并贴回原画，第三行检查接缝。输出为约 2.73 秒的 `runs/entry/final.mp4`。这里不会生成新动作。

```bash
python skills/icpc-reaction/scripts/reaction.py prepare examples/Shanghai-Case/demo/11.json -o runs/entry
python skills/icpc-reaction/scripts/reaction.py replay runs/entry examples/Shanghai-Case/cameras/Fixed11.mp4 --offset 109 --source examples/Shanghai-Case/segments/11.mp4
python skills/icpc-reaction/scripts/reaction.py audit runs/entry --joins
```

可换用另外两组对应文件。每组分配新任务目录。演示配置用后续 Shortcast 复盘原片，保留的是部分预制身份图。第 11 段使用压缩过的 ID 预览。它能回放旧版，无法保证相同模型输出。

| demo | 原片 segments | 已选镜头 cameras | offset | 内容 |
|---|---|---|---:|---|
| 01.json | 01.mp4 | TouchHD01.mp4 | 0 | 150 帧，左侧只露出半身，末段摸头 |
| 05.json | 05.mp4 | TeamHD05.mp4 | 64 | 41 帧，黄龙在画面左侧，红龙在中间 |
| 11.json | 11.mp4 | Fixed11.mp4 | 109 | 41 帧，第三人约在局部第 18 帧进入 |

**3. 重建完整定稿。** 复用 12 段已选镜头，无需步骤 1 或 2 的产物。保留母版原声、章节、字幕和计分区。

```bash
python skills/icpc-reaction/scripts/assemble.py examples/Shanghai-Case/assembly.json --check
python skills/icpc-reaction/scripts/assemble.py examples/Shanghai-Case/assembly.json -o runs/final.mp4
```

本次在原环境验证两个重建文件均与存档逐字节一致。FFmpeg 版本或编码器变化可能改变文件摘要。判断跨机器结果时另比画面、总帧和音轨。原声压缩流的 SHA-256 为 `8e41425797359d582c4547604d6faa03fce405405848ebcae0c7efe78b0f5882`。

## 原始素材与剪辑点

5 条原始文件在 `C/raw/`，共约 331 秒。列出的剪辑区间按 30 fps 从 0 数，左闭右开，精确对应 `rebuild_master.py`。在段间用 0.10 秒的音频交叉淡化，保留提示声和队员对话，不另加背景音乐。

| 题目 | 原片 | 原始时长 | 保留的原片帧区间 | 母版开始帧 |
|---|---|---:|---|---:|
| D | 7455.mp4 | 35.63 s | [3,486) | 0 |
| C | 8496.mp4 | 39.13 s | [15,633) | 483 |
| L | 8569.mp4 | 36.13 s | [15,494) | 1101 |
| H | 9539.mp4 | 164.73 s | [3,158) [1914,2073) [2926,3025) [3754,4206) | 1580 |
| K | 11496.mp4 | 55.33 s | [3,176) [458,1195) [1461,1660) | 2445 |

母版和定稿均为 1080×1920、30 fps、3554 帧，118.467 秒。左上角 (40,194) 开始的 1000×562 区域是摄像头。按 1024×576、15 fps 处理。整片 1777 帧，分成 11×150 帧和末段 127 帧。最终将镜头按帧拼接，Lanczos 缩回摄像头框，再转 30 fps，末尾 14 个帧间隔与母版淡出同步。

## 角色图怎么选

| 文件 | 用途 |
|---|---|
| R/user_team.png | 用户提供的 2720×1530 透明三人图，左红、后蓝、右黄。原片的主参考。透明通道只有前景，三个人还要分别编号。 |
| R/sheet_black.png | 黑底多姿态表，原图按蓝、黄、红排列，上排抱臂，下排手放低。完整身体适合站姿和伸手镜头。 |
| R/character_sheet.png、R/dragons.png | 前期设定和最早的角色原图，保留用来比较表情与动作。 |
| R/teamModelIn.png、R/sheet_front.png、R/sheet_angled.png | 512×288 的参考布局与姿态试验。检查轮廓、朝向、手和前后关系。 |
| R/ref1.png、R/ref3.png、R/ref_black.png、R/ref_black2.png、R/ref_arranged.png、R/ids_black.png | 单人、多人、黑底及排位试验，含一张身份色示例。使用身份图时核对对应关系。 |
| R/glasses.png | 早期遮挡穿帮用的蓝框眼镜贴图。定稿采用重制的镜头。 |
| C/camera-original.png、C/trial/ | 最初的实拍截图、三张场景参考试验和早期手工编排的 3D 试片。与 SCAIL-2 定稿分开。 |

Shortcast 示例从黑底表裁单人。像素框 [左,上,宽,高] 分别为蓝 [460,65,450,700]、黄 [1130,65,450,700]、红 [1810,65,450,700]。在新素材上重新测量。原制作脚本第 9 段三人镜头另用了上排红 [1846,98,372,640]，第 10 段使用下排红 [1842,816,390,652] 和黄 [1166,816,390,652]，蓝仍取三人图。颜色不同的身体部件容易使身份色混淆，务必另看掩码。

## 12 段站位与选片清单

以下为段内 **15 fps** 的起始帧号，角色按画面从左到右排列。每一行对应同编号的 `segments/NN.mp4` 原片和 `approved/NN.mp4` 带原声的回贴版。实际定稿用 `cameras/` 下的无声镜头重新贴回整片。`assembly.json` 固定了最终选片。

| 段 | 起始秒 | 镜头与角色 | 选片，省略 .mp4 | 回看重点 |
|---|---:|---|---|---|
| 01 | 0 | 0 蓝黄 | TouchHD01 | 左侧半身、一次摸头、离手后头顶 |
| 02 | 10 | 0 蓝黄，92 黄红 | TeamHD02 | 换位时重置身份 |
| 03 | 20 | 0 黄红 | TeamHD03 | 颜色正确仍可能站反 |
| 04 | 30 | 0 黄红，101 黄红 | TeamHD04 | 同样站位也有剪切 |
| 05 | 40 | 0 黄红 | TeamHD05 | 边缘真人和多生成一人 |
| 06 | 50 | 0 黄红，40 蓝黄，118 蓝黄 | SeatHD06 | 中间 78 帧局部合成 |
| 07 | 60 | 0、47、97 均蓝黄 | TeamHD07 | 两个剪点要分别看 |
| 08 | 70 | 0 蓝黄 | TeamHD08 | 连续动作与色差 |
| 09 | 80 | 0 蓝黄，23 蓝红黄，109 蓝红黄 | TeamHD09 | 中间镜头曾跟错路人，保留了旧版 |
| 10 | 90 | 0 蓝红黄 | LitHD10 | 黑边、接触阴影，仍有指尖粘连 |
| 11 | 100 | 0 红黄，109 红蓝黄 | Fixed11 | 末 41 帧蓝色入场，先看左上角 |
| 12 | 110 | 0 红蓝黄 | HD12Reach | 前臂横跨、遮挡、撤回 |

原成片用定制脚本生成并做局部后期。当前可运行代码来自之后的 Shortcast 0.1.2。旧的 `teamids_v2.mkv`、`track12reach.mkv` 及部分逐镜掩码未找回，不能保证从权重重新生成十二段时逐帧一致。有完整定稿、原片、全部选片、部分 ID 和审片对照，可以不经推理复原剪辑和回贴。
