# ICPC Reaction Skill

把比赛录像里的队员换成指定角色，保留原来的过题提示、现场声音、字幕和计分板。可以让 Codex 读这个 Skill 来做，也可以直接运行 Python 脚本。

[看上海站定稿](examples/Shanghai-Case/final.mp4) · [看第 1 段，10 秒](examples/Shanghai-Case/approved/01.mp4) · [制作手册 PDF](docs/ICPC-Reaction.pdf) · [下载轻量 Skill](https://github.com/carboxylBase/icpc-reaction-skill/raw/refs/heads/main/dist/icpc-reaction.zip)

<p align="center"><img src="examples/Character-Refs/user_team.png" alt="上海站使用的三人参考图，左红、后蓝、右黄" width="580"></p>

**上海站案例**　5 段录像 → 118.47 秒竖屏母版 → 12 段已选镜头 → 1080×1920、30 fps 定稿。只重绘摄像头区域。上图是制作时用的角色参考图。

## 先选一种用法

| 你想做的事 | 从这里开始 | 要不要 GPU |
|---|---|---|
| 拿自己的录像做一条 | [安装 Skill](#安装-skill) · [配置和命令](skills/icpc-reaction/references/workflow.md) | 生成需要 |
| 先看素材、重放入场或重建成片 | [上海站操作步骤](skills/icpc-reaction/references/shanghai.md) · [案例文件](examples/README.md) | 不需要 |
| 估算硬件与下载体积 | [模型文件、来源和显卡实测](skills/icpc-reaction/references/models.md) | 查清单不需要 |
| 处理角色串位、脸部残留、抬手或黑边 | [按症状排查](skills/icpc-reaction/references/repairs.md) | 取决于是否重做 |

## 安装 Skill

只做自己的视频时，下载上方轻量包即可。解压后把完整的 `icpc-reaction/` 文件夹放进项目的 `.agents/skills/` 下，确保入口是 `.agents/skills/icpc-reaction/SKILL.md`。打开项目，在 Codex 的技能列表中确认。如果你的客户端采用不同技能路径，参照 [OpenAI 的技能文档](https://developers.openai.com/codex/skills/)。也可以直接把 [SKILL.md](skills/icpc-reaction/SKILL.md) 路径交给能读本地文件、运行 Python 的助手。

例如，可以先让助手只做素材检查。

> 使用 $icpc-reaction，先检查我给的录像和每个人对应的角色图。保留计分板、字幕和原声，只处理摄像头区域。请先列出分镜和站位，选一段 41 帧的小样。先做能离线完成的检查，不租卡。把需要的权重、GPU 和待确认的镜头告诉我。

## 离线复现一条完整成片

下载[全仓库 ZIP](https://github.com/carboxylBase/icpc-reaction-skill/archive/refs/heads/main.zip) 或运行 `git clone https://github.com/carboxylBase/icpc-reaction-skill.git`。需要 Python 3.10+ 和带 libx264、AAC、FFV1 的 FFmpeg。将 FFmpeg 放入 PATH，或把环境变量 `FFMPEG` 设为可执行文件路径。以下命令从仓库根目录执行。

```bash
python -m pip install -r skills/icpc-reaction/scripts/requirements.txt
python skills/icpc-reaction/scripts/assemble.py examples/Shanghai-Case/assembly.json --check
python skills/icpc-reaction/scripts/assemble.py examples/Shanghai-Case/assembly.json -o runs/final.mp4
```

这会使用选定的 12 段摄像头画面和已剪好的母版，解码检查 3554 帧，并比对音轨哈希。希望从五份原片开始时，运行 `python examples/Shanghai-Case/rebuild_master.py -o runs/master.mp4`。两次重建在原环境中都与存档逐字节一致。换编码器版本后不承诺文件哈希相同。

## 用新录像时

1. 准备有权处理的视频及每个角色的透明图或黑底图。在 [配置模板](skills/icpc-reaction/assets/) 中修改摄像头矩形、人物和参考图。镜头切换时重新确认人物站位。
2. 已有身份掩码可离线准备。只有人物框时，用 SAM 3.1 跟踪。先看 `review.html` 与 `tracks.mp4`，重点看人物入场、遮挡和画面两侧。
3. 生成用 SCAIL-2（Wan 2.1 14B INT8）和 ComfyUI。原环境为一张 RTX PRO 6000 96 GB。6 份生成权重约 26.87 GB，加跟踪模型共 28.62 GB。仓库不含权重。显卡最低要求尚未测定。
4. 先跑小样，逐人检查，再逐镜回贴。上海站制作使用了定制脚本与局部后期。这里附带后续整理的 Shortcast 0.1.2 工具。部分旧掩码未留存，不能保证从头推理逐帧复现。新视频的自动跟踪路径还需要实机验证。

## 验证与素材范围

- 在仓库根目录运行 `python tests/run.py`。离线测试包含时间窗、身份图、组图、模型请求模拟、回放与合成。无需租卡。
- [素材清单与 SHA-256](examples/media.tsv) 只列出本次制作输入和选用版本。被淘汰的参考图、试片和失败对照不随仓库分发。排错经验保留为文字。
- 上海站录像含真实人物、屏幕和现场对话。角色图、比赛影像、模型与工具各有来源。公开示例不代表对第三方作品作出再授权。另行发布或商用前，请确认素材与相关权利人的许可。制作新片可以换成自己的角色。
