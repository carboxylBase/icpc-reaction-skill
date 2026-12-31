# 上海站制作素材

先看 [定稿](Shanghai-Case/final.mp4)，再看[合成前母版](Shanghai-Case/master.mp4)。在 GitHub 上遇到大文件无法预览时，下载原文件到本地播放。手册里的[逐镜对应表](../skills/icpc-reaction/references/shanghai.md)给出了 12 段站位、精确剪辑点及离线复现命令。

| 素材 | 用途 |
|---|---|
| [三人透明图](Character-Refs/user_team.png) | 主要角色参考。左红、后蓝、右黄。 |
| [黑底角色表](Character-Refs/sheet_black.png) | 蓝、黄、红多姿态。第 9 和 10 段用到单人裁片。 |
| [原始比赛视频](Shanghai-Case/raw) | 五份竖屏录像，过题顺序 D、C、L、H、K。 |
| [字幕和过题进度](Shanghai-Case/titles) | 25 层图片、时间轴和章节。配合 [剪辑脚本](Shanghai-Case/rebuild_master.py) 使用。 |
| [原片分段](Shanghai-Case/segments) | 已剪母版，前 11 段各 10 秒，最后一段约 8.47 秒。 |
| [身份掩码](Shanghai-Case/masks) 和 [配置](Shanghai-Case/demo) | 第 01、05、11 段示例。11 的掩码由压缩版预览读取。 |
| [摄像头选片](Shanghai-Case/cameras) | 全部 12 个 15 fps 镜头，顺序和长度在 [assembly.json](Shanghai-Case/assembly.json)。 |
| [带声音的 12 段](Shanghai-Case/approved) | 每段已回贴到原画幅，适合逐段查看。 |

[media.tsv](media.tsv) 记录每份媒体的相对路径、字节数、画幅、帧率、帧数和 SHA-256。两张角色图来自原制作素材。实际选片及原始录像保留原文件内容，部分文件为了使用方便改了名字。角色替换只处理画面中的目标人物，不会抹去全部旁人或声音。
