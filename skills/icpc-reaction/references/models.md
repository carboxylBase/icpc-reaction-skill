# SCAIL-2 模型与显卡

已有与摄像头画面对齐的 15 fps 身份掩码时，准备前 6 个文件，共 **26.87 GB**。从框选人物开始跟踪时，加上最后一项 SAM 3.1，共 **28.62 GB**。这是权重文件的磁盘用量，环境、缓存、视频和输出还要另留空间。工作流不需要训练。

## 放置权重

点击模型名称打开固定版本的文件页，按仓库说明获取权重。下表的目录都在 `ComfyUI/models/` 下。例如主模型应放在 `ComfyUI/models/diffusion_models/`，保留原文件名。无需把网页上的 `split_files` 或 `Lightx2v` 目录复制到本地。

| 模型文件页 | 子目录 | 文件名 | GB | 用途 |
|---|---|---|---:|---|
| [SCAIL-2 主模型](https://huggingface.co/Comfy-Org/SCAIL-2/blob/fe3c728bc793ba21ca674688f822afb709ad44fb/diffusion_models/wan2.1_14B_SCAIL_2_int8_convrot.safetensors) | `diffusion_models/` | `wan2.1_14B_SCAIL_2_int8_convrot.safetensors` | 16.655 | Wan 2.1 14B，INT8 ConvRot，生成替换后的镜头 |
| [DPO LoRA](https://huggingface.co/Comfy-Org/SCAIL-2/blob/fe3c728bc793ba21ca674688f822afb709ad44fb/loras/wan2.1_SCAIL_2_DPO_lora_bf16.safetensors) | `loras/` | `wan2.1_SCAIL_2_DPO_lora_bf16.safetensors` | 1.227 | SCAIL-2 配套适配器，强度 1.0 |
| [LightX2V LoRA](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19fd7a72304cad059160b95d843913f/Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors) | `loras/` | `lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` | 0.738 | 少步采样加速，强度 0.8 |
| [Wan VAE](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19fd7a72304cad059160b95d843913f/Wan2_1_VAE_bf16.safetensors) | `vae/` | `Wan2_1_VAE_bf16.safetensors` | 0.254 | 编码参考图与历史帧，将潜变量解码为画面 |
| [UMT5 XXL](https://huggingface.co/Comfy-Org/Wan-2.1/blob/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors) | `text_encoders/` | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6.736 | 把文字提示编码为模型输入 |
| [CLIP Vision H](https://huggingface.co/Comfy-Org/Wan-2.1/blob/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/clip_vision/clip_vision_h.safetensors) | `clip_vision/` | `clip_vision_h.safetensors` | 1.264 | 提取参考图的视觉特征 |
| [SAM 3.1](https://huggingface.co/Comfy-Org/sam3.1/blob/7bb8374780a725b4353ed31f3a9395c9742b5621/checkpoints/sam3.1_multiplex_fp16.safetensors) | `checkpoints/` | `sam3.1_multiplex_fp16.safetensors` | 1.746 | 从人物框分割和跟踪目标，已有对齐身份掩码时可省略 |

依据 [Comfy-Org 的 INT8 角色替换模板](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_wan21_scail2_character_replacement_int8.json)提取文件名，再从 [SCAIL-2](https://huggingface.co/Comfy-Org/SCAIL-2)、[Wan-2.1](https://huggingface.co/Comfy-Org/Wan-2.1)、[WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy) 和 [SAM 3.1](https://huggingface.co/Comfy-Org/sam3.1) 的仓库元数据读取版本、字节数和 SHA-256。模板旧名 `Wan_2.1_ComfyUI_repackaged` 已跳转到 `Wan-2.1`。使用前查看各仓库的许可和访问要求。

[models.json](models.json) 中的 `url` 指向清单核对时固定的仓库版本，`source_url` 保留模板给出的地址。旧项目没有逐个保存当时下载的全部权重哈希，无法据此承诺逐字节复现旧片。交付包不含权重。

## 离线检查

在含有 `scripts/` 与 `references/` 的 Skill 目录执行。把 `./ComfyUI` 换成自己的 ComfyUI 根目录。第一行适用于已有掩码，第二行包含 SAM 3.1 并完整校验内容。

```bash
python scripts/check_models.py ./ComfyUI
python scripts/check_models.py ./ComfyUI --with-sam --sha256
```

- 脚本只需 Python 标准库。默认检查路径、文件类型和字节数。加 `--sha256` 会分块读完每个大小正确的文件，耗时取决于磁盘速度。两项可选参数可独立使用。
- 返回码 `0` 表示所选项目全部通过，`1` 表示有文件缺失、不可读或不匹配，`2` 表示参数、根目录或清单错误。
- 脚本只看上表的默认路径。若使用自定义模型目录，需另行核对 ComfyUI 实际加载路径。通过检查后仍要验证服务端节点和小样能否运行。脚本不联网、不提交任务、不占用 GPU。

## 原项目环境与推理参数

实测服务器使用一张 **NVIDIA RTX PRO 6000 Blackwell Server Edition（96 GB）**，容器可用内存约 110 GiB。日志版本为 Python 3.12.3、PyTorch 2.8.0+cu128、[ComfyUI 0.48.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0)、comfy-kitchen 0.2.43。该组合在当时能完成任务，启动日志有 CUDA 性能警告。换机器时先确认驱动、PyTorch 和 ComfyUI 互相兼容。

使用 ComfyUI 原生 `WanSCAILToVideo` 节点，服务监听 `127.0.0.1:8188`。从框选人物开始还要有 `SAM3_Detect`、`SAM3_VideoTrack`、`SCAIL2ColoredMask`。下列耗时来自预制掩码实验，不含从头标注人物和追踪的时间。

- 工作画布为 1024 × 576，15 fps。Euler 采样，simple 调度，6 步，CFG 1.0，shift 5.0，denoise 1.0，姿态强度 1.0，负面提示为空。
- 默认起始种子 9216。150 帧连续镜头分两窗，第一窗 81 帧，第二窗 77 帧，复用 5 帧历史，去掉重复帧后裁去末尾 3 帧补齐画面。

| 原项目实验 | 画面时长 | 单条耗时，含队列 | 如何理解 |
|---|---:|---:|---|
| 第 11 段末尾，6 次单窗任务 | 41 帧，约 2.73 秒 | 74.47–92.69 秒 | 推理中采样观测到约 37.4–37.8 GiB 显存，未测峰值 |
| 第 1 段双窗任务 T9216 | 150 帧，10 秒 | 325.13 秒 | 摸头动作出现，左侧仍露出真人，该条未入选成片 |

两组数字只用于估算试片时间。无法由采样显存推断最低显存，也未在 24 GB 或 48 GB 卡上复核这套参数。先用一个短镜头检查实际峰值、出场顺序与人物残留，再估算重做次数和总预算。

实测依据为项目留存的 `live-9216/comfy.log`、`live-9216/RESULTS.md`、`direct-03/RESULTS.md` 与 `direct-03/jobs/T9216/quality.json`。这些名称用于指明历史记录，原服务器日志未附在分享包中。
