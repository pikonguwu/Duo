# quic_run：通用真机推理（single-piperx-0 & bi-piperx-2）

把之前散落在各个测试目录里的 **pi05 / FLOWER / DiT** 推理脚本合成为同一套代码，两台机器共用同一份目录结构。
**换模型 = 复制一份 yaml，改 `checkpoint` 那一行。**

```
quic_run/
├── run.sh                      # 统一启动脚本：./run.sh configs/<名字>.yaml ...
├── infer.py                    # 主入口：读配置 → offline / dry / engage
├── worker.py                   # 可选子进程模型桥（机器人环境与模型环境冲突时自动启用）
├── recorder.py                 # engage 时后台录头部相机 MP4
├── policies/
│   ├── base.py                 # 共用：单位与布局换算(Units)、种子、RTC 引导、SavGol 平滑、限位与输出检查
│   ├── pi05.py                 # LeRobot pretrained_model 与 TXL pi05va 两种格式自动识别
│   ├── flower.py               # FLOWER（Florence-2 + 12 层 DiT）
│   └── dit.py                  # YYQ / WBX dit_mit BimanualPolicy（DiT / DINO-DiT / Duo / ICL DiT）
├── configs/                    # 一个模型一份 yaml（sp0 与 bp2_*）
├── rigs/
│   ├── single-piperx-0.yaml    # 1 号单工位：3 路 ZMQ 相机
│   └── bi-piperx-2.yaml        # 2 号双臂台：左右腕 ZMQ + 头部 V4L2，自带 station2_y 横向保护
├── poses/                      # 起始位姿：box.json（硬包/盒子）、soft.json（软包）、zero.json（机械零位）
├── assets/paligemma_tokenizer  # 标准 LeRobot pi05 离线 tokenizer
└── third_party/flower/         # FLOWER 模型代码 + Florence-2 配置 + ema_keys.json
```

30 Hz 控制循环、异步推理队列、RTC 衔接、新旧块交叉淡化、起动门、电机温度停机、Ctrl-C 保持实测位姿直接复用各机器上的 `dit_mit.runner.Runner`（2 号机通过 `rigs/bi-piperx-2.yaml` 自动加载 `/home/ubuntu/wbx/dit_mit` 及其 `station2_y.json` 横向包络保护）。

---

## 1. 快速上手

```bash
cd ~/workspace/zjs/quic_run

# 1) 离线自检（默认模式，不连相机与 CAN，跑通普通推理 + RTC 引导推理）
./run.sh configs/flower_hard_156080.yaml                  # single-piperx-0
./run.sh configs/bp2_pi05_toy383_step001000.yaml          # bi-piperx-2
./run.sh configs/bp2_dit_icl_step013780.yaml --device cpu # GPU 正忙时可强制走 CPU 离线验收

# 2) 只读连机（连真实相机和关节，推理照跑并生成 preflight.json，绝不发动作）
./run.sh configs/flower_hard_156080.yaml --mode dry --duration 15

# 3) 真机执行（检查温度与故障码 → 回起始位姿 → 交给策略，同时录头部相机 MP4）
./run.sh configs/flower_hard_156080.yaml --mode engage
./run.sh configs/bp2_pi05_dagger124_step019967.yaml --mode engage --duration 0   # 0 = 跑到 Ctrl-C

# 4) 只查看合并后的配置
./run.sh configs/bp2_pi05_toy383_step001000.yaml --print
```

**新权重第一次上机顺序**：`offline` → `dry` → `engage`。

- **安全机制**：`run.lock` 防重复启动、`can0`/`can1` 状态检查、`bi-piperx-2` 自动暂停并在退出时恢复抢占头相机的 `quic-quick-field.service`、engage 前电机温度（< 75 °C）与双臂故障码检查、第一块动作起动门（`travel_tol_deg`）、运行中超温停机、**Ctrl-C 保持当前实测位姿**。遇到危险直接拍物理急停。
- **日志与录像**：日志保存在 `logs/<配置名>/<时间>_<模式>/`，录像保存在 `recordings/<配置名>/<时间>/head_cam.mp4`。

---

## 2. 换模型怎么改

同架构换新权重，只需复制一份 yaml，把 `model.checkpoint` 改成新路径：

```bash
cp configs/bp2_pi05_toy383_step001000.yaml configs/bp2_pi05_my_new_step.yaml
vim configs/bp2_pi05_my_new_step.yaml    # 只改 checkpoint: 那一行
./run.sh configs/bp2_pi05_my_new_step.yaml
```

### 两个核心机制（解决之前脚本各自为政的原因）

1. **单位与维度顺序自动换算（`model.units`）**  
   硬件与 `Runner` 永远使用 `[左6关节(°), 左夹爪(mm), 右6关节(°), 右夹爪(mm)]`，模型边界由 `BasePolicy` 统一换算（包括 RTC 前缀与关节引导掩码）：
   - `deg_mm`（默认）：`[L6°, Lg_mm, R6°, Rg_mm]`（`single-piperx-0` 各模型）
   - `rad_ratio`：`[L6_rad, Lg_0..1, R6_rad, Rg_0..1]`（如 `bi-piperx-2` 的 TXL `pi05va` 系列）
   - `rad_ratio_contiguous`：`[L6_rad, R6_rad, Lg_0..1, Rg_0..1]`（12 关节在前、2 夹爪在后，RTC 自动只引导前 12 维；如 `bi-piperx-2` 的 FLOWER 折盒、`pi05` 水瓶叠盒子）
   - `dit` 模型由 `dit_mit` 根据权重自带的 `norm` / `io_schema` 自动识别，无需手填。

2. **可选独立子进程模型桥（顶层 `worker:`）**  
   在 `single-piperx-0` 上机器人和模型共用同一个 venv，不写 `worker:`，单进程直接跑。  
   在 `bi-piperx-2` 上机器人驱动使用采集栈 `lerobot_session`，与 `pi05` 模型自带的 `lerobot` 包同名冲突；在配置里加上 `worker:` 段后，主进程跑机器人控制循环，子进程在模型 venv 里加载同一个 `policies/<type>.py`，通过匿名 `socketpair` 通信（不占端口，退出自动回收）。

---

## 3. 配置文件完整说明

```yaml
python: /path/to/robot_or_all_in_one/python   # run.sh 启动主进程用的 Python
pythonpath: [/optional/extra/src]             # 可选，主进程额外 PYTHONPATH
rig: rigs/bi-piperx-2.yaml                    # single-piperx-0.yaml 或 bi-piperx-2.yaml
start_pose: poses/zero.json                   # box.json | soft.json | zero.json
env: {DIT_MIT_DUO_GATE: 1}                    # 可选环境变量

# 可选：只有当主进程 Python 与模型 Python 冲突时才需要写（如 bp2 上的 pi05）
worker:
  python: /home/ubuntu/txl/envs/pi05_infer_torch210/bin/python
  pythonpath: [/home/ubuntu/txl/pi05_inference/vendor]

model:
  type: pi05 | flower | dit
  checkpoint: /path/to/ckpt     # pi05 支持 pretrained_model 目录或 TXL pi05va 目录；flower/dit 为 .pt
  units: deg_mm                 # deg_mm | rad_ratio | rad_ratio_contiguous（pi05va 默认 rad_ratio）
  task: Sort these packages     # 语言指令（pi05va 不写则自动读 pi05va_meta.json 里的 task）
  smooth_window: 7              # SavGol 关节平滑窗口，0 = 关
  # 可选项：
  #   pi05  : tokenizer, dtype (bfloat16|float32), jpeg_224 (bool), zero_model_dims, config_overrides
  #   flower: sample_steps, florence, image_norm (checkpoint|imagenet), clip_limits
  #   dit   : left / right（单臂双权重代替 checkpoint）, sample_steps, bf16

rtc:                            # = dit_mit.policy.RTCConfig
  enabled: true
  execution_horizon: 10
  max_guidance_weight: 10.0
  schedule: exp
  guide_grippers: false

run:                            # = dit_mit.runner.RunOptions
  fps: 30
  chunk_size: 20                # 每多少步重规划一次
  blend_steps: 8                # 新旧块交叉淡化步数，0 = 关
  seed: 0
  force_start: false            # false 时第一块动作超过 travel_tol_deg（默认 45°）拒绝启动
  duration_s: 135
```

### 已内置配置一览

| 机器 | 配置文件 | 模型族 | 单位 / 进程模式 | 重规划 / RTC / 平滑 / 淡化 | 原入口 |
|---|---|---|---|---|---|
| `single-piperx-0` | `pi05_box_ppu8_017412.yaml` | pi05 (`pretrained_model`) | `deg_mm` / 单进程 | 35 / 15 / 7 / 8 | `zjs/pi05_ppu8_20261102` |
| `single-piperx-0` | `dinodit_scaling_8h.yaml` | DINO-DiT | `deg_mm` / 单进程 | 35 / 15 / 7 / 8 | `zjs/test_dinodit_scaling_8h_20261111` |
| `single-piperx-0` | `flower_hard_089000.yaml` | FLOWER | `deg_mm` / 单进程 | 10 / 10 / 0 / 0 | `zjs/test_flower_hard_step089000_20261117` |
| `single-piperx-0` | `flower_hard_156080.yaml` | FLOWER | `deg_mm` / 单进程 | 10 / 10 / 0 / 0 | 11-19 新权重 |
| `single-piperx-0` | `flower_soft_continue10.yaml` | FLOWER | `deg_mm` / 单进程 | 10 / 10 / 0 / 0 | `zjs/test_flower_soft_continue10_20261117_rtc` |
| `bi-piperx-2` | `bp2_pi05_toy383_step001000.yaml` | pi05 (`pi05va`) | `rad_ratio` / `worker` | 10 / 5 / 0 / 0 | `zjs/test_pi05_toy383_step1000_20261108` |
| `bi-piperx-2` | `bp2_pi05_dagger124_step019967.yaml` | pi05 (`pi05va`) | `rad_ratio` / `worker` | 10 / 5 / 0 / 0 | DAgger 124 段 step 19967 |
| `bi-piperx-2` | `bp2_pi05_water_step004660.yaml` | pi05 (`pretrained_model`) | `rad_ratio_contiguous` / `worker` | 20 / 10 / 7 / 8 | `zjs/test_pi05_stackbox_step4660_20261102` |
| `bi-piperx-2` | `bp2_flower_foldtoy527_step040000.yaml` | FLOWER | `rad_ratio_contiguous` / 单进程 | 20 / 15 / 7 / 8 | `zjs/test_flower_foldtoy527_step040000_20261119` |
| `bi-piperx-2` | `bp2_dit_icl_step013780.yaml` | ICL DiT | 自动 / 单进程 | 20 / 10 / 7 / 8 | `myd/dit_three_weights_20261118` |

---

## 4. 接入一种全新的模型架构

在 `policies/` 下新建 `<type>.py`，继承 `BasePolicy`，只实现 `infer`（和可选的 `guide`）：

```python
from .base import BasePolicy, check_frame

class Policy(BasePolicy):
    def __init__(self, m, rtc):
        super().__init__(m, rtc, default_units='deg_mm')
        self.horizon = 50
        ...  # 加载权重

    def infer(self, frames, model_state):
        # frames: head_cam / left_cam / right_cam (uint8 RGB)
        # model_state: (14,) 已按 model.units 换算好的状态
        ...
        return model_chunk  # (horizon, 14)，同样是 model.units 单位；BasePolicy 自动换算回硬件度/mm

    def guide(self, model_prefix, delay):  # 可选：flow 模型需要 RTC 时实现
        p = ...  # 归一化后的 (n, 14) tensor
        return self.rtc_patch(self.model, '速度函数名', p, delay, x=(位置, 'x_t参数名'), t=(位置, 't参数名'))
```

写完后无论单进程跑还是配 `worker:` 子进程跑都直接生效，无需再写任何桥接或校验脚本。
