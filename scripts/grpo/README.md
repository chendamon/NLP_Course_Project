# Qwen3-1.7B 的 GRPO 工具调用实验

本目录对应课程项目的强化学习附加实验。训练从 Qwen3-1.7B 或单轮模型 `single_v3` 出发。目录内的 v1–v4 表示本实验的数据或训练版本，与主实验的 LoRA 版本独立。

## 用 CPU 检查奖励和模拟器

在仓库根目录执行以下命令。只需要 Python 3.10+ 和 jsonschema，无需模型、训练数据、BFCL 或 GPU。

```bash
python3 -m pip install 'jsonschema>=4.18,<5'
bash scripts/grpo/check_cpu.sh
```

脚本检查 xLAM、ToolRL 以及 single_v3 的奖励，生成并回放 6 种多轮合成任务，验证参考路径成功、提前停止失败。串行示例打印从查询站点编号到核对预订回执的完整调用。这些检查不衡量模型准确率。

## 代码导航

| 阶段 | 数据与奖励 | 运行入口 |
|---|---|---|
| xLAM 试验 | [样本清洗](rl_data/prepare_xlam.py)、[奖励](rl_training/tool_reward.py) | [训练配置](rl_training/config/) |
| ToolRL 复现与调整 | [原版适配器](toolRL/reward.py)、[结构化奖励](toolRL/structured_reward.py) | [ToolRL](toolRL/run.sh) |
| 单轮重构 | [v2 合成](rl_data/rebuild_v2/)、[v3 语义与对照样本](rl_data/rebuild_v3/) | [single_v2](rl_training/single_v2/)、[single_v3](rl_training/single_v3/) |
| SFT 与直接 GRPO | [多轮 v1](rl_data/multiturn_v1_src/)、[多轮 v2](rl_data/multiturn_v2_src/) | [v1](rl_training/multiturn_v1/)、[v2](rl_training/multiturn_v2/)、[直接对照](rl_training/direct_grpo/) |
| 实验 A | [跨轮依赖与模拟服务](rl_data/multiturn_v3_src/) | [多轮 v3](rl_training/multiturn_v3/) |
| 实验 D、E、F、G | [短链对照](rl_data/multiturn_v4_src/)、[分阶段奖励](rl_training/multiturn_v4/learning.py)、[难度采样](rl_training/multiturn_v4/schedule_v4.py) | [多轮 v4](rl_training/multiturn_v4/) |
| BFCL v4 | [评测清单](bfcl_full/catalog.py)、[分组统计](bfcl_full/report_four_groups.py) | [对照评测](bfcl_full/run_compare.py) |

## 评测结果

[单轮历史实验](../../outputs/grpo/single_turn.csv)按各批次基线比较。下表采用后期同设置重测的基线，完整记录见[23 个模型与检查点的 16 子集成绩](../../outputs/grpo/bfcl_scores.csv)、[多轮错误计数](../../outputs/grpo/multiturn_errors.csv)和[v4 训练统计](../../outputs/grpo/v4_training.csv)。

| 模型 | Non-live | Live | Multi-turn | Irrelevance Detection | 原六子集 |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B | 83.69% | 74.61% | 15.75% | 76.81% | 78.06% |
| single_v3 | 84.54% | 73.28% | 13.50% | 85.23% | 80.96% |
| E | 83.00% | 73.50% | 14.38% | 85.66% | 81.65% |
| F | 83.92% | 73.87% | 13.50% | 85.85% | 81.65% |
| G | 83.00% | 73.58% | 13.75% | 87.31% | 81.75% |

四分组覆盖 4,425 题，其中多轮 800 题。原六子集是其中 3,035 题的样本加权准确率，不能与四组相加或当作官方全量 Overall。实验 G 比原始模型在六子集多答对 112 题，不调用多对 132 题，应调用少对 20 题。多轮通过数从 126 降至 110。各组训练卡数和采样量不同，无法单独归因于奖励或课程策略。

## 完整实验需要的外部资源

仓库只保留源代码、配置、测试与小型统计表。训练数据、模型、训练记录和 BFCL 原题需在本地准备。以下命令均在仓库的 `scripts/grpo/` 目录执行。生成数据时使用新目录，已有目录可能被构建器拒绝或更新。

- 训练环境记录为 Python 3.12、PyTorch 2.8、Transformers 4.57.0、vLLM 0.11.0、PyArrow 21、Ray 2.50、[verl](https://github.com/volcengine/verl) 0.5.0.dev0（本地提交 `16c2a2106433774e95a19240c5775e49670924cd`）。使用本地 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 的 HF 权重和分词器。
- 评测使用独立的 Python 3.10 环境，PyTorch 2.6、vLLM 0.8.5 和 Transformers 4.51.3。将 [Gorilla](https://github.com/ShishirPatil/gorilla) 的 `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` 版本放在 `gorilla/`，依上游说明安装其中的 `berkeley-function-call-leaderboard`。见[版本约束](scripts/bfcl-constraints.txt)。
- 将有权使用的 [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) 原文件放在 `xlam/xlam_function_calling_60k.json`。ToolRL 的启动器首次运行会拉取并核验[上游固定版本](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840)。原版评分文件保留在 [vendor](toolRL/vendor/)，附 [Apache-2.0 许可](toolRL/vendor/LICENSE)。
- 所有目录均相对于本目录。先激活训练环境，按实际路径设置变量。训练脚本需要 Linux、CUDA 与相应硬件资源。

```bash
export GRPO_BASE_MODEL=/path/to/Qwen3-1.7B
export BFCL_BIN=/path/to/bfcl-env/bin
source env.sh
```

### 从原始数据准备单轮实验

```bash
python3 rl_data/prepare_xlam.py
# 仅预检并生成过滤后的 RLLA 文件。首次使用需要访问上游仓库。
bash toolRL/run.sh --model qwen3 --reward-mode structured_v1 --output "$RLLA_RUN"
for v in v2 v3; do
  python3 "rl_data/rebuild_$v/build.py"
  python3 "rl_data/rebuild_$v/validate.py" "rl_data/tool_single_$v"
  "$BFCL_BIN/python" "rl_data/rebuild_$v/check_bfcl_protocol.py" "rl_data/tool_single_$v"
done
bash rl_training/single_v3/run.sh --gpus 0,1,2,3,4,5,6,7
```

各训练入口默认预检，显式加 `--run` 才训练。ToolRL 原版对照使用 `--reward-mode official`，超过输入长度的样本会被过滤。训练 single_v3 后，将第 60 步的 actor 导出到下游使用的位置。已有该模型时可直接将其放在目标目录。

```bash
bash toolRL/export.sh /path/to/single_v3/checkpoints/global_step_60/actor \
  rl_models/qwen3_1_7b_single_v3_step60
```

### 多轮数据和训练

v3 继承 v2 的单轮样本，v4 在 v3 上补充 300 条训练题和 96 条验证题。各阶段的协议校验会写入数据及代码指纹，移动目录或变更代码后需重新校验。

```bash
for v in v2 v3 v4; do
  src="rl_data/multiturn_${v}_src"
  if [ "$v" = v4 ]; then python3 "$src/build_v4.py"; else python3 "$src/build.py"; fi
  "$BFCL_BIN/python" "$src/audit.py"
done
python3 rl_training/multiturn_v4/test_v4.py
```

下列命令展示训练配置，均只做预检。选择要执行的配置并追加 `--run`。v4 每卡每步一组、每组四条轨迹，默认 60 步。未生成本地历史基线时使用 `--no-auto-eval`，训练完成后单独评测。

```bash
bash rl_training/multiturn_v2/run.sh --stage all --gpus 0,1,2,3,4,5,6,7 --no-auto-eval
bash rl_training/multiturn_v3/run.sh --gpus 0,1,2,3,4,5,6,7 --no-auto-eval  # A
run=rl_training/multiturn_v4/run.sh
bash "$run" --gpus 6,7 --no-auto-eval                                    # D
bash "$run" --gpus 2,3,4,5,6,7 --max-new-tokens 2048 --no-auto-eval       # E
bash "$run" --gpus 2,3,4,5,6,7 --sampling fixed --no-auto-eval            # F
bash "$run" --gpus 0,1,2,3,4,5,6,7 --reward outcome --no-auto-eval        # G
```

### 独立评测

用同一对模型和输出目录，先执行预检，再将 `--preflight` 改为 `--run` 进行推理和判分。完成后执行最后一行生成报告。请指定空闲 GPU 及端口。

```bash
out="$GRPO_ROOT/bfcl_runs/my_comparison"
bash bfcl_full/run.sh --scope four-groups --threads 16 --protocol-canary \
  --base-model "$GRPO_BASE_MODEL" --rl-model /path/to/exported-hf-model \
  --base-gpus 0,1,2,3 --rl-gpus 4,5,6,7 --port-base 19200 --output "$out" --preflight
# 仅在实际评测完成后执行
"$BFCL_BIN/python" bfcl_full/report_four_groups.py "$out" --rl-name 'GRPO'
```

历史复现实验还依赖本地运行目录。汇总 CSV 仅保留统计结果。自动比较需要 `bfcl_runs/single_v3_step60_four_groups_v1/` 下的基线记录，v4 还需要 `rl_training/direct_grpo/runs/seed42/initial/` 下的同并发重测记录。直接 GRPO 对照脚本还需用 `GRPO_CONTROL` 指向已完成的多轮 v2 运行目录。独立评测入口不依赖上述历史记录。
