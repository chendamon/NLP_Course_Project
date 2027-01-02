# 小语言模型 Tool Use 能力的探究与增强（Qwen3-1.7B × BFCL v4）

> **课程项目可复现代码仓库** | 基于 `Qwen/Qwen3-1.7B`（BF16, Thinking prefill）与 BFCL v4（全量 5,217 题）  
> **Hugging Face 全量自建数据集**：[biontzz/Qwen3-1.7B-BFCL-v4-MultiTurn-Feedback](https://huggingface.co/datasets/biontzz/Qwen3-1.7B-BFCL-v4-MultiTurn-Feedback)（含 `v3 / v5-5400 / v10_1 / v11` 全部可执行多轮反馈轨迹）  
> **Hugging Face 核心 LoRA 适配器**：[biontzz/Qwen3-1.7B-BFCL-v4-ToolUse-Adapters](https://huggingface.co/biontzz/Qwen3-1.7B-BFCL-v4-ToolUse-Adapters)（含 `m4-merged-lora`、`v3`、`v5-5400`、`tm02`、`rkl32b-ck20`、`opd-ck10`）  
> **GRPO 附加实验**：[训练、数据构造与 CPU 回放](scripts/grpo/README.md) ｜ [四分组与单轮评测汇总](outputs/grpo/)（独立子集评测口径）

![总体技术路线与核心里程碑](docs/figures/bfcl_4stage_roadmap.png)

### 核心实验结果速览

| 实验路线 | 评测口径 | 代表模型 / 配置 | 核心结果 |
|---|---|---|---|
| **基线与教师上限** | Full 5,217 | `Base (3-run)` / `Qwen3-32B` | Base `31.74% / w/o 46.81%`；32B 教师 `49.01% / w/o 64.13%` |
| **单源异构 LoRA SFT** | Full 5,217 | `v3` / `v5-5400` / `tm02` | `v3` `33.49%`（Memory `20.00%`）；`v5` w/o `48.24%` |
| **正交子空间权重融合** | Full 5,217 | **`m4` (`0.55·v3+0.25·v5+0.35·tm02`)** | **`34.01% (+2.27 pp)` / w/o `50.48% (+3.67 pp)` / Multi-Turn `22.62% (+7.29 pp)`** |
| **二阶段 SFT 与微幅插值** | Dev + Full | `m4-p30-ck150` | Full `33.75%` / Memory `15.48%`（局部补回记忆） |
| **强教师在线策略蒸馏 (OPD)** | Full 5,217 | **`rkl32b-ck20`** / **`opd-ck10`** | 32B Top-32 RKL `33.77% / w/o 49.77%`（5/7 大类高于 m4）；10 步 DPO P95 降至 `54.98s` / 截断 `29` |
| **全参混合 SFT 对照** | Dev-630 | `fullft-ck96` (96 步) | Dev w/o `47.50%` 高于 m4，Memory（仅含 finance 场景 75 题）降至 `1.33%` |
| **免权重 Agent Skill 演化** | BFCL MT | `SkillOpt (6.7 KB)` / `Neon 6 条硬规则 (1.1 KB)` | `SkillOpt` 400 题 `14.75% → 15.00%`；`m4 @ val_32` `1.1 KB` 达 `28.12% (+9.37 pp)` |
| **全参数 GRPO** | 独立六子集 / 四分组 | `single_v3` / 实验 `E` / 实验 `G` | 实验 `G` 六子集 `81.75% (+3.69 pp)`、`Irrel 87.31%`（不调用多对 132 题）；多轮 800 题通过数 `126 → 110`（实验 `E` `14.38%`） |

<p align="center">
  <img src="docs/figures/bfcl_without_and_categories_bar.png" width="49%" />
  <img src="docs/figures/bfcl_skill_length_curve.png" width="49%" />
</p>

---

## 1. 目录结构

```text
NLP_Course_Project/
├── README.md                                  # 项目总览、实验结果、运行说明与检查点获取指南
├── requirements.txt                           # 主实验基础 Python 依赖说明
├── docs/                                      # 高清实验图表
│   └── figures/                               # 3 张高 DPI 核心实验图
├── data_samples/                              # 可在线预览的自建可执行多轮反馈数据抽样
│   └── v3_feedback_sample_10.jsonl            # v3 多轮反馈训练集前 10 条完整轨迹样例（全量见 HF Dataset）
├── scripts/                                   # 数据处理、训练、推理与评测核心代码
│   ├── benchmark_guard.py                     # BFCL 去重守卫（归一化精确匹配 + 5-gram shingle ≥85% 包含校验）
│   ├── feedback_simulator/                    # 自建可执行多轮工具模拟器与数据生成源码（core.py / evaluate.py / build_dataset.py 等，~80 KB）
│   ├── lora_sft/                              # 阶段一单源 LoRA SFT 训练脚本（train_lora / v3 / v5-5400 / tm02 / v9_r1）
│   ├── merge/                                 # 阶段二正交子空间权重融合脚本（build_round2_merges.py）
│   ├── stage2_sft/                            # 阶段三二阶段 SFT 数据构建与训练脚本（V10.1 / V11）
│   ├── opd_dpo/                               # 阶段四 A 商业 API On-Policy DPO 全流程（采样 / 盲评 / 训练）
│   ├── opd_32b_ablations/                     # 阶段四 B 32B RKL 消融脚本（动作聚焦 / Iter-2 / 权重插值）
│   ├── fullft_stage1_build_data.py            # 全参混合 SFT：11.3K 多源数据构建与分段加权（支持 BFCL_DATA_DIR 防泄露校验）
│   ├── fullft_stage2_train.py                 # 全参混合 SFT：4 卡 DDP BF16 训练
│   ├── opd32b_stage1_rollout.py               # 本地 32B Top-32 RKL OPD：Stage 1 On-Policy 采样
│   ├── opd32b_stage2_teacher_topk.py          # 本地 32B Top-32 RKL OPD：Stage 2 双 Worker 提取 Top-32 logprobs
│   ├── opd32b_stage3_train_rkl.py             # 本地 32B Top-32 RKL OPD：Stage 3 4 卡 DDP 逆向 KL 训练
│   ├── opd32b_stage4_eval_dev.py              # 本地 32B Top-32 RKL OPD：Stage 4 4 卡冻结 Dev-630 初筛
│   ├── opd32b_proxy_rkl.py                    # 确定性随机种子路由代理（确保 Thinking prefill 与 seed 一致）
│   ├── opd32b_mt_closedloop_stage1.py         # 闭环多轮交互 OPD：900 个有状态 Episode 闭环采样
│   ├── bfcl_full5217_4gpu_eval.py             # 官方 5,217 题 BFCL v4 4 卡并发（c256）一键全量评测脚本
│   ├── skill_transfer_openai_setup.py         # Skill-Transfer 双端点路由改造（Strong API / Weak 本地 vLLM）
│   ├── st_prepare_bfcl_mt_subset.py           # Skill-Transfer：从 SkillOpt 无跨集场景重叠划分抽取 train_20/val_32
│   ├── st_convert_worker_to_st.py             # Skill-Transfer：BFCL 多轮轨迹 → trajectory_json_v1 转换器
│   ├── st_run_bfcl_mt_rollout.py              # Skill-Transfer：Strong/Weak BFCL 多轮执行与官方打分
│   ├── st_run_mt_skill_transfer.sh            # Skill-Transfer：第 1 轮 Multi-Turn 迁移一键编排脚本
│   ├── mt_tooluse_baseline_SKILL.md           # Multi-Turn 初始基线 SKILL.md（4.5 KB）
│   ├── mt_tooluse_neon_compact_SKILL.md       # 基于强教师轨迹提炼的极简 6 条硬规则 SKILL.md（1.1 KB）
│   └── grpo/                                  # GRPO 全参数强化学习附加实验（详见 scripts/grpo/README.md）
│       ├── README.md                          # GRPO 环境配置、数据构造、训练与独立评测指南
│       ├── check_cpu.sh                       # 无需 GPU/模型的奖励函数与 6 类多轮合成任务回放校验脚本
│       ├── toolRL/                            # ToolRL 原版复现与 structured_v1 奖励适配器
│       ├── rl_data/                           # xLAM 清洗、单轮 rebuild_v2/v3、多轮 multiturn_v1–v4 合成与校验
│       ├── rl_training/                       # 单轮 single_v2/v3、多轮 v1–v4、直接 GRPO 对照与分阶段奖励实现
│       └── bfcl_full/                         # BFCL v4 六子集与四分组（16 子集、4,425 题）对照评测脚本
├── configs/                                   # 主要超参、融合几何统计与评测配置快照
│   ├── merge_summary.json                     # 5 个单轮 LoRA 的 Frobenius 范数与两两余弦相似度矩阵
│   ├── bfcl_v4_run_config.json                # BFCL v4 官方评测协议与生成参数快照
│   └── checkpoints_and_weights_manifest.json  # 所有模型、适配器与检查点的路径、规模及获取方式
├── manifests/                                 # 测试样本清单与防泄露划分审计
│   ├── bfcl_v4_dev630_ids.json                # 630 题冻结开发探针集完整样本 ID 清单
│   ├── skillopt_bfcl_mt_split_manifest.json   # BFCL v4 Multi-Turn 800 题 → 192 场景组无跨集重叠划分清单
│   ├── skill_transfer_train20_tasks.json      # Skill-Transfer 初版均衡训练集（4 类 × 5 = 20 题）
│   ├── skill_transfer_train40_tasks.json      # Skill-Transfer 正式均衡训练集（4 类 × 10 = 40 题，含 Neon 85.0% 基准）
│   └── skill_transfer_val32_tasks.json        # Skill-Transfer 均衡验证集（4 类 × 8 = 32 题）
└── outputs/                                   # 官方评测输出记录与关键实验汇总表
    ├── full_5217_leaderboard.csv              # 全部 17 轮全量 5,217 题官方评测结果总表
    ├── dev630_ablations_summary.csv           # 全部 10 轮 Dev-630 消融结果总表
    ├── skillopt_400_comparison.json           # SkillOpt 400 题 Multi-Turn 空 Skill vs 演化 Skill 原始对比
    ├── opd32b_mt_closedloop_stage1_summary.json # 闭环多轮采样成功率与轮次统计
    ├── fullft_data_meta.json                  # 全参混合 SFT 数据集构成统计
    ├── raw_official_csv/                      # 官方 bfcl evaluate 原始 data_overall.csv 快照
    │   ├── m4_data_overall.csv
    │   ├── rkl32b_ck20_data_overall.csv
    │   ├── opd_ck10_data_overall.csv
    │   └── qwen3_32b_data_overall.csv
    └── grpo/                                  # GRPO 附加实验评测与消融汇总
        ├── single_turn.csv                    # 单轮 6 组历史实验（xLAM / ToolRL / structured_v1 / single_v2 / single_v3）
        ├── bfcl_scores.csv                    # 23 个 GRPO 检查点在四分组 16 子集上的完整成绩
        ├── multiturn_errors.csv               # 800 题多轮任务按子类别与首次错误类型计数
        └── v4_training.csv                    # 实验 D / E / F / G 训练采样、整题通过与截断统计
```

---

## 2. 硬件与软件运行环境

- **计算节点**：`<GPU_SERVER_HOST>`（8×NVIDIA A800-SXM4-80GB；主实验统一使用 4 卡 BF16，GRPO 附加实验按配置使用 2–8 卡）
- **独立虚拟环境（互不干扰）**：
  - `.venv-vllm`（Python 3.10.12，`vLLM 0.20.2`）：本地模型推理、4 卡并发采样与 Dev/Full 评测；
  - `.venv-sft`（Python 3.10.12，`PyTorch` + `transformers` + `peft` + `safetensors`）：4 卡 DDP LoRA/全参训练与 `Qwen3-32B` Top-32 Logits 提取；
  - `.venv-bfcl`（Python 3.10.12，官方 `bfcl_eval`）：BFCL v4 全量 5,217 题与 Multi-Turn 官方评分；
  - `.venv-skill`（Python 3.12，`openai` + `openai-agents`）：`Skill-Transfer` 强弱轨迹迁移与多轮评测环境；
  - **GRPO 独立环境**（Python 3.12，`PyTorch 2.8` + `Transformers 4.57.0` + `vLLM 0.11.0` + `Ray 2.50` + `verl 0.5.0.dev0`；评测采用独立 Python 3.10 + `vLLM 0.8.5`，详见 [`scripts/grpo/README.md`](scripts/grpo/README.md)）。

---

## 3. 核心实验复现命令

以下脚本均位于本仓库 `scripts/` 目录（运行前请按本地路径配置脚本顶部模型/数据目录，并确保具备空闲 GPU）：

### （1）官方全量 5,217 题 BFCL v4 评测
```bash
python -u scripts/bfcl_full5217_4gpu_eval.py
```

### （2）本地 `Qwen3-32B` Top-32 Reverse-KL OPD 全流程
```bash
python -u scripts/opd32b_stage1_rollout.py          # Stage 1: m4 K=2 On-Policy 采样
python -u scripts/opd32b_stage2_teacher_topk.py --rank 0  # Stage 2 worker 0 (run --rank 1 in parallel on GPUs 6,7)
torchrun --nproc_per_node=4 scripts/opd32b_stage3_train_rkl.py   # Stage 3: 4 卡 DDP Top-32 Reverse-KL 训练（40 步）
python -u scripts/opd32b_stage4_eval_dev.py         # Stage 4: 4 卡 Dev-630 初筛
```

### （3）全参混合 SFT 对照实验（`full_ft_golden_sft`）
```bash
python -u scripts/fullft_stage1_build_data.py       # Stage 1: 从 11,999 抽样池经 max_len=4096 过滤构建 11,285 条训练集（跳过 714 条）
torchrun --nproc_per_node=4 scripts/fullft_stage2_train.py       # Stage 2: 4 卡 DDP BF16 全参训练（192 步）
```

### （4）免权重 Skill 强→弱迁移（`Skill-Transfer`）
```bash
# 运行 Skill-Transfer 第 1 轮 BFCL Multi-Turn 强→弱迁移（train_40 + val_32）
bash scripts/st_run_mt_skill_transfer.sh runs/mt_round1
```

### （5）GRPO 附加实验校验与训练复现（`scripts/grpo/`）
```bash
# 5A) 零 GPU 校验：检查 xLAM / ToolRL / single_v3 奖励函数及 6 类多轮合成任务回放
python3 -m pip install 'jsonschema>=4.18,<5'
bash scripts/grpo/check_cpu.sh

# 5B) 完整训练与四分组 BFCL 对照评测（均默认预检，追加 --run 执行；完整参数见 scripts/grpo/README.md）
cd scripts/grpo
export GRPO_BASE_MODEL=/path/to/Qwen3-1.7B
export BFCL_BIN=/path/to/bfcl-env/bin
source env.sh
bash rl_training/single_v3/run.sh --gpus 0,1,2,3,4,5,6,7
bash rl_training/multiturn_v4/run.sh --gpus 2,3,4,5,6,7 --max-new-tokens 2048 --no-auto-eval  # 实验 E
bash rl_training/multiturn_v4/run.sh --gpus 0,1,2,3,4,5,6,7 --reward outcome --no-auto-eval  # 实验 G
```

---

## 4. 数据集来源、托管地址

本项目所有训练与评测数据均严格遵守开源协议：

| 数据来源 | 公开获取地址 | 规模 / 说明 | 本项目处理方式 |
| :--- | :--- | :--- | :--- |
| **自建可执行多轮反馈数据集**（`v3 / v5-5400 / v10_1 / v11`） | [biontzz/Qwen3-1.7B-BFCL-v4-MultiTurn-Feedback](https://huggingface.co/datasets/biontzz/Qwen3-1.7B-BFCL-v4-MultiTurn-Feedback)（Hugging Face 公开托管，349 MB LFS） | 含 `v3`（3,600 条 + 保持回放）、`v5-5400`（5,400 组）、`v10_1`（8K）、`v11`（9.6K）及 `simulator/` 源码；本仓库 `data_samples/v3_feedback_sample_10.jsonl` 提供前 10 条在线预览 | 由 `scripts/feedback_simulator/core.py` 确定性有状态环境生成器构造，覆盖 15 类多轮能力桶，经真实执行器验证终态通过后入库 |
| **BFCL v4 官方评测集**（5,217 题） | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla)（`bfcl-eval`） | 官方基准评测集 | 主要用于基准评测；Skill-Transfer 另取 Multi-Turn 子集做规则提炼与验证（冻结模型权重）。[`scripts/benchmark_guard.py`](scripts/benchmark_guard.py) 按归一化精确匹配与 5-gram shingle（≥85%）过滤长英文查询 |
| **Nanbeige/ToolMind** | [Nanbeige/ToolMind](https://huggingface.co/datasets/Nanbeige/ToolMind)（Hugging Face 上游开源语料） | 原始语料 > 1 GB，按上游协议直接从 HF 拉取 | 经格式完整性、`<think>...</think>` 闭合校验及去重后精选子集（`tm01` 15,000 条、`tm02` 39,046 条、全参混合池 2,668 条），训练时对外部思考正文降权至 `0.05` 防 CoT 膨胀 |
| **xLAM / ToolRL (RLLA)**（GRPO 附加实验） | [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) ｜ [qiancheng0/ToolRL](https://github.com/qiancheng0/ToolRL) | GRPO 单轮与多轮实验基础语料，本地按脚本重构与合成 | 由 `scripts/grpo/rl_data/` 清洗、去重并构造同领域不调用负例、语义转换正例及多轮可执行环境任务，不使用任何 BFCL 原题或答案 |
| **On-Policy 采样与 32B Top-32 软标签** | 运行时由 `m4` 自采样并经本地 `Qwen3-32B` 标注 | Top-32 `.pt` 缓存约数 GB | 可由 `scripts/opd32b_stage1_rollout.py` 与 `scripts/opd32b_stage2_teacher_topk.py` 在 20 分钟内完整复现 |

---

## 5. 模型权重与核心 LoRA 适配器获取方式

所有开源底座模型与本项目产出的核心 LoRA 适配器均已托管至 Hugging Face Hub，支持一键下载与 PEFT 加载（详见 `configs/checkpoints_and_weights_manifest.json`）：

1. **开源基础模型与本地教师模型**：
   - 学生底座：[Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)（BF16）
   - 本地强教师：[Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)（BF16，65.54 GB，用于教师上限评测与 Top-32 Logits 提取）
2. **本项目核心 LoRA 适配器公开仓库**：[biontzz/Qwen3-1.7B-BFCL-v4-ToolUse-Adapters](https://huggingface.co/biontzz/Qwen3-1.7B-BFCL-v4-ToolUse-Adapters)（488 MB LFS，共 6 个检查点）：
   - **`m4-merged-lora/`**：正交融合 LoRA（`0.55·v3 + 0.25·v5 + 0.35·tm02`，Full Overall **`34.01%`** / Full w/o **`50.48%`** / Multi-Turn **`22.62%`**）
   - **`v3-ck300/`**：阶段一自建反馈 SFT（Overall `33.49%` / Memory **`20.00%`**）
   - **`v5-5400-ck1339/`**：阶段一扩充多轮 SFT（Multi-Turn `20.00%` / Full w/o `48.24%`）
   - **`tm02-ck1628/`**：阶段一 ToolMind 强推理 SFT（Relevance **`93.75%`**）
   - **`rkl32b-ck20/`**：本地 `Qwen3-32B` Top-32 Reverse-KL OPD 适配器（$\|\Delta W\|_F = 0.2757$，Overall **`33.77%`** / Full w/o **`49.77%`**，5/7 大类高于 `m4`）
   - **`opd-ck10/`**：10 步 On-Policy DPO 适配器（$\|\Delta W\|_F = 0.0574$，Overall `33.27%` / P95 **`54.98s`** / 截断 **`29`**）

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset

# 一键加载 m4 正交融合模型
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", torch_dtype="bfloat16", device_map="auto")
m4 = PeftModel.from_pretrained(base, "biontzz/Qwen3-1.7B-BFCL-v4-ToolUse-Adapters", subfolder="m4-merged-lora").merge_and_unload()

# 可选叠加 rkl32b-ck20（OPD）或 opd-ck10（极微扰动 DPO）
rkl = PeftModel.from_pretrained(m4, "biontzz/Qwen3-1.7B-BFCL-v4-ToolUse-Adapters", subfolder="rkl32b-ck20")

# 一键加载自建可执行多轮反馈数据集
ds = load_dataset("biontzz/Qwen3-1.7B-BFCL-v4-MultiTurn-Feedback", data_files="v3/train.jsonl")
```
