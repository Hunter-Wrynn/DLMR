# ViLMA 训练思路简述

> **整体目标**: 构建“视觉信息 + 逻辑推理”双分支的跨模态记忆增强多模态大语言模型

---

## 整体流程概述 (用于 Abstract)

### 核心创新

ViLMA (Vision-Language Memory Augmentation) 提出了一个**三阶段训练框架**，为多模态大语言模型 (MLLM) 引入**双分支跨模态潜在记忆**机制（视觉信息 / 逻辑推理），提升视觉感知与推理的协同能力。

### 关键组件

1. **Dual-Latent Memory (双分支潜在记忆)**
   - 仅维护两组可学习的记忆向量：`visual_latents (M_v)` 与 `reasoning_latents (M_r)`
   - `visual_latents`: 聚焦视觉线索摘要（属性、位置、对象关系等）
   - `reasoning_latents`: 聚焦推理线索摘要（规则、约束、可计算信息等）

2. **Memory Injector (记忆注入器)**
   - 以冻结的 MLLM 为基座，在注入器分支引入 LoRA
   - 将 latents 拼接到序列末尾，经 MLLM 上下文化后得到 `memory_tokens`
   - `memory_tokens` 作为额外 token 注入推理过程，无需改动 MLLM 架构

3. **Memory Router (记忆路由器)**
   - 在生成时的可插入位置输出离散动作，路由选择记忆类型与预算
   - 记忆类型：`Visual / Reasoning`
   - 预算：`token_num ∈ {4, 8, 16}`

### 训练流程

```
阶段划分:
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: Latent Memory Cold-Start (记忆向量冷启动)         │
│ ────────────────────────────────────────────────────────── │
│ 目标: 仅预热 visual/reasoning 两组 latents                  │
│ 方法: 自监督表征对齐 + 分离约束                             │
│ 数据: ShareGPT4V 100K (无需答案标注)                        │
│ 输出: latents.ckpt (visual_latents + reasoning_latents)     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ Stage 2: Memory Injector Training (记忆注入器训练)         │
│ ────────────────────────────────────────────────────────── │
│ 目标: 让 memory tokens 对任务性能产生增益                   │
│ 方法: SFT (监督学习) / GRPO (强化学习)                      │
│ 数据: 多模态推理数据集 (Openmmresoner)           │
│ 输出: injector.ckpt (injector LoRA + latents)               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ Stage 3: Memory Router Training (路由控制训练)             │
│ ────────────────────────────────────────────────────────── │
│ 目标: 训练自适应记忆控制器                                  │
│ 方法: GRPO (强化学习) - 智能选择记忆策略                    │
│ 决策: 策略 [Visual/Reasoning] × Token数 [4/8/16]            │
│ 输出: router.ckpt (动作策略网络)                             │
└─────────────────────────────────────────────────────────────┘
```

### 推理流程

```
推理时的完整流程:
输入: 图像 + 问题
    ↓
┌──────────────────────────────────────┐
│ 1. Prompt-End 注入 (固定)            │
│    在 prompt 末尾注入 visual_latents  │
│    → memory_tokens_v [B, M_v, H]     │
└──────────────────────────────────────┘
    ↓
┌──────────────────────────────────────┐
│ 2. 生成中路由注入 (可选)              │
│    在 delimiter 后的可插入点：         │
│    Router 选择 Visual/Reasoning + k   │
│    Injector 生成 k 个 memory tokens   │
│    → memory_tokens [B, k, H]          │
└──────────────────────────────────────┘
    ↓
┌──────────────────────────────────────┐
│ 3. 增强推理                           │
│    [image, question, memory_tokens]  │
│    → MLLM 生成答案                    │
└──────────────────────────────────────┘
```

### 核心优势

| 优势 | 说明 |
|------|------|
| **双路表示** | 显式分离“视觉信息/逻辑推理”两类记忆，减少相互干扰 |
| **跨模态融合** | 深度融合视觉和语言特征，非简单拼接 |
| **自监督预热** | Stage 1 无需标注，大规模数据预训练 |
| **灵活训练** | Stage 2 支持 SFT 和 GRPO 两种方式 |
| **自适应控制** | Stage 3 智能选择记忆策略和资源使用 |
| **参数高效** | 额外模块参数远小于基座模型，保持基座冻结 |
| **即插即用** | 记忆向量拼接增强，无需修改 MLLM 架构 |

### 技术贡献

1. **面向 MLLM 的双分支跨模态潜在记忆框架**
   - 将视觉线索与推理线索显式拆分为两路可控记忆，适配视觉-语言推理场景

2. **创新的三阶段训练范式**
   - Stage 1: 冷启动预热两组 latents（无答案标注）
   - Stage 2: 任务训练 memory injector（SFT/GRPO）
   - Stage 3: 路由控制训练 memory router（Visual/Reasoning + 4/8/16）

3. **高效的记忆增强机制**
   - 隐式记忆向量拼接，无需重训 MLLM
   - 支持 SFT 和 GRPO 灵活训练
   - 自适应选择记忆策略和资源

### 预期效果

在多模态推理任务上相比 baseline 提升:
- **视觉细节任务** (BLINK): +8-12%（prompt-end `visual_latents` + 生成期偏向 Visual 注入）
- **知识/文本推理任务** (MMMU): +5-8%（生成期偏向 `reasoning_latents` 注入）
- **数学推理任务** (MathVerse): +10-15%（生成期偏向 `reasoning_latents` 注入）
- **综合任务** (MMStar, MMVet): +6-10%（prompt-end `visual_latents` + 生成期 Visual/Reasoning 交叉注入）

参数效率:
- Stage 1/2/3 的新增参数取决于 memory token 数、是否启用融合层与分类头规模；整体保持“参数高效、基座冻结”的设计目标。

---

## Stage 1: Latent Memory Cold-Start (记忆向量冷启动)

### 一、训练目标

仅对两组 latents 进行“冷启动”预热，使其从随机向量变为可用的潜在记忆表征：

| 分支 | 参数 | 作用 |
|------|------|------|
| **Visual** | `visual_latents (M_v)` | 用于 prompt-end 注入，提供稳定的视觉线索摘要 |
| **Reasoning** | `reasoning_latents (M_r)` | 用于生成中的注入，提供推理线索摘要 |

### 二、核心思路

- **冻结 Base MLLM**：不更新任何基座参数
- **不训练 Injector LoRA**：Stage 1 只预热 latents，使其与 Stage 2 的任务训练更分离
- **自监督表征对齐**：不依赖答案标注，训练目标是“latents 能压缩上下文信息”

### 三、训练方式（自监督）

对同一条输入上下文，构造 teacher/student 两路表征并做对齐：

- **Teacher**：冻结 MLLM 在“无 latents”条件下得到 pooled hidden 表征 `t`
- **Student**：将 latents 追加到序列末尾，经冻结 MLLM 上下文化得到 latents hidden，并 pooled 为 `z`
- **对齐损失**：最小化 `1 - cos(z, t)`（或 MSE）
- **分离约束（可选）**：最小化 `|cos(pool(visual), pool(reasoning))|`，避免两路退化为相同表征
- **交叉注入策略（对齐推理分布）**：
  - prompt-end：固定注入 `visual_latents`
  - 生成期可插入点（delimiter 后）：在 `visual_latents` 与 `reasoning_latents` 间交替或按概率采样；并对 `token_num ∈ {4,8,16}` 做子采样（取前 k 个 latents），使两组 latents 在不同预算下均可用

**让两路更“真·Visual / 真·Reasoning”的可解释性约束（推荐）**：

为避免两组 latents 仅学到“两个不同分布的记忆”，Stage 1 额外引入“双 teacher 对齐 + 交叉负对齐”的约束。对冻结 MLLM 的最后层 hidden `H_teacher`，构造：

- 视觉 teacher：`t_v = pool(H_teacher[image_positions])`
- 推理 teacher：`t_r = pool(H_teacher[text_positions])`

其中 `image_positions` 可由 VLM 的图像占位符 mask 得到（无图样本则跳过 `t_v`），`text_positions` 为非图像位置。令 `z_v = pool(visual_latents_hidden)`、`z_r = pool(reasoning_latents_hidden)`，则：

```
L_pos = (1 - cos(z_v, t_v)) + (1 - cos(z_r, t_r))
L_neg = relu(cos(z_v, t_r) - m) + relu(cos(z_r, t_v) - m)
L_sep = |cos(z_v, z_r)|
L_stage1 = L_pos + λ_neg * L_neg + λ_sep * L_sep
```

直观上：visual_latents 只被鼓励贴近“图像相关表征”，reasoning_latents 贴近“文本/推理表征”，并显式压制“对错目标的混淆”。

### 四、衔接关系

Stage 1 产出 `latents.ckpt` 作为初始化；进入 Stage 2 后继续在任务数据上训练 memory injector（并可开启 LoRA）。

---

## Stage 2: Memory Injector Training (记忆注入器训练)

> **核心目标**：训练 memory injector 让 `memory_tokens` 对任务性能产生增益（SFT/GRPO），基座 MLLM 始终冻结

### 一、Injector 机制

给定上下文序列，在特定位置追加一组 latents，经 MLLM 上下文化后取回其 hidden states，作为 `memory_tokens` 注入推理过程。

### 二、注入策略（与 Stage 3 对齐）

- **prompt-end augmentation（固定）**：始终注入 `visual_latents`，得到 `memory_tokens_v`
- **inference augmentation（训练期交叉 / 推理期路由）**：
  - Stage 2 训练阶段：在 delimiter 后的可插入点，对 `visual_latents` / `reasoning_latents` 做交替或随机采样，并对子采样 `token_num ∈ {4,8,16}`（取前 k 个 latents）以覆盖不同预算
  - Stage 3 推理阶段：由 memory router 动态选择注入 `visual_latents` 或 `reasoning_latents`，并选择 `token_num ∈ {4,8,16}`

### 三、训练方式

- **SFT**：用带标注答案的任务数据最小化 CE loss
- **GRPO**：对每个问题采样多次生成，用组内相对优势优化（并加入 KL 约束）
 - **弱保持约束（可选）**：为保持两路分工，可在任务损失外加入很小的 `ε*(L_neg + L_sep)`，防止 Stage 2 把两路再次学回同质化

### 四、冻结/可训练参数

**冻结**：
- ✅ Base MLLM 全部参数
- ✅ Memory Router（Stage 3）

**可训练**：
- ✅ `visual_latents` 与 `reasoning_latents`
- ✅ Injector LoRA（Stage 2 开启）
- ✅ （可选）embedding 投影层（若 injector/reasoner hidden size 不同）

---

## Stage 3: Memory Router Training (路由控制训练)

> **核心目标**：在生成中的可插入点，学习选择“注入哪类记忆 + 注入多少 token”，从而在性能与开销间自适应权衡

### 一、决策空间

- 记忆类型：`strategy ∈ {Visual, Reasoning}`
- 预算：`token_num ∈ {4, 8, 16}`
- 动作数：`2 × 3 = 6`
- 约束：prompt-end 始终走 Visual（不参与路由），路由仅发生在生成过程的可插入点

### 二、GRPO 训练

对每个样本采样若干次生成（覆盖不同动作），用任务 reward 计算组内优势，并对触发点的动作 log-prob 做策略优化（含 KL 约束）。

### 三、奖励（示例）

组合 reward 可写为：`accuracy_reward + efficiency_reward`

- **accuracy_reward**：答案正确性（0/1 或 soft score）
- **efficiency_reward**：倾向更小的 `token_num`（仅在正确时计入）
  - 最大预算 16，效率得分 `1 - token_num/16`

### 四、冻结/可训练参数

**冻结**：
- ✅ Base MLLM
- ✅ Memory Injector（来自 Stage 2）

**可训练**：
- ✅ Memory Router（动作策略网络）

---

*文档生成日期: 2025-12-31*
*最后更新: 2026-01-19*
*适用版本: ViLMA v3.0*
