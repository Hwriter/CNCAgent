# 参考仓库调研笔记：Joshua-Zhang-Jiaquan/cnc（CADAgent）

- 调研对象：https://github.com/Joshua-Zhang-Jiaquan/cnc
- 调研时间：2026-12-16
- 调研快照：`7101b8d` *feat: adaptive generalization — registry-driven families, bounded repair, pilot sections*（2026-05-29）
- 规模：194 个纳入版本管理的文件，其中 88 个 `.py`、89 个 `.md`、1 个 `.pt`（GNN 权重）、6 个 yaml、6 个 json
- 我的项目对照栈：Python + FastAPI + LangGraph + MCP + DeepSeek，前端 React，自研 Agent Harness，要求完整执行记录

---

## 0. 一句话结论

这是一个**单机、CLI 驱动、确定性为主**的「STEP → 特征 → 矢量 → 刀路 → G-code → 体素校验 → 有界修复 → episode 记忆」流水线，外面套了一层**自研编排壳**（`cam_agent/`）。它**不是** LangGraph 式的 LLM Agent 系统：全仓只有**一处 LLM 调用**（OpenAI 兼容 Chat Completions，`cam_agent/planner.py`），作用是「在已有动作集合里选一组」，且失败/缺 key 一律回退到规则。

所以它真正的价值不在「Agent」，而在四件工程事：

1. **注册表驱动的声明式契约**（加工族 / 方法 / 仿真器 / 修复算子），把「能做什么」写成了数据；
2. **证据优先的权威模型**（GPU 体素校验是唯一权威，TCP 分析只能建议不能翻案）；
3. **first-bad-stage 定位 + 有界修复**（最多 N 轮、算子有自动化等级、人在环算子永不自动执行）；
4. **执行记录即数据**（job 目录 → `summary.json` / `tool_runs.json` / `decisions.json` / `repair_attempts.json` → `episode.json` → 长期记忆 `skills/`）。

几何部分：**用真实几何内核（OpenCASCADE / OCP）做面级解析与投影**，但整体是「2.5D + A 轴摆头」的强假设实现，且核心是两个万行级单文件里堆叠的经验启发式（`_recover_*` / `_filter_*` / `_stabilize_*`），**不是通用 CAM 内核**。

---

## 1. 技术栈与目录组织

### 1.1 技术栈（实测，非文档宣称）

| 维度 | 实际情况 | 证据 |
|---|---|---|
| 语言 | Python 3（大量 `from __future__ import annotations`、PEP 604 联合类型注解） | 全仓 |
| 几何内核 | **OpenCASCADE（OCP，pythonocc 同源）**：STEP 读写、面/边遍历、`BRepAdaptor_Surface`、`BRepAlgoAPI_Section`、`GCPnts_AbscissaPoint` | `step-ai-cam/gcode/occt_vectors.py#L24-L77` |
| 几何辅助 | 自写 `step_synth/synth/occ_utils.py`（面采样、面法向、圆柱轴/半径、STL 导出） | `occt_vectors.py#L14-L22` |
| 深度学习 | PyTorch，**DGCNN(EdgeConv) + 两层 GraphSAGE 的面分类网络**（6 维点特征 + 24 维几何签名，5 类标签） | `step-ai-cam/step_synth/train/models.py#L47-L115` |
| 校验 | numpy + trimesh + 可选 Kaolin(GPU)/PyEmbree，体素布尔仿真 | `gcode-test/GPU_gcode_volume_check.py#L1-L16` |
| Agent/LLM | **无 LangChain/LangGraph/AutoGen**；裸 `urllib.request` 调 OpenAI 兼容接口 | `cam_agent/planner.py#L288-L303` |
| Web/API | **完全没有**：无 FastAPI、无 MCP、无 React 前端，`.opencode/package-lock.json` 只是 OpenCode 插件依赖 | 全仓 grep 无命中 |
| 测试 | 无 pytest 工程；`cam_agent/test_*.py` 是「裸 assert 函数」，且 import 路径写死 `parents[2]/"cnc"`，实际不可直接跑 | `cam_agent/test_repair_loop.py#L7-L14`、`AGENTS.md#L84-L88` |
| 构建 | 无 `pyproject.toml` / `setup.py`，用 `python -m compileall` 当语法门槛 | `AGENTS.md#L77-L83` |
| 运行环境 | 多解释器：torch 环境跑推理、OCC 环境跑几何/流水线、validator 环境跑校验，靠 subprocess 串起来 | `cam_agent/tools.py#L134-L203`、`AGENTS.md#L62-L66` |

### 1.2 目录结构（含规模）

```
cnc/
├── step-ai-cam/                     # 「老的」核心几何与 CAM 实现
│   ├── step_synth/
│   │   ├── synth/                   # 合成数据集生成器（OCC 布尔造零件 + 打标签）
│   │   │   ├── config.py            # 标签编号 + 生成参数（尺寸/孔径/阵列/倒角概率…）
│   │   │   ├── base_solids.py features.py scenarios.py boolean_history.py
│   │   │   ├── exporter.py postprocess.py occ_utils.py
│   │   │   └── generate_dataset.py stats_coverage.py
│   │   └── train/                   # 训练 / 推理
│   │       ├── models.py (4.1K)     # DGCNN + GraphSAGE 面分类
│   │       ├── dataset.py (31K) train.py (23K) test.py
│   │       ├── infer.py (2085 行)   # 单件推理 + 后处理清洗 + 着色 STEP 导出
│   │       ├── occ_infer.py (35K)   # OCC 侧的几何采样/对齐/导出子进程
│   │       └── batch_infer.py
│   ├── gcode/
│   │   ├── interfaces.py (1K)       # MachiningFace / VectorLoop / PlaneFrame / ToolConfig
│   │   ├── occt_vectors.py (10455 行)  # STEP+标签 → 2D 矢量（主力，巨型单文件）
│   │   ├── toolpath.py (7726 行)       # 矢量 → G-code（巨型单文件，generate_gcode 占 3400 行）
│   │   ├── feature_scan.py (24K)       # 可加工区域扫描（top/side/sections 候选）
│   │   ├── run_pipeline.py (1073 行)   # 低层 CLI 主流程 + 顶层开口过滤/去重
│   │   ├── tooling.py analyze_nc_tcp.py
│   │   └── README.md INTERFACES.md AGENTS.md
│   └── runs/face_gnn_best.pt        # 训练好的权重
├── gcode-test/                      # 校验 / 诊断 / 优化 / 回归门
│   ├── gcode_volume_check.py        # CPU 体素仿真（2829 行）
│   ├── GPU_gcode_volume_check.py    # 同上，切片加速可插拔（Kaolin→Embree→trimesh）
│   ├── target_region_coverage.py    # 目标面覆盖率判定（1266 行）
│   ├── optimize_gcode_multi_strategy.py / bo_optimize_gcode_multi_strategy.py (231K!)
│   ├── run_issue_summary.py / run_auto_optimize.py / run_cli_support.py  # 薄 CLI 包装
│   ├── run_unknown_part_benchmark.py (68K)  # shadow→admitted 准入门
│   ├── run_geometry_perturbation_regression.py audit_*.py run_optimizer_logic_smoke.py
│   └── benchmarks/{manifests,shadow_unknown,admitted_unknown,episode_memory}
├── cam_agent/                       # ★ 自研编排壳（"agent"在这里）
│   ├── run_agent.py (9.4K)          # 唯一正式入口（argparse 50+ 参数）
│   ├── orchestrator.py (1043 行)    # 作业驱动：串阶段、记 trace、跑修复
│   ├── rules.py (5.4K)              # 确定性计划（护栏层）
│   ├── planner.py (14.5K)           # 规则计划 + 受约束 LLM 计划 + 守卫
│   ├── tools.py (19.7K)             # 全部阶段的外部工具封装（subprocess + 流式日志）
│   ├── families.py (5.1K)           # 加工族注册表
│   ├── methods.py (4.3K)            # 方法/产物流注册表
│   ├── simulators.py (8K)           # 仿真器注册表 + PassCriteria
│   ├── sim_evidence.py (10K)        # 归一化证据 + 权威/建议合并
│   ├── repair_loop.py (9.7K)        # RepairController 状态机（有界）
│   ├── pilot_adapter.py             # 试用族（sections）适配 + capability_gap
│   ├── models.py summary_schema.py env_defaults.py
│   ├── run_direct_gcode.py validate_single.py
│   └── evolution/                   # episode / 记忆 / 修复引导 / promotion
│       ├── models.py (14.5K) CapabilityProfile / FailureEpisode / WorkflowVariant …
│       ├── episode_schema.py        # EpisodePayload v2（13 个顶层字段）
│       ├── build_episode.py (810 行) case_memory.py (670) capability_profile.py
│       ├── stage_localizer.py       # first-bad-stage 判定
│       ├── capability_router.py workflow_search.py operator_manifest.py
│       ├── repair_guidance.py (679) reward.py promotion.py promotion_miner.py promotion_drafts.py
│       └── taxonomy.py
├── skills/                          # ★ "长期记忆"：给人和 agent 读的知识资产
│   ├── infer-machining-features/ top-hole-toolpath/ side-hole-toolpath/
│   ├── simulation-optimization/ training-data-and-training/
│   │   └── SKILL.md + references/ + agents/openai.yaml
│   └── references/
│       ├── capability-taxonomy/{taxonomy.v1.json, failure-modes.md, repair-operators.md,
│       │                          path-families.md, geometry-archetypes.md, promotion-gates.md}
│       ├── function-contracts/*.md   # 关键函数的「行为契约卡」（含不变量/禁止事项）
│       ├── issue-patterns/*.md       # 症状 → 阶段 → 归属函数 的排障卡片
│       ├── ISSUE_ROUTING_MAP.yaml    # 症状 → 阶段/函数 的路由表（机器可读）
│       └── AGENT_EVOLUTION_*.md AUTONOMOUS_NEW_PART_PLAYBOOK.md …
├── .opencode/commands/{run_agent,build_episode,benchmark,promote}.md  # 斜杠命令 = 给 LLM 的作业说明书
├── opencode/README.md
├── AGENTS.md                        # 给编码 agent 的仓库宪法（结构/命令/风格/禁忌）
└── README.md
```

**观察**：`step-ai-cam/` 是历史资产（命名带连字符、双导入 bootstrap、中英混注释），`cam_agent/` 与 `gcode-test/` 是新写的（Path、dataclass、类型注解、英文注释）。**模块边界不是按领域切的，而是按「谁先写」切的**——这是它最大的结构性债务。

---

## 2. Agent 是怎么编排的（harness / 状态 / 工具 / trace）

### 2.1 有没有自研 harness？——有，但很小，且是「流水线驱动器」

`cam_agent/orchestrator.py` 的 `CamAgent.run()`（`orchestrator.py#L876-L1043`）就是全部：

```
prepare_input → infer → scan → capability_profile →
plan(rules|LLM) → generate(top/side/full) → [validate] → [bounded repair] →
[optimize] → summary.json + manifest.json
```

特点：

- **同步、单进程、无事件循环、无状态机框架**；阶段顺序写死在 `run()` 里（`#L877-L964`）。
- **"状态"就是 job 目录**：`JobPaths`（`cam_agent/models.py#L85-L131`）在磁盘上预建 `input/ infer/ scan/ vectors/ gcode/ validate/ optimize/ trace/`，每阶段只做「读上游文件 → 写本阶段文件」。没有内存状态存储、没有 checkpoint、没有 resume。
- **失败即抛**：infer/scan 失败直接 `raise RuntimeError(...)` 并提示去看 `trace/01_infer.stderr.log`（`#L893-L901`）。只有 validate/optimize 失败被降级为「记录 + 继续」。
- **进度条是手算百分比**：`_split_progress_range(40, generate_end, len(actions))`（`#L926`）。

> 结论：它叫 agent，实质是**带证据留痕的 ETL 编排器**。对你的意义：**harness 的复杂度不在调度，在「记录什么」**。

### 2.2 计划层：确定性规则是主干，LLM 是可选装饰

- `rules.build_execution_plan()`（`cam_agent/rules.py#L64-L131`）：从 `scan` 输出的 `options_by_key` 里，按**注册表**迭代出动作，无 `if key == "top_holes"` 硬编码；两族都命中时追加 combined 动作。
- `planner.OpenAICompatiblePlanner`（`planner.py#L247-L308`）：把 `scan_payload` + **确定性参考计划** + capability profile + workflow variants 一起塞进 prompt，要求只输出 `{actions:[{tool:"generate_gcode",selection_keys,side_mode_candidates,rationale}]}`；再用 `_guard_plan()`（`#L76-L132`）做白名单过滤：非法 tool 丢、key 必须在 `available_keys` 内、side_mode 只允许 `legacy`、去重；**结果为空或异常 → 回退规则计划**并写 `planner_backend="rules-fallback"`。
- 一个值得引以为戒的细节：`decide_side_mode_candidates()`（`rules.py#L39-L61`）**四个分支全都返回 `legacy`**，也就是说这个「LLM 规划器」的决策空间实质只剩「要不要合并 top+side」。**决策空间坍缩后，LLM 只是昂贵的噪声源**——这正好反向证明：LLM 只能用在「有真实多分支且分支有可验证后果」的地方。

### 2.3 工具封装：subprocess + 结构化 `ToolRunRecord`

`cam_agent/tools.py` 是全部外部能力的唯一出口（infer / scan / generate / validate / optimize / issue_summary）：

- 每条命令都过 `_run_command()`（`#L134-L203`）：`subprocess.Popen` + 两个线程泵 stdout/stderr → **同时落盘 `trace/<step>.stdout.log` 和实时打到控制台**，每 15 秒打一条心跳，返回 `ToolRunRecord{name,status,command,cwd,returncode,stdout_path,stderr_path,outputs,details,elapsed_sec}`（`models.py#L137-L150`）。
- **命令即数据**：`command` 是 `List[str]`，完整落进 trace，可复现。
- 阶段名有稳定前缀序号：`01_infer` / `02_scan_part` / `03_generate_<slug>_<mode>` / `04_validate_<file>` / `04b_issue_summary_<file>` / `05_optimize_<file>`，**日志文件名天然带执行顺序**。
- scan 阶段甚至是把一小段 Python 用 `-c` 内联注入子进程执行（`#L254-L283`）——因为 scan 依赖 OCC 环境的解释器。这是「多解释器」代价的直接体现：**为了跨环境，工具层被迫接受内联脚本这种脏做法**。

### 2.4 trace / 日志：四件套 + schema 校验

一次 job 产出（`README.md#L220-L250`、`cam_agent/README.md#L302-L317`）：

```
job/
  input/ infer/ scan/ vectors/ gcode/ validate/ optimize/
  trace/
    tool_runs.json            # 每次子进程调用（含命令、返回码、日志路径、耗时、产出）
    decisions.json            # 关键决策（job_initialized / execution_plan / retry_generate_gcode / pilot_capability_gap …）
    capability_profile.json   # 该零件的能力画像（可被 validation 反向富化）
    repair_attempts.json      # 每个候选生成/修复尝试（触发失败模式、前后证据、是否被选为最佳）
  manifest.json               # config + job 路径 + summary 的整包快照
  summary.json                # 顶层汇总，带 schema_version="cam_agent.summary.v3"
  evolution/episode.json      # 进化 episode（可选 --emit-episode）
```

`summary.json` 是**强 schema**：`summary_schema.py#L8-L31` 列出 22 个必需顶层键与 5 组必需嵌套键，写入前 `assert_summary_payload()` 直接抛错（`orchestrator.py#L1033`）。这是全仓最值得抄的一个「小设计」：**执行记录的 schema 是代码里的常量，不是文档里的约定**。

`RepairAttemptRecord`（`models.py#L153-L178`）字段设计也很到位：`attempt_id / action_id / candidate_slug / selection_keys / side_mode / attempt_role(baseline|baseline_fallback|repair…) / workflow_key / operator_keys / trigger_stage / trigger_failure_modes / trigger_attempt_id / rationale / generation_status / validation_status / chosen_as_best / successful / gcode_path / vectors_path / validation_report_path / metrics / notes`。**一条记录就能回答「为什么重试、重试了什么、结果如何、最后为什么选它」。**

### 2.5 有界修复：状态机 + 自动化等级闸门

`cam_agent/repair_loop.py`：

- `RepairState`：`initial → zoom_in → apply_operator → revalidate → (passed|zoom_out|exhausted)`（`#L13-L20`）。
- `RepairController(max_iterations=3).run(evidence, validator_fn, get_operator_fn, apply_operator_fn)`（`#L31-L114`）：
  - 失败信号从归一化证据里提取：`collision_detected / missing_cut_detected / repeat_route_detected / target_coverage_drop / tool_reach_or_non_cutting_shank_risk / geometry_or_path_family_mismatch`（`#L153-L175`）；
  - 信号 → 候选算子表 `FAILURE_MODE_OPERATORS`（`evolution/workflow_search.py#L98-L126`）；
  - **只执行 `automation_level ∈ {deterministic, bounded_search}` 的算子**，`human_review` 的永不动（`operator_manifest.is_auto_executable`，`#L137-L138`）；
  - **同一 (算子, 参数) 签名只试一次**（`#L139-L141`）；
  - 同一 failure family 连续失败 ≥2 次就 `zoom_out` 扩大候选（`#L54-L68`）；
  - 每轮把 `before_evidence / after_evidence` 全量记进 attempts（`#L91-L101`）。
- 另有 `orchestrator._bounded_mode_switch_repairs()`（`#L563+`）做「side 模式切换」这一条最保守的自动修复，`--adaptive-repair` 默认关闭，**必须显式开**。

### 2.6 验证权威模型（这点设计非常好）

- `simulators.py`：`SimulatorSpec{sim_id, category(GPU|ANALYTICAL|TCP), is_authoritative, is_available, evidence_fields}`；`gpu_voxel` 是唯一 `is_authoritative=True`（`#L99-L127`）。
- `PassCriteria`（`#L26-L35`）：`max_collisions / max_missing_cuts / max_repeat_routes / min_coverage_ratio(0.9) / require_no_reach_flags`，按 family 注册（`#L134-L160`）。
- `sim_evidence.SimulationEvidence`（`#L33-L60`）：任何仿真器都归一化成同一张证据卡；`combine_evidence()` 规则写明「**建议性证据永不推翻权威结论**」「仿真器不可用要显式记 unavailable，不能当 pass」（`#L14-L18`）。

---

## 3. CAD/CNC 几何部分：真实内核 + 强假设 + 启发式泥潭

### 3.1 是真几何内核吗？——是，但只用到「面级」

- 真 OCP：`STEPControl_Reader` 读 STEP、`TopExp_Explorer` 遍历面/边、`BRepAdaptor_Surface` 判面类型、`BRepAdaptor_Curve`+`GCPnts_AbscissaPoint` 按弧长采样边、`BRepAlgoAPI_Section` 做平面剖切（`occt_vectors.py#L24-L77`）。
- 输出**不是** B-Rep/网格，而是中间表示 `MachiningFace{face_id, label, label_name, frame(origin/x_dir/y_dir/normal), loops[VectorLoop{points[(u,v)], closed}], meta}`（`gcode/interfaces.py#L8-L31`）。即：**把 3D 面压成「一个平面坐标系 + 若干 2D 闭合/开放折线」**。
- 后续刀路全部在 2D 上做：偏置、简化、去自交、排序、连接、抬刀。G-code 坐标再按「刀尖沿刀轴后退 `BASE_POINT_FROM_TIP_MM`(默认 200mm)」换算回机床基准点（`gcode/README.md#L13-L17`）。

### 3.2 强假设（决定了它「不是通用 CAM」）

| 假设 | 证据 |
|---|---|
| 只处理**平面 + 圆柱面**；锥面并进 `OTHER_PLANE`，圆环/样条/球面并进 `HOLE_SIDE`（不稳定类直接合并掉） | `step_synth/synth/config.py#L5-L14` |
| 机床是**A 轴绕 Y 摆动**的 4 轴（A=0 朝 -Z，A>0 朝 -X，A<0 朝 +X），刀轴只在 XZ 平面内旋转 | `gcode/toolpath.py#L8-L16`、`gcode/README.md#L13-L17` |
| 加工族只有 **顶面孔 / 侧面孔 / （试用）型腔截面**，侧孔模式实际只有 `legacy` 一种 | `cam_agent/families.py#L48-L74`、`rules.py#L39-L61` |
| 进料是**已对齐到机床象限**的 STEP（infer 会先平移 + 自动旋转），Ymin≥0、Zmax≤0 | `gcode/INTERFACES.md#L22-L24`、`infer.py#L1809-L1820` |
| 刀具简化为「半径 r + 有效切削长度 8mm 的短圆柱」或「球头」 | `gcode-test/gcode_volume_check.py#L43-L44` |
| 特征扫描用**轴标签粗分类**（法向/圆柱轴 → X/Y/Z/OTHER）筛掉斜向特征 | `gcode/feature_scan.py#L18-L51`、`#L84-L112` |

### 3.3 GNN 到底做了什么

- 任务：**面分类（5 类）**，不是生成几何。标签定义 `OTHER_PLANE=0, SECTION=1, HOLE_BOTTOM=2, HOLE_SIDE=3, OTHER_CYLINDER=4`（`synth/config.py#L5-L24`）。
- 模型：每个面采样 64 点（6 维：坐标+法向）→ `FaceDGCNN`(3 层 EdgeConv, k=8, 128 维) 得到面内嵌入；24 维几何签名过 MLP；两者拼起来过两层 `GraphSageLayer`（面邻接图，由共享边构建）→ 线性头输出 5 类（`train/models.py#L47-L115`）。
- 训练数据：**自己造**。`synth/` 用 OCC 在 95–175mm 基体上做布尔：孔/孔阵列/型腔/凸台/倒角/圆角，随机参数化，同时把布尔历史里的面打上标签并导出 `labels.json / points.json / tris.json`（`synth/config.py#L31-L120`、`synth/features.py`、`boolean_history.py`）。
- 推理（`train/infer.py`，2085 行）：先用 OCC 子进程做**对齐+自动旋转**（`#L1809-L1820`），采样面点与 geom_sig → 前向 → 取 argmax，再做**一大堆几何后处理清洗**：`_build_hole_groups / _apply_hole_groups / _smooth_sections / _cleanup_plane_holes / _cleanup_outer_chamfer_planes / _cleanup_outer_cylinder_fillet / _cleanup_low_z_outer_faces / _cleanup_bottom_outer_faces / _cleanup_boundary_hole_planes / _cleanup_left_right_outer_faces / _enforce_hole_membership / _apply_other_cylinder_label`（`#L226-L1483`），最后导出**着色 STEP**（按标签刷色，供下游按色取面）+ JSON。
- 关键判断：**GNN 只负责「粗筛候选面集」，真正的正确性靠下游几何规则 + 体素校验兜底**。`--max-attempts` 会重试直到「所有目标面都着色成功」（`#L1799-L1805`）——这已经是在用规则补模型。

### 3.4 几何流水线的数据契约

```
STEP ──infer──► *_pred.json {schema_version, step_file, label_def, faces:[{face_id,label,label_name,score,geom_sig{centroid,surf,axis_dir,radius,…}}]}
              + *_pred.step（同几何、按标签着色、已对齐机床象限）
      ──feature_scan──► feature_scan.json {options:[{key}], stats{labels:{…}}, options_by_key{top_holes,side_holes,…}}
      ──run_pipeline/occt_vectors──► *_vectors.json {schema_version, faces:[{face_id,label,label_name,frame{origin,x_dir,y_dir,normal},loops[{closed,points[[u,v]]}],meta}]}
      ──toolpath──► *.nc（G-code，基准点坐标）
```
（`gcode/INTERFACES.md#L1-L62`、`tools.py#L254-L283`）

### 3.5 代码组织：这是最该「反面学习」的部分

| 文件 | 行数 | 症状 |
|---|---|---|
| `gcode/occt_vectors.py` | **10455** | ~120 个顶层函数，其中 `extract_complex_side_hole_vectors` **单函数跨 L4214–L7333（3100+ 行）**；命名全是被症状驱动的补丁：`_recover_grouped_opening_segments`、`_recover_boundary_hole_bottom_faces`、`_stabilize_other_plane_openings`、`_verify_z_coverage`、`_append_z_coverage_fallbacks`、`_dedup_side_faces_by_world_geom`… |
| `gcode/toolpath.py` | **7726** | `generate_gcode` **单函数跨 L4316–L7721（3400+ 行）**，内含偏置/圆角/连接线/排序/抬刀/补偿全部逻辑；另有 `_tool_comp_points_legacy`(L2756–3506) 与 `_tool_comp_points_stable`(L3612–4303) 两份并存 |
| `gcode-test/bo_optimize_gcode_multi_strategy.py` | 231KB | 贝叶斯优化 + 全部策略混在一个文件 |
| `gcode/run_pipeline.py` | 1073 | 顶层开口的「按 XY 去重 / 按 span 过滤 / 按 Z 分层」等目标选择规则与 CLI 混在一起 |

**这些规则的来源是「某个零件出错了 → 加一个 if / 加一个 recover 函数」**，仓库自己也承认：`skills/references/issue-patterns/` 里 7 张卡片全是这类症状-补丁记录；`README.md#L295-L301`「当前限制」直接写「结构性修复往往要改 `occt_vectors.py` 或 `toolpath.py`」。

**它用「函数契约卡」来对冲这个债务**（`skills/references/function-contracts/*.md`，13 张，如 `toolpath._tool_comp_points.md`、`occt_vectors.extract_hole_openings.md`）：把巨型函数的**输入不变量、禁止事项、已知坑**写成外部文档，并用 `validate_function_contracts.py` 做结构化校验、用 `run_function_contract_blind_rebuild_drills.py`（90KB）做「盲重建演练」——**这是把「不可维护的代码」转化成「可迁移的知识」的实用手段**，但对你的新项目应该是「避免走到这一步」。

### 3.6 可测试性 / 可复现性

- 有**字节级回归**意识：`skills/README.md#L32-L42` 记录「skills-only live-swap byte check」，用 `full.nc` / `full_vectors.json` 全字节比对；`issue-patterns/validation_fails_with_expected_hashes.md` 把 hash 差异当作症状。
- 有**扰动回归**（`run_geometry_perturbation_regression.py`，35KB）、**优化器逻辑 smoke 矩阵**（`run_optimizer_logic_smoke.py`，39KB）。
- 但：**无 pytest、无 CI、无固定 golden 目录（全在个人机器 `C:\Users\chrischen\Desktop\3dModel`）**，`gcode-test/README.md` 里大量 `C:\Users\...` 绝对路径。所以「可复现」只在作者机器上成立。

---

## 4. 验证层与记忆层（简要，作为设计参考）

### 4.1 体素仿真校验（`gcode_volume_check.py`）

1. `parse_gcode_segments()`（`#L125`）把 NC 解成线段，每条线段同时保留 **tip（刀尖）和 head（基准点）** 两个端点 → 天然支持 A 轴摆头（刀具方向 = tip−head）。
2. `build_grid_around_target()` 在目标 bbox 外扩建体素栅格；`voxelize_target()` 用 trimesh `contains` 把目标实体体素化。
3. `simulate_from_stock()`（`#L398-L515`）：对每条线段按 `step_factor*voxel` 细分，**沿线扫掠一个「半径 r、长 CUTTING_LENGTH_MM=8mm 的胶囊体」**，把所有落在胶囊内的体素标成 removed（并记 `removed_by_line` 用于归因到行号）。GPU 版只是把「点在网格内」替换成 Kaolin/Embree 加速（`GPU_gcode_volume_check.py#L1-L16`）。
4. `extract_surface_mask()` 取表面体素 → 与目标表面体素比对得到 **漏切（missing）**；刀具体素落在毛坯外 = **碰撞**；同一区域被重复扫 = **重复走刀**；再叠加 `target_region_coverage.py` 的**按目标面覆盖率**判定（`evaluate_pred_face_coverage` L945、`evaluate_target_coverage` L1113，支持把未覆盖目标面导出成彩色 STEP 供人看）。
5. 通过与否不写死在代码里，而是 `PassCriteria`（family 级阈值）+ `check_pass()`（`simulators.py#L208-L255`）。

**可直接借鉴的点**：把「校验」做成**可插拔仿真器 + family 级 PassCriteria + 归一化证据卡**，以及「用着色 STEP 把失败可视化」这种低成本诊断输出。

### 4.2 episode / 记忆 / 进化

- `episode.json`（`evolution/episode_schema.py#L42-L58`，`schema_version="cam_agent.evolution.episode.v2"`）共 15 个顶层字段，除 `schema_version / episode_id / created_at_utc` 外是 12 个业务块：
  `job / artifacts / capability_profile / stage_observations / repair_attempts / stage_localization / memory_context / repair_guidance / evidence_contract / reward / benchmark_admission / promotion`。
- `CapabilityProfile`（`evolution/models.py#L71-L134`）：`geometry_archetypes / machining_primitives / path_families / failure_modes / repair_operators / validation_targets / promotion_gates / dominant_axes / risk_flags / scan_counts / topology_fingerprint / complexity / first_bad_stage / evidence_paths`。**记忆键是「能力族」而不是零件名**（README#L112-L114、`AGENTS.md#L55-L60` 反复强调禁止 part-name 路由）。
- **first-bad-stage 定位**（`stage_localizer.py#L65-L184`）：`STAGE_ORDER = infer→scan→vectors→toolpath→validation→optimization`；规则极简但有效——制品缺失直接定位（infer/scan/vectors/gcode 不存在）、有 issue_summary 就用 `owner_modules` 反推阶段、再退回 `ISSUE_TYPE_STAGE_MAP` 映射、最后用「缺切/碰撞>0 → toolpath，否则 validation」兜底，并给出 `confidence` 与 `evidence` 列表。
- **记忆库**（`case_memory.py`）：就是 JSON 目录 `episode_memory/{episodes,episode_payloads,profiles,index.json}`；检索用**加权集合重合度**（`SIMILARITY_WEIGHTS`：geometry_archetypes 0.22、path_families 0.16、failure_modes 0.16、first_bad_stage 0.08、signal_keys 0.08、support_face_signals 0.07 …，`#L11-L22`），并输出 `novelty`（未见过的能力键/失败族）。
- **修复引导排序策略**（`repair_guidance.py#L283-L296`）显式写着：
  `workflow_order = [actual_success_support, chosen_trajectory_support, guidance_support, taxonomy_default]`，
  `operator_order = [actual_success_support, chosen_trajectory_support, issue_summary_support, optimizer_support, guidance_support, taxonomy_default]`，
  `self_evolution_mode = "actual_repair_evidence_first"`。
  → **「真实修复成功证据」优先于「模型/文档的建议」**，这条原则很值得抄。
- **reward**（`reward.py#L36-L124`）：不是 RL，而是**加权扣分的可解释评分**：从 1.0 起按 missing/collision/repeat/coverage/失败面数扣分，同时输出 `hard_gates`（向量/NC 存在、校验跑过、无碰撞、无重复、覆盖率≥0.92）、`safety_gate`（有任一硬伤即 blocked）、`fitness_band(strong/borderline/weak)`。
- **promotion**：从累积 episode 里挖「可复用教训」→ 生成 `skills/references/promotion-drafts/` 草稿 + `promotion_candidates.json/txt`，**人工审核后才进 memory**；未知零件走 `shadow_unknown → admitted_unknown` 准入（`run_unknown_part_benchmark.py#L132-L138` 用退出码表达 gate）。
- **人类可读的长期记忆**：`skills/` = `SKILL.md`（何时用/怎么用）+ `references/`（workflow、function-contract、issue-pattern、taxonomy）+ `agents/openai.yaml`（元数据）；`ISSUE_ROUTING_MAP.yaml`（`#L3-L47`）是**机器可读的症状→阶段→归属函数路由表**，还带 `first_distinguishing_command`（第一条能区分阶段的命令）。

---

## 5. 值得借鉴到我的项目（按优先级）

> 我的栈：Python + FastAPI + LangGraph + MCP + DeepSeek，React 前端，自研 harness + 完整执行记录。

### A. 一定要抄（性价比最高，5 条）

| # | 借鉴点 | 参考实现 | 落到我的栈上怎么做 |
|---|---|---|---|
| A1 | **schema 化的执行记录**：`summary.json` 带 `schema_version` + 必需键常量，写入前断言 | `summary_schema.py#L6-L106`、`orchestrator.py#L1033` | 定义 `RunSummary`/`StageObservation`/`ToolCallRecord`/`RepairAttempt` 为 Pydantic 模型（FastAPI 天然产物），落 Postgres（run/stage/artifact/tool_call/attempt 五张表）+ 对象存储放日志与产物；schema_version 进迁移体系；**任何 summary 写入前 `model_validate` 失败即失败**，不要「尽力写入」 |
| A2 | **工具调用即数据**：每条外部命令/工具都记 `command[] / cwd / returncode / stdout_path / stderr_path / elapsed / outputs`，日志流式落盘 + 心跳 | `tools.py#L134-L203`、`models.py#L137-L150` | MCP tool 调用的统一 middleware：包装 `tool_name / args(JSON) / uri 产物 / 耗时 / 错误`；长任务（几何运算、仿真）打 SSE 心跳（FastAPI `EventSourceResponse` 直接给 React 时间线用） |
| A3 | **注册表驱动的能力声明**（族 / 方法 / 仿真器 / 算子四张表） | `families.py`、`methods.py`、`simulators.py`、`operator_manifest.py` | 变成 `capabilities/` 装饰器注册 + 自描述 manifest；**每张表都是 MCP 的 tool/resource 描述来源**，避免「能力散落在 if-else 里」。新增能力 = 注册 + 过闸门 + `enabled` 打开，代码零改动 |
| A4 | **验证权威模型 + family 级 PassCriteria + 归一化证据卡** | `simulators.py`、`sim_evidence.py#L14-L18` | 校验结果统一成 `SimulationEvidence`（pass/fail + 计数 + 覆盖率 + 可达标记 + 原始报告）；规则：**不可用记 unavailable，不得当 pass；建议性证据不得推翻权威结论**。这条写进代码注释和 review checklist |
| A5 | **first-bad-stage 定位 + 有界修复 + 人在环闸门** | `stage_localizer.py#L65-L184`、`repair_loop.py#L31-L114`、`operator_manifest.py#L60-L75` | LangGraph 里做成 `diagnose → select_operator → apply → revalidate` 子图，配 `max_iterations`、签名去重、`human_review` 算子走 LangGraph `interrupt`（人工确认后才继续）；DeepSeek 只负责「从候选算子/工作流里挑 + 解释」，**不产出几何数字** |

### B. 值得抄（有取舍，4 条）

| # | 借鉴点 | 说明 |
|---|---|---|
| B1 | **LLM 只在「受约束的动作空间」里决策，且必须可回退** | 照抄 `_guard_plan()` 的白名单/子集/去重/回退模式（`planner.py#L76-L132`）。但**先确认动作空间真的存在多分支**——参考仓库的教训是：side_mode 只剩 `legacy` 一个值时，LLM 规划器纯属浪费 |
| B2 | **「真实修复证据优先于建议」的排序策略** | `repair_guidance.py#L283-L289` 的 `actual_success_support > chosen_trajectory_support > issue_summary_support > guidance_support > taxonomy_default`，可以直接当我的检索排序实现 |
| B3 | **能力族 + 失败族 作为记忆主键，禁止零件名路由** | 参考仓库反复强调（`AGENTS.md#L55-L60`、`README.md#L312-L314`）；对我的意义：episode 检索用 `geometry_archetype / failure_mode / path_family`，而不是 `part_id`，否则永远不泛化 |
| B4 | **`skills/` 式知识资产 + 机器可读路由表** | `ISSUE_ROUTING_MAP.yaml`（症状→阶段→归属模块→第一区分命令）可以做成 MCP Resource，DeepSeek 排查时按需读取；`function-contracts/` 的思路用于「关键算子行为契约」，前端可展示成「这个算子不能碰什么」 |

### C. 只挑点，不要整套照搬（3 条）

- **C1 体素仿真**：思路可抄（扫掠胶囊体 + 表面体素比对 + 按行归因 + 未覆盖面着色导出），但别抄它的 2800 行单文件与环境变量阈值散落。落地建议：单独的 `simulator` 服务/MCP server，`PassCriteria` 从配置（yaml/db）读，输出结构化证据 + 可视化产物（着色 STEP / 差距热力图）给 React。
- **C2 episode 记忆**：`episode.json` 的字段设计可抄；但**不要用 JSON 文件当存储**（它靠 glob + index.json 重建索引，规模一大就爆）。我用 Postgres（run/episode 表 + pgvector 存能力键向量）+ S3 存产物。
- **C3 benchmark 准入（shadow→admitted）**：概念极好（新能力先影子跑，不参与 promote），但它的实现是 68KB 脚本 + 退出码。我用 CI job + benchmark 表 + gate 规则表实现。

### D. 明确不要学

1. **万行单文件**：`occt_vectors.py` 10455 行 / `toolpath.py` 7726 行 / `generate_gcode` 单函数 3400 行。再急也要按「几何原语 / 特征提取 / 轮廓重建 / 刀路生成 / 后置」分层，每层可单测。
2. **手搓几何算法**：它自己实现了多边形偏置、自交检测、凸包、简化、kmeans 一维聚类（`toolpath.py#L280-L740`）。用 `shapely`（buffer/offset_curve/unary_union）或 OCCT 现成的能力，别重写。
3. **多解释器 subprocess 编排**：torch/OCC/validator 三套环境靠命令行串，导致工具层要 `python -c` 内联脚本（`tools.py#L254-L283`）。用容器（每个能力一个镜像）或统一 conda/uv 环境，MCP server 各自打包自己的依赖。
4. **症状驱动补丁堆积**：`_recover_*` / `_cleanup_*` 家族就是「哪个零件错就加一个函数」的产物，最终 89 个 md 文档在解释代码。新项目要在一开始就定「算子契约 + 失败族 + 回归样本」三件套。
5. **无单测、无 CI、绝对路径**：`C:\Users\chrischen\Desktop\3dModel` 进 README、`test_*.py` 裸 assert + 写死 `../../../cnc`。
6. **LLM 装饰性使用**：决策空间已坍缩还接 LLM。

---

## 6. 如果我照它的骨架重写一遍（映射到我的栈）

```
my-cnc-agent/
├── apps/api/                 # FastAPI：run 创建/查询、SSE 事件流、产物下载
├── apps/web/                 # React：run 时间线（stage→tool_call→attempt）、证据面板、diff/着色STEP预览
├── agent/                    # 自研 harness（LangGraph 之外的那层"记录与约束"）
│   ├── graph/                # LangGraph: infer→scan→plan→generate→validate→repair→optimize→episode
│   ├── nodes/                # 每个节点 = 一个注册过的 Method
│   ├── registries/           # families.py / methods.py / simulators.py / operators.py（照抄思路）
│   ├── contracts/            # Pydantic schema：RunSummary / StageObservation / ToolCallRecord / RepairAttempt
│   └── recorder/             # 执行记录中间件（tool call / decision / evidence / artifact）
├── mcp_servers/
│   ├── geometry/             # STEP 读写、面采样、剖面、矢量提取（真实 OCCT）
│   ├── toolpath/             # 矢量→刀路→G-code（shapely 做偏置，不手搓）
│   └── validator/            # 体素仿真 + PassCriteria + 证据卡
├── knowledge/                # 长期记忆（= skills/ 的对应物）
│   ├── issue-routing.yaml    # 症状→阶段→模块→第一区分命令（MCP Resource 暴露）
│   ├── function-contracts/   # 关键算子行为契约
│   └── failure-modes.yaml    # 失败族 → 候选算子 → 自动化等级
└── evals/                    # benchmark manifest + shadow/admitted 准入 + 字节级回归样本
```

**DeepSeek 的明确分工**（避免重演参考仓库的「装饰性 LLM」）：
1. 计划：在注册表给出的合法动作集合里选组合（受 `_guard_plan` 式白名单约束，非法即回退规则）。
2. 诊断：把 `SimulationEvidence + issue_summary + 相似 episode` 变成人话解释与修复优先级（输出结构化 JSON，不输出几何参数）。
3. 知识：读取 `knowledge/`（MCP Resource）做检索增强，而不是把排障经验塞进 prompt。
4. 绝不负责：几何坐标、刀补量、覆盖率阈值判定（这些必须是确定性代码 + 可回归的数值）。

---

## 7. 证据索引（便于回查）

| 主题 | 位置 |
|---|---|
| 全仓流水线与分层 | `README.md#L9-L22`、`#L47-L88`、`#L90-L101` |
| 给编码 agent 的仓库宪法 | `AGENTS.md#L5-L23`（结构）、`#L27-L40`（code map）、`#L55-L60`（原则） |
| 作业驱动主循环 | `cam_agent/orchestrator.py#L876-L1043` |
| job 目录/产物路径 | `cam_agent/models.py#L63-L134`、`cam_agent/README.md#L302-L317` |
| 工具封装与日志 | `cam_agent/tools.py#L134-L203`、`#L254-L283`、`#L295-L353` |
| 确定性计划 | `cam_agent/rules.py#L39-L61`、`#L64-L131` |
| 受约束 LLM 规划 + 回退 | `cam_agent/planner.py#L17-L61`、`#L76-L132`、`#L247-L308` |
| 注册表 | `families.py#L14-L74`、`methods.py#L37-L73`、`simulators.py#L97-L160`、`operator_manifest.py#L31-L160` |
| 证据与权威模型 | `sim_evidence.py#L14-L60`、`simulators.py#L208-L255` |
| 有界修复状态机 | `repair_loop.py#L13-L114`、`orchestrator.py#L563-L876` |
| summary schema | `summary_schema.py#L6-L106` |
| episode schema | `evolution/episode_schema.py#L42-L58`、`evolution/models.py#L71-L334` |
| first-bad-stage | `evolution/stage_localizer.py#L7-L184` |
| 失败族→算子表 | `evolution/workflow_search.py#L7-L126` |
| reward/评分 | `evolution/reward.py#L36-L124` |
| 记忆库与相似度 | `evolution/case_memory.py#L11-L156` |
| 修复引导排序 | `evolution/repair_guidance.py#L227-L296` |
| 几何中间表示 | `step-ai-cam/gcode/interfaces.py#L8-L49`、`gcode/INTERFACES.md#L1-L62` |
| OCP 真实调用 | `step-ai-cam/gcode/occt_vectors.py#L24-L77` |
| 巨型函数证据 | `occt_vectors.py#L4214-L7333`、`toolpath.py#L4316-L7721` |
| GNN 模型 | `step-ai-cam/step_synth/train/models.py#L47-L115` |
| 标签定义/合成参数 | `step-ai-cam/step_synth/synth/config.py#L5-L120` |
| 推理 + 后处理清洗 | `step-ai-cam/step_synth/train/infer.py#L226-L1483`、`#L1786-L1820` |
| 体素仿真 | `gcode-test/gcode_volume_check.py#L32-L64`、`#L398-L515`、`#L520-L560` |
| 覆盖率判定 | `gcode-test/target_region_coverage.py#L889-L1200` |
| benchmark 准入 | `gcode-test/run_unknown_part_benchmark.py#L132-L138`、`#L287-L382` |
| 知识资产与路由表 | `skills/README.md#L1-L25`、`#L65-L108`、`skills/references/ISSUE_ROUTING_MAP.yaml#L1-L80` |
| OpenCode 斜杠命令 | `.opencode/commands/run_agent.md#L1-L53` |
| 扩展新族的检查单 | `cam_agent/ADAPTIVE_EXTENSION_GUIDE.md#L17-L79` |

---

## 8. 复现调研的命令（本地留档）

```powershell
git clone --depth 1 https://github.com/Joshua-Zhang-Jiaquan/cnc.git $env:TEMP\cnc-ref2
# 规模统计
cd $env:TEMP\cnc-ref2; (git ls-files).Count
# 关键文件行数
Get-Content step-ai-cam\gcode\occt_vectors.py | Measure-Object -Line
Get-Content step-ai-cam\gcode\toolpath.py | Measure-Object -Line
```

> 注意：该仓库依赖 OCP/torch/trimesh/kaolin 与特定机床（A 轴绕 Y、刀尖基准 200mm），**不能直接跑通**，本次调研只做了静态阅读与结构分析，未执行其流水线。
