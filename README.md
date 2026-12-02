# 张量推理工作台

内容团队可以用合成字幕特征复核 CPU 图的计算结果，在登记执行计划前核对张量缓冲容量，并用原来的输入、图和计划回读过去的结果；也可以在已完成的算子边界暂停运行、取得绑定图版本与实际输入的检查点凭据，在新时段用另一份布局和内核计划凭额度接续，得到可与一次运行对照的两段证据。

## 启动

需要 Node.js 22 或更新版本。开发依赖按 `package-lock.json` 安装，业务运行只使用 Node.js 内置模块。

```sh
npm run build
npm test
npm run acceptance
PORT=3000 npm start
```

服务监听本机 `127.0.0.1`。用 `GET /health` 查看引擎和记录目录状态。服务和 CLI 都用 `TENSOR_HOME` 指定记录目录，默认 `.tensor-workbench/`。记录写入需要支持原子硬链接和目录同步的本地文件系统。

## 办理接口

HTTP 使用 `POST /v1/<操作>` 和 `application/json`。CLI 使用 `npm run --silent workbench -- <操作> <JSON文件>`，文件为 `-` 或省略时读标准输入。除健康检查外，两者使用相同的 JSON 请求字段和返回值。程序内可从构建产物 `dist/src/workbench/workbench.js` 导入 `Workbench`，编译器同时生成类型声明。

| 操作 | 请求字段 | 返回 |
| --- | --- | --- |
| `register-graph` | `graph` | 图定义和 `graphHash` |
| `get-graph`、`describe-graph` | `id`、`version` | 原始图，或推导出的输入输出合同、固定符号、待绑定约束 |
| `list-versions` | `id` | 已登记的版本和摘要 |
| `register-input` | `graph`（含 `id` 和 `version`）、`feed` | 输入登记 `{id,value}` |
| `preview-plan`、`register-plan` | `inputId`、可选 `config` | 计划 `{id,value}`，登记后才可执行 |
| `explain-plan` | `inputId`、`planId` | 每一步的占用、释放及保留值 |
| `run` | `inputId`、`planId` | 输出及运行证据 `{id,value}` |
| `reference` | `inputId`、`planId` | 独立参考张量和摘要 |
| `calibrate` | `inputId`、`planId`、可选 `tolerance` | 校准证据 `{id,value}` |
| `compare-plans` | `inputId`、`baselinePlanId`、`candidatePlanId`、可选 `tolerance` | 同一输入上的内核、资源统计与输出差异 |
| `get-input`、`get-plan`、`get-run`、`get-calibration` | 各自的 `inputId`、`planId`、`runId` 或 `calibrationId` | 对应归档 |
| `inspect-run`、`audit-run`、`replay-run` | `runId` | 完整归属，保存的证据核对，或用原计划重新计算 |
| `pause-run`（别名 `pause`、`create-checkpoint`、`checkpoint`、`checkpoint-run`、`checkpoint-pause`、`pause-checkpoint`、`suspend-run`） | `inputId`、`planId`、`boundary`（原图已完成算子 id，或规范序号） | 检查点凭据 `{id,value}`：边界存活张量字节、值指纹、第一段步骤证据与已/未交付输出 |
| `plan-resume`（别名 `preview-resume`、`explain-resume`、`resume-plan`、`checkpoint-plan`、`plan-checkpoint`、`evaluate-resume`） | `checkpointId` 或内联 `checkpoint`/`credential`；`planId`（或即时 `config`）；可选 `inputId`；`limits`（或顶层）`checkpointBytes`、`bufferBytes`、`accessQuota` | 不执行的接续资格报告 `{feasible,checks,resources,strategy,blocking}`，逐阶段说明限制 |
| `resume-run`（别名 `resume`、`continue-run`、`continue`、`resume-checkpoint`、`checkpoint-resume`、`restore-run`） | 同 `plan-resume` | 接续证据 `{id,value}`：完整命名输出、两段步骤/工作量归属、与原图一次运行的对照；资格不成立返回 `RESUME_LIMIT`（`details.stage="resources"`、`details.constraint`），凭据仍可复用 |
| `get-checkpoint`、`list-checkpoints`、`inspect-checkpoint` | `checkpointId`（列表无参） | 凭据归档、凭据摘要列表、凭据与图/输入/原计划的归属核对 |
| `get-resume`、`list-resumes`、`audit-resume`（别名 `verify-resume`） | `resumeId`（列表无参） | 接续证据归档、接续记录列表、用检查点与接续计划重算并逐步骤核对 |

请求失败使用 `{"error":{"code":"…","message":"…"}}`。任何预算拒绝都发生在计划登记之前。并发登记同一图版本时，相同内容可幂等重试。不同内容使用新版标识，旧记录仍按原来的图、输入和计划工作。执行数值失败不会保存成功证据。运行耗时是观测值，输出指纹仅依赖张量数据。检查点凭据只绑定其图版本与实际输入；接续额度不成立只拒绝本次接续，检查点保持有效，可改选计划重试。

## 图与数值

图协议版本为 `schemaVersion: 1`。图和输入的完整示例见 `fixtures/subtitle.json`。每个张量使用 `{dtype, shape, data}`，按行主序铺平，支持 `f32`、`f64` 和形状为 `[]` 的标量。每轴至少有一个元素，最多六轴，每个张量最多 1,048,576 个元素。输入声明的形状可以包含符号，同一符号在同一次绑定中必须处处一致。图描述用 `null` 表示依赖广播结果、尚无法预定的维度。索引、名称和参数在登记或绑定时校验，每个输入均须提供。

`add` 与 `mul` 从末轴对齐广播。矩阵乘在末两轴执行，前缀批轴可广播。`relu`、`transpose`、`sum`、`mean` 和 `softmax` 保持输入类型。规约与 softmax 支持负轴，规约还可通过 `keepDims` 保留长度为一的轴。中间标量计算使用 JavaScript Number，逐节点写回时舍入至声明类型。求和和矩阵乘按收缩轴顺序进行，平均按顺序累积，溢出风险存在时先以切片绝对最大值缩放再还原，softmax 沿指定轴先减最大值再指数归一化。无限值和 NaN 会被拒绝，正负零统一写为零。

校准逐元素比较 `|实际-参考| <= absolute + relative * |参考|`。默认 `absolute=1e-7`，`relative=1e-6`，两者可显式设为零。无法以有限数字表示的最大误差字段返回 `null`。参考运行限于小图，最多 50 万个驻留张量元素和 200 万次元素访问单位。

## 预算与运行证据

`config` 可指定 `budgetBytes`（默认 32 MiB，上限 256 MiB）、`buffers`（`auto`、`fresh`、`reuse`）和 `kernels`（`auto`、`scalar`、`tiled`、`packed`）。自动缓冲策略先尝试为每个步骤分配独立槽，预算紧张时尝试复用。同精度的空闲槽按所需容量匹配，生产时仍被上游步骤或输出引用的槽保持占用。共享输出使用同一图值，各命名输出可以独立读取。自动内核按具体形状决定是否打包矩阵，打包暂存或工作量超出上限时尝试标量路径。显式选择的内核策略保留其资源承诺。

预算计入本次实际物化的源张量、所有缓冲槽和内核复用暂存区的底层字节。JSON、Node.js 运行时开销和参考路径另有范围约束。物理容量与每步在用的张量容量分别记录，输出复制按导出元素上限约束。审计按照原计划重新数消费者和释放时机，逐步比对运行的数据访问次数、缓冲槽、暂存区及引用关系。

## 检查点与跨时段接续

一份字幕特征图可能分两个工作时段计算：第一段在工作台用原计划跑到调用者选定的算子边界（例如 `subtitle.json` 中的 `project` 共享投影），第二段机器可用缓冲变小，需要换一份布局或内核计划。`pause-run` 只执行原计划到该边界，把暂停瞬间**仍然存活**的值写入检查点凭据（新集合 `checkpoints/`，内容寻址、原子落盘）：边界处已无消费者的值（如 `project` 步即释放的 `features`、`weights`）不会入凭据；已算完且仍是命名输出目标的值（如边界选在 `quality` 时的 `quality`）随凭据留存并标记为第一段已交付。

边界用**原图算子身份**解释（节点 id 及其在活动算子规范拓扑序列中的序号），不使用随计划变化的槽编号或执行步号。检查点记录绑定 `graphHash`、`inputId`（输入登记 id，内容含 feed 指纹）、第一段 `planId`、每个张量的指纹和整份凭据的 `checkpointHash`。因此：同形状的另一份特征（`inputId` 不同）、只改常量的图版本（`graphHash` 不同）、删掉或改动部分张量的残缺凭据，都不能与原值拼出成功接续，分别以 `CHECKPOINT_MISMATCH`、`CHECKPOINT_INCOMPLETE`/`CHECKPOINT_INVALID` 拒绝。

第二段调用 `plan-resume` 先做不执行的资格评估，再用 `resume-run` 办理。调用者给出三项时段额度：`checkpointBytes`（允许载入/留存的检查点张量字节）、`bufferBytes`（接续期间缓冲上限）、`accessQuota`（第二段元素访问额度，含补算）。资格核算不只看检查点大小，而是对每种“载入哪些存活值、哪些前缀值补算”的策略精确模拟：

- 载入值字节（直接物化检查点张量）；
- 未载入的算子值按依赖闭包在第二段补算（`strategy.recomputedNodes`），所需原图来源按登记输入/常量重绑；
- 剩余后缀与补算算子实际触及的缓冲槽容量、内核暂存区；
- 按 `run` 同款生存期口径得到的同时占用峰值 `peakBytes` 与物理承诺 `requiredBytes`（载入 + 重绑来源 + 槽 + 暂存）；
- 第二段全部内核访问次数 `visits`（后缀固定工作量 + 补算工作量）。

调度器在“全部载入（补算最少）”“只载入算子值”“全部补算”、贪心翻转和小规模精确枚举中，选择满足三项额度且访问最少、复用检查点最多的策略。额度不成立时 `plan-resume` 返回 `feasible:false` 与 `blocking.constraint`（`checkpointBytes`/`bufferBytes`/`accessQuota`）及带各分量的中文诊断，`resume-run` 抛出 `RESUME_LIMIT`（HTTP 422，`details.stage="resources"`）；**失败不写入接续证据，也不使检查点失效**，调用者可用同一凭据对另一份已登记计划再次 `plan-resume`/`resume-run`。

成功接续保存到 `resumptions/` 的证据包含：完整的命名输出（第一段交付与第二段计算合并）、`outputsHash` 与 `provenance`（每个命名输出来自哪一段）、两段各自的逐步 `StepStats`、`nodeWork`（每个原图算子在第一段的访问/槽/内核与第二段是否执行、是否补算）、第二段资源合计与额度消耗，以及用第一段原计划做一次完整运行的对照 `comparison`（零容差逐元素比较与指纹）。`audit-resume` 重新读取凭据与两份计划，重建调度并重跑第二段、复现检查点前缀值和对照指纹。未接续的旧运行仍由 `run`/`get-run`/`audit-run`/`replay-run` 照常读取与重算；检查点流程不产生也不覆盖普通 `runs` 记录。CLI 与 HTTP 使用同一契约，跨进程时让新进程以相同 `TENSOR_HOME` 打开工作台并传递 `checkpointId` 即可；内联 `checkpoint` 凭据对象也可直接传入请求。
