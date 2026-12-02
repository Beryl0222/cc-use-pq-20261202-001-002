import { performance } from "node:perf_hooks";
import { BoundGraph } from "../graph/bind.js";
import { byteWidth, count, materialize, readTensor, serialize, storage, Storage, Tensor, TensorLiteral } from "../graph/tensor.js";
import { array, demand, fields, identifier, integer, named, object, option, WorkbenchError } from "../graph/wire.js";
import { Kernel } from "../cpu/contract.js";
import { applyKernel } from "../cpu/kernels.js";
import { digest, digestId } from "../ledger/digest.js";
import { graphRef, GraphRef } from "../ledger/evidence.js";
import { ENGINE, MAX_BYTES, MAX_VISITS, Plan, Step as PlanStep } from "./plan.js";
import { StepStats } from "./run.js";
import { compare, Difference, readTolerance, Tolerance } from "../workbench/compare.js";
import { runPlan } from "./run.js";

/* ------------------------------------------------------------------ */
/* 凭据数据模型                                                         */
/* ------------------------------------------------------------------ */

export interface CheckpointBoundary {
  /** 边界处已经完成的算子（原图节点 id，跨计划稳定）。 */
  nodeId: string;
  /** 该算子在原图活动算子规范序列中的序号；槽号与执行步号随计划变化，此序号不随计划变化。 */
  activeIndex: number;
}

export interface CheckpointValueRecord {
  id: string;
  origin: "node" | "source";
  dtype: TensorLiteral["dtype"];
  shape: number[];
  /** 该张量底层字节数（dtype 宽度 × 元素数），即“检查点张量字节”。 */
  bytes: number;
  /** 张量内容指纹。 */
  digest: string;
  /** 可留存的检查点张量字节（行主序铺平后的完整张量字面量）。 */
  tensor: TensorLiteral;
}

export interface CheckpointSegment1 {
  planId: string;
  boundary: CheckpointBoundary;
  /** 第一段真正执行过的原图算子，按执行顺序。 */
  completedNodes: string[];
  steps: StepStats[];
  visits: number;
  reusedWrites: number;
  kernels: Partial<Record<Kernel, number>>;
  durationMs: number;
  valueBytes: number;
}

export interface CheckpointRecord {
  schemaVersion: 1;
  kind: "workbench-checkpoint";
  engine: string;
  graph: GraphRef;
  graphHash: string;
  /** 凭据绑定的实际输入登记 id（其内容含 feed 指纹），同形不同值会得到不同 id。 */
  inputId: string;
  feedHash: string;
  /** 第一段使用的原计划。 */
  planId: string;
  boundary: CheckpointBoundary;
  /** 暂停瞬间仍然存活、后续仍须使用的值；已无消费者的值不在其中。 */
  values: Record<string, CheckpointValueRecord>;
  valueBytes: number;
  /** 边界处已经算完的命名输出（可能先于整份结果完成）。 */
  readyOutputs: Record<string, string>;
  /** 尚未交付的命名输出。 */
  pendingOutputs: Record<string, string>;
  segment1: CheckpointSegment1;
  /** 除本字段外整份凭据的指纹，供进程间内联传递时校验完整性。 */
  checkpointHash: string;
}

export interface ResumeLimits {
  /** 新时段允许载入/留存的检查点张量字节上限。 */
  checkpointBytes: number;
  /** 接续期间可用的缓冲字节上限（载入值 + 缓冲槽 + 暂存区的物理承诺）。 */
  bufferBytes: number;
  /** 新时段可用的元素访问额度（含补算）。 */
  accessQuota: number;
}

export type ResumeStage = "credential" | "binding" | "content" | "plan" | "resources";

export interface ResumeCheck {
  stage: ResumeStage;
  ok: boolean;
  code?: string;
  message?: string;
}

export interface LoadedValueView {
  id: string;
  origin: "node" | "source";
  bytes: number;
}

export interface ResumeResourceReport {
  checkpointBytes: { limit: number; used: number };
  bufferBytes: {
    limit: number;
    required: number;
    peak: number;
    loadedBytes: number;
    sourceBytes: number;
    arenaBytes: number;
    scratchBytes: number;
  };
  accessQuota: { limit: number; used: number };
}

export interface ResumeStrategyView {
  /** 从检查点直接载入的存活值。 */
  loaded: LoadedValueView[];
  /** 第二段为补齐未载入值而补算的前缀算子（按规范顺序）。 */
  recomputedNodes: string[];
  /** 第二段实际执行的全部算子（补算前缀 + 剩余后缀，按执行顺序）。 */
  executedNodes: string[];
  /** 由第一段检查点直接交付的命名输出。 */
  outputsFromSegment1: string[];
  /** 由第二段计算交付的命名输出。 */
  outputsFromSegment2: string[];
}

export interface ResumeReport {
  feasible: boolean;
  checkpointId: string | null;
  inputId: string;
  planId: string;
  sourcePlanId: string;
  boundary: CheckpointBoundary;
  checks: ResumeCheck[];
  limits: ResumeLimits;
  resources: ResumeResourceReport;
  strategy: ResumeStrategyView | null;
  blocking?: {
    stage: "resources";
    constraint: "checkpointBytes" | "bufferBytes" | "accessQuota";
    message: string;
  };
  candidatesEvaluated: number;
}

export interface ResumeComparison {
  sourcePlanId: string;
  referenceOutputsHash: string;
  mergedOutputsHash: string;
  exact: boolean;
  matched: boolean;
  tolerance: Tolerance;
  differences: Difference[];
}

export interface ResumeNodeWork {
  nodeId: string;
  visits1: number;
  kernel1: Kernel | null;
  slot1: number | null;
  executedInSegment2: boolean;
  recomputed: boolean;
  visits2: number;
  kernel2: Kernel | null;
  slot2: number | null;
}

export interface Segment2Stats {
  steps: StepStats[];
  executedNodes: string[];
  recomputedNodes: string[];
  loadedValues: string[];
  visits: number;
  reusedWrites: number;
  kernels: Partial<Record<Kernel, number>>;
  durationMs: number;
  requiredBytes: number;
  sourceBytes: number;
  loadedBytes: number;
  arenaBytes: number;
  scratchBytes: number;
  peakBytes: number;
  quotaLimit: number;
}

export interface ResumeEvidence {
  schemaVersion: 1;
  engine: string;
  graph: GraphRef;
  graphHash: string;
  inputId: string;
  checkpointId: string;
  planId: string;
  sourcePlanId: string;
  boundary: CheckpointBoundary;
  limits: ResumeLimits;
  checks: ResumeCheck[];
  strategy: ResumeStrategyView;
  segment1: CheckpointSegment1;
  segment2: Segment2Stats;
  nodeWork: ResumeNodeWork[];
  outputs: Record<string, TensorLiteral>;
  outputsHash: string;
  provenance: Record<string, "segment-1" | "segment-2">;
  comparison: ResumeComparison;
}

/* ------------------------------------------------------------------ */
/* 请求归一化                                                           */
/* ------------------------------------------------------------------ */

function pickAliases(raw: Record<string, unknown>, names: string[]): unknown {
  for (const name of names) {
    if (Object.hasOwn(raw, name) && raw[name] !== undefined) return raw[name];
  }
  return undefined;
}

export function normalizeLimits(value: unknown): ResumeLimits {
  const raw = object(value ?? {}, "接续额度");
  const nested = raw.limits ?? raw.resources ?? raw.quotas;
  const scope = nested !== undefined && nested !== null && typeof nested === "object" && !Array.isArray(nested)
    ? nested as Record<string, unknown>
    : raw;
  const checkpointRaw = pickAliases(scope, [
    "checkpointBytes", "checkpointBudgetBytes", "checkpointBudget", "checkpointSizeBytes",
    "retainedCheckpointBytes", "checkpointLimitBytes", "checkpointRetentionBytes",
  ]);
  const bufferRaw = pickAliases(scope, [
    "bufferBytes", "bufferBudgetBytes", "bufferBudget", "bufferLimitBytes",
    "continuationBufferBytes", "continuationBytes",
  ]);
  const quotaRaw = pickAliases(scope, [
    "accessQuota", "elementAccessQuota", "accessBudget", "visitQuota", "visitsQuota",
    "visitBudget", "visits", "quota", "maxVisits",
  ]);
  return {
    checkpointBytes: checkpointRaw === undefined ? MAX_BYTES : integer(checkpointRaw, "checkpointBytes", 0, MAX_BYTES),
    bufferBytes: bufferRaw === undefined ? MAX_BYTES : integer(bufferRaw, "bufferBytes", 0, MAX_BYTES),
    accessQuota: quotaRaw === undefined ? MAX_VISITS : integer(quotaRaw, "accessQuota", 0, MAX_VISITS),
  };
}

export function normalizeBoundaryRef(value: unknown): unknown {
  if (value === undefined || value === null) return value;
  if (typeof value === "string" || typeof value === "number") return value;
  if (typeof value === "object" && !Array.isArray(value)) {
    const raw = value as Record<string, unknown>;
    return raw.nodeId ?? raw.node ?? raw.id ?? raw.activeIndex ?? raw.index;
  }
  return value;
}

/** 边界按原图（计划步骤的规范拓扑序列）解释；槽号/步号不作为凭据身份。 */
export function resolveBoundary(plan: Plan, ref: unknown): CheckpointBoundary & { stepIndex: number } {
  const normalized = normalizeBoundaryRef(ref);
  if (typeof normalized === "string") {
    const index = plan.steps.findIndex(step => step.id === normalized);
    demand(index >= 0, "BOUNDARY",
      `边界算子 ${normalized} 不在该计划实际执行的算子序列中（可能属于被剪枝或另一图版本）`);
    return { nodeId: normalized, activeIndex: index, stepIndex: index };
  }
  if (typeof normalized === "number" && Number.isSafeInteger(normalized) && normalized >= 0 && normalized < plan.steps.length) {
    return { nodeId: plan.steps[normalized]!.id, activeIndex: normalized, stepIndex: normalized };
  }
  throw new WorkbenchError("FORMAT", "boundary 应为原图中已完成算子的 id（字符串）或规范序号（整数）");
}

/* ------------------------------------------------------------------ */
/* 第一段：在选定边界暂停并截取存活值                                     */
/* ------------------------------------------------------------------ */

interface PrefixRun {
  values: Map<string, Tensor>;
  steps: StepStats[];
  visits: number;
  reusedWrites: number;
  kernels: Partial<Record<Kernel, number>>;
  durationMs: number;
  peakBytes: number;
}

/** 按原计划执行到（含）边界步，机制与 runPlan 完全一致，便于证据核对。 */
export function runPrefix(bound: BoundGraph, plan: Plan, untilIndex: number): PrefixRun {
  const started = performance.now();
  const values = new Map<string, Tensor>();
  for (const id of plan.sources) {
    values.set(id, materialize(bound.sources.get(id)!));
  }
  const arena = plan.slots.map(slot => storage(slot.dtype, slot.elements));
  const scratch = new ArrayBuffer(plan.scratchBytes);
  const nodes = new Map(bound.nodes.map(node => [node.node.id, node]));
  const owners = new Map<number, string>();
  const slotsByValue = new Map<string, number>();
  const written = new Set<number>();
  const kernels: Partial<Record<Kernel, number>> = {};
  const steps: StepStats[] = [];
  let reusedWrites = 0;
  let visits = 0;
  let live = plan.sourceBytes;
  let peakBytes = live;

  for (let index = 0; index <= untilIndex; index++) {
    const step = plan.steps[index]!;
    const slotStorage = arena[step.slot]!;
    const node = nodes.get(step.id);
    demand(node && !owners.has(step.slot), "PLAN", `暂停执行到步骤 ${step.id} 时槽位状态异常`);
    const operands = step.args.map(id => {
      const value = values.get(id);
      demand(value, "PLAN", `暂停步骤 ${step.id} 读到了已释放的值 ${id}`);
      return value.data;
    });
    const data = slotStorage.subarray(0, count(step.spec.shape));
    demand(data.length === count(step.spec.shape), "PLAN", `${step.id} 的槽容量不足`);
    const start = performance.now();
    const actualVisits = applyKernel(node, step.call, operands, data, scratch);
    const durationMs = performance.now() - start;
    demand(actualVisits === step.visits, "PLAN", `${step.id} 的内核访问次数超出计划`);
    values.set(step.id, { ...step.spec, data });
    owners.set(step.slot, step.id);
    slotsByValue.set(step.id, step.slot);
    const reused = written.has(step.slot);
    if (reused) reusedWrites++;
    written.add(step.slot);
    const kernel = step.call.kind;
    kernels[kernel] = (kernels[kernel] ?? 0) + 1;
    visits += actualVisits;
    live += data.byteLength;
    peakBytes = Math.max(peakBytes, live + step.scratchBytes);
    steps.push({
      id: step.id, kernel, slot: step.slot, occupiedBytes: live,
      scratchBytes: step.scratchBytes, visits: actualVisits, reused, durationMs,
    });
    for (const expired of step.release) {
      const value = values.get(expired);
      demand(value, "PLAN", `暂停时释放了不存在的图值 ${expired}`);
      live -= value.data.byteLength;
      values.delete(expired);
      const slotId = slotsByValue.get(expired);
      if (slotId !== undefined) {
        owners.delete(slotId);
        slotsByValue.delete(expired);
      }
    }
  }
  return {
    values, steps, visits, reusedWrites, kernels,
    durationMs: performance.now() - started, peakBytes,
  };
}

export function captureCheckpoint(
  bound: BoundGraph, inputId: string, feedHash: string, plan: Plan, boundaryRef: unknown,
): CheckpointRecord {
  const boundary = resolveBoundary(plan, boundaryRef);
  const prefix = runPrefix(bound, plan, boundary.stepIndex);
  const valueRecords: Record<string, CheckpointValueRecord> = {};
  let valueBytes = 0;
  for (const [id, tensor] of prefix.values.entries()) {
    const literal = serialize(tensor);
    const bytes = byteWidth(literal.dtype) * count(literal.shape);
    valueBytes += bytes;
    valueRecords[id] = {
      id,
      origin: bound.sources.has(id) ? "source" : "node",
      dtype: literal.dtype,
      shape: [...literal.shape],
      bytes,
      digest: digest(literal),
      tensor: literal,
    };
  }
  const readyOutputs: Record<string, string> = {};
  const pendingOutputs: Record<string, string> = {};
  for (const [name, target] of Object.entries(plan.outputs)) {
    (prefix.values.has(target) ? readyOutputs : pendingOutputs)[name] = target;
  }
  const segment1: CheckpointSegment1 = {
    planId: plan.id,
    boundary: { nodeId: boundary.nodeId, activeIndex: boundary.activeIndex },
    completedNodes: prefix.steps.map(step => step.id),
    steps: prefix.steps,
    visits: prefix.visits,
    reusedWrites: prefix.reusedWrites,
    kernels: prefix.kernels,
    durationMs: prefix.durationMs,
    valueBytes,
  };
  const body = {
    schemaVersion: 1 as const,
    kind: "workbench-checkpoint" as const,
    engine: ENGINE,
    graph: { id: bound.graph.id, version: bound.graph.version },
    graphHash: digest(bound.graph),
    inputId,
    feedHash,
    planId: plan.id,
    boundary: segment1.boundary,
    values: valueRecords,
    valueBytes,
    readyOutputs,
    pendingOutputs,
    segment1,
  };
  return { ...body, checkpointHash: digest(body) };
}

/* ------------------------------------------------------------------ */
/* 凭据读取与校验                                                       */
/* ------------------------------------------------------------------ */

function readStepStats(value: unknown, path: string): StepStats {
  const raw = fields(value, path, ["id", "kernel", "slot", "occupiedBytes", "scratchBytes", "visits", "reused", "durationMs"]);
  return {
    id: identifier(raw.id, path + ".id"),
    kernel: option(raw.kernel, path + ".kernel", [
      "point-strided", "point-dense", "relu-dense", "matmul-scalar", "matmul-tiled",
      "matmul-packed", "reduce-axis", "softmax-axis", "transpose-copy",
    ] as const),
    slot: integer(raw.slot, path + ".slot", 0, 255),
    occupiedBytes: integer(raw.occupiedBytes, path + ".occupiedBytes", 0, MAX_BYTES),
    scratchBytes: integer(raw.scratchBytes, path + ".scratchBytes", 0, MAX_BYTES),
    visits: integer(raw.visits, path + ".visits", 1, MAX_VISITS),
    reused: demandBoolean(raw.reused, path + ".reused"),
    durationMs: demandNonNegativeFinite(raw.durationMs, path + ".durationMs"),
  };
}

function demandBoolean(value: unknown, path: string): boolean {
  demand(typeof value === "boolean", "CHECKPOINT_INVALID", `${path} 应为布尔值`);
  return value;
}

function demandNonNegativeFinite(value: unknown, path: string): number {
  demand(typeof value === "number" && Number.isFinite(value) && value >= 0, "CHECKPOINT_INVALID", `${path} 无效`);
  return value;
}

function readCheckpointValue(value: unknown, path: string): CheckpointValueRecord {
  const raw = fields(value, path, ["id", "origin", "dtype", "shape", "bytes", "digest", "tensor"]);
  const id = identifier(raw.id, path + ".id");
  const origin = option(raw.origin, path + ".origin", ["node", "source"] as const);
  const tensor = readTensor(raw.tensor, path + ".tensor");
  demand(raw.dtype === tensor.dtype, "CHECKPOINT_INVALID", `${path}.dtype 与张量不符`);
  const bytes = integer(raw.bytes, path + ".bytes", 0, MAX_BYTES);
  demand(bytes === byteWidth(tensor.dtype) * count(tensor.shape), "CHECKPOINT_INVALID", `检查点值 ${id} 的字节数不符`);
  const hash = digestId(raw.digest, path + ".digest");
  demand(hash === digest(tensor), "CHECKPOINT_INVALID", `检查点值 ${id} 的张量指纹不符，内容可能残缺或被改动`);
  return { id, origin, dtype: tensor.dtype, shape: [...tensor.shape], bytes, digest: hash, tensor };
}

export function readCheckpointRecord(value: unknown): CheckpointRecord {
  const raw = fields(value, "checkpoint", [
    "schemaVersion", "kind", "engine", "graph", "graphHash", "inputId", "feedHash", "planId",
    "boundary", "values", "valueBytes", "readyOutputs", "pendingOutputs", "segment1", "checkpointHash",
  ]);
  demand(raw.schemaVersion === 1 && raw.kind === "workbench-checkpoint", "INCOMPATIBLE", "检查点协议版本不受支持");
  const graph = graphRef(raw.graph);
  const graphHash = digestId(raw.graphHash, "graphHash");
  const inputId = digestId(raw.inputId, "inputId");
  const feedHash = digestId(raw.feedHash, "feedHash");
  const planId = digestId(raw.planId, "planId");
  const boundaryRaw = fields(raw.boundary, "boundary", ["nodeId", "activeIndex"]);
  const boundary: CheckpointBoundary = {
    nodeId: identifier(boundaryRaw.nodeId, "boundary.nodeId"),
    activeIndex: integer(boundaryRaw.activeIndex, "boundary.activeIndex", 0, 255),
  };
  const values = named(raw.values, "checkpoint.values", readCheckpointValue);
  const valueBytes = integer(raw.valueBytes, "valueBytes", 0, MAX_BYTES);
  const summed = Object.values(values).reduce((total, record) => total + record.bytes, 0);
  demand(valueBytes === summed, "CHECKPOINT_INVALID", "检查点张量字节合计与各值不符");
  const readyOutputs = named(raw.readyOutputs, "readyOutputs", identifier);
  const pendingOutputs = named(raw.pendingOutputs, "pendingOutputs", identifier);
  const segRaw = fields(raw.segment1, "segment1", [
    "planId", "boundary", "completedNodes", "steps", "visits", "reusedWrites", "kernels", "durationMs", "valueBytes",
  ]);
  demand(digestId(segRaw.planId, "segment1.planId") === planId, "CHECKPOINT_INVALID", "第一段计划 id 与凭据不一致");
  const segBoundaryRaw = fields(segRaw.boundary, "segment1.boundary", ["nodeId", "activeIndex"]);
  demand(segBoundaryRaw.nodeId === boundary.nodeId && segBoundaryRaw.activeIndex === boundary.activeIndex,
    "CHECKPOINT_INVALID", "第一段边界与凭据边界不符");
  const completedNodes = (segRaw.completedNodes as unknown[]).map((entry, i) => identifier(entry, `segment1.completedNodes[${i}]`));
  const steps = (segRaw.steps as unknown[]).map((entry, i) => readStepStats(entry, `segment1.steps[${i}]`));
  const visits = integer(segRaw.visits, "segment1.visits", 0, MAX_VISITS);
  demand(visits === steps.reduce((total, step) => total + step.visits, 0), "CHECKPOINT_INVALID", "第一段访问量与步骤记录不符");
  const reusedWrites = integer(segRaw.reusedWrites, "segment1.reusedWrites", 0, 256);
  const kernels = named(segRaw.kernels, "segment1.kernels", (entry, path) => integer(entry, path, 1, 256)) as Partial<Record<Kernel, number>>;
  for (const key of Object.keys(kernels)) {
    option(key, "segment1.kernels", ["point-strided", "point-dense", "relu-dense", "matmul-scalar", "matmul-tiled",
      "matmul-packed", "reduce-axis", "softmax-axis", "transpose-copy"] as const);
  }
  const durationMs = Number(segRaw.durationMs);
  demand(Number.isFinite(durationMs) && durationMs >= 0, "CHECKPOINT_INVALID", "第一段计时无效");
  const segment1ValueBytes = integer(segRaw.valueBytes, "segment1.valueBytes", 0, MAX_BYTES);
  demand(segment1ValueBytes === valueBytes, "CHECKPOINT_INVALID", "第一段记录的检查点字节不符");
  const checkpointHash = digestId(raw.checkpointHash, "checkpointHash");
  const record: CheckpointRecord = {
    schemaVersion: 1, kind: "workbench-checkpoint", engine: identifier(raw.engine, "engine"),
    graph, graphHash, inputId, feedHash, planId, boundary, values, valueBytes,
    readyOutputs, pendingOutputs,
    segment1: { planId, boundary, completedNodes, steps, visits, reusedWrites, kernels, durationMs, valueBytes },
    checkpointHash,
  };
  demand(checkpointHash === digest(stripHash(record)), "CHECKPOINT_INVALID",
    "检查点凭据指纹不符（内容可能被改动或只有一部分有效）");
  return record;
}

function stripHash(record: CheckpointRecord): Record<string, unknown> {
  const copy = { ...record };
  delete (copy as Partial<CheckpointRecord>).checkpointHash;
  return copy;
}

/* ------------------------------------------------------------------ */
/* 接续调度：载入 vs 补算，资源核算与资格判定                            */
/* ------------------------------------------------------------------ */

function specBytes(bound: BoundGraph, id: string): number {
  const spec = bound.specs.get(id);
  demand(spec !== undefined, "CHECKPOINT_MISMATCH", `图中找不到值 ${id} 的张量合同`);
  return byteWidth(spec.dtype) * count(spec.shape);
}

/** 边界（含）之后仍然存活的值集合，只取决于图结构与拓扑顺序，与计划布局无关。 */
export function liveSetAfter(plan: Plan, boundaryIndex: number): Set<string> {
  const lastUse = new Map<string, number>();
  plan.steps.forEach((step, index) => {
    for (const arg of step.args) lastUse.set(arg, index);
  });
  for (const target of Object.values(plan.outputs)) lastUse.set(target, plan.steps.length);
  const produced = new Set<string>(plan.sources);
  for (const step of plan.steps.slice(0, boundaryIndex + 1)) produced.add(step.id);
  const live = new Set<string>();
  for (const id of produced) {
    if ((lastUse.get(id) ?? -1) > boundaryIndex) live.add(id);
  }
  return live;
}

export interface ResumeStrategy {
  loadSet: Set<string>;
  loadedIds: string[];
  reboundSources: string[];
  recomputedNodes: string[];
  executed: PlanStep[];
  loadedBytes: number;
  sourceBytes: number;
  arenaBytes: number;
  scratchBytes: number;
  requiredBytes: number;
  peakBytes: number;
  visits: number;
}

/** 给定“从检查点载入哪些值”，构造第二段的执行序列并精确核算资源。 */
export function strategyForLoadSet(
  bound: BoundGraph, plan: Plan, checkpoint: CheckpointRecord, loadSet: Set<string>,
): ResumeStrategy {
  const stepIndex = new Map(plan.steps.map((step, index) => [step.id, index]));
  const boundaryIndex = stepIndex.get(checkpoint.boundary.nodeId);
  demand(boundaryIndex !== undefined, "CHECKPOINT_MISMATCH", "边界算子不在接续计划中");
  const cpIds = new Set(Object.keys(checkpoint.values));
  for (const id of loadSet) demand(cpIds.has(id), "CHECKPOINT_MISMATCH", `载入选择包含检查点中不存在的值 ${id}`);

  // 未载入的节点存活值需要在第二段补算其生产闭包；遇到已载入的值即停止依赖展开。
  const recompute = new Set<string>();
  const stack: string[] = [];
  for (const id of cpIds) {
    const record = checkpoint.values[id]!;
    if (!loadSet.has(id) && record.origin === "node") stack.push(id);
  }
  while (stack.length > 0) {
    const id = stack.pop()!;
    if (recompute.has(id)) continue;
    const index = stepIndex.get(id);
    demand(index !== undefined && index <= boundaryIndex, "CHECKPOINT_MISMATCH",
      `补算值 ${id} 不属于边界之前的计算`);
    recompute.add(id);
    const step = plan.steps[index]!;
    for (const arg of step.args) {
      const argIndex = stepIndex.get(arg);
      if (argIndex === undefined) continue; // 原图来源（输入/常量），直接绑定
      if (loadSet.has(arg)) continue;        // 该前缀值由检查点载入
      stack.push(arg);
    }
  }

  const recomputeSteps = plan.steps.slice(0, boundaryIndex + 1).filter(step => recompute.has(step.id));
  const suffixSteps = plan.steps.slice(boundaryIndex + 1);
  const executed: PlanStep[] = [...recomputeSteps, ...suffixSteps];

  let loadedBytes = 0;
  const loadedIds: string[] = [];
  for (const id of loadSet) {
    const record = checkpoint.values[id]!;
    loadedBytes += record.bytes;
    loadedIds.push(id);
  }

  // 第二段执行所需、但未从检查点载入的原图来源，用登记的输入/常量重新物化。
  const reboundSources = new Set<string>();
  for (const step of executed) {
    for (const arg of step.args) {
      if (bound.sources.has(arg) && !loadSet.has(arg)) reboundSources.add(arg);
    }
  }
  let sourceBytes = 0;
  for (const id of reboundSources) sourceBytes += specBytes(bound, id);

  const usedSlots = new Set<number>();
  for (const step of executed) usedSlots.add(step.slot);
  let arenaBytes = 0;
  for (const slotId of usedSlots) {
    const slot = plan.slots[slotId]!;
    arenaBytes += slot.elements * byteWidth(slot.dtype);
  }
  const scratchBytes = executed.reduce((max, step) => Math.max(max, step.scratchBytes), 0);
  const visits = executed.reduce((total, step) => total + step.visits, 0);

  // 按 run.ts 的生存期口径模拟同时占用峰值（先加输出、计峰值，再按 release 释放）。
  const liveBytesById = new Map<string, number>();
  let live = loadedBytes + sourceBytes;
  let peakBytes = live;
  for (const id of loadSet) liveBytesById.set(id, checkpoint.values[id]!.bytes);
  for (const id of reboundSources) liveBytesById.set(id, specBytes(bound, id));
  for (const step of executed) {
    const outBytes = byteWidth(step.spec.dtype) * count(step.spec.shape);
    live += outBytes;
    peakBytes = Math.max(peakBytes, live + step.scratchBytes);
    liveBytesById.set(step.id, outBytes);
    for (const arg of step.release) {
      const held = liveBytesById.get(arg) ?? specBytes(bound, arg);
      live -= held;
      liveBytesById.delete(arg);
    }
  }

  return {
    loadSet, loadedIds: [...loadedIds].sort(), reboundSources: [...reboundSources].sort(),
    recomputedNodes: recomputeSteps.map(step => step.id),
    executed, loadedBytes, sourceBytes, arenaBytes, scratchBytes,
    requiredBytes: loadedBytes + sourceBytes + arenaBytes + scratchBytes,
    peakBytes, visits,
  };
}

export function strategyFits(strategy: ResumeStrategy, limits: ResumeLimits): boolean {
  return strategy.loadedBytes <= limits.checkpointBytes
    && strategy.requiredBytes <= limits.bufferBytes
    && strategy.visits <= limits.accessQuota;
}

function strategyView(
  checkpoint: CheckpointRecord, plan: Plan, strategy: ResumeStrategy,
): ResumeStrategyView {
  const from1: string[] = [];
  const from2: string[] = [];
  for (const [name, target] of Object.entries(plan.outputs)) {
    if (strategy.loadSet.has(target)) from1.push(name);
    else from2.push(name);
  }
  return {
    loaded: strategy.loadedIds.map(id => ({ id, origin: checkpoint.values[id]!.origin, bytes: checkpoint.values[id]!.bytes })),
    recomputedNodes: strategy.recomputedNodes,
    executedNodes: strategy.executed.map(step => step.id),
    outputsFromSegment1: from1.sort(),
    outputsFromSegment2: from2.sort(),
  };
}

export interface EvaluateResumeArgs {
  bound: BoundGraph;
  checkpoint: CheckpointRecord;
  checkpointId: string | null;
  plan: Plan;
  limits: ResumeLimits;
  expectedInputId: string;
}

export interface ResumeEvaluation {
  report: ResumeReport;
  strategy: ResumeStrategy | null;
}

/**
 * 完整资格评估：先做凭据/绑定/内容/计划四类硬校验（不通过直接抛错），
 * 再在“载入 / 补算”选择空间中寻找满足三项额度的接续策略。
 * 资源不成立时返回 feasible:false 与阻塞阶段，不抛错、不消费凭据。
 */
export function evaluateResume(args: EvaluateResumeArgs): ResumeEvaluation {
  const { bound, checkpoint: cp, checkpointId, plan, limits, expectedInputId } = args;
  const checks: ResumeCheck[] = [];
  const addCheck = (stage: ResumeStage, ok: boolean, message?: string, code?: string) => {
    checks.push({
      stage, ok,
      ...(!ok && code ? { code } : {}),
      ...(message ? { message } : {}),
    });
  };

  // 1) 凭据自身完整性（读取器已校验哈希，这里再确认协议字段）。
  const credentialOk = cp.schemaVersion === 1 && cp.kind === "workbench-checkpoint" && cp.engine === ENGINE;
  addCheck("credential", credentialOk, credentialOk ? undefined : "检查点协议或引擎不受支持", "CHECKPOINT_INVALID");
  demand(credentialOk, "CHECKPOINT_INVALID", "检查点凭据的协议或引擎不受支持");
  demand(/^[a-f0-9]{64}$/.test(cp.checkpointHash) && cp.checkpointHash === digest(stripHash(cp)),
    "CHECKPOINT_INVALID", "检查点凭据指纹不自洽");

  // 2) 绑定到唯一图版本与实际输入。
  const graphHash = digest(bound.graph);
  const bindingProblems: string[] = [];
  if (cp.graphHash !== graphHash || cp.graph.id !== bound.graph.id || cp.graph.version !== bound.graph.version) {
    bindingProblems.push("凭据属于另一个图版本（图哈希不符）");
  }
  if (cp.inputId !== expectedInputId) bindingProblems.push("凭据绑定的实际输入与本次接续输入不同（同形状的另一份特征不能拼接）");
  addCheck("binding", bindingProblems.length === 0, bindingProblems.join("；") || "图版本与实际输入绑定一致", "CHECKPOINT_MISMATCH");
  demand(bindingProblems.length === 0, "CHECKPOINT_MISMATCH", bindingProblems.join("；"));

  // 3) 检查点内容完整且与边界存活集一致。
  const boundaryIndex = plan.steps.findIndex(step => step.id === cp.boundary.nodeId);
  const contentProblems: string[] = [];
  if (boundaryIndex < 0) contentProblems.push(`边界算子 ${cp.boundary.nodeId} 不在接续计划中`);
  if (boundaryIndex >= 0 && boundaryIndex !== cp.boundary.activeIndex) {
    contentProblems.push("边界的规范序号在计划间不一致");
  }
  if (boundaryIndex >= 0) {
    const prefixIds = plan.steps.slice(0, boundaryIndex + 1).map(step => step.id);
    if (JSON.stringify(prefixIds) !== JSON.stringify(cp.segment1.completedNodes)) {
      contentProblems.push("边界之前的算子序列与第一段已完成计算不符");
    }
    const expectedLive = liveSetAfter(plan, boundaryIndex);
    const actualKeys = new Set(Object.keys(cp.values));
    const missing = [...expectedLive].filter(id => !actualKeys.has(id));
    const extra = [...actualKeys].filter(id => !expectedLive.has(id));
    if (missing.length > 0) contentProblems.push(`检查点缺少边界存活值：${missing.join("、")}`);
    if (extra.length > 0) contentProblems.push(`检查点含边界处已无消费者的值：${extra.join("、")}`);
    for (const [id, record] of Object.entries(cp.values)) {
      const spec = bound.specs.get(id);
      if (!spec) { contentProblems.push(`检查点值 ${id} 在图中不存在`); continue; }
      if (record.dtype !== spec.dtype || record.shape.length !== spec.shape.length
        || record.shape.some((dim, i) => dim !== spec.shape[i])) {
        contentProblems.push(`检查点值 ${id} 的合同与图推导不符`);
      }
      if (digest(record.tensor) !== record.digest) contentProblems.push(`检查点值 ${id} 的字节指纹不符`);
      if (record.origin === "source") {
        const source = bound.sources.get(id);
        if (source && digest(source) !== digest(record.tensor)) {
          contentProblems.push(`检查点来源值 ${id} 与登记的实际输入/常量不一致`);
        }
      }
    }
  }
  addCheck("content", contentProblems.length === 0, contentProblems.join("；") || "检查点张量完整且与边界存活集一致", "CHECKPOINT_INCOMPLETE");
  demand(contentProblems.length === 0, "CHECKPOINT_INCOMPLETE", contentProblems.join("；"));

  // 4) 接续计划自身合法（Workbench 已 tracePlan），这里确认输出合同一致。
  const planProblems: string[] = [];
  if (plan.graphHash !== graphHash) planProblems.push("接续计划的图指纹不符");
  if (digest(plan.outputs) !== digest(bound.graph.outputs)) planProblems.push("接续计划的命名输出与原图不符");
  addCheck("plan", planProblems.length === 0, planProblems.join("；") || "接续计划是同一图上的合法布局/内核计划", "PLAN");
  demand(planProblems.length === 0, "PLAN", planProblems.join("；"));

  // 5) 在载入/补算选择空间中寻找满足三项额度的策略。
  const cpIds = Object.keys(cp.values);
  const vectors = new Map<string, Set<string>>();
  const addVector = (load: Set<string>) => {
    const key = [...load].sort().join("|");
    if (!vectors.has(key)) vectors.set(key, load);
  };
  addVector(new Set(cpIds));                                   // 全部载入：补算最少
  addVector(new Set(cpIds.filter(id => cp.values[id]!.origin === "node"))); // 只载入算子值，来源重新绑定
  addVector(new Set());                                        // 全部补算/重绑
  // 从“全部载入”出发做贪心翻转，覆盖额度受限的混合策略。
  let greedy = new Set(cpIds);
  for (let round = 0; round <= cpIds.length + 1; round++) {
    addVector(greedy);
    const current = strategyForLoadSet(bound, plan, cp, greedy);
    if (strategyFits(current, limits)) break;
    let bestNext: Set<string> | null = null;
    let bestMargin = -Infinity;
    for (const id of cpIds) {
      if (!greedy.has(id)) continue;
      const next = new Set(greedy);
      next.delete(id);
      const candidate = strategyForLoadSet(bound, plan, cp, next);
      const margin = constraintMargin(candidate, limits);
      if (margin > bestMargin) { bestMargin = margin; bestNext = next; }
    }
    if (!bestNext) break;
    const beforeMargin = constraintMargin(current, limits);
    if (bestMargin <= beforeMargin) break;
    greedy = bestNext;
  }
  // 小规模边界存活集做精确枚举，保证找到最优混合。
  if (cpIds.length <= 12) {
    for (let mask = 0; mask < 1 << cpIds.length; mask++) {
      addVector(new Set(cpIds.filter((_, i) => (mask >> i) & 1)));
    }
  }

  let best: ResumeStrategy | null = null;
  let evaluated = 0;
  let closest: ResumeStrategy | null = null;
  let closestMargin = -Infinity;
  for (const load of vectors.values()) {
    const strategy = strategyForLoadSet(bound, plan, cp, load);
    evaluated++;
    const margin = constraintMargin(strategy, limits);
    if (margin > closestMargin) { closestMargin = margin; closest = strategy; }
    if (strategyFits(strategy, limits)) {
      // 同等工作量下优先复用更多检查点字节（少重绑/少补算来源），再比物理承诺。
      if (!best || strategy.visits < best.visits
        || (strategy.visits === best.visits && strategy.loadedBytes > best.loadedBytes)
        || (strategy.visits === best.visits && strategy.loadedBytes === best.loadedBytes
          && strategy.requiredBytes < best.requiredBytes)) {
        best = strategy;
      }
    }
  }

  const loadAll = strategyForLoadSet(bound, plan, cp, new Set(cpIds));
  const resources: ResumeResourceReport = {
    checkpointBytes: { limit: limits.checkpointBytes, used: best?.loadedBytes ?? loadAll.loadedBytes },
    bufferBytes: {
      limit: limits.bufferBytes,
      required: best?.requiredBytes ?? loadAll.requiredBytes,
      peak: best?.peakBytes ?? loadAll.peakBytes,
      loadedBytes: best?.loadedBytes ?? loadAll.loadedBytes,
      sourceBytes: best?.sourceBytes ?? loadAll.sourceBytes,
      arenaBytes: best?.arenaBytes ?? loadAll.arenaBytes,
      scratchBytes: best?.scratchBytes ?? loadAll.scratchBytes,
    },
    accessQuota: { limit: limits.accessQuota, used: best?.visits ?? loadAll.visits },
  };

  if (!best) {
    const blocking: NonNullable<ResumeReport["blocking"]> = diagnoseBlocking(closest ?? loadAll, limits);
    addCheck("resources", false, blocking.message, blocking.constraint === "accessQuota" ? "RESUME_QUOTA" : "RESUME_LIMIT");
    const report: ResumeReport = {
      feasible: false, checkpointId, inputId: expectedInputId, planId: plan.id, sourcePlanId: cp.planId,
      boundary: { ...cp.boundary }, checks, limits: { ...limits }, resources, strategy: null,
      blocking, candidatesEvaluated: evaluated,
    };
    return { report, strategy: null };
  }

  addCheck("resources", true,
    `接续策略可行：载入 ${best.loadedIds.length} 个检查点值，补算 ${best.recomputedNodes.length} 个前缀算子，第二段访问 ${best.visits} 次`);
  const report: ResumeReport = {
    feasible: true, checkpointId, inputId: expectedInputId, planId: plan.id, sourcePlanId: cp.planId,
    boundary: { ...cp.boundary }, checks, limits: { ...limits }, resources,
    strategy: strategyView(cp, plan, best), candidatesEvaluated: evaluated,
  };
  return { report, strategy: best };
}

function constraintMargin(s: ResumeStrategy, l: ResumeLimits): number {
  // 越小越紧张；用归一化余量之和作为贪心翻转的改善目标。
  return Math.min(
    l.checkpointBytes === 0 ? (s.loadedBytes === 0 ? 0 : -1) : 1 - s.loadedBytes / l.checkpointBytes,
    l.bufferBytes === 0 ? (s.requiredBytes === 0 ? 0 : -1) : 1 - s.requiredBytes / l.bufferBytes,
    l.accessQuota === 0 ? (s.visits === 0 ? 0 : -1) : 1 - s.visits / l.accessQuota,
  );
}

function diagnoseBlocking(s: ResumeStrategy, l: ResumeLimits): NonNullable<ResumeReport["blocking"]> {
  const constraints: Array<{ constraint: "checkpointBytes" | "bufferBytes" | "accessQuota"; over: number; limit: number; used: number; message: string }> = [
    {
      constraint: "checkpointBytes", over: s.loadedBytes - l.checkpointBytes, limit: l.checkpointBytes, used: s.loadedBytes,
      message: `检查点载入阶段超限：实际载入检查点张量 ${s.loadedBytes} 字节，超过可留存/载入额度 ${l.checkpointBytes} 字节`,
    },
    {
      constraint: "bufferBytes", over: s.requiredBytes - l.bufferBytes, limit: l.bufferBytes, used: s.requiredBytes,
      message: `接续内存核算超限：载入值 ${s.loadedBytes} + 重绑来源 ${s.sourceBytes} + 缓冲槽 ${s.arenaBytes} + 内核暂存 ${s.scratchBytes}`
        + ` = 物理承诺 ${s.requiredBytes} 字节（补算/执行同时占用峰值 ${s.peakBytes}），接续缓冲额度 ${l.bufferBytes} 字节`,
    },
    {
      constraint: "accessQuota", over: s.visits - l.accessQuota, limit: l.accessQuota, used: s.visits,
      message: `元素访问额度超限：第二段（含 ${s.recomputedNodes.length} 个补算算子）共需 ${s.visits} 次元素访问，超过可用额度 ${l.accessQuota}`,
    },
  ];
  const violated = constraints.filter(c => c.over > 0)
    .sort((a, b) => b.over / Math.max(1, b.limit) - a.over / Math.max(1, a.limit));
  const top = violated[0]
    ?? constraints.sort((a, b) => (b.used / Math.max(1, b.limit)) - (a.used / Math.max(1, a.limit)))[0]!;
  return { stage: "resources", constraint: top.constraint, message: top.message };
}

/* ------------------------------------------------------------------ */
/* 第二段执行                                                            */
/* ------------------------------------------------------------------ */

export interface ResumeExecution {
  outputs: Record<string, TensorLiteral>;
  runtime: Segment2Stats;
  provenance: Record<string, "segment-1" | "segment-2">;
}

export function executeResume(
  bound: BoundGraph, plan: Plan, checkpoint: CheckpointRecord, strategy: ResumeStrategy, quotaLimit: number,
): ResumeExecution {
  const started = performance.now();
  const values = new Map<string, Tensor>();
  for (const id of strategy.loadedIds) {
    values.set(id, materialize(checkpoint.values[id]!.tensor));
  }
  for (const id of strategy.reboundSources) {
    values.set(id, materialize(bound.sources.get(id)!));
  }
  const arena: Array<Storage | undefined> = new Array(plan.slots.length);
  const scratch = new ArrayBuffer(strategy.scratchBytes);
  const nodes = new Map(bound.nodes.map(node => [node.node.id, node]));
  const owners = new Map<number, string>();
  const slotsByValue = new Map<string, number>();
  const written = new Set<number>();
  const kernels: Partial<Record<Kernel, number>> = {};
  const steps: StepStats[] = [];
  let reusedWrites = 0;
  let visits = 0;
  let live = strategy.loadedBytes + strategy.sourceBytes;
  let peakBytes = live;

  for (const step of strategy.executed) {
    let target = arena[step.slot];
    if (!target) {
      const slot = plan.slots[step.slot]!;
      target = storage(slot.dtype, slot.elements);
      arena[step.slot] = target;
    }
    const node = nodes.get(step.id);
    demand(node && !owners.has(step.slot), "PLAN", `接续步骤 ${step.id} 的槽被占用或不存在`);
    const operands = step.args.map(id => {
      const value = values.get(id);
      demand(value, "PLAN", `接续步骤 ${step.id} 读到了不可用的值 ${id}`);
      return value.data;
    });
    const data = target.subarray(0, count(step.spec.shape));
    demand(data.length === count(step.spec.shape), "PLAN", `${step.id} 的槽容量不足`);
    const start = performance.now();
    const actualVisits = applyKernel(node, step.call, operands, data, scratch);
    const durationMs = performance.now() - start;
    demand(actualVisits === step.visits, "PLAN", `${step.id} 的内核访问次数超出接续计划`);
    values.set(step.id, { ...step.spec, data });
    owners.set(step.slot, step.id);
    slotsByValue.set(step.id, step.slot);
    const reused = written.has(step.slot);
    if (reused) reusedWrites++;
    written.add(step.slot);
    const kernel = step.call.kind;
    kernels[kernel] = (kernels[kernel] ?? 0) + 1;
    visits += actualVisits;
    live += data.byteLength;
    peakBytes = Math.max(peakBytes, live + step.scratchBytes);
    steps.push({
      id: step.id, kernel, slot: step.slot, occupiedBytes: live,
      scratchBytes: step.scratchBytes, visits: actualVisits, reused, durationMs,
    });
    for (const expired of step.release) {
      const value = values.get(expired);
      demand(value, "PLAN", `接续时释放了不存在的图值 ${expired}`);
      live -= value.data.byteLength;
      values.delete(expired);
      const slotId = slotsByValue.get(expired);
      if (slotId !== undefined) {
        owners.delete(slotId);
        slotsByValue.delete(expired);
      }
    }
  }

  demand(visits === strategy.visits && peakBytes === strategy.peakBytes, "PLAN", "接续运行的工作量或峰值与调度核算不符");
  const slotBytes = strategy.arenaBytes;
  const requiredBytes = strategy.requiredBytes;
  demand(requiredBytes === strategy.loadedBytes + strategy.sourceBytes + slotBytes + strategy.scratchBytes,
    "PLAN", "接续资源合计不符");

  const outputs: Record<string, TensorLiteral> = {};
  const provenance: Record<string, "segment-1" | "segment-2"> = {};
  for (const [name, targetId] of Object.entries(plan.outputs)) {
    const tensor = values.get(targetId);
    demand(tensor, "PLAN", `接续输出 ${name} 的值未保留`);
    outputs[name] = serialize(tensor);
    provenance[name] = strategy.loadSet.has(targetId) ? "segment-1" : "segment-2";
  }

  const runtime: Segment2Stats = {
    steps,
    executedNodes: strategy.executed.map(step => step.id),
    recomputedNodes: strategy.recomputedNodes,
    loadedValues: strategy.loadedIds,
    visits, reusedWrites, kernels,
    durationMs: performance.now() - started,
    requiredBytes, sourceBytes: strategy.sourceBytes, loadedBytes: strategy.loadedBytes,
    arenaBytes: slotBytes, scratchBytes: strategy.scratchBytes, peakBytes,
    quotaLimit,
  };
  return { outputs, runtime, provenance };
}

/* ------------------------------------------------------------------ */
/* 与原图一次运行对照、证据组装与读取                                    */
/* ------------------------------------------------------------------ */

export function compareWithFullRun(
  bound: BoundGraph, sourcePlan: Plan, mergedOutputs: Record<string, TensorLiteral>, tolerance?: unknown,
): ResumeComparison {
  const full = runPlan(bound, sourcePlan);
  const tol: Tolerance = readTolerance(tolerance ?? { absolute: 0, relative: 0 });
  const differences = compare(mergedOutputs, full.outputs, tol);
  const mergedOutputsHash = digest(mergedOutputs);
  const referenceOutputsHash = digest(full.outputs);
  return {
    sourcePlanId: sourcePlan.id,
    referenceOutputsHash,
    mergedOutputsHash,
    exact: mergedOutputsHash === referenceOutputsHash,
    matched: differences.every(difference => difference.failures === 0),
    tolerance: tol,
    differences,
  };
}

export function buildNodeWork(
  checkpoint: CheckpointRecord, plan: Plan, segment2: Segment2Stats,
): ResumeNodeWork[] {
  const seg1Steps = new Map(checkpoint.segment1.steps.map(step => [step.id, step]));
  const seg2Steps = new Map(segment2.steps.map(step => [step.id, step]));
  // plan.steps 即原图活动算子的规范拓扑顺序，两段归属按此顺序输出。
  return plan.steps.map(step => {
    const first = seg1Steps.get(step.id);
    const second = seg2Steps.get(step.id);
    return {
      nodeId: step.id,
      visits1: first?.visits ?? 0,
      kernel1: first?.kernel ?? null,
      slot1: first?.slot ?? null,
      executedInSegment2: second !== undefined,
      recomputed: segment2.recomputedNodes.includes(step.id),
      visits2: second?.visits ?? 0,
      kernel2: second?.kernel ?? null,
      slot2: second?.slot ?? null,
    };
  });
}

function readResumeCheck(value: unknown, path: string): ResumeCheck {
  const raw = fields(value, path, ["stage", "ok"], ["code", "message"]);
  return {
    stage: option(raw.stage, path + ".stage", ["credential", "binding", "content", "plan", "resources"] as const),
    ok: raw.ok === true,
    ...(typeof raw.code === "string" ? { code: identifier(raw.code, path + ".code") } : {}),
    ...(typeof raw.message === "string" ? { message: raw.message } : {}),
  };
}

export function readResumeEvidence(value: unknown): ResumeEvidence {
  const raw = fields(value, "resume", [
    "schemaVersion", "engine", "graph", "graphHash", "inputId", "checkpointId", "planId", "sourcePlanId",
    "boundary", "limits", "checks", "strategy", "segment1", "segment2", "nodeWork", "outputs",
    "outputsHash", "provenance", "comparison",
  ]);
  demand(raw.schemaVersion === 1, "INCOMPATIBLE", "接续证据协议版本不受支持");
  const graph = graphRef(raw.graph);
  const graphHash = digestId(raw.graphHash, "graphHash");
  const inputId = digestId(raw.inputId, "inputId");
  const checkpointId = digestId(raw.checkpointId, "checkpointId");
  const planId = digestId(raw.planId, "planId");
  const sourcePlanId = digestId(raw.sourcePlanId, "sourcePlanId");
  const boundaryRaw = fields(raw.boundary, "boundary", ["nodeId", "activeIndex"]);
  const boundary = { nodeId: identifier(boundaryRaw.nodeId, "boundary.nodeId"), activeIndex: integer(boundaryRaw.activeIndex, "boundary.activeIndex", 0, 255) };
  const limitsRaw = fields(raw.limits, "limits", ["checkpointBytes", "bufferBytes", "accessQuota"]);
  const limits: ResumeLimits = {
    checkpointBytes: integer(limitsRaw.checkpointBytes, "limits.checkpointBytes", 0, MAX_BYTES),
    bufferBytes: integer(limitsRaw.bufferBytes, "limits.bufferBytes", 0, MAX_BYTES),
    accessQuota: integer(limitsRaw.accessQuota, "limits.accessQuota", 0, MAX_VISITS),
  };
  const checks = (raw.checks as unknown[]).map((entry, i) => readResumeCheck(entry, `checks[${i}]`));
  const strategyRaw = fields(raw.strategy, "strategy", ["loaded", "recomputedNodes", "executedNodes", "outputsFromSegment1", "outputsFromSegment2"]);
  const loaded = array(strategyRaw.loaded, "strategy.loaded", 256).map((entry, i) => {
    const path = `strategy.loaded[${i}]`;
    const item = fields(entry, path, ["id", "origin", "bytes"]);
    return {
      id: identifier(item.id, path + ".id"),
      origin: option(item.origin, path + ".origin", ["node", "source"] as const),
      bytes: integer(item.bytes, path + ".bytes", 0, MAX_BYTES),
    };
  });
  const strategy: ResumeStrategyView = {
    loaded,
    recomputedNodes: (strategyRaw.recomputedNodes as unknown[]).map((entry, i) => identifier(entry, `strategy.recomputedNodes[${i}]`)),
    executedNodes: (strategyRaw.executedNodes as unknown[]).map((entry, i) => identifier(entry, `strategy.executedNodes[${i}]`)),
    outputsFromSegment1: (strategyRaw.outputsFromSegment1 as unknown[]).map((entry, i) => identifier(entry, `strategy.outputsFromSegment1[${i}]`)),
    outputsFromSegment2: (strategyRaw.outputsFromSegment2 as unknown[]).map((entry, i) => identifier(entry, `strategy.outputsFromSegment2[${i}]`)),
  };
  const segment1 = readCheckpointSegment1FromEvidence(raw.segment1, "segment1");
  const seg2Raw = fields(raw.segment2, "segment2", [
    "steps", "executedNodes", "recomputedNodes", "loadedValues", "visits", "reusedWrites", "kernels",
    "durationMs", "requiredBytes", "sourceBytes", "loadedBytes", "arenaBytes", "scratchBytes", "peakBytes", "quotaLimit",
  ]);
  const segment2: Segment2Stats = {
    steps: (seg2Raw.steps as unknown[]).map((entry, i) => readStepStats(entry, `segment2.steps[${i}]`)),
    executedNodes: (seg2Raw.executedNodes as unknown[]).map((entry, i) => identifier(entry, `segment2.executedNodes[${i}]`)),
    recomputedNodes: (seg2Raw.recomputedNodes as unknown[]).map((entry, i) => identifier(entry, `segment2.recomputedNodes[${i}]`)),
    loadedValues: (seg2Raw.loadedValues as unknown[]).map((entry, i) => identifier(entry, `segment2.loadedValues[${i}]`)),
    visits: integer(seg2Raw.visits, "segment2.visits", 0, MAX_VISITS),
    reusedWrites: integer(seg2Raw.reusedWrites, "segment2.reusedWrites", 0, 256),
    kernels: named(seg2Raw.kernels, "segment2.kernels", (entry, path) => integer(entry, path, 1, 256)) as Partial<Record<Kernel, number>>,
    durationMs: Number(seg2Raw.durationMs),
    requiredBytes: integer(seg2Raw.requiredBytes, "segment2.requiredBytes", 0, MAX_BYTES),
    sourceBytes: integer(seg2Raw.sourceBytes, "segment2.sourceBytes", 0, MAX_BYTES),
    loadedBytes: integer(seg2Raw.loadedBytes, "segment2.loadedBytes", 0, MAX_BYTES),
    arenaBytes: integer(seg2Raw.arenaBytes, "segment2.arenaBytes", 0, MAX_BYTES),
    scratchBytes: integer(seg2Raw.scratchBytes, "segment2.scratchBytes", 0, MAX_BYTES),
    peakBytes: integer(seg2Raw.peakBytes, "segment2.peakBytes", 0, MAX_BYTES),
    quotaLimit: integer(seg2Raw.quotaLimit, "segment2.quotaLimit", 0, MAX_VISITS),
  };
  demand(segment2.visits === segment2.steps.reduce((total, step) => total + step.visits, 0), "CHECKPOINT_INVALID", "第二段访问量与步骤不符");
  const nodeWork = (raw.nodeWork as unknown[]).map((entry, i) => readNodeWork(entry, `nodeWork[${i}]`));
  const outputs = named(raw.outputs, "outputs", readTensor);
  const outputsHash = digestId(raw.outputsHash, "outputsHash");
  demand(digest(outputs) === outputsHash, "CORRUPT", "接续证据的输出指纹不符");
  const provenance = named(raw.provenance, "provenance", (entry, path) => option(entry, path, ["segment-1", "segment-2"] as const));
  const comparisonRaw = fields(raw.comparison, "comparison", [
    "sourcePlanId", "referenceOutputsHash", "mergedOutputsHash", "exact", "matched", "tolerance", "differences",
  ]);
  const comparison: ResumeComparison = {
    sourcePlanId: digestId(comparisonRaw.sourcePlanId, "comparison.sourcePlanId"),
    referenceOutputsHash: digestId(comparisonRaw.referenceOutputsHash, "comparison.referenceOutputsHash"),
    mergedOutputsHash: digestId(comparisonRaw.mergedOutputsHash, "comparison.mergedOutputsHash"),
    exact: comparisonRaw.exact === true,
    matched: comparisonRaw.matched === true,
    tolerance: readTolerance(comparisonRaw.tolerance),
    differences: (comparisonRaw.differences as unknown[]).map((entry, i) => readDifference(entry, `comparison.differences[${i}]`)),
  };
  return {
    schemaVersion: 1, engine: identifier(raw.engine, "engine"), graph, graphHash, inputId, checkpointId,
    planId, sourcePlanId, boundary, limits, checks, strategy, segment1, segment2, nodeWork,
    outputs, outputsHash, provenance, comparison,
  };
}

function readCheckpointSegment1FromEvidence(value: unknown, path: string): CheckpointSegment1 {
  const raw = fields(value, path, [
    "planId", "boundary", "completedNodes", "steps", "visits", "reusedWrites", "kernels", "durationMs", "valueBytes",
  ]);
  const boundaryRaw = fields(raw.boundary, path + ".boundary", ["nodeId", "activeIndex"]);
  return {
    planId: digestId(raw.planId, path + ".planId"),
    boundary: { nodeId: identifier(boundaryRaw.nodeId, path + ".boundary.nodeId"), activeIndex: integer(boundaryRaw.activeIndex, path + ".boundary.activeIndex", 0, 255) },
    completedNodes: (raw.completedNodes as unknown[]).map((entry, i) => identifier(entry, `${path}.completedNodes[${i}]`)),
    steps: (raw.steps as unknown[]).map((entry, i) => readStepStats(entry, `${path}.steps[${i}]`)),
    visits: integer(raw.visits, path + ".visits", 0, MAX_VISITS),
    reusedWrites: integer(raw.reusedWrites, path + ".reusedWrites", 0, 256),
    kernels: named(raw.kernels, path + ".kernels", (entry, p) => integer(entry, p, 1, 256)) as Partial<Record<Kernel, number>>,
    durationMs: Number(raw.durationMs),
    valueBytes: integer(raw.valueBytes, path + ".valueBytes", 0, MAX_BYTES),
  };
}

function readNodeWork(value: unknown, path: string): ResumeNodeWork {
  const raw = fields(value, path, [
    "nodeId", "visits1", "kernel1", "slot1", "executedInSegment2", "recomputed", "visits2", "kernel2", "slot2",
  ]);
  const kernelOrNull = (entry: unknown, p: string): Kernel | null =>
    entry === null ? null : option(entry, p, ["point-strided", "point-dense", "relu-dense", "matmul-scalar", "matmul-tiled",
      "matmul-packed", "reduce-axis", "softmax-axis", "transpose-copy"] as const);
  return {
    nodeId: identifier(raw.nodeId, path + ".nodeId"),
    visits1: integer(raw.visits1, path + ".visits1", 0, MAX_VISITS),
    kernel1: kernelOrNull(raw.kernel1, path + ".kernel1"),
    slot1: raw.slot1 === null ? null : integer(raw.slot1, path + ".slot1", 0, 255),
    executedInSegment2: raw.executedInSegment2 === true,
    recomputed: raw.recomputed === true,
    visits2: integer(raw.visits2, path + ".visits2", 0, MAX_VISITS),
    kernel2: kernelOrNull(raw.kernel2, path + ".kernel2"),
    slot2: raw.slot2 === null ? null : integer(raw.slot2, path + ".slot2", 0, 255),
  };
}

function readDifference(value: unknown, path: string): Difference {
  const raw = fields(value, path, ["name", "length", "failures", "firstFailure", "maxAbsolute", "maxRelative"]);
  const length = integer(raw.length, path + ".length", 1, 2 ** 20);
  const failures = integer(raw.failures, path + ".failures", 0, length);
  let firstFailure: Difference["firstFailure"] = null;
  if (raw.firstFailure !== null) {
    const first = fields(raw.firstFailure, path + ".firstFailure", ["index", "actual", "expected"]);
    firstFailure = {
      index: integer(first.index, path + ".firstFailure.index", 0, length - 1),
      actual: Number(first.actual), expected: Number(first.expected),
    };
  }
  return {
    name: identifier(raw.name, path + ".name"), length, failures, firstFailure,
    maxAbsolute: raw.maxAbsolute === null ? null : Number(raw.maxAbsolute),
    maxRelative: raw.maxRelative === null ? null : Number(raw.maxRelative),
  };
}
