import { validateGraph, bindGraph } from "../graph/bind.js";
import { shapeContract } from "../graph/symbols.js";
import { Graph, orderGraph } from "../graph/contract.js";
import { readTensor, sameShape, count, serialize } from "../graph/tensor.js";
import { demand, named, object, WorkbenchError } from "../graph/wire.js";
import { executeReference } from "../cpu/reference.js";
import { digest, digestId } from "../ledger/digest.js";
import { CalibrationEvidence, decodeEvidence, graphRef, InputRevision, readCalibration, readInputRevision, readRun,
  RunEvidence } from "../ledger/evidence.js";
import { Ledger } from "../ledger/files.js";
import { activeValues, ENGINE, Plan, planGraph, readConfiguration } from "../planning/plan.js";
import { readPlan } from "../planning/archive.js";
import { tracePlan, verifyStats } from "../planning/audit.js";
import { runPlan } from "../planning/run.js";
import {
  buildNodeWork, captureCheckpoint, compareWithFullRun, evaluateResume, executeResume,
  normalizeLimits, readCheckpointRecord, readResumeEvidence, runPrefix, strategyForLoadSet,
  CheckpointRecord, ResumeEvidence, ResumeLimits, ResumeReport,
} from "../planning/checkpoint.js";
import { comparePlansOnInput } from "./plan-comparison.js";
import { compare, readTolerance } from "./compare.js";

interface GraphVersion {
  graph: Graph;
  graphHash: string;
}

interface Candidate {
  id: string;
  value: Omit<Plan, "id">;
}

const MAX_REFERENCE_VISITS = 2_000_000;
const MAX_REFERENCE_ELEMENTS = 500_000;

export class Workbench {
  private readonly ledger: Ledger;

  constructor(root: string) {
    this.ledger = new Ledger(root);
  }

  checkStorage(): void {
    this.ledger.checkDirectories();
  }

  listVersions(id: string) {
    return this.ledger.graphVersions(id).map(version => {
      const { graphHash, graph } = this.getGraph({ id, version });
      return { version, graphHash, schemaVersion: graph.schemaVersion };
    });
  }

  registerGraph(value: unknown): GraphVersion {
    const graph = validateGraph(value);
    const record = { graph, graphHash: digest(graph) };
    return this.ledger.put("graphs", graph.id + "/" + graph.version, record);
  }

  getGraph(value: unknown): GraphVersion {
    const { id, version } = graphRef(value);
    const record = this.ledger.get("graphs", id + "/" + version) as GraphVersion;
    demand(record.graph.id === id && record.graph.version === version && record.graphHash === digest(record.graph),
      "CORRUPT", "图的版本或指纹不符");
    return record;
  }

  describeGraph(value: unknown) {
    const { graph, graphHash } = this.getGraph(value);
    const order = orderGraph(graph);
    return { graphHash, inputs: graph.inputs, order: order.map(node => node.id), ...shapeContract(graph, order) };
  }

  registerInput(value: unknown, input: unknown): { id: string; value: InputRevision } {
    const graph = graphRef(value);
    const { graph: recorded, graphHash } = this.getGraph(graph);
    const feed = named(input, "feed", readTensor);
    bindGraph(recorded, feed);
    return this.ledger.save<InputRevision>("inputs", { schemaVersion: 1, graph, graphHash, feed });
  }

  getInput(id: unknown): InputRevision {
    return decodeEvidence(this.ledger.get("inputs", digestId(id, "inputId")), readInputRevision);
  }

  private bind(input: unknown) {
    const inputId = digestId(input, "inputId");
    const revision = this.getInput(inputId);
    const { graph, graphHash } = this.getGraph(revision.graph);
    demand(revision.schemaVersion === 1 && revision.graphHash === graphHash,
      "CORRUPT", "输入保存的图指纹与版本不符");
    return { bound: bindGraph(graph, revision.feed), revision, inputId };
  }

  private compile(input: unknown, configuration: unknown): Candidate {
    const { bound } = this.bind(input);
    const plan = planGraph(bound, readConfiguration(configuration));
    tracePlan(bound, plan);
    const { id, ...value } = plan;
    return { id, value };
  }

  previewPlan(input: unknown, configuration: unknown = {}): Candidate {
    return this.compile(input, configuration);
  }

  registerPlan(input: unknown, configuration: unknown = {}): Candidate {
    const { id, value } = this.compile(input, configuration);
    return { id, value: this.ledger.put("plans", id, value) };
  }

  getPlan(id: unknown): Omit<Plan, "id"> {
    const raw = this.ledger.get("plans", digestId(id, "planId"));
    return decodeEvidence(raw, readPlan);
  }

  private prepare(input: unknown, planKey: unknown) {
    const planId = digestId(planKey, "planId");
    const saved = this.getPlan(planId);
    demand(saved.engine === ENGINE, "INCOMPATIBLE", "当前引擎无法执行这个版本的计划");
    const { bound, revision, inputId } = this.bind(input);
    demand(saved.graphHash === revision.graphHash, "PLAN_MISMATCH", "计划与输入所属的图版本不同");
    const plan = planGraph(bound, readConfiguration(saved.config));
    demand(plan.id === planId, "PLAN_MISMATCH", "计划与当前输入形状或执行契约不符");
    return { bound, revision, inputId, plan };
  }

  explainPlan(input: unknown, planKey: unknown) {
    const { bound, plan } = this.prepare(input, planKey);
    return { planId: plan.id, ...tracePlan(bound, plan) };
  }

  comparePlans(input: unknown, baselineKey: unknown, candidateKey: unknown, tolerance: unknown = {}) {
    const { bound, plan: baseline, inputId } = this.prepare(input, baselineKey);
    const { plan: candidate } = this.prepare(inputId, candidateKey);
    return { inputId, ...comparePlansOnInput(bound, baseline, candidate, readTolerance(tolerance)) };
  }

  run(input: unknown, planKey: unknown): { id: string; value: RunEvidence } {
    const { bound, revision, inputId, plan } = this.prepare(input, planKey);
    const trace = tracePlan(bound, plan);
    const result = runPlan(bound, plan);
    verifyStats(trace, result.stats);
    return this.ledger.save("runs", {
      schemaVersion: 1, engine: ENGINE, graph: revision.graph, graphHash: revision.graphHash,
      inputId, planId: plan.id, outputsHash: digest(result.outputs), ...result,
    });
  }

  getRun(key: unknown): RunEvidence {
    return decodeEvidence(this.ledger.get("runs", digestId(key, "runId")), readRun);
  }

  inspectRun(key: unknown) {
    const run = this.getRun(key);
    const graph = this.getGraph(run.graph);
    const input = this.getInput(run.inputId);
    const plan = this.getPlan(run.planId);
    demand(graph.graphHash === run.graphHash && input.graphHash === run.graphHash
      && plan.graphHash === run.graphHash && plan.engine === run.engine
      && digest(run.outputs) === run.outputsHash, "CORRUPT", "运行的图、输入、计划或输出证据不相符");
    return { run, graph, input, plan };
  }

  auditRun(key: unknown) {
    const evidence = this.inspectRun(key);
    const { bound } = this.bind(evidence.run.inputId);
    const trace = tracePlan(bound, evidence.plan);
    verifyStats(trace, evidence.run.stats);
    const aliases = new Map<string, string>();
    const outputs = named(evidence.run.outputs, "outputs", readTensor);
    demand(Object.keys(outputs).length === Object.keys(evidence.plan.outputs).length,
      "CORRUPT", "运行输出数与计划不符");
    for (const [name, target] of Object.entries(evidence.plan.outputs)) {
      const output = Object.hasOwn(outputs, name) ? outputs[name] : undefined;
      const spec = bound.specs.get(target)!;
      demand(output && output.dtype === spec.dtype && sameShape(output.shape, spec.shape),
        "CORRUPT", `归档输出 ${name} 的张量合同不符`);
      const checksum = digest(output);
      demand(!aliases.has(target) || aliases.get(target) === checksum,
        "CORRUPT", `输出 ${name} 与同一图值的另一别名不一致`);
      aliases.set(target, checksum);
    }
    return { runId: digestId(key, "runId"), outputsHash: evidence.run.outputsHash, trace, verified: true };
  }

  replayRun(key: unknown) {
    const { run: old } = this.inspectRun(key);
    const { bound, plan } = this.prepare(old.inputId, old.planId);
    const execution = runPlan(bound, plan);
    const outputsHash = digest(execution.outputs);
    return { matched: outputsHash === old.outputsHash, outputsHash, execution };
  }

  /* ---------------- 检查点暂停与跨时段接续 ---------------- */

  /**
   * 在调用者选定的已完成算子边界暂停原计划一次运行，持久化可跨进程使用的检查点凭据。
   * 既可传请求对象 {inputId, planId, boundary}，也可按 (inputId, planId, boundary) 位置调用。
   */
  pauseRun(request: unknown, planKey?: unknown, boundary?: unknown): { id: string; value: CheckpointRecord } {
    const body = pauseRequestFromArgs(request, planKey, boundary);
    const { bound, revision, inputId, plan } = this.prepare(body.inputId, body.planId);
    tracePlan(bound, plan);
    const record = captureCheckpoint(bound, inputId, digest(revision.feed), plan, body.boundary);
    return this.ledger.save("checkpoints", record);
  }

  /** 仅评估某个检查点与候选接续计划/额度是否成立，返回分阶段诊断，不执行、不消费凭据。 */
  planResume(request: unknown): ResumeReport {
    const ctx = this.resolveResume(request);
    tracePlan(ctx.bound, ctx.plan);
    return evaluateResume({
      bound: ctx.bound, checkpoint: ctx.checkpoint, checkpointId: ctx.checkpointId,
      plan: ctx.plan, limits: ctx.limits, expectedInputId: ctx.inputId,
    }).report;
  }

  /**
   * 凭有效检查点在新时段接续：可使用另一份合法布局/内核计划与三项额度，
   * 产出完整命名输出、两段工作证据和与原图一次运行的对照。
   * 额度/内存不成立时抛 RESUME_LIMIT（details.stage 指明阶段），检查点仍可复用。
   */
  resumeRun(request: unknown, planKey?: unknown, limits?: unknown): { id: string; value: ResumeEvidence } {
    const ctx = this.resolveResume(resumeRequestFromArgs(request, planKey, limits));
    tracePlan(ctx.bound, ctx.plan);
    const evaluation = evaluateResume({
      bound: ctx.bound, checkpoint: ctx.checkpoint, checkpointId: ctx.checkpointId,
      plan: ctx.plan, limits: ctx.limits, expectedInputId: ctx.inputId,
    });
    if (!evaluation.strategy || !evaluation.report.feasible) {
      const blocking = evaluation.report.blocking!;
      throw new WorkbenchError("RESUME_LIMIT", `接续资格在 ${blocking.constraint} 阶段不成立：${blocking.message}`, {
        stage: "resources",
        constraint: blocking.constraint,
        resources: evaluation.report.resources,
        checks: evaluation.report.checks,
      });
    }
    const strategy = evaluation.strategy;
    const execution = executeResume(ctx.bound, ctx.plan, ctx.checkpoint, strategy, ctx.limits.accessQuota);
    const sourcePlan: Plan = { id: ctx.checkpoint.planId, ...this.getPlan(ctx.checkpoint.planId) };
    demand(sourcePlan.graphHash === ctx.checkpoint.graphHash, "CHECKPOINT_MISMATCH", "第一段原计划与检查点的图版本不符");
    const comparison = compareWithFullRun(ctx.bound, sourcePlan, execution.outputs);
    const nodeWork = buildNodeWork(ctx.checkpoint, ctx.plan, execution.runtime);
    const evidence: ResumeEvidence = {
      schemaVersion: 1,
      engine: ENGINE,
      graph: ctx.checkpoint.graph,
      graphHash: ctx.checkpoint.graphHash,
      inputId: ctx.inputId,
      checkpointId: ctx.checkpointId,
      planId: ctx.plan.id,
      sourcePlanId: ctx.checkpoint.planId,
      boundary: { ...ctx.checkpoint.boundary },
      limits: { ...ctx.limits },
      checks: evaluation.report.checks,
      strategy: evaluation.report.strategy!,
      segment1: ctx.checkpoint.segment1,
      segment2: execution.runtime,
      nodeWork,
      outputs: execution.outputs,
      outputsHash: digest(execution.outputs),
      provenance: { ...execution.provenance },
      comparison,
    };
    return this.ledger.save("resumptions", evidence);
  }

  getCheckpoint(key: unknown): CheckpointRecord {
    return decodeEvidence(this.ledger.get("checkpoints", digestId(key, "checkpointId")), readCheckpointRecord);
  }

  /** 列出已留存的检查点凭据摘要，供调用者在接续失败后挑选可用凭据与计划。 */
  listCheckpoints() {
    return this.ledger.listKeys("checkpoints").map(id => {
      const checkpoint = this.getCheckpoint(id);
      return {
        id,
        graph: checkpoint.graph,
        graphHash: checkpoint.graphHash,
        inputId: checkpoint.inputId,
        planId: checkpoint.planId,
        boundary: checkpoint.boundary,
        valueBytes: checkpoint.valueBytes,
        values: Object.keys(checkpoint.values).sort(),
        readyOutputs: Object.keys(checkpoint.readyOutputs).sort(),
        pendingOutputs: Object.keys(checkpoint.pendingOutputs).sort(),
        segment1Visits: checkpoint.segment1.visits,
      };
    });
  }

  listResumes() {
    return this.ledger.listKeys("resumptions").map(id => {
      const evidence = this.getResume(id);
      return {
        id, checkpointId: evidence.checkpointId, inputId: evidence.inputId,
        planId: evidence.planId, sourcePlanId: evidence.sourcePlanId,
        boundary: evidence.boundary, outputsHash: evidence.outputsHash,
        exactMatch: evidence.comparison.exact, matched: evidence.comparison.matched,
        segment1Visits: evidence.segment1.visits, segment2Visits: evidence.segment2.visits,
      };
    });
  }

  inspectCheckpoint(key: unknown) {
    const checkpointId = digestId(key, "checkpointId");
    const checkpoint = this.getCheckpoint(checkpointId);
    const graph = this.getGraph(checkpoint.graph);
    const input = this.getInput(checkpoint.inputId);
    const plan = this.getPlan(checkpoint.planId);
    demand(graph.graphHash === checkpoint.graphHash && input.graphHash === checkpoint.graphHash
      && plan.graphHash === checkpoint.graphHash, "CORRUPT", "检查点的图、输入或原计划归属不一致");
    return { checkpointId, checkpoint, graph, input, plan };
  }

  getResume(key: unknown): ResumeEvidence {
    return decodeEvidence(this.ledger.get("resumptions", digestId(key, "resumeId")), readResumeEvidence);
  }

  auditResume(key: unknown) {
    const resumeId = digestId(key, "resumeId");
    const evidence = this.getResume(resumeId);
    const checkpoint = this.getCheckpoint(evidence.checkpointId);
    const graph = this.getGraph(evidence.graph);
    const input = this.getInput(evidence.inputId);
    const continuation = this.getPlan(evidence.planId);
    const source = this.getPlan(evidence.sourcePlanId);
    demand(graph.graphHash === evidence.graphHash && input.graphHash === evidence.graphHash
      && continuation.graphHash === evidence.graphHash && source.graphHash === evidence.graphHash
      && checkpoint.graphHash === evidence.graphHash && checkpoint.inputId === evidence.inputId,
      "CORRUPT", "接续证据的图、输入、检查点或计划归属链不一致");
    const { bound } = this.bind(evidence.inputId);
    const plan: Plan = { id: evidence.planId, ...continuation };
    const sourcePlan: Plan = { id: evidence.sourcePlanId, ...source };
    tracePlan(bound, plan);
    tracePlan(bound, sourcePlan);

    const strategy = strategyForLoadSet(bound, plan, checkpoint, new Set(evidence.strategy.loaded.map(value => value.id)));
    demand(strategy.visits === evidence.segment2.visits
      && strategy.requiredBytes === evidence.segment2.requiredBytes
      && JSON.stringify(strategy.executed.map(step => step.id)) === JSON.stringify(evidence.segment2.executedNodes),
      "CORRUPT", "接续证据的调度核算无法由检查点与计划复现");
    const execution = executeResume(bound, plan, checkpoint, strategy, evidence.limits.accessQuota);
    demand(digest(execution.outputs) === evidence.outputsHash, "CORRUPT", "重算的接续输出与证据指纹不符");
    demand(execution.runtime.steps.length === evidence.segment2.steps.length, "CORRUPT", "第二段步骤数与证据不符");
    for (const [i, ran] of execution.runtime.steps.entries()) {
      const saved = evidence.segment2.steps[i]!;
      demand(ran.id === saved.id && ran.kernel === saved.kernel && ran.slot === saved.slot
        && ran.occupiedBytes === saved.occupiedBytes && ran.scratchBytes === saved.scratchBytes
        && ran.reused === saved.reused && ran.visits === saved.visits,
        "CORRUPT", `第二段步骤 ${saved.id} 的资源或访问证据不符`);
    }

    const prefix = runPrefix(bound, sourcePlan, checkpoint.boundary.activeIndex);
    for (const [id, record] of Object.entries(checkpoint.values)) {
      const tensor = prefix.values.get(id);
      demand(tensor !== undefined && digest(serialize(tensor)) === record.digest,
        "CORRUPT", `检查点值 ${id} 无法用原计划前缀复现`);
    }
    const full = runPlan(bound, sourcePlan);
    demand(digest(full.outputs) === evidence.comparison.referenceOutputsHash, "CORRUPT", "原图一次运行的对照指纹不符");
    demand(evidence.comparison.mergedOutputsHash === evidence.outputsHash, "CORRUPT", "对照记录的接续输出指纹不一致");
    return {
      resumeId, verified: true, outputsHash: evidence.outputsHash,
      comparison: evidence.comparison,
      segment1: { planId: evidence.sourcePlanId, visits: evidence.segment1.visits, nodes: evidence.segment1.completedNodes },
      segment2: { planId: evidence.planId, visits: evidence.segment2.visits, nodes: evidence.segment2.executedNodes },
    };
  }

  /** 解析接续请求：检查点凭据（id 或内联）、输入绑定、接续计划（planId 或即时 config）与三项额度。 */
  private resolveResume(request: unknown): {
    checkpoint: CheckpointRecord; checkpointId: string; inputId: string; bound: ReturnType<Workbench["bind"]>["bound"];
    plan: Plan; limits: ResumeLimits;
  } {
    const raw = object(request, "resume") as Record<string, unknown>;
    const idValue = raw.checkpointId ?? raw.credentialId ?? raw.checkpointKey;
    const inline = raw.checkpoint ?? raw.credential;
    let checkpoint: CheckpointRecord;
    let checkpointId: string;
    if (typeof idValue === "string") {
      checkpointId = digestId(idValue, "checkpointId");
      checkpoint = this.getCheckpoint(checkpointId);
    } else if (typeof inline === "string") {
      checkpointId = digestId(inline, "checkpointId");
      checkpoint = this.getCheckpoint(checkpointId);
    } else if (inline !== undefined) {
      checkpoint = readCheckpointRecord(inline);
      checkpointId = digest(checkpoint);
      this.ledger.put("checkpoints", checkpointId, checkpoint);
    } else {
      throw new WorkbenchError("FORMAT", "resume 请求需要 checkpointId，或内联的 checkpoint 凭据");
    }

    const inputId = typeof raw.inputId === "string" ? digestId(raw.inputId, "inputId") : checkpoint.inputId;
    demand(inputId === checkpoint.inputId, "CHECKPOINT_MISMATCH", "接续输入与检查点绑定的实际输入不一致");

    let bound: ReturnType<Workbench["bind"]>["bound"];
    let plan: Plan;
    const planKeyValue = raw.planId ?? raw.planKey;
    if (typeof planKeyValue === "string") {
      const prepared = this.prepare(inputId, planKeyValue);
      bound = prepared.bound;
      plan = prepared.plan;
    } else if (raw.config !== undefined) {
      bound = this.bind(inputId).bound;
      const candidate = this.compile(inputId, raw.config);
      this.ledger.put("plans", candidate.id, candidate.value);
      plan = { id: candidate.id, ...candidate.value };
    } else {
      throw new WorkbenchError("FORMAT", "resume 请求需要已登记的 planId，或可即时编译的 config");
    }
    return { checkpoint, checkpointId, inputId, bound, plan, limits: normalizeLimits(raw) };
  }

  // 常见接口别名，便于不同调用习惯与跨进程脚本使用。
  pause(input: unknown, planId?: unknown, boundary?: unknown) {
    return this.pauseRun(input, planId, boundary);
  }
  createCheckpoint(input: unknown, planId?: unknown, boundary?: unknown) {
    return this.pauseRun(input, planId, boundary);
  }
  checkpointRun(input: unknown, planId?: unknown, boundary?: unknown) {
    return this.pauseRun(input, planId, boundary);
  }
  resume(request: unknown, planId?: unknown, limits?: unknown) {
    return this.resumeRun(request, planId, limits);
  }
  continueRun(request: unknown, planId?: unknown, limits?: unknown) {
    return this.resumeRun(request, planId, limits);
  }
  resumeCheckpoint(request: unknown, planId?: unknown, limits?: unknown) {
    return this.resumeRun(request, planId, limits);
  }
  previewResume(request: unknown) {
    return this.planResume(request);
  }
  explainResume(request: unknown) {
    return this.planResume(request);
  }

  reference(input: unknown, planKey: unknown) {
    const { bound, inputId, plan } = this.prepare(input, planKey);
    const outputs = this.referenceOutputs(bound, plan);
    return { inputId, planId: plan.id, outputsHash: digest(outputs), outputs };
  }

  private referenceOutputs(bound: ReturnType<typeof bindGraph>, plan: Plan) {
    const totalElements = plan.sources.reduce((n, id) => n + bound.sources.get(id)!.data.length, 0)
      + plan.steps.reduce((n, step) => n + count(step.spec.shape), 0);
    const referenceVisits = plan.steps.reduce((n, step) => {
      if (step.call.kind !== "matmul-packed") return n + step.visits;
      return n + count(step.spec.shape) * step.call.layout.k;
    }, 0);
    demand(referenceVisits <= MAX_REFERENCE_VISITS && totalElements <= MAX_REFERENCE_ELEMENTS,
      "REFERENCE_LIMIT", "这次输入超过独立参考路径的小图范围");
    return executeReference(bound, activeValues(bound));
  }

  calibrate(input: unknown, planKey: unknown, rawTolerance: unknown = {}): { id: string; value: CalibrationEvidence } {
    const tolerance = readTolerance(rawTolerance);
    const { bound, revision, inputId, plan } = this.prepare(input, planKey);
    const reference = this.referenceOutputs(bound, plan);
    const candidate = runPlan(bound, plan);
    const differences = compare(candidate.outputs, reference, tolerance);
    return this.ledger.save("calibrations", {
      schemaVersion: 1, engine: ENGINE, graphHash: revision.graphHash, inputId, planId: plan.id,
      candidateHash: digest(candidate.outputs), referenceHash: digest(reference), tolerance,
      passed: differences.every(output => output.failures === 0), differences,
    });
  }

  getCalibration(key: unknown): CalibrationEvidence {
    const record = decodeEvidence(this.ledger.get("calibrations", digestId(key, "calibrationId")), readCalibration);
    const input = this.getInput(record.inputId);
    const plan = this.getPlan(record.planId);
    demand(input.graphHash === record.graphHash && plan.graphHash === record.graphHash && plan.engine === record.engine,
      "CORRUPT", "校准记录与输入及计划的归属不一致");
    const names = record.differences.map(entry => entry.name).sort();
    demand(digest(names) === digest(Object.keys(plan.outputs).sort()), "CORRUPT", "校准输出与计划不符");
    return record;
  }
}

/** 兼容请求对象与 (inputId, planId, boundary) 位置参数两种调用方式。 */
function pauseRequestFromArgs(request: unknown, planKey?: unknown, boundary?: unknown): {
  inputId: unknown; planId: unknown; boundary: unknown;
} {
  if (request !== null && typeof request === "object" && !Array.isArray(request)) {
    const raw = request as Record<string, unknown>;
    if (raw.inputId !== undefined || raw.planId !== undefined) {
      return {
        inputId: raw.inputId,
        planId: raw.planId ?? planKey,
        boundary: raw.boundary ?? raw.boundaryNode ?? raw.at ?? raw.after ?? raw.stopAfter
          ?? raw.operator ?? boundary,
      };
    }
  }
  return { inputId: request, planId: planKey, boundary };
}

/** 兼容请求对象与 (checkpointId, planId, limits) 位置参数两种调用方式。 */
function resumeRequestFromArgs(request: unknown, planKey?: unknown, limits?: unknown): unknown {
  if (typeof request === "string" && planKey !== undefined) {
    return {
      checkpointId: request,
      planId: planKey,
      ...(limits !== undefined ? { limits } : {}),
    };
  }
  return request;
}
