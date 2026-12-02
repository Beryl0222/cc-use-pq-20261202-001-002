import assert from "node:assert/strict";
import test from "node:test";
import { once } from "node:events";
import { spawnSync } from "node:child_process";
import { AddressInfo } from "node:net";
import { fileURLToPath } from "node:url";
import { Workbench } from "../src/workbench/workbench.js";
import { workbenchServer } from "../src/workbench/http.js";
import { digest } from "../src/ledger/digest.js";
import { code, demo, graph, literal, registered, temporary } from "./support.js";

const TIGHT = { checkpointBytes: 24, bufferBytes: 64, accessQuota: 24 } as const;
const TIGHT_QUALITY = { checkpointBytes: 24, bufferBytes: 40, accessQuota: 12 } as const;

test("暂停在 project 边界产出绑定凭据，新实例用另一份计划接续且输出与一次运行完全一致", t => {
  const { path, bench, input } = registered(t);
  const plan1 = bench.registerPlan(input.id, { budgetBytes: 80 });
  const paused = bench.pauseRun({ inputId: input.id, planId: plan1.id, boundary: "project" });
  const cp = paused.value;

  assert.equal(paused.id, digest(cp));
  assert.equal(cp.schemaVersion, 1);
  assert.equal(cp.engine, "cpu-v1");
  assert.equal(cp.boundary.nodeId, "project");
  assert.equal(cp.boundary.activeIndex, 0);
  assert.equal(cp.valueBytes, 24);
  assert.deepEqual(Object.keys(cp.values).sort(), ["bias", "project"]);
  assert.deepEqual(cp.values.project.tensor.data, [2, 2, -2, 1]);
  assert.equal(cp.values.project.bytes, 16);
  assert.equal(cp.values.bias.bytes, 8);
  // project 步已释放 features/weights，它们当时已无消费者，不得进入检查点。
  assert.ok(!("features" in cp.values) && !("weights" in cp.values));
  assert.deepEqual(cp.segment1.completedNodes, ["project"]);
  assert.equal(cp.segment1.visits, 8);
  assert.deepEqual(cp.pendingOutputs.score, "score");
  assert.deepEqual(cp.pendingOutputs.quality, "quality");
  assert.deepEqual(cp.readyOutputs, {});
  const cpBody = Object.fromEntries(Object.entries(cp).filter(([key]) => key !== "checkpointHash"));
  assert.equal(cp.checkpointHash, digest(cpBody));

  // 新进程等价物：重新打开同一记录目录的 Workbench。
  const reopened = new Workbench(path);
  const plan2 = reopened.registerPlan(input.id, { budgetBytes: 80, buffers: "reuse", kernels: "scalar" });
  assert.notEqual(plan2.id, plan1.id);
  assert.deepEqual(plan2.value.steps.map(step => step.slot), [0, 1, 0, 2, 1]);

  const preview = reopened.planResume({ checkpointId: paused.id, planId: plan2.id, limits: TIGHT });
  assert.equal(preview.feasible, true, JSON.stringify(preview.blocking));
  assert.equal(preview.checkpointId, paused.id);
  assert.deepEqual(preview.limits, TIGHT);
  assert.deepEqual(preview.resources.checkpointBytes, { limit: 24, used: 24 });
  assert.equal(preview.resources.bufferBytes.required, 64);
  assert.equal(preview.resources.bufferBytes.peak, 40);
  assert.equal(preview.resources.bufferBytes.loadedBytes, 24);
  assert.equal(preview.resources.bufferBytes.arenaBytes, 40);
  assert.equal(preview.resources.accessQuota.used, 24);
  assert.deepEqual(preview.strategy?.executedNodes, ["logits", "clip", "quality", "score"]);
  assert.deepEqual(preview.strategy?.recomputedNodes, []);
  assert.deepEqual(preview.strategy?.outputsFromSegment1, []);
  assert.deepEqual(preview.strategy?.outputsFromSegment2.sort(), ["preview", "quality", "score"]);
  assert.ok(preview.checks.every(check => check.ok));

  const resumed = reopened.resumeRun({ checkpointId: paused.id, planId: plan2.id, limits: TIGHT });
  const evidence = resumed.value;
  assert.equal(resumed.id, digest(evidence));
  assert.equal(evidence.checkpointId, paused.id);
  assert.equal(evidence.planId, plan2.id);
  assert.equal(evidence.sourcePlanId, plan1.id);
  assert.deepEqual(evidence.outputs.quality.data, [4, -1]);
  assert.deepEqual(evidence.outputs.score.data, [
    Math.fround(1 / (1 + Math.exp(-2))), Math.fround(Math.exp(-2) / (1 + Math.exp(-2))), 0.5, 0.5,
  ]);
  assert.deepEqual(evidence.outputs.score, evidence.outputs.preview);
  assert.ok(Object.values(evidence.provenance).every(provenance => provenance === "segment-2"));
  assert.equal(evidence.segment2.visits, 24);
  assert.deepEqual(evidence.segment2.executedNodes, ["logits", "clip", "quality", "score"]);
  assert.equal(evidence.segment2.requiredBytes, 64);
  assert.equal(evidence.comparison.exact, true);
  assert.equal(evidence.comparison.matched, true);

  // 与原图原计划一次运行逐字节一致。
  const full = reopened.run(input.id, plan1.id);
  assert.deepEqual(evidence.outputs, full.value.outputs);
  assert.equal(evidence.outputsHash, full.value.outputsHash);
  const replay = reopened.replayRun(full.id);
  assert.equal(replay.matched, true);

  // 两段真正做过的工作可逐节点核对。
  const work = Object.fromEntries(evidence.nodeWork.map(row => [row.nodeId, row]));
  assert.equal(work.project.visits1, 8);
  assert.equal(work.project.visits2, 0);
  assert.equal(work.project.executedInSegment2, false);
  assert.equal(work.logits.visits1, 0);
  assert.equal(work.logits.visits2, 4);
  assert.equal(work.score.visits2, 12);
  assert.equal(evidence.segment1.steps.length, 1);
  assert.equal(evidence.segment2.steps.length, 4);

  const audit = reopened.auditResume(resumed.id);
  assert.equal(audit.verified, true);
  assert.equal(reopened.getResume(resumed.id).outputsHash, evidence.outputsHash);
  assert.equal(reopened.getCheckpoint(paused.id).valueBytes, 24);
  const inspected = reopened.inspectCheckpoint(paused.id);
  assert.equal(inspected.graph.graph.version, "v1");
  assert.equal(inspected.checkpoint.planId, plan1.id);
  assert.equal(inspected.plan.graphHash, plan1.value.graphHash);
  assert.deepEqual(reopened.listCheckpoints().map(row => row.id), [paused.id]);
  assert.deepEqual(reopened.listResumes().map(row => row.id), [resumed.id]);
});

test("边界是原图算子身份：槽号与步号随计划变化，先完成的命名输出归第一段交付", t => {
  const { path, bench, input } = registered(t);
  const planReuse = bench.registerPlan(input.id, { budgetBytes: 80 });
  const paused = bench.pauseRun({ inputId: input.id, planId: planReuse.id, boundary: "quality" });
  assert.deepEqual(Object.keys(paused.value.values).sort(), ["clip", "quality"]);
  assert.equal(paused.value.valueBytes, 24); // clip 16 + quality 8
  assert.deepEqual(paused.value.readyOutputs, { quality: "quality" });
  assert.deepEqual(paused.value.pendingOutputs, { preview: "score", score: "score" });
  assert.deepEqual(paused.value.segment1.completedNodes, ["project", "logits", "clip", "quality"]);
  assert.equal(paused.value.segment1.visits, 20);

  const reopened = new Workbench(path);
  // 另一份全新槽位布局（fresh，每步独立槽），槽编号与原计划完全不同。
  const planFresh = reopened.registerPlan(input.id, { budgetBytes: 112, buffers: "fresh", kernels: "tiled" });
  assert.deepEqual(planFresh.value.steps.map(step => step.slot), [0, 1, 2, 3, 4]);

  const preview = reopened.planResume({
    checkpointId: paused.id, planId: planFresh.id,
    limits: { checkpointBytes: 24, bufferBytes: 128, accessQuota: 12 },
  });
  assert.equal(preview.feasible, true, JSON.stringify(preview.blocking));
  assert.deepEqual(preview.strategy?.executedNodes, ["score"]);
  assert.deepEqual(preview.strategy?.outputsFromSegment1, ["quality"]);
  assert.deepEqual(preview.strategy?.outputsFromSegment2.sort(), ["preview", "score"]);

  const resumed = reopened.resumeRun({
    checkpointId: paused.id, planId: planFresh.id,
    limits: TIGHT_QUALITY,
  });
  assert.equal(resumed.value.provenance.quality, "segment-1");
  assert.equal(resumed.value.provenance.score, "segment-2");
  assert.equal(resumed.value.provenance.preview, "segment-2");
  assert.deepEqual(resumed.value.segment2.executedNodes, ["score"]);
  assert.equal(resumed.value.segment2.visits, 12);
  assert.equal(resumed.value.comparison.exact, true);
  assert.deepEqual(resumed.value.outputs.quality.data, [4, -1]);
  assert.equal(reopened.auditResume(resumed.id).verified, true);

  // 用原计划自身接续同一边界也合法（凭据不要求必须换计划）。
  const same = reopened.resumeRun({ checkpointId: paused.id, planId: planReuse.id, limits: TIGHT_QUALITY });
  assert.equal(same.value.comparison.exact, true);
  assert.equal(same.value.provenance.quality, "segment-1");
});

test("额度/内存不成立时定位阶段并拒绝执行，检查点仍可凭另一份计划重试", t => {
  const { bench, input } = registered(t);
  const plan1 = bench.registerPlan(input.id, { budgetBytes: 80 });
  const paused = bench.pauseRun({ inputId: input.id, planId: plan1.id, boundary: "project" });
  const planReuse = bench.registerPlan(input.id, { budgetBytes: 80, buffers: "reuse", kernels: "scalar" });
  const planFresh = bench.registerPlan(input.id, { budgetBytes: 112, buffers: "fresh" });

  // 访问额度不足：最小补算为空时第二段也要 24 次。
  const quotaPreview = bench.planResume({
    checkpointId: paused.id, planId: planReuse.id,
    limits: { checkpointBytes: 24, bufferBytes: 200, accessQuota: 10 },
  });
  assert.equal(quotaPreview.feasible, false);
  assert.equal(quotaPreview.blocking?.constraint, "accessQuota");
  assert.match(quotaPreview.blocking?.message ?? "", /元素访问额度/);
  assert.throws(
    () => bench.resumeRun({ checkpointId: paused.id, planId: planReuse.id, limits: { checkpointBytes: 24, bufferBytes: 200, accessQuota: 10 } }),
    (error: unknown) => code("RESUME_LIMIT")(error)
      && (error as { details: { stage: string; constraint: string } }).details.stage === "resources"
      && (error as { details: { constraint: string } }).details.constraint === "accessQuota",
  );
  // 失败没有产生接续证据。
  assert.deepEqual(bench.listResumes(), []);

  // 缓冲不足：核算列出载入值、槽、暂存与同时占用峰值。
  const memPreview = bench.planResume({
    checkpointId: paused.id, planId: planReuse.id,
    limits: { checkpointBytes: 24, bufferBytes: 10, accessQuota: 1000 },
  });
  assert.equal(memPreview.feasible, false);
  assert.equal(memPreview.blocking?.constraint, "bufferBytes");
  assert.match(memPreview.blocking?.message ?? "", /物理承诺 64/);
  assert.equal(memPreview.resources.bufferBytes.peak, 40);
  assert.throws(
    () => bench.resumeRun({ checkpointId: paused.id, planId: planReuse.id, limits: { checkpointBytes: 24, bufferBytes: 10, accessQuota: 1000 } }),
    code("RESUME_LIMIT"),
  );

  // 检查点字节额度只够载入 bias(8) 时，工作台选择补算 project（而非从头重跑全图）。
  const recomputePreview = bench.planResume({
    checkpointId: paused.id, planId: planReuse.id,
    limits: { checkpointBytes: 8, bufferBytes: 120, accessQuota: 32 },
  });
  assert.equal(recomputePreview.feasible, true, JSON.stringify(recomputePreview.blocking));
  assert.deepEqual(recomputePreview.strategy?.recomputedNodes, ["project"]);
  assert.equal(recomputePreview.resources.checkpointBytes.used, 8);
  assert.equal(recomputePreview.resources.accessQuota.used, 32);
  const recomputed = bench.resumeRun({
    checkpointId: paused.id, planId: planReuse.id,
    limits: { checkpointBytes: 8, bufferBytes: 120, accessQuota: 32 },
  });
  assert.equal(recomputed.value.comparison.exact, true);
  assert.equal(recomputed.value.segment2.visits, 32);
  assert.equal(recomputed.value.nodeWork.find(row => row.nodeId === "project")?.recomputed, true);
  assert.equal(bench.auditResume(recomputed.id).verified, true);

  // 完全不载入且额度只给 24：补算 project 后总计 32，仍不成立。
  const impossible = bench.planResume({
    checkpointId: paused.id, planId: planReuse.id,
    limits: { checkpointBytes: 0, bufferBytes: 200, accessQuota: 24 },
  });
  assert.equal(impossible.feasible, false);
  assert.equal(impossible.blocking?.constraint, "accessQuota");

  // 原检查点始终有效：换一份 fresh 计划与充足额度即可成功。
  const alternative = bench.resumeRun({
    checkpointId: paused.id, planId: planFresh.id,
    limits: { checkpointBytes: 24, bufferBytes: 200, accessQuota: 100 },
  });
  assert.equal(alternative.value.comparison.exact, true);
  assert.equal(bench.auditResume(alternative.id).verified, true);
});

test("凭据只适用于那次图版本和实际输入，残缺或被改动的检查点不能拼接成功", t => {
  const { bench, sample, ref, input } = registered(t);
  const plan1 = bench.registerPlan(input.id, { budgetBytes: 80 });
  const paused = bench.pauseRun({ inputId: input.id, planId: plan1.id, boundary: "project" });

  // 同形状的另一份特征：inputId（含 feed 指纹）不同。
  const otherInput = bench.registerInput(ref, {
    features: literal([2, 2], [2, 1, 0, -1]),
  });
  assert.notEqual(otherInput.id, input.id);
  assert.throws(
    () => bench.planResume({ checkpointId: paused.id, inputId: otherInput.id, planId: plan1.id }),
    code("CHECKPOINT_MISMATCH"),
  );
  assert.throws(
    () => bench.resumeRun({ checkpointId: paused.id, inputId: otherInput.id, planId: plan1.id }),
    code("CHECKPOINT_MISMATCH"),
  );

  // 只修改常量的图版本：graphHash 改变，旧凭据不能用于新版本。
  const v2Graph = {
    ...sample.graph, version: "v2",
    constants: { ...sample.graph.constants, bias: literal([2], [5, 0]) },
  };
  bench.registerGraph(v2Graph);
  const v2Input = bench.registerInput({ id: v2Graph.id, version: "v2" }, sample.feed);
  const v2Plan = bench.registerPlan(v2Input.id, { budgetBytes: 80 });
  assert.throws(
    () => bench.planResume({ checkpointId: paused.id, inputId: v2Input.id, planId: v2Plan.id }),
    code("CHECKPOINT_MISMATCH"),
  );

  // 只有一部分有效内容的检查点：删掉 project 并重新计算自洽指纹；
  // 读取器可能先以字节合计/指纹不符（CHECKPOINT_INVALID）拒绝，也可能由存活集完整性拒绝（CHECKPOINT_INCOMPLETE）。
  const incomplete = structuredClone(paused.value) as typeof paused.value;
  delete incomplete.values.project;
  incomplete.valueBytes = 8;
  incomplete.segment1.valueBytes = 8;
  incomplete.checkpointHash = digest(
    Object.fromEntries(Object.entries(incomplete).filter(([key]) => key !== "checkpointHash")),
  );
  assert.throws(
    () => bench.resumeRun({ checkpoint: incomplete, planId: plan1.id }),
    code("CHECKPOINT_INCOMPLETE"),
  );

  // 张量字节被改动但指纹未更新：凭据自指纹/值指纹拒绝。
  const tampered = structuredClone(paused.value);
  tampered.values.project.tensor.data[0] = 999;
  assert.throws(
    () => bench.resumeRun({ checkpoint: tampered, planId: plan1.id }),
    code("CHECKPOINT_INVALID"),
  );

  // 伪造的 checkpointId 不存在。
  assert.throws(() => bench.getCheckpoint("a".repeat(64)), code("NOT_FOUND"));

  // 受攻击后原检查点仍可正常接续。
  const ok = bench.resumeRun({ checkpointId: paused.id, planId: plan1.id, limits: TIGHT });
  assert.equal(ok.value.comparison.exact, true);
});

test("非法边界与无算子图给出明确错误，旧 run 的读取与重算不受影响", t => {
  const { bench, input } = registered(t);
  const plan = bench.registerPlan(input.id, { budgetBytes: 80 });
  assert.throws(
    () => bench.pauseRun({ inputId: input.id, planId: plan.id, boundary: "unused" }),
    code("BOUNDARY"),
  );
  assert.throws(
    () => bench.pauseRun({ inputId: input.id, planId: plan.id, boundary: 99 }),
    code("FORMAT"),
  );

  const emptyGraph = graph([], { out: "x" }, { x: { dtype: "f32", shape: [2] } });
  bench.registerGraph(emptyGraph);
  const emptyRef = { id: emptyGraph.id, version: emptyGraph.version };
  const emptyInput = bench.registerInput(emptyRef, { x: literal([2], [3, -2]) });
  const emptyPlan = bench.registerPlan(emptyInput.id);
  assert.equal(emptyPlan.value.steps.length, 0);
  assert.throws(
    () => bench.pauseRun({ inputId: emptyInput.id, planId: emptyPlan.id, boundary: "x" }),
    code("BOUNDARY"),
  );

  const run = bench.run(input.id, plan.id);
  assert.equal(bench.getRun(run.id).outputsHash, run.value.outputsHash);
  assert.equal(bench.auditRun(run.id).verified, true);
  assert.equal(bench.replayRun(run.id).matched, true);
});

test("HTTP 办理暂停/评估/接续，错误保持稳定状态码", async t => {
  const root = temporary(t);
  const server = workbenchServer(root);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => new Promise<void>((resolve, reject) => server.close(error => (error ? reject(error) : resolve()))));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  async function post(operation: string, value: unknown, status = 200): Promise<any> {
    const reply = await fetch(`${base}/v1/${operation}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(value),
    });
    const body = await reply.json();
    assert.equal(reply.status, status, JSON.stringify(body));
    return body;
  }

  const sample = demo();
  await post("register-graph", { graph: sample.graph });
  const graphRef = { id: sample.graph.id, version: sample.graph.version };
  const input = await post("register-input", { graph: graphRef, feed: sample.feed });
  const plan1 = await post("register-plan", { inputId: input.id, config: { budgetBytes: 80 } });
  const paused = await post("pause-run", { inputId: input.id, planId: plan1.id, boundary: "project" });
  assert.equal(paused.value.valueBytes, 24);

  const plan2 = await post("register-plan", { inputId: input.id, config: { budgetBytes: 80, buffers: "reuse", kernels: "scalar" } });
  const preview = await post("plan-resume", {
    checkpointId: paused.id, planId: plan2.id,
    limits: { checkpointBytes: 24, bufferBytes: 64, accessQuota: 24 },
  });
  assert.equal(preview.feasible, true);

  const resumed = await post("resume-run", {
    checkpointId: paused.id, planId: plan2.id,
    limits: { checkpointBytes: 24, bufferBytes: 64, accessQuota: 24 },
  });
  assert.deepEqual(resumed.value.outputs.quality.data, [4, -1]);
  assert.equal(resumed.value.comparison.exact, true);
  const audit = await post("audit-resume", { resumeId: resumed.id });
  assert.equal(audit.verified, true);
  const listed = await post("list-checkpoints", {});
  assert.equal(listed.length, 1);
  const listedResumes = await post("list-resumes", {});
  assert.equal(listedResumes.length, 1);

  // 额度拒绝经 HTTP 返回 422 与结构化 details。
  const rejected = await post("resume-run", {
    checkpointId: paused.id, planId: plan2.id,
    limits: { checkpointBytes: 24, bufferBytes: 64, accessQuota: 1 },
  }, 422);
  assert.equal(rejected.error.code, "RESUME_LIMIT");
  assert.equal(rejected.error.details.stage, "resources");
  assert.equal(rejected.error.details.constraint, "accessQuota");

  // 别名操作同样可用。
  const aliasPause = await post("checkpoint", { inputId: input.id, planId: plan1.id, boundary: "quality" });
  assert.equal(aliasPause.value.boundary.nodeId, "quality");
  const aliasResume = await post("continue-run", {
    checkpointId: aliasPause.id, planId: plan2.id,
    limits: { checkpointBytes: 24, bufferBytes: 40, accessQuota: 12 },
  });
  assert.equal(aliasResume.value.comparison.exact, true);
});

test("CLI 在独立新进程中凭检查点凭据完成接续", t => {
  const root = temporary(t);
  const cli = fileURLToPath(new URL("../src/cli.js", import.meta.url));
  const sample = demo();
  function call(operation: string, value: unknown) {
    const child = spawnSync(process.execPath, [cli, operation, "-"], {
      input: JSON.stringify(value), encoding: "utf8", env: { ...process.env, TENSOR_HOME: root },
    });
    assert.ifError(child.error);
    return child;
  }
  assert.equal(call("register-graph", { graph: sample.graph }).status, 0);
  const ref = { id: sample.graph.id, version: sample.graph.version };
  const input = JSON.parse(call("register-input", { graph: ref, feed: sample.feed }).stdout);
  const plan1 = JSON.parse(call("register-plan", { inputId: input.id, config: { budgetBytes: 80 } }).stdout);
  const pausedChild = call("pause-run", { inputId: input.id, planId: plan1.id, boundary: "project" });
  assert.equal(pausedChild.status, 0, pausedChild.stderr);
  const paused = JSON.parse(pausedChild.stdout);
  assert.equal(paused.value.valueBytes, 24);

  const plan2 = JSON.parse(call("register-plan", {
    inputId: input.id, config: { budgetBytes: 80, buffers: "reuse", kernels: "scalar" },
  }).stdout);
  const resumeChild = call("resume-run", {
    checkpointId: paused.id, planId: plan2.id,
    limits: { checkpointBytes: 24, bufferBytes: 64, accessQuota: 24 },
  });
  assert.equal(resumeChild.status, 0, resumeChild.stderr);
  const resumed = JSON.parse(resumeChild.stdout);
  assert.deepEqual(resumed.value.outputs.quality.data, [4, -1]);
  assert.equal(resumed.value.comparison.exact, true);
  const auditChild = call("audit-resume", { resumeId: resumed.id });
  assert.equal(auditChild.status, 0, auditChild.stderr);
  assert.equal(JSON.parse(auditChild.stdout).verified, true);

  // 失败退出且错误体稳定。
  const bad = call("resume-run", {
    checkpointId: paused.id, planId: plan2.id,
    limits: { checkpointBytes: 24, bufferBytes: 1, accessQuota: 24 },
  });
  assert.equal(bad.status, 1);
  assert.equal(JSON.parse(bad.stderr).error.code, "RESUME_LIMIT");
});

test("第二段可以使用带暂存的 packed 内核与 f64 图，资源核算包含工作区且结果仍与一次运行一致", t => {
  const root = temporary(t);
  const bench = new Workbench(root);
  const n = 8;
  const packedGraph = graph([
    { id: "pre", op: "relu", args: ["x"] },
    { id: "mm", op: "matmul", args: ["pre", "W"] },
    { id: "out", op: "relu", args: ["mm"] },
  ], { o: "out" }, { x: { dtype: "f32", shape: [n, n] } });
  packedGraph.constants = { W: literal([n, n], Array.from({ length: n * n }, (_, i) => ((i * 3) % 4) - 1)) };
  bench.registerGraph(packedGraph);
  const ref = { id: packedGraph.id, version: packedGraph.version };
  const input = bench.registerInput(ref, {
    x: literal([n, n], Array.from({ length: n * n }, (_, i) => ((i * 7) % 5) - 2)),
  });
  const scalarPlan = bench.registerPlan(input.id, { budgetBytes: 1 << 20 });
  const paused = bench.pauseRun({ inputId: input.id, planId: scalarPlan.id, boundary: "pre" });
  assert.deepEqual(Object.keys(paused.value.values).sort(), ["W", "pre"]);
  assert.equal(paused.value.valueBytes, 512);

  const packedPlan = bench.registerPlan(input.id, { budgetBytes: 1 << 20, buffers: "fresh", kernels: "packed" });
  assert.equal(packedPlan.value.steps[1]?.call.kind, "matmul-packed");
  assert.equal(packedPlan.value.steps[1]?.scratchBytes, 256);

  const preview = bench.planResume({
    checkpointId: paused.id, planId: packedPlan.id,
    limits: { checkpointBytes: 512, bufferBytes: 1280, accessQuota: 640 },
  });
  assert.equal(preview.feasible, true, JSON.stringify(preview.blocking));
  assert.equal(preview.resources.bufferBytes.scratchBytes, 256);
  assert.equal(preview.resources.bufferBytes.required, 1280);
  assert.equal(preview.resources.bufferBytes.peak, 1024);
  assert.equal(preview.resources.accessQuota.used, 640);

  const resumed = bench.resumeRun({
    checkpointId: paused.id, planId: packedPlan.id,
    limits: { checkpointBytes: 512, bufferBytes: 1280, accessQuota: 640 },
  });
  assert.equal(resumed.value.comparison.exact, true);
  assert.equal(resumed.value.segment2.kernels["matmul-packed"], 1);
  assert.equal(resumed.value.segment2.kernels["relu-dense"], 1);
  assert.equal(bench.auditResume(resumed.id).verified, true);

  // f64 标量规约链：字节宽度按 8 核算。
  const f64Graph: import("../src/graph/contract.js").Graph = {
    schemaVersion: 1, id: "f64case", version: "v1",
    inputs: { x: { dtype: "f64", shape: [3] } },
    constants: { c: literal([3], [1.5, 2.5, -3.5], "f64") },
    nodes: [
      { id: "add", op: "add", args: ["x", "c"] },
      { id: "sum", op: "sum", args: ["add"], axis: 0, keepDims: false },
    ],
    outputs: { total: "sum" },
  };
  bench.registerGraph(f64Graph);
  const f64Ref = { id: f64Graph.id, version: f64Graph.version };
  const f64Input = bench.registerInput(f64Ref, { x: literal([3], [1, 2, 3], "f64") });
  const f64Plan = bench.registerPlan(f64Input.id, {});
  const f64Cp = bench.pauseRun({ inputId: f64Input.id, planId: f64Plan.id, boundary: "add" });
  assert.equal(f64Cp.value.valueBytes, 24);
  const f64Resume = bench.resumeRun({
    checkpointId: f64Cp.id, planId: f64Plan.id,
    limits: { checkpointBytes: 24, bufferBytes: 200, accessQuota: 4 },
  });
  assert.deepEqual(f64Resume.value.outputs.total.data, [6.5]);
  assert.equal(f64Resume.value.comparison.exact, true);
  assert.equal(bench.auditResume(f64Resume.id).verified, true);
});
