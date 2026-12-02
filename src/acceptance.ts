import assert from "node:assert/strict";
import { once } from "node:events";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AddressInfo } from "node:net";
import { workbenchServer } from "./workbench/http.js";
import { Command } from "./workbench/commands.js";
import { Workbench } from "./workbench/workbench.js";
import { Graph } from "./graph/contract.js";
import { TensorLiteral } from "./graph/tensor.js";

const demo = JSON.parse(readFileSync(new URL("../../fixtures/subtitle.json", import.meta.url), "utf8")) as {
  graph: Graph;
  feed: Record<string, TensorLiteral>;
};
const home = mkdtempSync(join(tmpdir(), "tensor-demo-"));
const server = workbenchServer(home);
try {
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  async function call<T>(action: Command, value: unknown, status = 200): Promise<T> {
    const reply = await fetch(`${url}/v1/${action}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(value),
    });
    const result: unknown = await reply.json();
    assert.equal(reply.status, status, JSON.stringify(result));
    return result as T;
  }
  assert.deepEqual(await (await fetch(url + "/health")).json(), { status: "ok", engine: "cpu-v1" });
  await call("register-graph", { graph: demo.graph });
  const graph = { id: demo.graph.id, version: demo.graph.version };
  const shapeError = await call<{ error: { code: string } }>("register-input", {
    graph, feed: { features: { dtype: "f32", shape: [2, 1], data: [1, 2] } },
  }, 422);
  assert.equal(shapeError.error.code, "SHAPE");
  const { id: inputId } = await call<{ id: string }>("register-input", { graph, feed: demo.feed });
  const refusal = await call<{ error: { code: string; details: { requiredBytes: number } } }>("register-plan", {
    inputId, config: { budgetBytes: 79 },
  }, 422);
  assert.equal(refusal.error.code, "BUDGET");
  assert.equal(refusal.error.details.requiredBytes, 80);
  const candidate = await call<ReturnType<Workbench["registerPlan"]>>("register-plan", {
    inputId, config: { budgetBytes: 80, kernels: "tiled" },
  });
  assert.equal(candidate.value.strategy, "reuse");
  assert.deepEqual(candidate.value.pruned, ["unused"]);
  const planId = candidate.id;
  const run = await call<ReturnType<Workbench["run"]>>("run", { inputId, planId });
  const { outputs, stats } = run.value;
  assert.deepEqual(outputs.quality, { dtype: "f32", shape: [2], data: [4, -1] });
  assert.deepEqual(outputs.score.data, [
    Math.fround(1 / (1 + Math.exp(-2))), Math.fround(Math.exp(-2) / (1 + Math.exp(-2))), 0.5, 0.5,
  ]);
  assert.deepEqual(outputs.score, outputs.preview);
  assert.equal(stats.requiredBytes, 80);
  assert.equal(stats.reusedWrites, 2);
  const calibration = await call<ReturnType<Workbench["calibrate"]>>("calibrate", {
    inputId, planId, tolerance: { absolute: 0, relative: 0 },
  });
  assert.equal(calibration.value.passed, true);
  assert.equal(calibration.value.candidateHash, calibration.value.referenceHash);
  const reference = await call<ReturnType<Workbench["reference"]>>("reference", { inputId, planId });
  assert.deepEqual(reference.outputs, outputs);
  assert.equal(reference.outputsHash, calibration.value.referenceHash);
  await call("register-graph", { graph: {
    ...demo.graph, version: "v2",
    constants: { ...demo.graph.constants, bias: { dtype: "f32", shape: [2], data: [5, 0] } },
  } });
  const historic = await call<ReturnType<Workbench["inspectRun"]>>("inspect-run", { runId: run.id });
  assert.equal(historic.graph.graph.version, "v1");
  assert.deepEqual(historic.run.outputs, outputs);
  const replay = await call<ReturnType<Workbench["replayRun"]>>("replay-run", { runId: run.id });
  assert.equal(replay.matched, true);

  // 两个工作时段：在已完成的 project 共享投影边界暂停，凭检查点凭据换一份计划接续。
  const paused = await call<ReturnType<Workbench["pauseRun"]>>("pause-run", {
    inputId, planId: planId, boundary: "project",
  });
  assert.equal(paused.value.boundary.nodeId, "project");
  assert.equal(paused.value.valueBytes, 24); // project 16B + 仍存活的 bias 8B
  assert.deepEqual(Object.keys(paused.value.values).sort(), ["bias", "project"]);
  assert.equal(paused.value.segment1.visits, 8);
  const continuationPlan = await call<ReturnType<Workbench["registerPlan"]>>("register-plan", {
    inputId, config: { budgetBytes: 80, buffers: "reuse", kernels: "scalar" },
  });
  const resumeLimits = { checkpointBytes: 24, bufferBytes: 64, accessQuota: 24 };
  const resumePreview = await call<ReturnType<Workbench["planResume"]>>("plan-resume", {
    checkpointId: paused.id, planId: continuationPlan.id, limits: resumeLimits,
  });
  assert.equal(resumePreview.feasible, true, JSON.stringify(resumePreview.blocking));
  assert.equal(resumePreview.resources.bufferBytes.required, 64);
  assert.equal(resumePreview.resources.accessQuota.used, 24);
  const resumed = await call<ReturnType<Workbench["resumeRun"]>>("resume-run", {
    checkpointId: paused.id, planId: continuationPlan.id, limits: resumeLimits,
  });
  assert.deepEqual(resumed.value.outputs, outputs);
  assert.equal(resumed.value.comparison.exact, true);
  assert.equal(resumed.value.segment1.visits, 8);
  assert.equal(resumed.value.segment2.visits, 24);
  const resumeAudit = await call<ReturnType<Workbench["auditResume"]>>("audit-resume", { resumeId: resumed.id });
  assert.equal(resumeAudit.verified, true);
  const quotaRefusal = await call<{ error: { code: string; details: { stage: string; constraint: string } } }>(
    "resume-run",
    { checkpointId: paused.id, planId: continuationPlan.id, limits: { checkpointBytes: 24, bufferBytes: 64, accessQuota: 1 } },
    422,
  );
  assert.equal(quotaRefusal.error.code, "RESUME_LIMIT");
  assert.equal(quotaRefusal.error.details.stage, "resources");
  assert.equal(quotaRefusal.error.details.constraint, "accessQuota");
  // 被拒后原检查点仍可凭原计划成功接续。
  const retry = await call<ReturnType<Workbench["resumeRun"]>>("resume-run", {
    checkpointId: paused.id, planId: planId, limits: resumeLimits,
  });
  assert.equal(retry.value.comparison.exact, true);

  console.log(JSON.stringify({
    score: outputs.score.data, quality: outputs.quality.data,
    allocatedBytes: stats.requiredBytes, reusedWrites: stats.reusedWrites,
    budgetRefusal: refusal.error.code, shapeRefusal: shapeError.error.code,
    calibrated: calibration.value.passed, originalVersion: historic.graph.graph.version, replay: replay.matched,
    checkpoint: {
      id: paused.id.slice(0, 12), boundary: paused.value.boundary.nodeId, valueBytes: paused.value.valueBytes,
      segment1Visits: paused.value.segment1.visits, segment2Visits: resumed.value.segment2.visits,
      resumedExact: resumed.value.comparison.exact, auditVerified: resumeAudit.verified,
      quotaRefusal: quotaRefusal.error.code, retryExact: retry.value.comparison.exact,
    },
  }));
} finally {
  await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
  rmSync(home, { recursive: true, force: true });
}
