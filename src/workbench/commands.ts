import { demand, fields, identifier } from "../graph/wire.js";
import { Workbench } from "./workbench.js";

export const COMMANDS = [
  "register-graph", "get-graph", "describe-graph", "list-versions", "register-input", "get-input",
  "preview-plan", "register-plan", "get-plan", "explain-plan", "compare-plans", "run", "get-run",
  "inspect-run", "audit-run", "replay-run", "reference", "calibrate", "get-calibration",
  // 检查点暂停与跨时段接续（canonical 在前，别名兼容不同调用习惯）。
  "pause-run", "pause", "create-checkpoint", "checkpoint", "checkpoint-run",
  "checkpoint-pause", "pause-checkpoint", "suspend-run",
  "plan-resume", "preview-resume", "explain-resume", "resume-plan",
  "checkpoint-plan", "plan-checkpoint", "evaluate-resume",
  "resume-run", "resume", "continue-run", "continue", "resume-checkpoint",
  "checkpoint-resume", "restore-run", "restore",
  "get-checkpoint", "list-checkpoints", "inspect-checkpoint",
  "get-resume", "list-resumes", "get-resumption", "get-continuation",
  "audit-resume", "verify-resume",
] as const;

export type Command = typeof COMMANDS[number];

export function commandName(value: unknown): Command {
  const name = identifier(value, "operation");
  demand(COMMANDS.includes(name as Command), "UNKNOWN_OPERATION", `未知操作 ${name}`);
  return name as Command;
}

function checkpointKey(body: Record<string, unknown>, ...names: string[]): unknown {
  for (const name of names) {
    if (Object.hasOwn(body, name) && body[name] !== undefined) return body[name];
  }
  return undefined;
}

export function dispatch(workbench: Workbench, command: Command, request: unknown): unknown {
  switch (command) {
    case "register-graph": {
      const body = fields(request, command, ["graph"]);
      return workbench.registerGraph(body.graph);
    }
    case "get-graph":
      return workbench.getGraph(request);
    case "list-versions":
      return workbench.listVersions(identifier(fields(request, command, ["id"]).id, "id"));
    case "describe-graph":
      return workbench.describeGraph(request);
    case "register-input": {
      const body = fields(request, command, ["graph", "feed"]);
      return workbench.registerInput(body.graph, body.feed);
    }
    case "get-input":
      return workbench.getInput(fields(request, command, ["inputId"]).inputId);
    case "preview-plan":
    case "register-plan": {
      const body = fields(request, command, ["inputId"], ["config"]);
      return command === "preview-plan"
        ? workbench.previewPlan(body.inputId, body.config)
        : workbench.registerPlan(body.inputId, body.config);
    }
    case "get-plan":
      return workbench.getPlan(fields(request, command, ["planId"]).planId);
    case "explain-plan": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.explainPlan(body.inputId, body.planId);
    }
    case "compare-plans": {
      const body = fields(request, command, ["inputId", "baselinePlanId", "candidatePlanId"], ["tolerance"]);
      return workbench.comparePlans(body.inputId, body.baselinePlanId, body.candidatePlanId, body.tolerance);
    }
    case "run": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.run(body.inputId, body.planId);
    }
    case "get-run":
      return workbench.getRun(fields(request, command, ["runId"]).runId);
    case "inspect-run":
      return workbench.inspectRun(fields(request, command, ["runId"]).runId);
    case "audit-run":
      return workbench.auditRun(fields(request, command, ["runId"]).runId);
    case "replay-run":
      return workbench.replayRun(fields(request, command, ["runId"]).runId);
    case "reference": {
      const body = fields(request, command, ["inputId", "planId"]);
      return workbench.reference(body.inputId, body.planId);
    }
    case "calibrate": {
      const body = fields(request, command, ["inputId", "planId"], ["tolerance"]);
      return workbench.calibrate(body.inputId, body.planId, body.tolerance);
    }
    case "get-calibration":
      return workbench.getCalibration(fields(request, command, ["calibrationId"]).calibrationId);

    /* 检查点与接续：请求体原样交给 Workbench 做别名/字段归一化。 */
    case "pause-run":
    case "pause":
    case "create-checkpoint":
    case "checkpoint":
    case "checkpoint-run":
    case "checkpoint-pause":
    case "pause-checkpoint":
    case "suspend-run":
      return workbench.pauseRun(request);
    case "plan-resume":
    case "preview-resume":
    case "explain-resume":
    case "resume-plan":
    case "checkpoint-plan":
    case "plan-checkpoint":
    case "evaluate-resume":
      return workbench.planResume(request);
    case "resume-run":
    case "resume":
    case "continue-run":
    case "continue":
    case "resume-checkpoint":
    case "checkpoint-resume":
    case "restore-run":
    case "restore":
      return workbench.resumeRun(request);
    case "get-checkpoint": {
      const body = fields(request, command, [], ["checkpointId", "id"]);
      return workbench.getCheckpoint(checkpointKey(body, "checkpointId", "id"));
    }
    case "list-checkpoints":
      return workbench.listCheckpoints();
    case "inspect-checkpoint": {
      const body = fields(request, command, [], ["checkpointId", "id"]);
      return workbench.inspectCheckpoint(checkpointKey(body, "checkpointId", "id"));
    }
    case "get-resume":
    case "get-resumption":
    case "get-continuation": {
      const body = fields(request, command, [], ["resumeId", "id"]);
      return workbench.getResume(checkpointKey(body, "resumeId", "id"));
    }
    case "list-resumes":
      return workbench.listResumes();
    case "audit-resume":
    case "verify-resume": {
      const body = fields(request, command, [], ["resumeId", "id"]);
      return workbench.auditResume(checkpointKey(body, "resumeId", "id"));
    }
  }
}
