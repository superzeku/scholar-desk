import type { GroundingStatus, LeanVerdict } from "../api/types";

export function GroundingBadge({ status }: { status: GroundingStatus }) {
  return (
    <span className={status === "GROUNDED" ? "badge badge-grounded" : "badge badge-refused"}>
      {status}
    </span>
  );
}

export function LeanVerdictBadge({ verdict }: { verdict: LeanVerdict }) {
  const isAllow = verdict === "ALLOW";
  return (
    <span
      className={isAllow ? "badge badge-allow" : "badge badge-deny"}
      title={isAllow ? "Lean 4 FileSafetyKernel: ALLOW" : "Lean 4 FileSafetyKernel: BLOCK (DENY)"}
    >
      {isAllow ? "ALLOW" : "DENY"}
    </span>
  );
}

export function StatusBadge({
  ok,
  okLabel,
  failLabel,
}: {
  ok: boolean;
  okLabel: string;
  failLabel: string;
}) {
  return <span className={ok ? "badge badge-grounded" : "badge badge-warn"}>{ok ? okLabel : failLabel}</span>;
}
