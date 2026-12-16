"""Read raw rollouts with Python's standard library. Write a CSV to stdout."""

import csv
import json
import sys
from math import dist
from pathlib import Path


def row(file, folder):
    r = json.loads(file.read_text(encoding="utf-8"))
    turns = r["turns"]
    calls = r["calls"]
    changes = r.get("changes", [])
    first = turns[0].get("t_first_cmd_ms") if turns else None
    out = {
        "case": file.parent.relative_to(folder).as_posix(),
        "task": r["task_id"],
        "state": r["init"],
        "mode": r["mode"],
        "passed": int(r["env_success"]),
        "steps": r["steps"],
        "wall_s": r["policy_wall_s"],
        "first_cmd_ms": round(first, 2) if first is not None else "",
        "choice": " -> ".join(c.get("text", "")[:32] for c in calls),
        "overrides": r.get("intent_overrides", 0),
        "expected_override": int(bool(r.get("requested_start"))),
        "slowed": int(
            any(e.get("event") == "SLOW_ON_CHANGE" and not e.get("blocked") for e in r["events"])
        ),
        "on_change": r.get("on_change", "stock") if changes else "",
        "change_ms": "",
        "next_cmd_ms": "",
        "peak_cm": "",
        "net_cm": "",
        "waiting_steps": "",
        "old_decoding": "",
        "early_close": "",
        "result": r["status"],
        "error": " | ".join(c["error"] for c in calls if c.get("error")),
    }
    if len(changes) == 1 and len(turns) >= 2 and turns[1].get("t_first_cmd_ms") is not None:
        c = changes[0]
        # Controller ownership partitions the two plans without rounding frame times.
        start = c["step"]
        end = turns[0]["sim_steps"]
        if not 0 <= start <= end <= len(r["trajectory"]):
            raise ValueError(f"Inconsistent step count in {file}")
        before_new = r["trajectory"][start:end]
        moves = [0.0] + [100 * dist(p["tcp"][:3], c["tcp"]) for p in before_new]
        out.update(
            change_ms=c["at_ms"],
            next_cmd_ms=round(turns[1]["t_first_cmd_ms"] - c["at_ms"], 2),
            peak_cm=round(max(moves), 3),
            net_cm=round(moves[-1], 3),
            waiting_steps=end - start,
            old_decoding=int(c["stream_active"]),
            early_close=int(any(p["command"] < 0.5 for p in before_new)),
        )
    return out


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/local_qwen")
    rows = [row(f, folder) for f in sorted(folder.rglob("result.json"))]
    if not rows:
        raise SystemExit("No result.json files")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
