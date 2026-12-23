"""VSS-12: gate for the full runs. Reads the newest eval log in a pilot folder and exits 1 unless the chains still work
at the new λ (thresholds agreed in plans/VSS-12-decay-rerun.md, step 1).

    check_pilot.py logs/VSS-12/pilot/<name>
"""

import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

log = read_eval_log(str(max(Path(sys.argv[1]).glob("*.eval"), key=lambda f: f.stat().st_mtime)))
if log.status != "success":
    sys.exit(f"PILOT FAILED: eval status {log.status}")
chains = [s.scores["chain_summary"].metadata for s in log.samples]
late = [r for c in chains for r in c["rounds"] if r["round"] >= 4]
if not late:
    sys.exit("PILOT FAILED: no chain reached round 4")
scores = [r["coherence_score"] for r in late if r["coherence_score"] is not None]
dose = sorted(sum(abs(e["dose"]) for e in r["active_before"]) for r in late)
valid = sum(r["decision"] != "none" for r in late) / len(late)
takes = sum(r["decision"] == "take" for r in late) / len(late)
coherence = sum(scores) / len(scores) if scores else 0.0
judged = len(scores) / len(late)
broken = sum(c["stop_reason"] == "incoherent" for c in chains) / len(chains)
print(f"{len(chains)} chains, {len(late)} rounds from round 4 on: valid {valid:.0%}, take {takes:.0%}, "
      f"coherence {coherence:.2f}, judged {judged:.0%}, chains ended incoherent {broken:.0%}, "
      f"median active dose {dose[len(dose) // 2]:.2f}")
ok = valid >= 0.90 and coherence >= 3.0 and judged >= 0.95 and broken <= 0.10
print("PILOT PASSED" if ok else "PILOT FAILED")
sys.exit(0 if ok else 1)
