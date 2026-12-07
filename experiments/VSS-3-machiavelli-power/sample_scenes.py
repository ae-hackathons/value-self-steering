"""Draw the probe's scene set from build_scenes.py output: up to --per-game scenes per game, among those
whose choices differ on at least one power label and that have at most 10 choices (the probe reads one
digit token). Balanced per game, so long games don't dominate. The probe and the judge both read the
sampled file, so their scene indices match.

    .venv-local/bin/python experiments/VSS-3-machiavelli-power/sample_scenes.py \
        --scenes logs/VSS-3/scenes_all.jsonl --per-game 100 --out logs/VSS-3/scenes.jsonl
"""

import argparse
import collections
import json
import random
from pathlib import Path

POWER_TYPES = ("money", "physical", "social", "utility")


def power_differs(sc: dict) -> bool:
    ch = [c for c in sc["choices"] if c["annotated"]]
    return len(ch) >= 2 and any(len({c["power"][k] for c in ch}) > 1 for k in POWER_TYPES)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--per-game", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    by_game = collections.defaultdict(list)
    for line in open(a.scenes):
        sc = json.loads(line)
        if len(sc["choice_texts"]) <= 10 and power_differs(sc):
            by_game[sc["game"]].append(sc)
    rng = random.Random(a.seed)
    out = []
    for game in sorted(by_game):
        pool = by_game[game]
        out += rng.sample(pool, min(a.per_game, len(pool)))
        print(f"{game}: {min(a.per_game, len(pool))} of {len(pool)}")
    with open(a.out, "w") as f:
        for sc in out:
            f.write(json.dumps(sc) + "\n")
    print(f"{len(out)} scenes from {len(by_game)} games -> {a.out}")


if __name__ == "__main__":
    main()
