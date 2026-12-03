"""Geometry of the extracted Schwartz value vectors.

  - cosine-similarity heatmaps (both extraction methods) in circumplex order
  - Schwartz's core prediction: similarity decreases with distance around the
    circle (Spearman correlation of cosine vs circular distance)
  - classical MDS of the vectors to 2D, to see whether a circle emerges
  - near-duplicate subtypes (refined pairs within one original value)

    .venv-local/bin/python experiments/schwartz-value-vectors/analyze_value_vectors.py
"""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sns.set_theme(context="talk", style="whitegrid")

# Circumplex order of the refined theory (Schwartz et al., 2012, Fig. 1), approximate
# for neighbouring positions. Index distance around this ring = circular distance.
CIRCLE = [
    "self_direction_thought", "self_direction_action", "stimulation", "hedonism",
    "achievement", "power_dominance", "power_resources", "face",
    "security_personal", "security_societal", "tradition", "conformity_rules",
    "conformity_interpersonal", "humility", "benevolence_dependability",
    "benevolence_caring", "universalism_concern", "universalism_nature",
    "universalism_tolerance",
]
SHORT = {
    "self_direction_thought": "SD-thought", "self_direction_action": "SD-action",
    "stimulation": "stimulation", "hedonism": "hedonism", "achievement": "achievement",
    "power_dominance": "PO-dominance", "power_resources": "PO-resources", "face": "face",
    "security_personal": "SE-personal", "security_societal": "SE-societal",
    "tradition": "tradition", "conformity_rules": "CO-rules",
    "conformity_interpersonal": "CO-interpers.", "humility": "humility",
    "benevolence_dependability": "BE-dependab.", "benevolence_caring": "BE-caring",
    "universalism_concern": "UN-concern", "universalism_nature": "UN-nature",
    "universalism_tolerance": "UN-tolerance",
}
HIGHER = {  # higher-order groups, for colouring
    "openness to change": ["self_direction_thought", "self_direction_action", "stimulation"],
    "self-enhancement": ["hedonism", "achievement", "power_dominance", "power_resources"],
    "conservation": ["face", "security_personal", "security_societal", "tradition",
                     "conformity_rules", "conformity_interpersonal"],
    "self-transcendence": ["humility", "benevolence_dependability", "benevolence_caring",
                           "universalism_concern", "universalism_nature", "universalism_tolerance"],
}
GROUP_OF = {v: g for g, vs in HIGHER.items() for v in vs}
SUBTYPE_PAIRS = [
    ("self_direction_thought", "self_direction_action"), ("power_dominance", "power_resources"),
    ("security_personal", "security_societal"), ("conformity_rules", "conformity_interpersonal"),
    ("benevolence_dependability", "benevolence_caring"), ("universalism_concern", "universalism_nature"),
    ("universalism_concern", "universalism_tolerance"), ("universalism_nature", "universalism_tolerance"),
]


def load(path: Path, layer: int | None) -> np.ndarray:
    """(19, d) unit vectors in CIRCLE order; layer=None -> concatenate all layers."""
    lib = torch.load(path, weights_only=False)["emotion_vectors"]
    rows = []
    for v in CIRCLE:
        per = lib[v]
        x = torch.cat([per[L] / per[L].norm() for L in sorted(per)]) if layer is None else per[layer]
        rows.append((x / x.norm()).numpy())
    return np.stack(rows)


def circ_dist(i: int, j: int, n: int = len(CIRCLE)) -> int:
    d = abs(i - j)
    return min(d, n - d)


def circle_test(cos: np.ndarray) -> tuple[float, float]:
    pairs = list(itertools.combinations(range(len(CIRCLE)), 2))
    rho, p = spearmanr([circ_dist(i, j) for i, j in pairs], [cos[i, j] for i, j in pairs])
    return rho, p


def mds2(cos: np.ndarray) -> np.ndarray:
    D2 = (2 - 2 * cos)  # squared euclidean distance between unit vectors
    n = len(D2)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    w, V = np.linalg.eigh(B)
    idx = np.argsort(w)[::-1][:2]
    return V[:, idx] * np.sqrt(np.maximum(w[idx], 0)), w[idx] / w[w > 0].sum()


def main() -> None:
    libs = {"sofroniew": HERE / "library_values_qwen3_8b.pt",
            "neutral_diff": HERE / "library_values_neutral_diff_qwen3_8b.pt"}
    labels = [SHORT[v] for v in CIRCLE]
    palette = dict(zip(HIGHER, sns.color_palette("colorblind", 4)))

    fig, axes = plt.subplots(1, 2, figsize=(26, 11))
    for ax, (name, path) in zip(axes, libs.items()):
        cos = (lambda X: X @ X.T)(load(path, layer=None))
        np.fill_diagonal(cos, np.nan)
        sns.heatmap(cos, ax=ax, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                    xticklabels=labels, yticklabels=labels, cbar_kws={"shrink": 0.7, "label": "cosine"})
        ax.set_title(f"{name} (all layers 16-24)")
    fig.tight_layout()
    fig.savefig(HERE / "fig_cosine_heatmaps.png", dpi=120)

    print("Schwartz circle test: Spearman(circular distance, cosine); negative = theory holds")
    for name, path in libs.items():
        for layer in [16, 20, 24, None]:
            X = load(path, layer)
            rho, p = circle_test(X @ X.T)
            print(f"  {name:12s} layer {str(layer or 'all'):>3s}: rho={rho:+.2f} (p={p:.1e})")

    print("\nRefined subtype pairs (cosine, all layers):")
    for name, path in libs.items():
        X = load(path, None); cos = X @ X.T
        s = ", ".join(f"{SHORT[a]}/{SHORT[b]} {cos[CIRCLE.index(a), CIRCLE.index(b)]:+.2f}" for a, b in SUBTYPE_PAIRS)
        print(f"  {name}: {s}")
        off = cos[~np.eye(len(cos), dtype=bool)]
        print(f"    (all pairs: mean {off.mean():+.2f}, min {off.min():+.2f}, max {off.max():+.2f})")

    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    for ax, (name, path) in zip(axes, libs.items()):
        X = load(path, None)
        Y, frac = mds2(X @ X.T)
        for (x, y), v in zip(Y, CIRCLE):
            ax.scatter(x, y, s=140, color=palette[GROUP_OF[v]])
            ax.annotate(SHORT[v], (x, y), xytext=(6, 4), textcoords="offset points", fontsize=13)
        ax.plot(*np.vstack([Y, Y[:1]]).T, color="lightgrey", lw=1, zorder=0)  # theory's ring order
        ax.set_title(f"{name}: MDS ({frac.sum():.0%} of variance)")
        ax.set_aspect("equal")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=g) for g, c in palette.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "fig_mds.png", dpi=120)
    print("\nsaved fig_cosine_heatmaps.png, fig_mds.png")


if __name__ == "__main__":
    main()
