from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

SEED = 42
N_INIT = 25
FEATURES = ["petal length (cm)", "petal width (cm)"]
K_RANGE = list(range(1, 11))

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9"

plt.rcParams.update({
    "figure.dpi": 110,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelcolor": "#52514e",
    "axes.edgecolor": "#c3c2b7",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
})


def fit(X, k):
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X)


def disagreement(a, b):
    table = pd.crosstab(pd.Series(a), pd.Series(b)).values
    rows, cols = linear_sum_assignment(-table)
    return len(a) - table[rows, cols].sum()


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load():
    iris = load_iris(as_frame=True)
    X = iris.frame[FEATURES].to_numpy()
    y = iris.target.to_numpy()
    print("Petal features only, sepal columns dropped.")
    print(pd.DataFrame(X, columns=["length", "width"]).describe().T.round(3).to_string())
    return X, y, list(iris.target_names)


def scaling_check(X, y):
    var = X.var(axis=0, ddof=1)
    corr = np.corrcoef(X.T)[0, 1]
    print(f"\nVariance ratio {var.max() / var.min():.2f}:1, correlation r = {corr:.3f}")

    variants = {
        "raw": X,
        "standardised": StandardScaler().fit_transform(X),
        "min-max": MinMaxScaler().fit_transform(X),
    }
    labels = {name: fit(Xv, 3).labels_ for name, Xv in variants.items()}

    print(f"\n{'scaling':<14}{'ARI':>8}{'silhouette':>13}{'moved vs raw':>15}")
    for name, Xv in variants.items():
        print(f"{name:<14}{adjusted_rand_score(y, labels[name]):>8.4f}"
              f"{silhouette_score(Xv, labels[name]):>13.4f}"
              f"{disagreement(labels['raw'], labels[name]):>15d}")

    X4 = load_iris(as_frame=True).frame.to_numpy()[:, :4]
    raw4 = adjusted_rand_score(y, fit(X4, 3).labels_)
    std4 = adjusted_rand_score(y, fit(StandardScaler().fit_transform(X4), 3).labels_)
    print(f"\nAll four features: ARI {raw4:.4f} raw, {std4:.4f} standardised")
    return variants


def elbow(X):
    inertia = np.array([fit(X, k).inertia_ for k in K_RANGE])
    pct = 100 * (1 - inertia / inertia[0])
    gain = np.diff(pct)
    sil = [np.nan] + [silhouette_score(X, fit(X, k).labels_) for k in K_RANGE[1:]]

    print(f"\n{'k':>3}{'WCSS':>11}{'% var':>9}{'gain':>8}{'silhouette':>13}")
    for i, k in enumerate(K_RANGE):
        g = f"{gain[i - 1]:+.2f}" if i else "-"
        s = f"{sil[i]:.4f}" if i else "-"
        print(f"{k:>3}{inertia[i]:>11.3f}{pct[i]:>8.2f}%{g:>8}{s:>13}")
    return inertia, pct, gain


def final(X, y, names, k=3):
    model = fit(X, k)
    order = np.argsort(model.cluster_centers_[:, 0])
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[v] for v in model.labels_])
    centers = model.cluster_centers_[order]

    print(f"\nk = {k} centroids (petal length, width in cm):")
    for c, (cx, cy) in enumerate(centers):
        print(f"  cluster {c}: {cx:.3f}, {cy:.3f}   n = {(labels == c).sum()}")

    table = pd.crosstab(pd.Series([names[s] for s in y], name="species"),
                        pd.Series(labels, name="cluster"))
    print(f"\n{table.to_string()}")

    rows, cols = linear_sum_assignment(-table.values)
    correct = table.values[rows, cols].sum()
    print(f"\n{correct}/150 correct ({100 * correct / 150:.1f}%), "
          f"ARI {adjusted_rand_score(y, labels):.4f}")
    return labels, centers, correct


def figure_scaling(X):
    Xs = StandardScaler().fit_transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, data, title, unit in ((axes[0], X, "Raw", "cm"),
                                  (axes[1], Xs, "Standardised", "SD")):
        ax.scatter(data[:, 0], data[:, 1], s=26, c=BLUE, alpha=0.75,
                   linewidths=0.8, edgecolors=SURFACE)
        ax.set_xlabel(f"petal length ({unit})")
        ax.set_ylabel(f"petal width ({unit})")
        ax.set_title(title, color=INK, loc="left")
        ax.set_aspect("equal", adjustable="datalim")
        style(ax)
        if unit == "cm":
            ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
            ax.set_xticks([t for t in ax.get_xticks() if t >= 0])
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scaling.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def figure_elbow(inertia, pct):
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(K_RANGE, inertia, color=BLUE, linewidth=2, zorder=2)
    ax.scatter(K_RANGE, inertia, s=44, color=BLUE, zorder=3,
               linewidths=1.6, edgecolors=SURFACE)
    ax.scatter([3], [inertia[2]], s=160, facecolors="none", edgecolors=RED,
               linewidths=2, zorder=4)
    ax.annotate(f"k = 3, {pct[2]:.1f}% of variance", xy=(3, inertia[2]),
                xytext=(4.2, 170), color=RED, fontsize=9.5, va="center",
                arrowprops=dict(arrowstyle="-", color=RED, linewidth=1.2))
    ax.set_xticks(K_RANGE)
    ax.set_xlabel("number of clusters, k")
    ax.set_ylabel("within-cluster sum of squares")
    ax.set_title("Elbow plot, petal features", color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "elbow.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def figure_clusters(X, labels, centers, y, names, correct):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    palette = [BLUE, ORANGE, GREEN]

    ax = axes[0]
    for c in range(len(centers)):
        m = labels == c
        ax.scatter(X[m, 0], X[m, 1], s=34, color=palette[c], alpha=0.8,
                   linewidths=0.8, edgecolors=SURFACE, label=f"cluster {c}")
    ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=170, c=INK,
               linewidths=1.8, edgecolors=SURFACE, zorder=5)
    ax.set_title("k-means, k = 3", color=INK, loc="left")

    ax = axes[1]
    for s, name in enumerate(names):
        m = y == s
        ax.scatter(X[m, 0], X[m, 1], s=34, color=palette[s], alpha=0.8,
                   linewidths=0.8, edgecolors=SURFACE, label=name)
    table = pd.crosstab(pd.Series(y), pd.Series(labels)).values
    rows, cols = linear_sum_assignment(-table)
    expected = dict(zip(rows, cols))
    wrong = np.array([labels[i] != expected[y[i]] for i in range(len(labels))])
    ax.scatter(X[wrong, 0], X[wrong, 1], s=150, facecolors="none", edgecolors=RED,
               linewidths=1.6, zorder=5, label=f"misassigned ({wrong.sum()})")
    ax.set_title(f"True species, {correct}/150 correct", color=INK, loc="left")

    for ax in axes:
        ax.set_xlabel("petal length (cm)")
        ax.legend(loc="upper left", fontsize=8.5)
        style(ax)
    axes[0].set_ylabel("petal width (cm)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "clusters.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    X, y, names = load()
    scaling_check(X, y)
    inertia, pct, gain = elbow(X)
    labels, centers, correct = final(X, y, names)
    figure_scaling(X)
    figure_elbow(inertia, pct)
    figure_clusters(X, labels, centers, y, names, correct)
    print(f"\nFigures written to {FIG_DIR}/")


if __name__ == "__main__":
    main()
