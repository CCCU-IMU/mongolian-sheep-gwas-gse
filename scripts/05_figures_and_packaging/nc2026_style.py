"""Unified Nature Communications (2026, s41467-026-68807-4) + NSR (2025, nwaf048) visual style module."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

# Exact NC 2026 Fig. 7a & Fig. 5 muted editorial palette
GENO_COLS = {
    0: "#C45B4D",  # 0/0 terracotta brick red
    1: "#4A81B0",  # 0/1 muted steel cerulean
    2: "#4F9D69",  # 1/1 muted sage forest green
}
GENO_ALT_PEACH = "#DF9A57"  # 1/0 warm peach amber (used for 4th category)

BREED_ORDER = ["MAIN", "HU", "STH", "EF"]
BREED_COLS = {
    "MAIN": "#4A81B0",  # muted steel blue
    "HU": "#C45B4D",    # terracotta coral
    "STH": "#4F9D69",   # sage green
    "EF": "#DF9A57",    # warm amber
}
BREED_LABELS = {
    "MAIN": "Mongolia Sheep (MG, n = 366)",
    "HU": "Hu (n = 29)",
    "STH": "Small-tailed Han (n = 28)",
    "EF": "East Friesian (n = 47)",
}
BREED_SHORT = {"MAIN": "MG", "HU": "Hu", "STH": "STH", "EF": "EF"}

# NC 2026 Fig. 7d QQ colors
QQ_CORAL = "#DF7E7E"
QQ_TEAL = "#4BB3B5"

# NC 2026 Fig. 7b/c 26-chromosome tasteful multi-color palette
CHR26_PALETTE = [
    "#A94438", "#3B6E9C", "#C98A2C", "#4E8C5B", "#7E6EA8",
    "#8A96A3", "#E3C978", "#C85C79", "#2F4F8F", "#C75A32",
    "#57B482", "#4BA1D2", "#9E77B8", "#E6B08A", "#9B2C32",
    "#2E3440", "#9EA7B0", "#3D73A8", "#C87D32", "#4B8F5E",
    "#7D6CA5", "#D9B86C", "#B84C5E", "#365B96", "#C45B4D",
    "#52A89C",
]

# Single-cell dotplot-clarity rectangular diverging colormap (crisp white neutral band around 0)
NC_DIV_CMAP = LinearSegmentedColormap.from_list(
    "nc_dotplot_clarity_div",
    [
        (0.00, "#194366"),
        (0.18, "#3B78A8"),
        (0.36, "#9DC4DF"),
        (0.46, "#FAFBFC"),
        (0.50, "#FFFFFF"),
        (0.54, "#FAFBFC"),
        (0.64, "#F2B6A8"),
        (0.82, "#CE5345"),
        (1.00, "#8B1A22"),
    ],
)

# Sequential pearl-to-terracotta colormap for one-sided heatmaps
NC_SEQ_CMAP = LinearSegmentedColormap.from_list(
    "nc_seq_coral",
    [
        (0.00, "#FFFFFF"),
        (0.15, "#FAF4F2"),
        (0.45, "#F0B6A6"),
        (0.75, "#D15949"),
        (1.00, "#8B1A22"),
    ],
)


def apply_nc2026_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_letter(ax, letter: str, x: float = -0.10, y: float = 1.06, fontsize: float = 14.0):
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold", va="bottom", ha="left", color="black",
    )


def draw_nc_geno_box(ax, groups: list, labels: list, colors: list,
                     marker: str = "o", seed: int = 42, point_size: float = 14.0,
                     box_width: float = 0.42):
    """Draw NC 2026 Fig. 7a style jitter + white IQR box + thick solid black mean bar."""
    rng = np.random.default_rng(seed)
    positions = np.arange(len(groups))
    for i, (vals, col) in enumerate(zip(groups, colors)):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue
        xj = i + rng.uniform(-0.18, 0.18, size=len(arr))
        ax.scatter(
            xj, arr, c=col, s=point_size, marker=marker,
            alpha=0.58, edgecolors="none", zorder=2, rasterized=False,
        )
        mean_v = float(np.mean(arr))
        if len(arr) >= 4:
            q25, q75 = np.percentile(arr, [25, 75])
            rect = Rectangle(
                (i - box_width / 2.0, q25), box_width, max(q75 - q25, 1e-6),
                facecolor=(1.0, 1.0, 1.0, 0.62), edgecolor="#222222",
                linewidth=0.75, zorder=3,
            )
            ax.add_patch(rect)
        elif len(arr) >= 2:
            se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
            rect = Rectangle(
                (i - box_width / 2.0, mean_v - se), box_width, max(2 * se, 1e-6),
                facecolor=(1.0, 1.0, 1.0, 0.62), edgecolor="#222222",
                linewidth=0.75, zorder=3,
            )
            ax.add_patch(rect)
        # Signature thick black mean bar
        ax.hlines(mean_v, i - box_width * 0.56, i + box_width * 0.56,
                  colors="black", linewidth=3.0, zorder=4)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, len(groups) - 0.45)


def draw_nc_manhattan(ax, df, chr_col: str, pos_col: str, val_col: str,
                      thresh: float = None, thresh2: float = None,
                      solid_thresh: float = 4.0, two_sided: bool = False,
                      gap: float = 1.4e7, show_xticks: bool = True,
                      label_chrs=None):
    """Draw NC 2026 Fig. 7b/c style multi-color hollow-background / solid-peak Manhattan."""
    d = df[df[chr_col].isin(range(1, 27))].copy()
    chr_max = d.groupby(chr_col)[pos_col].max().reindex(range(1, 27)).fillna(0).to_dict()
    offsets, centers = {}, {}
    cur = 0.0
    for c in range(1, 27):
        offsets[c] = cur
        centers[c] = cur + chr_max[c] / 2.0
        cur += chr_max[c] + gap
    d["_gx"] = d[chr_col].map(offsets) + d[pos_col]
    d["_y"] = d[val_col].to_numpy(dtype=float)

    for c in range(1, 27):
        sub = d[d[chr_col] == c]
        col = CHR26_PALETTE[(c - 1) % len(CHR26_PALETTE)]
        if two_sided:
            hi_mask = np.abs(sub["_y"]) >= solid_thresh
        else:
            hi_mask = sub["_y"] >= solid_thresh
        bg = sub[~hi_mask]
        fg = sub[hi_mask]
        if len(bg):
            ax.scatter(
                bg["_gx"], bg["_y"], s=9.5,
                facecolors="none", edgecolors=col, linewidths=0.52,
                alpha=0.75, rasterized=True, zorder=2,
            )
        if len(fg):
            ax.scatter(
                fg["_gx"], fg["_y"], s=14.0,
                facecolors=col, edgecolors=col, linewidths=0.3,
                alpha=0.95, zorder=3,
            )

    if thresh is not None:
        ax.axhline(thresh, color="#222222", ls="--", lw=0.9, zorder=4)
    if thresh2 is not None:
        ax.axhline(thresh2, color="#666666", ls=":", lw=0.8, zorder=4)
    ax.set_xlim(-gap * 0.6, cur - gap * 0.4)
    if show_xticks:
        if label_chrs is None:
            label_chrs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24, 26]
        ax.set_xticks([centers[c] for c in label_chrs])
        ax.set_xticklabels([f"chr {c}" if c == 1 else str(c) for c in label_chrs], fontsize=7.6)
    else:
        ax.set_xticks([])
    return offsets, centers


def draw_nc_square_heatmap(ax, val_mat: np.ndarray, sig_mat: np.ndarray,
                           row_labels: list, col_labels: list,
                           cmap=NC_DIV_CMAP, vmin: float = -1.0, vmax: float = 1.0,
                           size_scale: bool = True, show_nums: bool = False,
                           col_groups: list = None, row_groups: list = None,
                           top_col_labels: bool = True, right_row_labels: bool = False):
    """NC 2026 Fig. 2d-f + NSR 2025 Fig. 5a hybrid rectangular/square tile heatmap.
    Every cell has a subtle pearl frame; inner colored rectangle scales with |val|/vmax (if size_scale=True)
    giving single-cell dotplot-level instant scannability while remaining 100% crisp squares/rectangles.
    """
    n_rows, n_cols = val_mat.shape
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    max_abs = max(abs(vmin), abs(vmax))

    # Draw subtle light grid cell frames (NSR Fig. 5a / NC Fig. 2d-f)
    for r in range(n_rows):
        for c in range(n_cols):
            bg_rect = Rectangle(
                (c - 0.46, r - 0.46), 0.92, 0.92,
                facecolor="#F3F5F7", edgecolor="white", linewidth=0.9, zorder=1,
            )
            ax.add_patch(bg_rect)
            v = val_mat[r, c]
            if not np.isfinite(v):
                continue
            frac = min(abs(v) / max_abs, 1.0)
            if size_scale:
                # Scale side length smoothly from 0.28 (weak) to 0.88 (strong)
                side = 0.26 + 0.62 * (frac ** 0.65)
            else:
                side = 0.88
            col = cmap(norm(v))
            tile = Rectangle(
                (c - side / 2.0, r - side / 2.0), side, side,
                facecolor=col, edgecolor="none", zorder=2,
            )
            ax.add_patch(tile)

            # Star or numeric annotation
            star = sig_mat[r, c] if sig_mat is not None else ""
            dark_bg = frac > 0.52
            txt_col = "white" if dark_bg else "#1F2933"
            if show_nums and frac >= 0.24:
                lbl = f"{v:+.2f}\n{star}" if star else f"{v:+.2f}"
                ax.text(c, r, lbl, ha="center", va="center", fontsize=5.8,
                        fontweight="bold" if star else "normal", color=txt_col, zorder=3, linespacing=0.9)
            elif star:
                ax.text(c, r, star, ha="center", va="center", fontsize=6.8,
                        fontweight="bold", color=txt_col, zorder=3)

    # Optional white divider gaps between groups
    if col_groups is not None:
        for idx in range(1, n_cols):
            if col_groups[idx] != col_groups[idx - 1]:
                ax.axvline(idx - 0.5, color="white", lw=2.6, zorder=4)
    if row_groups is not None:
        for idx in range(1, n_rows):
            if row_groups[idx] != row_groups[idx - 1]:
                ax.axhline(idx - 0.5, color="white", lw=2.6, zorder=4)

    ax.set_xlim(-0.55, n_cols - 0.45)
    ax.set_ylim(n_rows - 0.45, -0.55)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=90 if top_col_labels else 45,
                       ha="center" if top_col_labels else "right", fontsize=7.3)
    if top_col_labels:
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=7.5)
    if right_row_labels:
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=3)
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)


def draw_nc_qq(ax, series_list: list):
    """Draw NC 2026 Fig. 7d style multi-series Q-Q plot (coral & teal filled dots + 45° dashed line)."""
    max_exp = 0.0
    max_obs = 0.0
    for pvals, label, col in series_list:
        p = np.asarray(pvals, dtype=float)
        p = p[np.isfinite(p) & (p > 0) & (p <= 1.0)]
        p = np.sort(p)
        n = len(p)
        exp = -np.log10((np.arange(1, n + 1) - 0.5) / n)
        obs = -np.log10(np.clip(p, 1e-300, 1.0))
        # Keep top 500 points + evenly thinned tail for crisp vector rendering
        if n > 2000:
            idx = np.unique(np.concatenate([np.arange(0, 600), np.linspace(600, n - 1, 1400, dtype=int)]))
            exp, obs = exp[idx], obs[idx]
        ax.scatter(exp, obs, s=11.0, c=col, alpha=0.85, edgecolors="none", label=label, zorder=3)
        max_exp = max(max_exp, float(exp.max()))
        max_obs = max(max_obs, float(obs.max()))
    diag_max = max_exp * 1.04
    ax.plot([0, diag_max], [0, diag_max], color="#222222", ls="--", lw=0.95, zorder=2)
    ax.set_xlim(-0.15, diag_max)
    ax.set_ylim(-0.3, max(max_obs * 1.08, diag_max * 1.05))
    ax.set_xlabel(r"Expected $-\log_{10}(P)$")
    ax.set_ylabel(r"Observed $-\log_{10}(P)$")
    ax.legend(loc="upper left", frameon=False, fontsize=7.8, markerscale=1.2)
