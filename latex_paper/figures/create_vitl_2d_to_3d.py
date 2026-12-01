from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).parent

COLORS = {
    "source": "#E9F0F7",
    "transform": "#FFF0D2",
    "target": "#DDEFE8",
    "edge": "#456579",
    "text": "#182B38",
    "arrow": "#536F80",
}


def draw_box(ax, x, y, width, height, title, detail, facecolor):
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.035,rounding_size=0.08",
        linewidth=0.9,
        edgecolor=COLORS["edge"],
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height * 0.68,
        title,
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=COLORS["text"],
        linespacing=1.1,
    )
    ax.text(
        x + width / 2,
        y + height * 0.30,
        detail,
        ha="center",
        va="center",
        fontsize=6.9,
        color=COLORS["text"],
        linespacing=1.1,
    )


def draw_flow(ax, y, boxes):
    widths = [1.55, 1.20, 1.55, 1.55]
    gap = 0.28
    x = 0.30
    height = 0.70
    positions = []
    for i, (title, detail, color) in enumerate(boxes):
        draw_box(ax, x, y, widths[i], height, title, detail, color)
        positions.append((x, widths[i]))
        x += widths[i] + gap

    for (left_x, left_width), (right_x, _) in zip(positions, positions[1:]):
        ax.add_patch(FancyArrowPatch(
            (left_x + left_width + 0.035, y + height / 2),
            (right_x - 0.035, y + height / 2),
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=1.0,
            color=COLORS["arrow"],
        ))


def main():
    fig, ax = plt.subplots(figsize=(7.25, 3.15))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 7.25)
    ax.set_ylim(0, 3.15)
    ax.axis("off")

    ax.text(
        3.625, 3.00,
        "Adapting ImageNet-21k ViT-L/16 to volumetric MRI",
        ha="center", va="center", fontsize=9.4, fontweight="bold",
        color=COLORS["text"],
    )

    ax.text(0.30, 2.66, "PATCH PROJECTION", fontsize=7.4, fontweight="bold",
            color=COLORS["edge"], va="center")
    draw_flow(ax, 1.86, [
        ("2D patch kernel", r"$d\times3\times16\times16$", COLORS["source"]),
        ("Collapse RGB", r"$W_{gray}=\sum_c W_c$", COLORS["transform"]),
        ("Gaussian depth expansion", r"$K=12,\quad\sum_z\gamma_z=1$", COLORS["transform"]),
        ("Inflated 3D kernel", r"$d\times1\times12\times16\times16$", COLORS["target"]),
    ])

    ax.text(0.30, 1.55, "POSITIONAL EMBEDDINGS", fontsize=7.4, fontweight="bold",
            color=COLORS["edge"], va="center")
    draw_flow(ax, 0.75, [
        ("2D position table", "CLS + 14×14 patches", COLORS["source"]),
        ("Keep CLS; reshape", "patch grid → 1×14×14", COLORS["transform"]),
        ("Trilinear interpolation", "1×14×14 → 10×10×10", COLORS["transform"]),
        ("3D position table", "CLS + 10×10×10 grid", COLORS["target"]),
    ])

    ax.text(
        3.625, 0.24,
        "MRI input: 120×160×160 voxels  ·  3D patch size: 12×16×16  ·  patch grid: 10×10×10",
        ha="center", va="center", fontsize=6.9, color=COLORS["text"],
    )

    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.06)
    fig.savefig(OUT / "vitl_2d_to_3d.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "vitl_2d_to_3d.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
