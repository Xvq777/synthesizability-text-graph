"""Prepare and plot Fig. 5 and the disorder-classifier supplementary figures."""
import argparse
import io
from pathlib import Path
from shutil import copyfile
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import nbformat
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from build_gnome_screening import HEATMAP, SCORES, SUMMARY, prepare_gnome

ROOT = Path(__file__).resolve().parent
MAIN = "Fig5_disorder_screening"
PERFORMANCE = "FigS11_disorder_classifier_evaluation"
DATASET = "FigS12_disorder_dataset_context"
COMPOSITION = "FigS13_gnome_class_composition"
CLASSES = ("Ordered", "Disordered")
OTHER_COLOR = "#858C92"
SHORTLIST_COLOR = "#778EBE"
DENSITY_SHAPE = (60, 60)
DENSITY_SMOOTH = 1.0


def surface_density(x, y, shape=DENSITY_SHAPE, sigma=DENSITY_SMOOTH):
    """Shared-scale 2-D structure density on the fusion-disorder plane.

    The lightly smoothed histogram is normalized by the group total, so every
    layer and both screening groups are measured in the same unit: fraction of
    that group's structures per grid cell. Cells with no structure are masked
    and never acquire a smoothed (false) peak.
    """
    counts, _, _ = np.histogram2d(x, y, bins=shape, range=((0, 1), (0, 1)))
    total = counts.sum()
    if total == 0:
        return np.zeros(shape[::-1])
    density = gaussian_filter(counts, sigma=sigma, mode="constant") / total
    density[counts == 0] = 0.0
    return density.T


def prepare(project, manuscript, output):
    disorder = project / "disorder"
    data = output / "data"
    assets = output / "SI" / "data"
    data.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    epochs = manuscript / "data" / "30_disorder_accuracy_epoch.csv"
    if epochs.resolve() != (data / epochs.name).resolve():
        copyfile(epochs, data / epochs.name)

    summary = prepare_gnome(project, manuscript, output)

    internal_matrix = [
        ("deck_internal_percent", CLASSES[k // 2], CLASSES[k % 2], value)
        for k, value in enumerate([97.2, 2.8, 8.6, 91.4])
    ]
    pd.DataFrame(internal_matrix, columns=["dataset", "true_class", "predicted_class", "value"]).to_csv(
        assets / "disorder_confusion_matrices.csv", index=False)

    systems = [
        ("Triclinic", 2.2, "1, 2"), ("Monoclinic", 11.8, "11, 12, 14, 15"),
        ("Orthorhombic", 16.4, "62, 63"), ("Tetragonal", 15.2, "123, 129, 136, 139, 140, 141"),
        ("Trigonal", 11.3, "148, 160, 161, 164, 166, 167"), ("Hexagonal", 11.9, "173, 176, 186, 191, 194"),
        ("Cubic", 31.2, "216, 221, 225, 227"),
    ]
    pd.DataFrame(systems, columns=["crystal_system", "share_pct", "labeled_space_groups"]).to_csv(
        assets / "disorder_crystal_system_shares.csv", index=False)
    with zipfile.ZipFile(disorder / "无序度模型训练结果.pptx") as deck:
        Image.MAX_IMAGE_PIXELS = 150_000_000
        for media, name, size in [
            ("image1.png", "element_pair_frequency.png", (3200, 3200)),
            ("image2.png", "space_group_breakdown.png", (3200, 3200)),
            ("image4.png", "internal_score_histogram.png", (1020, 871)),
        ]:
            with Image.open(io.BytesIO(deck.read(f"ppt/media/{media}"))) as source:
                source.thumbnail(size, Image.Resampling.LANCZOS)
                source.save(assets / name, optimize=True)
    return summary


def add_letter(fig, ax, label, style, left=None):
    box = ax.get_position()
    x = box.x0 - 1.15 / (fig.get_figwidth() * 2.54) if left is None else left
    fig.text(x, box.y1 + .013, label, fontsize=10, fontweight="bold", va="bottom",
             color=style.INK)


def right_scale(ax, style, label, image, ticks):
    scale = ax.inset_axes([1.02, 0, .028, 1])
    ax.figure.colorbar(image, cax=scale, ticks=ticks)
    style.box_frame(scale)
    scale.set_ylabel(label, labelpad=1)
    return scale


def plot_pettifor(ax, path, style):
    cells = pd.read_csv(path).pivot(index="pettifor_y", columns="pettifor_x", values="svg_hex_color")
    colors = np.array([to_rgb(color) for color in cells.to_numpy().ravel()])
    image = colors.reshape(*cells.shape, 3)
    ax.imshow(image, extent=(0, cells.shape[1], 0, cells.shape[0]), origin="lower",
              interpolation="none", aspect="equal")
    ticks = np.arange(0, 101, 10)
    ax.set(xticks=ticks + .5, yticks=ticks + .5, xticklabels=ticks, yticklabels=ticks,
           xlabel="Modified Pettifor number", ylabel="Modified Pettifor number")
    palette = LinearSegmentedColormap.from_list("GNoME disorder", ["#D86868", "#FFFFFF", "#4A68A8"])
    scale = right_scale(ax, style, "Disorder probability", plt.cm.ScalarMappable(cmap=palette),
                        np.linspace(0, 1, 6))
    scale.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))


def internal_histogram(ax, assets, style):
    with Image.open(assets / "internal_score_histogram.png") as source:
        plot = np.array(source.convert("RGB").crop((208, 28, 965, 710)))
    # The original legend occupies an empty area of the chart. Draw it using house typography.
    plot[26:126, 218:540] = 255
    ax.imshow(plot, origin="upper", extent=(0, 1, 0, 2927), interpolation="none", aspect="auto")
    ax.set(xlim=(0, 1), ylim=(0, 2927), xticks=np.linspace(0, 1, 6),
           yticks=np.arange(0, 2501, 500), xlabel="Predicted disorder score", ylabel="Count")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    style.legend(ax, loc="upper left", bbox_to_anchor=(.22, .98), ncol=2, columnspacing=.85,
                 handles=[Line2D([], [], color=col, label=label)
                          for col, label in zip(("#2878B5", "#C82423"), CLASSES)])
    inset = ax.inset_axes([.49, .43, .41, .41])
    table = pd.read_csv(assets / "disorder_confusion_matrices.csv")
    matrix = table.loc[table.dataset.eq("deck_internal_percent"), "value"].to_numpy().reshape(2, 2)
    plot_matrix(inset, matrix, style)


SCHEMATIC_ATOM_A = "#5C6B7A"
SCHEMATIC_ATOM_B = "#C9CED3"
SCHEMATIC_INK = "#46566A"


def disorder_schematic(ax, style):
    """Flat vector schematic of substitutional disorder and the classifier score.

    Top: two 4 x 4 site-occupancy lattices (regular A/B alternation versus a
    random equiatomic mixture). Bottom: the abstract model mapping a structure
    to a continuous 0-1 disorder score with a 0.5 decision threshold. No data
    are plotted, no in-panel title, no grid, no 3-D rendering.
    """
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.tick_params(length=0)

    def lattice(cx, cy, ordered):
        step, radius = .078, .024
        xs = [cx + (i - 1.5) * step for i in range(4)]
        ys = [cy + (j - 1.5) * step for j in range(4)]
        for y in ys:
            ax.plot([xs[0], xs[-1]], [y, y], color="#DCE2E6", lw=.5, zorder=1)
        for x in xs:
            ax.plot([x, x], [ys[0], ys[-1]], color="#DCE2E6", lw=.5, zorder=1)
        rng = np.random.default_rng(11)
        mix = rng.random((4, 4)) < .5
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                a_site = ((i + j) % 2 == 0) if ordered else mix[j, i]
                ax.add_patch(Circle((x, y), radius,
                                    facecolor=SCHEMATIC_ATOM_A if a_site else SCHEMATIC_ATOM_B,
                                    edgecolor="none", zorder=2))
        half = 1.5 * step + .036
        ax.add_patch(FancyBboxPatch((cx - half, cy - half), 2 * half, 2 * half,
                                    boxstyle="round,pad=0.004,rounding_size=.012",
                                    facecolor="none", edgecolor="#C5CBD0",
                                    lw=.6, zorder=0))

    lattice(.27, .775, True)
    lattice(.73, .775, False)
    ax.text(.27, .585, "Ordered", ha="center", va="top", fontsize=8.5, color=style.INK)
    ax.text(.73, .585, "Disordered", ha="center", va="top", fontsize=8.5, color=style.INK)

    # Abstract model flow: structures are mapped onto one continuous score.
    for x0, x1 in ((.27, .44), (.73, .56)):
        ax.add_patch(FancyArrowPatch((x0, .565), (x1, .455), arrowstyle="-|>",
                                     mutation_scale=8, lw=.8, color="#8A8C8E",
                                     connectionstyle="arc3,rad=.12", zorder=1))
    ax.add_patch(FancyBboxPatch((.315, .365), .37, .085,
                                boxstyle="round,pad=0.004,rounding_size=.016",
                                facecolor="#DDE3E8", edgecolor="#9AA7B4", lw=.6, zorder=2))
    ax.text(.5, .4075, "Disorder classifier", ha="center", va="center",
            fontsize=8.5, color=style.INK, zorder=3)
    ax.add_patch(FancyArrowPatch((.5, .36), (.5, .277), arrowstyle="-|>",
                                 mutation_scale=8, lw=.8, color="#8A8C8E", zorder=1))

    bar_x0, bar_x1, bar_y0, bar_h = .12, .88, .195, .062
    ramp = LinearSegmentedColormap.from_list("disorder score",
                                             ["#EDF0F2", "#9AA7B4", SCHEMATIC_INK])
    segments = 60
    for k in range(segments):
        ax.add_patch(Rectangle((bar_x0 + (bar_x1 - bar_x0) * k / segments, bar_y0),
                               (bar_x1 - bar_x0) / segments + .0006, bar_h,
                               facecolor=ramp(k / (segments - 1)), edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((bar_x0, bar_y0), bar_x1 - bar_x0, bar_h,
                           facecolor="none", edgecolor="#C5CBD0", lw=.6, zorder=3))
    ax.plot([.5, .5], [bar_y0 - .012, bar_y0 + bar_h + .012],
            ls=(0, (2.5, 1.8)), lw=.7, color=style.GRAY, zorder=4)
    for x, label in ((bar_x0, "0.0"), (.5, "0.5"), (bar_x1, "1.0")):
        ax.text(x, bar_y0 - .028, label, ha="center", va="top",
                fontsize=7, color=style.GRAY)
    ax.text(.5, .085, "Disorder score", ha="center", va="top",
            fontsize=8, color=style.INK)


def density_surface(ax, pool, cutoff, style, *, compact=False):
    """Two-group 3-D structure-density surface, used as a main panel or inset."""
    x_edges = np.linspace(0, 1, DENSITY_SHAPE[0] + 1)
    y_edges = np.linspace(0, 1, DENSITY_SHAPE[1] + 1)
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    xx, yy = np.meshgrid(x_centers, y_centers)
    densities, density_ref = {}, 0.0
    for selected in (False, True):
        subset = pool.loc[pool.Shortlisted.eq(selected)]
        density = surface_density(subset["Disorder score"].to_numpy(),
                                  subset["Final fusion"].to_numpy())
        densities[selected] = density
        density_ref = max(density_ref, density.max())
    density_ref = density_ref or 1.0

    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], np.zeros(5),
            color="#D8DCDE", linewidth=.55, alpha=.9)
    for selected, density in densities.items():
        face_density = (density[:-1, :-1] + density[:-1, 1:] +
                        density[1:, :-1] + density[1:, 1:]) / 4
        ratio = face_density / density_ref
        rgb = np.array(to_rgb(SHORTLIST_COLOR if selected else OTHER_COLOR))
        alpha = (.10 + .80 * np.power(ratio, .35)) if not selected else (.06 + .74 * np.power(ratio, .5))
        faces = np.dstack([np.broadcast_to(rgb, (*ratio.shape, 3)),
                           np.where(face_density > 0, alpha, 0)])
        ax.plot_surface(xx, yy, density, facecolors=faces, linewidth=0,
                        antialiased=True, shade=False)
        if selected:
            peak_i = density.argmax(axis=1)
            rows = density[np.arange(density.shape[0]), peak_i] > 0
            ax.plot(x_centers[peak_i[rows]], y_centers[rows],
                    density[rows, peak_i[rows]], color=SHORTLIST_COLOR,
                    linewidth=.9, alpha=.85)
    ax.plot([0, 1], [cutoff, cutoff], [0, 0],
            linestyle="--", color=style.GRAY, linewidth=.7, alpha=.75)
    ax.set(xlim=(0, 1), ylim=(1, 0), zlim=(0, density_ref * 1.08))
    ax.set(xticks=[0, 1] if compact else [0, .5, 1],
           yticks=[0, 1] if compact else [0, .5, 1])
    ax.zaxis.set_major_locator(mticker.MaxNLocator(nbins=2 if compact else 3))
    label_size = style.ps.FONT["inset_label"] if compact else style.ps.FONT["label"]
    tick_size = style.ps.FONT["floor"]
    label_pad = -3 if compact else 0
    ax.set_xlabel("Disorder score", labelpad=label_pad, fontsize=label_size)
    ax.set_ylabel("Final fusion score", labelpad=label_pad, fontsize=label_size)
    ax.set_zlabel("Structure density", labelpad=label_pad, fontsize=label_size)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        # Clear matplotlib's default pane alpha (0.5 white) so the RGBA face
        # colour stays fully transparent while the pane edges remain visible.
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor("#C5CBD0")
        axis.pane.set_alpha(None)
        axis.set_tick_params(pad=-1 if compact else 0, labelsize=tick_size)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.zaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.set_box_aspect((1, 1, .82), zoom=.95)
    ax.view_init(elev=30, azim=-66)
    ax.grid(True)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"].update(color="#C5CBD0", linewidth=.6, linestyle="-")
    handles = [Patch(facecolor=OTHER_COLOR, edgecolor="#A9ABAE", label="Other GNoME"),
               Patch(facecolor=SHORTLIST_COLOR, edgecolor=SHORTLIST_COLOR,
                     label="Shortlisted")]
    if compact:
        style.legend(ax, loc="upper center", bbox_to_anchor=(.50, 1.015),
                     ncol=2, columnspacing=.8, handlelength=.9, handletextpad=.3,
                     fontsize=style.ps.FONT["floor"], handles=handles)
    else:
        ax.text2D(.04, .91, f"Cutoff {cutoff:.5f}", transform=ax.transAxes,
                  fontsize=style.ps.FONT["floor"], color=style.GRAY, ha="left", va="top")
        style.legend(ax, loc="upper center", bbox_to_anchor=(.50, 1.015),
                     ncol=2, columnspacing=1, handlelength=1.2, handletextpad=.4,
                     handles=handles)
    return density_ref


def main_figure(root, style):
    plt.rcParams.update({"axes.grid": False, "svg.fonttype": "none", "axes.facecolor": "none",
                         "grid.color": "#DCE2E6", "grid.linewidth": .5})
    side = 6.48
    fig = plt.figure(figsize=(18.3 / 2.54, 16.77 / 2.54))
    a, b, c, d = [
        style.ps.add_axes_cm(fig, x, top, side, side)
        for top in (.69, 8.98) for x in (1.70, 10.43)
    ]
    for ax in (a, b, c, d):
        style.box_frame(ax)

    # a: flat schematic of site disorder and the abstract classifier score.
    disorder_schematic(a, style)
    # b: internal disorder-score histogram (formerly panel a).
    internal_histogram(b, root / "SI" / "data", style)
    # c: element-pair disorder-probability map (formerly panel b).
    plot_pettifor(c, root / "data" / HEATMAP, style)

    pool = pd.read_csv(root / "data" / SCORES, usecols=["Final fusion", "Disorder score",
                                                       "Shortlisted"])
    summary = pd.read_csv(root / "tables" / SUMMARY).set_index("metric")["value"]
    cutoff = summary.loc["Frozen final-fusion cutoff"]

    # d: shortlisted disorder-score histogram, with the KDE curve removed.
    scores = pool.loc[pool.Shortlisted, "Disorder score"].dropna().to_numpy()
    d.hist(scores, bins=np.linspace(0, 1, 26), density=True,
           facecolor=style.LIGHTBLUE, edgecolor=style.BLUE, linewidth=.55)
    d.axvline(.5, ls="--", lw=.75, color=style.GRAY, ymax=.40)
    d.set(xlim=(0, 1), xticks=[0, .25, .5, .75, 1],
          xlabel="Predicted disorder score", ylabel="Density")
    d.set_ylim(bottom=0)
    d.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    # The former panel c becomes a 3-D structure-density subplot inside d.
    # It sits in the empty upper-left region, above the low-density histogram bars.
    bx, by, bw, bh = d.get_position().bounds
    inset_bounds = [bx + .035 * bw, by + .42 * bh, .60 * bw, .50 * bh]
    surface = fig.add_axes(inset_bounds, projection="3d", proj_type="ortho")
    density_surface(surface, pool, cutoff, style, compact=True)

    axes = (a, b, c, d)
    for ax, letter in zip(axes, "abcd"):
        add_letter(fig, ax, letter, style)
    return fig


def plot_matrix(ax, values, style):
    shading = values / 100
    palette = LinearSegmentedColormap.from_list("light orange", ["#FFF8F4", "#E9A987"])
    ax.imshow(shading, vmin=0, vmax=1, cmap=palette, interpolation="nearest", aspect="equal")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.1f}%", ha="center", va="center", fontsize=7,
                color=style.INK)
    ax.set(xticks=[0, 1], xticklabels=["O", "D"], yticks=[0, 1], yticklabels=["O", "D"])
    ax.set_xlabel("Predicted class", fontsize=7, labelpad=1)
    ax.set_ylabel("True class", fontsize=7, labelpad=1)
    style.box_frame(ax)
    ax.tick_params(labelsize=7, length=1.6, pad=1.2)


def performance_figure(root, style):
    fig = plt.figure(figsize=(18.3 / 2.54, 7.05 / 2.54))
    ax = style.ps.add_axes_cm(fig, 3.4, .6, 11.5, 5.25)
    style.box_frame(ax)
    epochs = pd.read_csv(root / "data/30_disorder_accuracy_epoch.csv")
    ax.plot(epochs.epoch, epochs.train_accuracy_pct, color=style.ORANGE, lw=1.9, label="Training")
    ax.plot(epochs.epoch, epochs.validation_accuracy_pct, color=style.BLUE, lw=1.9, label="Validation")
    ax.set(xlim=(0, 100), ylim=(75, 100), xlabel="Epoch", ylabel="Accuracy (%)",
           xticks=np.arange(0, 101, 20), yticks=np.arange(75, 101, 5))
    style.legend(ax, loc="lower right")
    return fig


def dataset_figure(root, style):
    plt.style.use(str(style.ROOT / "style/paper.mplstyle"))
    fig = plt.figure(figsize=(18.3 / 2.54, 20.15 / 2.54))
    assets = root / "SI" / "data"
    a = style.ps.add_axes_cm(fig, 1.35, .68, 15.25, 13.55)
    a.imshow(plt.imread(assets / "element_pair_frequency.png"))
    a.set_axis_off()
    b = style.ps.add_axes_cm(fig, 2.65, 14.64, 13.8, 4.25)
    shares = pd.read_csv(assets / "disorder_crystal_system_shares.csv").iloc[::-1]
    bars = b.barh(shares.crystal_system, shares.share_pct, height=.59, color=style.LIGHTBLUE,
                  edgecolor=style.BLUE, linewidth=.8)
    b.bar_label(bars, labels=[f"{n:.1f}%" for n in shares.share_pct], padding=4, fontsize=8)
    b.set(xlim=(0, 35), xticks=np.arange(0, 36, 5), xlabel="Structures (%)")
    style.box_frame(b)
    b.tick_params(axis="y", length=0, pad=4)
    for ax, letter in [(a, "a"), (b, "b")]:
        add_letter(fig, ax, letter, style, left=.027)
    return fig


def composition_figure(root, style):
    fig = plt.figure(figsize=(18.3 / 2.54, 7.60 / 2.54))
    d = style.ps.add_axes_cm(fig, 4.10, .49, 10.1, 5.67)
    style.box_frame(d)
    results = pd.read_csv(root / "tables" / SUMMARY).set_index("metric")["value"]
    groups = ["Below cutoff", "Shortlisted"]
    n = [int(results["Below-cutoff IDs"]), int(results["Shortlisted IDs"])]
    labels = [f"{group}\n(n = {count:,})" for group, count in zip(groups, n)]
    fractions = {
        "Ordered": [results["Predicted ordered share below cutoff"],
                    results["Predicted ordered share of shortlist"]],
        "Disordered": [results["Predicted disordered share below cutoff"],
                       results["Predicted disordered share of shortlist"]],
    }
    bottom = np.zeros(len(groups))
    for (label, share), color, edge in zip(fractions.items(), [style.LIGHTBLUE, "#F3D4C7"],
                                          [style.BLUE, style.ORANGE]):
        height = np.array(share) * 100
        bars = d.bar(labels, height, bottom=bottom, width=.56, color=color,
                     edgecolor=edge, linewidth=.85, label=label)
        d.bar_label(bars, labels=[f"{v:.2f}%" for v in height], label_type="center", fontsize=8)
        bottom += height
    d.set(ylim=(0, 116), yticks=np.arange(0, 101, 25), ylabel="Predicted class (%)")
    style.legend(d, loc="upper center", ncol=2, columnspacing=1)
    return fig


def render_disorder(name, output=ROOT, style_root=ROOT):
    sys.path.insert(0, str(style_root))
    import draw_figures as style

    output = Path(output)
    builders = {MAIN: main_figure, PERFORMANCE: performance_figure, DATASET: dataset_figure, COMPOSITION: composition_figure}
    with plt.rc_context():
        style.ps.apply_style(strict=True)
        fig = builders[name](output, style)
        plt.rcParams["savefig.bbox"] = None
        folder = output / ("figures" if name == MAIN else "SI")
        for kind in ("svg", "png"):
            (folder / kind).mkdir(parents=True, exist_ok=True)
        png = folder / "png" / (name + ".png")
        fig.savefig(folder / "svg" / f"{name}.svg", transparent=True, bbox_inches=None)
        fig.savefig(png, dpi=400, transparent=False, facecolor="white", bbox_inches=None)
        plt.close(fig)
    return png


def notebook(name, output):
    folder = output / ("figures" if name == MAIN else "SI") / "ipynb"
    folder.mkdir(parents=True, exist_ok=True)
    source = (
        "from pathlib import Path\nimport sys\nfrom IPython.display import Image, display\n\n"
        "here = Path.cwd().resolve()\n"
        "root = next(p for p in (here, *here.parents) if (p / 'build_disorder_figures.py').is_file())\n"
        "sys.path.insert(0, str(root))\n"
        "from build_disorder_figures import render_disorder\n"
        f"output = render_disorder({name!r})\n"
        "display(Image(filename=str(output), width=1000))"
    )
    book = nbformat.v4.new_notebook(
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        cells=[nbformat.v4.new_markdown_cell(
            f"# {name}\nRun from this notebook's directory or the manuscript root. "
            "The plot uses the frozen inputs prepared by build_disorder_figures.py."),
            nbformat.v4.new_code_cell(source)],
    )
    nbformat.write(book, folder / f"{name}.ipynb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    project = next((p for p in ROOT.parents if (p / "gnome_infer").is_dir()), ROOT.parent)
    parser.add_argument("--project", type=Path, default=project)
    parser.add_argument("--manuscript", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    summary = prepare(args.project, args.manuscript, args.output)
    for figure in (MAIN, PERFORMANCE, DATASET, COMPOSITION):
        print(render_disorder(figure, args.output, args.manuscript))
        notebook(figure, args.output)
    print(pd.Series(summary).to_string())
