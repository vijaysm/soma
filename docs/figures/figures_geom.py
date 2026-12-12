# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2022-2026, Vijay Mahadevan.

"""The figures of the geometry pages (docs/geometry).

Drawn with matplotlib alone (no ParaView): surfaces as polygons in the
orthographic Camera of figlib, painted back to front and lit by one light, so
that the figures render wherever render.py runs. The data are the JSON files
sets_geom.cpp writes: part<r>.json per rank, model.json and agreement.json.
"""

import math
from pathlib import Path

from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from PIL import Image, ImageChops

import style
from figlib import Camera, figure, load_json

plt = style.plt

# Front, a little right and above: the cylinder's side, its top cap and its seam in one view.
CYL_VIEW = Camera((0.55, -1.0, 0.62))
LIGHT = (0.35, -0.55, 0.76)
# Model faces and ranks: the Okabe-Ito colours (style.CATEGORY).
FACE_NAMES = ["side (cylinder)", "bottom cap (plane)", "top cap (plane)"]
# Vertex classification: colour and marker, so that it reads without colour too.
DIMS = {0: ("#000000", "s", "on a node"), 1: ("#D55E00", "o", "on an edge"), 2: ("#56B4E9", ".", "on a face")}
# Ranks, in colours no other mark of the figures uses.
RANKS = ["#0072B2", "#CC79A7", "#F0E442", "#BBBBBB"]
DPI = 200


def save_png(fig, path, dpi=DPI):
    """Saves at dpi, crops to the drawing (a margin kept), and cuts to 256 colours with no dithering."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.04, metadata={"Software": None})
    plt.close(fig)
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    box = ImageChops.difference(rgb, Image.new("RGB", rgb.size, (255, 255, 255))).getbbox()
    if box:
        m = 12
        rgb = rgb.crop((max(box[0] - m, 0), max(box[1] - m, 0), min(box[2] + m, rgb.width),
                        min(box[3] + m, rgb.height)))
    rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)


def parts(directory):
    """The per-rank files of a set, merged key by key (vertices and cells listed rank after rank)."""
    out = {}
    for f in sorted(Path(directory).glob("part*.json"), key=lambda p: int(p.stem[4:])):
        for key, value in load_json(f).items():
            slot = out.setdefault(key, {})
            if "vertices" in value or "cells" in value:
                for k in ("vertices", "cells"):
                    slot.setdefault(k, []).extend(value.get(k, []))
            else:
                for name, mesh in value.items():
                    inner = slot.setdefault(name, {})
                    for k in ("vertices", "cells"):
                        inner.setdefault(k, []).extend(mesh.get(k, []))
    return out


def normal(poly):
    """Newell's normal of a polygon (not normalised)."""
    n = [0.0, 0.0, 0.0]
    for a, b in zip(poly, poly[1:] + poly[:1]):
        n[0] += (a[1] - b[1]) * (a[2] + b[2])
        n[1] += (a[2] - b[2]) * (a[0] + b[0])
        n[2] += (a[0] - b[0]) * (a[1] + b[1])
    return n


def shade(rgb, n, two_sided):
    """A colour lit by LIGHT: 55 % ambient, 45 % Lambert (the absolute cosine for unoriented cells)."""
    length = math.sqrt(sum(c * c for c in n)) or 1.0
    cos = sum(a * b for a, b in zip(n, LIGHT)) / length / math.sqrt(sum(c * c for c in LIGHT))
    cos = abs(cos) if two_sided else max(cos, 0.0)
    k = 0.6 + 0.4 * cos
    return tuple(min(1.0, c * k) for c in rgb)


def to_rgb(colour):
    from matplotlib.colors import to_rgb as convert

    return convert(colour)


def draw_surface(ax, polys, colours, camera, cull=True, edge="#333333", lw=0.3, two_sided=False):
    """Polygons painted back to front; with cull, those facing away are left out (closed, outward cells)."""
    items = []
    for poly, colour in zip(polys, colours):
        n = normal(poly)
        if cull and camera.depth(n) <= 0:
            continue
        depth = sum(camera.depth(p) for p in poly) / len(poly)
        items.append((depth, [camera(p) for p in poly], shade(to_rgb(colour), n, two_sided)))
    items.sort(key=lambda t: t[0])
    ax.add_collection(PolyCollection([i[1] for i in items], facecolors=[i[2] for i in items],
                                     edgecolors=edge if edge else "face", linewidths=lw, zorder=1))
    return items


def draw_edges(ax, edges, camera, hidden_from=None, zorder=3):
    """Model edges as black lines; seams dashed. Each polyline's points behind `hidden_from` (a depth test) drop out."""
    for e in edges:
        pts = e["points"]
        segs = []
        for a, b in zip(pts, pts[1:]):
            if hidden_from and not (hidden_from(a) and hidden_from(b)):
                continue
            segs.append([camera(a), camera(b)])
        ax.add_collection(LineCollection(segs, colors="#000000", linewidths=1.6 if not e["seam"] else 1.4,
                                         linestyles=(0, (4, 3)) if e["seam"] else "-", zorder=zorder))


def depth_buffer(tris2d, depths, bounds, size=900):
    """The nearest depth at each pixel of a size x size raster of `bounds` (x0, x1, y0, y1): -inf where empty.

    Triangles given projected (three (x, y) each) with their corners' depths; used only to tell which
    points of the model's edges are hidden, so its resolution need not match the picture's.
    """
    import numpy as np

    x0, x1, y0, y1 = bounds
    sx, sy = (size - 1) / (x1 - x0), (size - 1) / (y1 - y0)
    zbuf = np.full((size, size), -np.inf)
    for (a, b, c), (da, db, dc) in zip(tris2d, depths):
        pa = ((a[0] - x0) * sx, (a[1] - y0) * sy)
        pb = ((b[0] - x0) * sx, (b[1] - y0) * sy)
        pc = ((c[0] - x0) * sx, (c[1] - y0) * sy)
        lo_i, hi_i = int(max(0, math.floor(min(pa[0], pb[0], pc[0])))), int(min(size - 1, math.ceil(max(pa[0], pb[0], pc[0]))))
        lo_j, hi_j = int(max(0, math.floor(min(pa[1], pb[1], pc[1])))), int(min(size - 1, math.ceil(max(pa[1], pb[1], pc[1]))))
        if hi_i < lo_i or hi_j < lo_j:
            continue
        den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1])
        if abs(den) < 1e-12:
            continue
        ii, jj = np.meshgrid(np.arange(lo_i, hi_i + 1), np.arange(lo_j, hi_j + 1))
        l1 = ((pb[1] - pc[1]) * (ii - pc[0]) + (pc[0] - pb[0]) * (jj - pc[1])) / den
        l2 = ((pc[1] - pa[1]) * (ii - pc[0]) + (pa[0] - pc[0]) * (jj - pc[1])) / den
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        z = l1 * da + l2 * db + l3 * dc
        view = zbuf[lo_j:hi_j + 1, lo_i:hi_i + 1]
        np.maximum(view, np.where(inside, z, -np.inf), out=view)
    return zbuf, (x0, sx, y0, sy)


def visible_edges(ax, edges, camera, zbuf, frame, slack, lw=0.8):
    """The parts of the model's edges no triangle covers (within `slack` in depth), as black lines."""
    import numpy as np

    x0, sx, y0, sy = frame
    n = zbuf.shape[0]

    def seen(p):
        x, y = camera(p)
        i, j = int(round((x - x0) * sx)), int(round((y - y0) * sy))
        lo_i, hi_i, lo_j, hi_j = max(i - 1, 0), min(i + 2, n), max(j - 1, 0), min(j + 2, n)
        return camera.depth(p) >= np.max(zbuf[lo_j:hi_j, lo_i:hi_i]) - slack

    segs = []
    for e in edges:
        pts = e["points"]
        flags = [seen(p) for p in pts]
        for a, b, fa, fb in zip(pts, pts[1:], flags, flags[1:]):
            if fa and fb:
                segs.append([camera(a), camera(b)])
    ax.add_collection(LineCollection(segs, colors="#000000", linewidths=lw, zorder=3))


def finish(ax, pad=0.05):
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.autoscale_view()
    ax.margins(pad)


def visible_on_cylinder(camera, radius=1.5, height=2.0):
    """Whether a point of the cylinder's surface faces the camera (its radial normal, or a cap's).

    The data hold 9 digits, so points on a rim are told by a tolerance of 1e-6.
    """
    tol = 1e-6

    def test(p):
        r = math.hypot(p[0], p[1])
        on_top, on_bottom = abs(p[2] - height) < tol, abs(p[2]) < tol
        if r < radius - tol:
            return camera.depth((0, 0, 1 if on_top else -1)) > 0
        side = camera.depth((p[0], p[1], 0)) > -tol
        cap = (on_top and camera.depth((0, 0, 1)) > 0) or (on_bottom and camera.depth((0, 0, -1)) > 0)
        return side or cap
    return test


def outward(poly, direction):
    """The polygon turned so that its normal points along `direction` (cells whose order is not known)."""
    n = normal(poly)
    return poly if sum(a * b for a, b in zip(n, direction)) >= 0 else poly[::-1]


def box(ax, xy, w, h, text, colour):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=1.2,
                                edgecolor="#333333", facecolor=colour))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=9.5, linespacing=1.15)


def arrow(ax, a, b, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color="#333333",
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha="center", va="bottom", fontsize=9,
                color="#4D4D4D")


@figure("geom-pipeline", ["geommodel"], "svg")
def geom_pipeline(data, path):
    fig, ax = style.svg_figure(11.5, 3.9)
    w, h, step = 2.2, 0.95, 2.55
    pale = ["#E8F1FA", "#FDF1DC", "#E6F4EF"]
    ax.text(0.0, 3.35, "Every rank holds the model", fontsize=11, ha="left", va="bottom")
    top = [("STEP, IGES, .egads:\nfull EGADS, once\n(EG_exportModel)", pale[1]),
           (".egadslite stream\n(bytes)", pale[1]),
           ("rank 0 reads it,\none MPI broadcast", pale[0]),
           ("Model on every rank\n(flat arrays, checked)", pale[0]),
           ("DeviceModel\n(host, CUDA, SYCL)", pale[0])]
    for i, (t, c) in enumerate(top):
        box(ax, (i * step, 2.25), w, h, t, c)
        if i:
            arrow(ax, ((i - 1) * step + w, 2.25 + h / 2), (i * step, 2.25 + h / 2))
    ax.text(0.0, 1.35, "The mesh on the model (collective, the same on any number of ranks)", fontsize=11,
            ha="left", va="bottom")
    low = [("classify\n(by coordinates)", pale[2]), ("refine\n(cells keep\ntheir face)", pale[2]),
           ("complete\n(new vertices,\nfrom their cells)", pale[2]), ("snap\n(Newton, in kernels)", pale[2]),
           ("quality_smooth\n(model edges held)", pale[2])]
    for i, (t, c) in enumerate(low):
        box(ax, (i * step, 0.25), w, h, t, c)
        if i:
            arrow(ax, ((i - 1) * step + w, 0.25 + h / 2), (i * step, 0.25 + h / 2))
    # Smoothing leaves face vertices off a curved face: snap again.
    arrow(ax, (4 * step + w / 2, 0.25), (3 * step + w / 2, 0.25), rad=-0.45)
    ax.text(3.5 * step + w / 2, -0.5, "snap again", ha="center", va="top", fontsize=9, color="#4D4D4D")
    # The model feeds the steps below it.
    arrow(ax, (3 * step + w / 2, 2.25), (3 * step + w / 2, 0.25 + h))
    ax.set_xlim(-0.1, 4 * step + w + 0.1)
    ax.set_ylim(-0.8, 3.65)
    style.save_svg(fig, path)


@figure("geom-cylinder-model", ["geommodel"], "png")
def geom_cylinder_model(data, path):
    m = load_json(data / "geommodel" / "model.json")
    fig = plt.figure(figsize=(10.5, 3.9))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.5, 0.95], wspace=0.42)
    ax = fig.add_subplot(grid[0])
    polys, colours = [], []
    for f, quads in enumerate(m["faces"]):
        for q in quads:
            # Outwards: the side radially, the caps down and up.
            c = [sum(p[k] for p in q) / len(q) for k in range(3)]
            polys.append(outward(q, (c[0], c[1], 0) if f == 0 else (0, 0, -1 if f == 1 else 1)))
            colours.append(style.CATEGORY[f])
    draw_surface(ax, polys, colours, CYL_VIEW, edge=None)
    draw_edges(ax, m["edges"], CYL_VIEW, hidden_from=visible_on_cylinder(CYL_VIEW))
    for k, p in enumerate(m["nodes"]):
        x, y = CYL_VIEW(p)
        ax.plot([x], [y], "s", color="#000000", markersize=6, zorder=5)
        ax.annotate(f"node {k}", (x, y), xytext=(7, -12 if k == 0 else 4), textcoords="offset points", fontsize=9)
    seam = next(e for e in m["edges"] if e["seam"])
    sx, sy = CYL_VIEW(seam["points"][len(seam["points"]) // 2])
    ax.annotate("seam: one edge\nthe side uses twice", (sx, sy), xytext=(-110, -6), textcoords="offset points",
                fontsize=9, ha="left", va="center", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
                arrowprops={"arrowstyle": "-", "color": "#4D4D4D", "lw": 0.8})
    finish(ax, 0.08)
    ax.legend(handles=[Patch(facecolor=style.CATEGORY[f], label=FACE_NAMES[f]) for f in (0, 2)] +
              [Line2D([], [], color="#000000", lw=1.6, label="edge (circle)"),
               Line2D([], [], color="#000000", lw=1.2, ls="--", label="seam (line)")],
              loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
    ax.text(0.0, 1.02, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # The side's (u, v): the loop runs bottom circle, seam at 2 pi, top circle back, seam at 0.
    uv = fig.add_subplot(grid[1])
    side = m["loops"]["0"]
    uv.fill([p[0] for p in side], [p[1] for p in side], color=style.CATEGORY[0], alpha=0.35, lw=0)
    uv.plot([p[0] for p in side] + [side[0][0]], [p[1] for p in side] + [side[0][1]], color="#000000", lw=1.0)
    for u in (0.0, 2 * math.pi):
        uv.plot([u, u], [0, 2], color="#000000", lw=1.2, ls="--")
    for u, v, du, dv in ((3.0, 0.0, 0.6, 0), (2 * math.pi, 0.8, 0, 0.4), (3.6, 2.0, -0.6, 0), (0.0, 1.2, 0, -0.4)):
        uv.annotate("", (u + du, v + dv), (u, v), arrowprops={"arrowstyle": "-|>", "color": "#000000", "lw": 1.0})
    uv.text(math.pi, 1.0, "side face\n(u around, v up)", ha="center", va="center", fontsize=9)
    uv.text(0.15, 1.0, "seam", rotation=90, ha="left", va="center", fontsize=9)
    uv.text(2 * math.pi - 0.15, 1.0, "seam", rotation=90, ha="right", va="center", fontsize=9)
    uv.set_xticks([0, math.pi, 2 * math.pi], ["0", "π", "2π"])
    uv.set_yticks([0, 1, 2])
    uv.set_xlabel("u (angle)")
    uv.set_ylabel("v (height)")
    uv.set_xlim(-0.4, 2 * math.pi + 0.4)
    uv.set_ylim(-0.3, 2.3)
    uv.set_aspect("equal")
    for s in ("top", "right"):
        uv.spines[s].set_visible(False)
    uv.set_title("trimming loop in (u, v)", fontsize=10, loc="left")
    uv.text(-0.2, 1.08, "b", transform=uv.transAxes, fontsize=12, fontweight="bold")

    cap = fig.add_subplot(grid[2])
    top = m["loops"]["2"]
    cap.fill([p[0] for p in top], [p[1] for p in top], color=style.CATEGORY[2], alpha=0.35, lw=0)
    cap.plot([p[0] for p in top] + [top[0][0]], [p[1] for p in top] + [top[0][1]], color="#000000", lw=1.0,
             marker=".", markersize=2.5)
    cap.text(0, 0, "top cap\n48 points\nper edge", ha="center", va="center", fontsize=9)
    cap.set_aspect("equal")
    cap.set_xticks([-1.5, 0, 1.5])
    cap.set_yticks([-1.5, 0, 1.5])
    cap.set_xlabel("u (x)")
    cap.set_ylabel("v (y)")
    for s in ("top", "right"):
        cap.spines[s].set_visible(False)
    cap.set_title("a circle edge's loop", fontsize=10, loc="left")
    cap.text(-0.3, 1.08, "c", transform=cap.transAxes, fontsize=12, fontweight="bold")
    save_png(fig, path)


def cells_and_colours(mesh, colour_of):
    polys, colours = [], []
    for c in mesh["cells"]:
        polys.append(c["corners"])
        colours.append(colour_of(c))
    return polys, colours


def vertex_marks(ax, mesh, camera, visible, size=1.0, dims=(0, 1, 2)):
    for d in dims:
        colour, marker, _ = DIMS[d]
        pts = [camera(v[:3]) for v in mesh["vertices"] if v[3] == d and visible(v[:3])]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=(16 if d < 2 else 10) * size, c=colour,
                       marker=marker, linewidths=0, zorder=4 + (2 - d))


@figure("geom-cylinder-classified", ["geomcylinder"], "png")
def geom_cylinder_classified(data, path):
    p = parts(data / "geomcylinder")
    m = load_json(data / "geomcylinder" / "model.json")
    coarse = p["coarse"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 4.2), gridspec_kw={"wspace": 0.05})
    seen = visible_on_cylinder(CYL_VIEW)
    polys, colours = cells_and_colours(coarse, lambda c: style.CATEGORY[c["face"]])
    draw_surface(a, polys, colours, CYL_VIEW, lw=0.5)
    draw_edges(a, m["edges"], CYL_VIEW, hidden_from=seen)
    vertex_marks(a, coarse, CYL_VIEW, seen, size=1.6)
    finish(a)
    a.legend(handles=[Patch(facecolor=style.CATEGORY[f], label=FACE_NAMES[f]) for f in (0, 2)] +
             [Line2D([], [], color=DIMS[d][0], marker=DIMS[d][1], ls="", markersize=6 if d < 2 else 8,
                     label="vertex " + DIMS[d][2]) for d in (0, 1, 2)],
             loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=9)
    a.set_title("cells on faces, vertices on nodes, edges, faces", fontsize=10, loc="left")
    a.text(0.0, 1.06, "a", transform=a.transAxes, fontsize=12, fontweight="bold")
    ranks = sorted({c["rank"] for c in coarse["cells"]})
    polys, colours = cells_and_colours(coarse, lambda c: RANKS[c["rank"] % len(RANKS)])
    draw_surface(b, polys, colours, CYL_VIEW, lw=0.5)
    draw_edges(b, m["edges"], CYL_VIEW, hidden_from=seen)
    finish(b)
    b.legend(handles=[Patch(facecolor=RANKS[r % len(RANKS)], label=f"rank {r}") for r in ranks],
             loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False, fontsize=9)
    b.set_title(f"owned by {len(ranks)} ranks: the same classification as on one", fontsize=10, loc="left")
    b.text(0.0, 1.06, "b", transform=b.transAxes, fontsize=12, fontweight="bold")
    save_png(fig, path)


@figure("geom-complete-snap", ["geomcylinder"], "png")
def geom_complete_snap(data, path):
    p = parts(data / "geomcylinder")
    m = load_json(data / "geomcylinder" / "model.json")
    # Seen from above: the top cap's rim, a sector from 0 to 50 degrees.
    lo_x, hi_x, lo_y, hi_y = 0.88, 1.56, -0.06, 1.2
    panels = [("by_coordinates", "classify by coordinates:\nchord points land on the cap"),
              ("completed", "complete from cells:\nthey are the rim's"),
              ("snapped", "snap: on the circle\n(moved up to {:.3f})".format(m["max_move"]))]
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 4.4), gridspec_kw={"wspace": 0.08})
    for k, (ax, (key, title)) in enumerate(zip(axes, panels)):
        mesh = p[key]
        top = [c for c in mesh["cells"] if c["face"] == 2]
        polys = [[(q[0], q[1]) for q in c["corners"]] for c in top]
        ax.add_collection(PolyCollection(polys, facecolors=style.CATEGORY[2] + "55", edgecolors="#333333",
                                         linewidths=0.6, zorder=1))
        t = [i * math.pi / 2 / 200 for i in range(201)]
        ax.plot([1.5 * math.cos(s) for s in t], [1.5 * math.sin(s) for s in t], color="#000000", lw=1.0, ls=":",
                zorder=2)
        for d in (2, 1, 0):
            colour, marker, label = DIMS[d]
            pts = [v for v in mesh["vertices"] if v[3] == d and abs(v[2] - 2.0) < 1e-9 and
                   lo_x <= v[0] <= hi_x and lo_y <= v[1] <= hi_y]
            ax.scatter([v[0] for v in pts], [v[1] for v in pts], s=34 if d < 2 else 22, c=colour, marker=marker,
                       linewidths=0, zorder=5 - d, label=f"vertex {label}")
        ax.set_xlim(lo_x, hi_x)
        ax.set_ylim(lo_y, hi_y)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, loc="left")
        ax.text(-0.04, 1.0, "abc"[k], transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom",
                ha="right")
    handles = [Line2D([], [], color=DIMS[d][0], marker=DIMS[d][1], ls="", markersize=6 if d < 2 else 8,
                      label="vertex " + DIMS[d][2]) for d in (0, 1, 2)]
    handles.append(Line2D([], [], color="#000000", ls=":", lw=1.0, label="the model's circle"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    save_png(fig, path)


KIND_COLOURS = {"plane": "#BBBBBB", "cylinder": style.OKABE_ITO[2], "cone": style.OKABE_ITO[1],
                "torus": style.OKABE_ITO[3], "B-spline": style.OKABE_ITO[7], "sphere": style.OKABE_ITO[5],
                "revolution": style.OKABE_ITO[4], "extrusion": style.OKABE_ITO[6], "other": "#666666"}


@figure("geom-egads-models", ["geomegads"], "png")
def geom_egads_models(data, path):
    p = parts(data / "geomegads")
    m = load_json(data / "geomegads" / "model.json")
    views = {"Nozzle_example": Camera((0.9, -1.0, 0.55)), "complex": Camera((0.35, -0.6, 1.0))}
    titles = {"Nozzle_example": "nozzle: {} faces, {} edges", "complex": "part: {} faces, {} edges"}
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6), gridspec_kw={"wspace": 0.06})
    used = set()
    for k, (ax, name) in enumerate(zip(axes, ("Nozzle_example", "complex"))):
        cam = views[name]
        kinds = m[name]["face_kinds"]
        mesh = p[name]["snapped"]
        used |= {kinds[c["face"]] for c in mesh["cells"]}
        polys, colours = cells_and_colours(mesh, lambda c: KIND_COLOURS[kinds[c["face"]]])
        dense = len(polys) > 30000
        items = draw_surface(ax, polys, colours, cam, cull=False, two_sided=True,
                             edge=None if dense else "#555555", lw=0.1)
        # The model's edges where no triangle hides them.
        tris2d = [[cam(q) for q in poly] for poly in polys]
        depths = [[cam.depth(q) for q in poly] for poly in polys]
        xs = [q[0] for t in tris2d for q in t]
        ys = [q[1] for t in tris2d for q in t]
        pad = 0.01 * max(max(xs) - min(xs), max(ys) - min(ys))
        zbuf, frame = depth_buffer(tris2d, depths, (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad))
        visible_edges(ax, m[name]["edges"], cam, zbuf, frame, slack=0.004 * m[name]["size"], lw=0.6 if dense else 0.9)
        finish(ax, 0.03)
        if name == "Nozzle_example":
            # The throat, where the cone, the torus and the cylinder meet, enlarged.
            small = [t for t, c in zip(tris2d, mesh["cells"]) if kinds[c["face"]] not in ("plane", "B-spline")]
            sx = [q[0] for t in small for q in t]
            sy = [q[1] for t in small for q in t]
            cx, cy, half = (min(sx) + max(sx)) / 2, (min(sy) + max(sy)) / 2, 0.55 * max(max(sx) - min(sx),
                                                                                     max(sy) - min(sy))
            inset = ax.inset_axes([0.6, -0.08, 0.42, 0.42])
            inset.add_collection(PolyCollection([i[1] for i in items], facecolors=[i[2] for i in items],
                                                edgecolors="#555555", linewidths=0.15))
            visible_edges(inset, m[name]["edges"], cam, zbuf, frame, slack=0.004 * m[name]["size"], lw=0.9)
            inset.set_xlim(cx - half, cx + half)
            inset.set_ylim(cy - half, cy + half)
            inset.set_aspect("equal")
            inset.set_xticks([])
            inset.set_yticks([])
            ax.indicate_inset_zoom(inset, edgecolor="#4D4D4D", linewidth=0.8)
        nf, ne = len(kinds), len(m[name]["edges"])
        ax.set_title(titles[name].format(nf, ne) + f"; {len(polys)} triangles", fontsize=10, loc="left")
        ax.text(-0.03, 1.0, "ab"[k], transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right",
                va="bottom")
    order = [k for k in KIND_COLOURS if k in used]
    fig.legend(handles=[Patch(facecolor=KIND_COLOURS[k], edgecolor="#555555", label=k) for k in order] +
               [Line2D([], [], color="#000000", lw=0.9, label="model edge")],
               loc="lower center", ncol=len(order) + 1, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    save_png(fig, path, dpi=170)


@figure("geom-egads-agreement", ["geomegads"], "svg")
def geom_egads_agreement(data, path):
    a = load_json(data / "geomegads" / "agreement.json")
    names = list(a)
    short = {"box": "box", "cylinder": "cylinder", "cylinder_example": "cylinder 2", "sphere_example": "sphere",
             "cone_example": "cone", "Nozzle_example": "nozzle", "complex": "64-face part",
             "multisolids_v2": "4 solids", "sphere_and_nozzle_tryB": "sphere + nozzle"}
    floor = 1e-19
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    style.matplotlib.rcParams["svg.hashsalt"] = "soma"
    zeros = 0
    for i, name in enumerate(names):
        for key, marker, colour, dx in (("faces", "o", style.OKABE_ITO[5], -0.15), ("edges", "^", style.OKABE_ITO[6],
                                                                                     0.15)):
            vals = a[name][key]
            pos = [v for v in vals if v > 0]
            zero = len(vals) - len(pos)
            zeros += zero
            xs = [i + dx + 0.18 * (((j * 0.6180339887) % 1.0) - 0.5) for j in range(len(pos))]
            ax.scatter(xs, pos, s=10, marker=marker, facecolors=colour, edgecolors="none", alpha=0.75)
            if zero:
                ax.scatter([i + dx], [floor], s=22, marker=marker, facecolors="none", edgecolors=colour, lw=0.9)
                ax.text(i + dx, floor / 2.2, str(zero), ha="center", va="top", fontsize=7, color="#4D4D4D")
    ax.set_yscale("log")
    ax.set_ylim(floor / 30, 1e-7)
    ax.axhline(1e-11, color="#4D4D4D", lw=0.8, ls="--")
    ax.text(len(names) - 0.5, 1.25e-11, "test bound", ha="right", va="bottom", fontsize=8, color="#4D4D4D")
    eps = 2.220446049250313e-16
    ax.axhline(eps, color="#4D4D4D", lw=0.8, ls=":")
    ax.text(len(names) - 0.5, eps * 1.25, "double epsilon", ha="right", va="bottom", fontsize=8, color="#4D4D4D")
    ticks = [floor, 1e-17, 1e-15, 1e-13, 1e-11, 1e-9, 1e-7]
    ax.set_yticks(ticks, ["0 (exact)", "10⁻¹⁷", "10⁻¹⁵", "10⁻¹³", "10⁻¹¹", "10⁻⁹", "10⁻⁷"])
    ax.minorticks_off()
    ax.set_xticks(range(len(names)), [short.get(n, n) for n in names], rotation=30, ha="right", fontsize=8)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel("largest relative difference\nper face or edge")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=style.OKABE_ITO[5], label="face: point and 5 derivatives"),
                       Line2D([], [], marker="^", ls="", color=style.OKABE_ITO[6], label="edge: point and 2 derivatives"),
                       Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="#4D4D4D",
                              label="open, with a count: entities that agree to the bit")],
              loc="upper left", frameon=False, fontsize=8)
    ax.set_title("SOMA's evaluators against EGADSlite's, on 9 CAD models", fontsize=10, loc="left")
    style.save_svg(fig, path)
