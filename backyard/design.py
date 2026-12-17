"""Planting design: layered beds, drifts, focal trees, boulder groupings, lawn edging, plant schedule.

Design rules (what a landscape designer would do, and what this code enforces):
- Layering: evergreen backbone against the fence, flowering shrubs in the middle, one continuous
  low edger along every bed edge so the beds read as a single designed composition.
- Massing: each species is planted in drifts (Voronoi cells along the bed), never one-of-each.
- Repetition: a short palette repeated along the length of the yard creates rhythm.
- Focal points: specimen trees at the patio corner, the fire-pit entry, and flanking the bench.
- Boulders in odd-numbered groups (1 large, 1 medium, 1 small), sunk a third into grade.
- Steel edging along the lawn so the lawn reads as a clean shape.
"""
import math
import os
import random

import numpy as np

import yard as Y

HERE = os.path.dirname(os.path.abspath(__file__))

# kind: (height m, spacing m, botanical name, note)
PALETTE = {  # mature height (rendered at 3-5 years after install)
    "inkberry": (1.7, 1.3, "Ilex glabra 'Shamrock'", "evergreen screen, wet tolerant"),
    "oakleaf_hydrangea": (1.8, 1.5, "Hydrangea quercifolia 'Snow Queen'", "native, white panicles, fall color"),
    "azalea": (1.05, 1.0, "Rhododendron Encore 'Autumn Royalty'", "repeat-blooming magenta"),
    "sweetspire": (1.2, 1.0, "Itea virginica 'Henry's Garnet'", "native, wet tolerant, red fall color"),
    "hydrangea_ball": (1.3, 1.1, "Hydrangea arborescens 'Annabelle'", "native, white mopheads"),
    "boxwood": (0.9, 0.8, "Buxus 'Green Velvet'", "formal evergreen near the house"),
    "hosta": (0.5, 0.65, "Hosta 'Sum and Substance' / 'Halcyon'", "shade"),
    "fern": (0.7, 0.65, "Dryopteris erythrosora (autumn fern)", "evergreen fern"),
    "forest_grass": (0.45, 0.5, "Carex oshimensis 'Evergold'", "evergreen sedge, creek banks"),
    "switchgrass": (1.4, 0.8, "Panicum virgatum 'Shenandoah'", "rain garden, native"),
    "liriope": (0.35, 0.4, "Liriope muscari 'Big Blue'", "continuous bed edger"),
}
TREES = {
    "river_birch": ("Betula nigra 'Heritage'", "multi-stem, rain garden anchor"),
    "japanese_maple": ("Acer palmatum 'Bloodgood'", "focal specimen"),
    "dogwood": ("Cornus florida", "native understory, spring bloom"),
    "redbud": ("Cercis canadensis 'Forest Pansy'", "understory, spring bloom"),
    "cryptomeria": ("Cryptomeria japonica 'Yoshino'", "evergreen screen along back fence"),
    "holly": ("Ilex x 'Nellie R. Stevens'", "evergreen screen, deck-side fence"),
    "magnolia": ("Magnolia grandiflora 'Little Gem'", "evergreen screen toward green house"),
}

DRIFTS = {  # layer -> region -> species cycle (adjacent drifts alternate in this order)
    "back": {"default": ["inkberry", "oakleaf_hydrangea", "inkberry", "sweetspire"],
             "shade": ["inkberry", "azalea", "oakleaf_hydrangea", "azalea"]},
    "middle": {"default": ["oakleaf_hydrangea", "fern", "sweetspire", "fern"],
               "shade": ["hosta", "fern", "hydrangea_ball", "fern", "azalea", "hosta"],
               "house": ["boxwood", "hydrangea_ball", "boxwood"],
               "rain": ["switchgrass", "switchgrass", "sweetspire"]},
    "edge": {"lawn": ["liriope"], "creek": ["forest_grass", "fern", "forest_grass", "hosta"],
             "terrace": ["hosta", "fern"], "rain": ["forest_grass"]},
}


def _closed(line):
    return np.vstack([line, line[:1]])


def _edge_distances(px, py, path_pts):
    """Distance from each point to the nearest designed bed edge, and which edge it is."""
    dl, _ = Y.dist_polyline(px, py, _closed(Y.LAWN))
    z = Y.zones(px, py)
    dc = np.maximum(z["creek_dist"] - z["creek_hw"], 0)
    dpat, _ = Y.dist_polyline(px, py, _closed(Y.PATIO))
    dfire = np.abs(np.hypot(px - Y.FIRE[0], py - Y.FIRE[1]) - Y.FIRE[2])
    drain = np.abs(np.hypot(px - Y.RAIN[0], py - Y.RAIN[1]) - 0.9)
    dpath = np.full(px.shape, 9.0)
    for p in path_pts:
        dpath = np.minimum(dpath, np.hypot(px - p[0], py - p[1]) - 0.3)
    stack = np.stack([dl, dc, np.minimum(dpat, dpath), dfire, drain])
    return stack.min(0), stack.argmin(0), z


def _drift_ids(px, py, spacing, seed):
    rng = np.random.default_rng(seed)
    n = int(Y.W * Y.D / (spacing * spacing)) + 8
    cx = rng.uniform(-1, Y.W + 1, n)
    cy = rng.uniform(-1, Y.D + 1, n)
    order = np.argsort(cx + 0.3 * cy)  # number drifts along the yard so the cycle reads as rhythm
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    d = (px[:, None] - cx[None]) ** 2 + (py[:, None] - cy[None]) ** 2
    return rank[d.argmin(1)]


def screen_trees(existing, inset=0.95):
    """Evergreen screen planted in rhythm along the fences, skipping spots taken by focal trees."""
    W, D = Y.W, Y.D
    runs = [  # (start, end, species cycle, spacing, height)
        ((2.2, D - inset), (W - 1.5, D - inset), ["cryptomeria", "magnolia", "cryptomeria", "holly"], 2.5, 8.5),
        ((W - inset, D - 2.0), (W - inset, 3.0), ["holly", "cryptomeria"], 3.4, 7.0),
        ((inset, D - 2.2), (inset, 2.6), ["magnolia", "magnolia", "cryptomeria"], 3.2, 6.5),
    ]
    out = []
    for (x0, y0), (x1, y1), cyc, sp, h in runs:
        L = math.hypot(x1 - x0, y1 - y0)
        n = int(L / sp) + 1
        for k in range(n):
            t = k / max(n - 1, 1)
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            if any(math.hypot(x - e[1], y - e[2]) < 1.8 for e in existing + out):
                continue
            if math.hypot(x - Y.BENCH[0], y - Y.BENCH[1]) < 1.6 or math.hypot(x - (W + 1.6), y - 9.5) < 1:
                continue
            out.append((cyc[k % len(cyc)], x, y, h * (0.92 + 0.16 * ((k * 7) % 5) / 4), True))
    return out


def planting_plan(path_pts, seed=11):
    """Return [(kind, x, y, size, is_tree)]."""
    rng = random.Random(seed)
    W, D = Y.W, Y.D
    fx, fy, fr = Y.FIRE
    trees = [
        ("river_birch", Y.RAIN[0] - 0.75, Y.RAIN[1] + 0.95, 8.5, True),
        ("japanese_maple", Y.HX0 + 1.0, 5.55, 3.0, True),                      # patio corner focal
        ("japanese_maple", fx - fr - 0.95, fy + 1.25, 3.4, True),            # fire terrace entry
        ("dogwood", Y.BENCH[0] + 1.75, D - 1.0, 5.0, True),                  # frames the bench nook
        ("dogwood", W * 0.72, D - 1.0, 4.6, True),
        ("redbud", W * 0.50, D - 1.15, 5.5, True),
        ("redbud", 1.6, D - 6.8, 5.0, True),
        ("japanese_maple", W - 1.6, 4.2, 3.2, True),                        # shade garden focal from the landing
        ("japanese_maple", 18.6, 10.4, 2.6, True),                           # peninsula bed specimen, kept low under the deck view
    ]
    trees += screen_trees(trees)
    blocked = [(p[0], p[1], 0.5) for p in path_pts]
    blocked += [(Y.BENCH[0], Y.BENCH[1], 1.0), (W + 1.6, 9.5, 0.1), (W - 8.4, 2.6, 1.3)]
    blocked += [(t[1], t[2], {"river_birch": 0.7, "cryptomeria": 1.1, "holly": 1.0, "magnolia": 1.2}.get(t[0], 0.9)) for t in trees]

    cand = np.array(poisson(0.3, W - 0.3, 0.3, D - 0.3, 0.2, seed))
    px, py = cand[:, 0], cand[:, 1]
    de, which, z = _edge_distances(px, py, path_pts)
    dfence = np.minimum(np.minimum(px, W - px), D - py)
    ok = (z["bed"] > 0.5) & (dfence > 0.4)
    ok &= ~((px > Y.PX0 - 2.3) & (px < Y.PX1 + 2.4) & (py < Y.PY1 + 1.5))     # porch, stairs, planter
    ok &= ~((py < 1.7) & ((px < Y.HX0) | (px > Y.HX1)))                        # side corridors stay open
    for bx, by, br in blocked:
        ok &= np.hypot(px - bx, py - by) > br
    rain_r = np.hypot(px - Y.RAIN[0], py - Y.RAIN[1])
    shade = (px > W * 0.64) | (py > D - 2.4)
    ids = {L: _drift_ids(px, py, s, seed + k) for k, (L, s) in enumerate((("back", 4.2), ("middle", 3.0), ("edge", 2.4)))}

    layer = np.where(de < 0.75, "edge", np.where(dfence < 1.9, "back", "middle"))
    accepted = []  # (x, y, spacing)
    plan = list(trees)
    # place big plants first so small ones fill around them
    pri = {"edge": 0, "back": 1, "middle": 2}   # edger ribbon first so it stays continuous
    order = sorted(np.nonzero(ok)[0], key=lambda i: (pri[layer[i]], rng.random()))
    grid = {}

    def free(x, y, sp):
        gx, gy = int(x / 1.0), int(y / 1.0)
        for i in range(gx - 2, gx + 3):
            for j in range(gy - 2, gy + 3):
                for (qx, qy, qs) in grid.get((i, j), ()):
                    if (qx - x) ** 2 + (qy - y) ** 2 < (0.36 * (sp + qs)) ** 2:  # random packing runs ~1.2x loose
                        return False
        return True

    for i in order:
        x, y, L = float(px[i]), float(py[i]), layer[i]
        if L == "edge":
            if de[i] < 0.16:
                continue
            region = ("lawn", "creek", "terrace", "terrace", "rain")[which[i]]
            if rain_r[i] < Y.RAIN[2] + 0.3:
                region = "rain"
            if region == "lawn" and shade[i]:
                region = "lawn"  # one edger everywhere along the lawn: unity
        elif L == "back":
            region = "shade" if shade[i] or x > W * 0.6 else "default"
        else:
            if rain_r[i] < Y.RAIN[2] + 0.2:
                region = "rain"
            elif y < 7.6 and x < Y.PX0:
                region = "house"
            elif shade[i]:
                region = "shade"
            else:
                region = "default"
        cyc = DRIFTS[L][region]
        kind = cyc[ids[L][i] % len(cyc)]
        h, sp, *_ = PALETTE[kind]
        if not free(x, y, sp):
            continue
        grid.setdefault((int(x), int(y)), []).append((x, y, sp))
        plan.append((kind, x, y, h * rng.uniform(0.88, 1.12), False))
    # underplanting: fill every remaining gap with low groundcover drifts so no bare mulch shows
    fill_ids = _drift_ids(px, py, 2.0, seed + 9)
    for i in order:
        x, y = float(px[i]), float(py[i])
        cyc = (["fern", "hosta", "fern"] if shade[i] else ["liriope", "forest_grass", "liriope"])
        if rain_r[i] < Y.RAIN[2] + 0.2:
            cyc = ["forest_grass"]
        kind = cyc[fill_ids[i] % len(cyc)]
        h, sp, *_ = PALETTE[kind]
        if not free(x, y, sp * 0.9):
            continue
        grid.setdefault((int(x), int(y)), []).append((x, y, sp * 0.9))
        plan.append((kind, x, y, h * rng.uniform(0.85, 1.1), False))
    return plan


def poisson(x0, x1, y0, y1, r, seed, tries=30):
    rng = random.Random(seed)
    pts = []
    cell = r / math.sqrt(2)
    grid = {}
    active = []

    def ok(p):
        gx, gy = int(p[0] / cell), int(p[1] / cell)
        for i in range(gx - 2, gx + 3):
            for j in range(gy - 2, gy + 3):
                q = grid.get((i, j))
                if q and (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < r * r:
                    return False
        return True

    p = (rng.uniform(x0, x1), rng.uniform(y0, y1))
    pts.append(p)
    active.append(p)
    grid[(int(p[0] / cell), int(p[1] / cell))] = p
    while active:
        a = active[rng.randrange(len(active))]
        for _ in range(tries):
            ang = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(r, 2 * r)
            q = (a[0] + d * math.cos(ang), a[1] + d * math.sin(ang))
            if x0 <= q[0] <= x1 and y0 <= q[1] <= y1 and ok(q):
                pts.append(q)
                active.append(q)
                grid[(int(q[0] / cell), int(q[1] / cell))] = q
                break
        else:
            active.remove(a)
    return pts


def boulder_groups(seed=21):
    """[(x, y, size)] in groups of three, placed at creek bends, the creek head and the rain-garden inlet."""
    rng = random.Random(seed)
    line = Y.CREEK
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    out = []
    for s_frac, side in ((0.03, -1), (0.21, 1), (0.47, -1), (0.66, 1), (0.84, -1), (0.97, 1)):
        s = s_frac * cum[-1]
        i = max(0, min(int(np.searchsorted(cum, s) - 1), len(seg) - 1))
        p = line[i] + (line[i + 1] - line[i]) * (s - cum[i]) / seg[i]
        d = (line[i + 1] - line[i]) / seg[i]
        n = np.array([-d[1], d[0]]) * side
        base = p + n * 0.95
        if math.hypot(base[0] - Y.BENCH[0], base[1] - (Y.D - 2.0)) < 1.5:
            base = base + d * 1.6
        big = rng.uniform(0.85, 1.0)
        out.append((float(base[0]), float(base[1]), big))
        out.append((float(base[0] + d[0] * 0.85 + n[0] * 0.15), float(base[1] + d[1] * 0.85 + n[1] * 0.15), big * 0.62))
        out.append((float(base[0] - d[0] * 0.7 + n[0] * 0.35), float(base[1] - d[1] * 0.7 + n[1] * 0.35), big * 0.42))
    # fire terrace entry accent (pair + one)
    fx, fy, fr = Y.FIRE
    for dx, dy, s in ((-fr - 0.5, -0.7, 0.7), (-fr - 0.3, -1.35, 0.45), (-fr - 1.0, -1.1, 0.35)):
        out.append((fx + dx, fy + dy, s))
    return out


def lawn_edging_segments(step=0.12):
    """Polyline pieces of the lawn outline that border beds (not the patio)."""
    pts = Y._resample(Y.LAWN, step, closed=True)
    z = Y.zones(pts[:, 0], pts[:, 1])
    keep = ~z["patio"]
    runs, cur = [], []
    for p, k in zip(pts, keep):
        if k:
            cur.append(p)
        elif cur:
            runs.append(np.array(cur))
            cur = []
    if cur:
        if runs and keep[0]:
            runs[0] = np.vstack([np.array(cur), runs[0]])
        else:
            runs.append(np.array(cur))
    return [r for r in runs if len(r) > 2]


def write_schedule(plan, path=os.path.join(HERE, "PLANT_SCHEDULE.md")):
    from collections import Counter
    c = Counter(k for k, *_ in plan)
    lines = ["# Plant schedule", "", "Generated by `build.py` from the layout in `design.py`. Counts match the 3D model.", "",
             "| Plant | Botanical name | Qty | Mature height | Spacing | Role |", "|---|---|---|---|---|---|"]
    for k, (h, sp, bot, note) in PALETTE.items():
        if c.get(k):
            lines.append(f"| {k.replace('_', ' ')} | {bot} | {c[k]} | {h / 0.3048:.1f} ft | {sp / 0.3048:.1f} ft | {note} |")
    for k, (bot, note) in TREES.items():
        if c.get(k):
            lines.append(f"| {k.replace('_', ' ')} | {bot} | {c[k]} | tree | | {note} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path
