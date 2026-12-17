"""Build the full backyard scene, save backyard.blend, and render the cameras.

Usage (Blender 5.3 bpy module):
  python build.py [--cams deck,patio,back,lawn,plan] [--res 1600x1200] [--samples 128]
                  [--dusk] [--lite] [--no-render] [--out renders]
"""
import argparse
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

import yard as Y  # noqa: E402


def try_import(name):
    try:
        return __import__(name)
    except Exception as e:  # a module still being written must not stop the build
        print(f"[build] {name} unavailable: {e}")
        return None


plants = try_import("plants")
rocks = try_import("rocks")
props = try_import("props")
import design  # noqa: E402


def zone_at(x, y):
    z = Y.zones(np.array([x]), np.array([y]))
    return {k: (v[0] if hasattr(v, "__len__") else v) for k, v in z.items()}


# ----------------------------------------------------------------------------- instancing library
LIB = {}


def lib_collection():
    lib = bpy.data.collections.get("lib")
    if not lib:
        lib = bpy.data.collections.new("lib")
        bpy.context.scene.collection.children.link(lib)
        bpy.context.view_layer.layer_collection.children["lib"].exclude = True
    return lib


def _move_tree(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)
    for ch in obj.children:
        _move_tree(ch, coll)


def variant(kind, maker, size, seed):
    """Build a plant once per (kind, size bucket, seed) and return its collection."""
    key = (kind, round(size, 1), seed)
    if key in LIB:
        return LIB[key]
    t = time.time()
    obj = maker(kind, size, seed)
    c = bpy.data.collections.new(f"lib_{kind}_{key[1]}_{seed}")
    lib_collection().children.link(c)
    _move_tree(obj, c)
    obj.location = (0, 0, 0)
    LIB[key] = c
    print(f"[build] made {kind} {size:.1f} m seed {seed} in {time.time() - t:.1f}s")
    return c


def instance(coll, loc, rot=0.0, scale=1.0, parent_coll=None, name="inst"):
    e = bpy.data.objects.new(name, None)
    e.instance_type = "COLLECTION"
    e.instance_collection = coll
    e.location = loc
    e.rotation_euler = (0, 0, rot)
    e.scale = (scale, scale, scale)
    (parent_coll or bpy.context.scene.collection).objects.link(e)
    return e


# ----------------------------------------------------------------------------- planting plan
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


def planting_plan(path_pts, seed=11):
    """Return [(kind, x, y, size, is_tree)] for the designed beds."""
    rng = random.Random(seed)
    W, D = Y.W, Y.D
    plan = []
    # designed trees
    plan += [
        ("river_birch", Y.RAIN[0] - 0.4, Y.RAIN[1] + 1.1, 8.5, True),
        ("japanese_maple", Y.HX0 + 0.9, 5.4, 3.0, True),
        ("japanese_maple", W - 2.6, Y.FIRE[1] - 2.9, 3.4, True),
        ("dogwood", W * 0.60, D - 0.95, 5.0, True),
        ("dogwood", W * 0.13, D - 0.9, 4.5, True),
    ]
    blocked = [(p[0], p[1], 0.55) for p in path_pts]
    blocked += [(Y.FIRE[0], Y.FIRE[1], Y.FIRE[2] + 0.5), (Y.BENCH[0], Y.BENCH[1], 1.1),
                (W - 6.9, 6.2, 1.0), (W - 8.4, 2.6, 1.2)]
    blocked += [(t[1], t[2], 0.9) for t in plan]
    pts = poisson(0.3, W - 0.3, 0.3, D - 0.3, 0.95, seed)
    for x, y in pts:
        if any((x - bx) ** 2 + (y - by) ** 2 < br * br for bx, by, br in blocked):
            continue
        if x > Y.PX0 - 2.2 and x < Y.PX1 + 2.4 and y < Y.PY1 + 1.5:
            continue  # under porch, stairs, landing, planter
        if x < 0.35 or x > W - 0.35 or y > D - 0.35:
            continue
        if y < 1.6 and (x < Y.HX0 or x > Y.HX1):
            continue  # side corridors stay walkable
        z = zone_at(x, y)
        if z["bed"] < 0.5:
            continue
        bank = (z["creek_dist"] - z["creek_hw"]) < 0.75
        dr = math.hypot(x - Y.RAIN[0], y - Y.RAIN[1]) - Y.RAIN[2]
        r = rng.random()
        if dr < 1.3:
            kind = ["switchgrass", "sweetspire", "inkberry", "forest_grass"][int(r * 4)]
        elif bank:
            kind = ["forest_grass", "liriope", "fern", "hosta", "forest_grass"][int(r * 5)]
        elif y > D - 2.6:
            kind = ["oakleaf_hydrangea", "inkberry", "sweetspire", "fern", "azalea", "oakleaf_hydrangea"][int(r * 6)]
        elif x > W * 0.66:
            kind = ["hosta", "fern", "hydrangea_ball", "azalea", "fern", "forest_grass"][int(r * 6)]
        elif x < 2.6:
            kind = ["inkberry", "oakleaf_hydrangea", "fern"][int(r * 3)]
        elif y < 7.5:
            kind = ["boxwood", "hydrangea_ball", "liriope", "boxwood"][int(r * 4)]
        else:
            kind = ["liriope", "fern", "forest_grass"][int(r * 3)]
        size = SIZES[kind] * rng.uniform(0.8, 1.15)
        plan.append((kind, x, y, size, False))
    return plan


SIZES = {"oakleaf_hydrangea": 1.5, "hydrangea_ball": 1.1, "boxwood": 0.8, "inkberry": 1.4, "azalea": 0.95,
         "sweetspire": 1.0, "hosta": 0.42, "fern": 0.62, "forest_grass": 0.42, "switchgrass": 1.3, "liriope": 0.32}


def woods_plan(seed=5):
    rng = random.Random(seed)
    W, D = Y.W, Y.D
    out = [("oak", W + 1.6, 9.5, 21.0, True), ("pine", W - 8.4, 2.6, 13.0, True), ("maple", -6.5, 11.0, 10.0, True),
           ("pine", W + 3.0, 8.0, 22.0, True), ("oak", -9.0, D + 2.0, 19.0, True)]
    for x, y in poisson(-14, W + 14, D + 1.6, D + 30, 4.2, seed):
        r = rng.random()
        kind = "oak" if r < 0.45 else ("pine" if r < 0.75 else "maple")
        h = {"oak": 19, "pine": 22, "maple": 13}[kind] * rng.uniform(0.8, 1.2)
        out.append((kind, x, y, h, True))
    for x, y in poisson(-40, -2.5, 3.5, D + 1.5, 7.5, seed + 2):      # neighbor yards on the green side
        kind = ["maple", "oak", "pine", "dogwood"][rng.randrange(4)]
        out.append((kind, x, y, {"oak": 17, "pine": 20, "maple": 10, "dogwood": 5}[kind] * rng.uniform(0.8, 1.2), True))
    for x, y in poisson(-45, W + 45, D + 30, D + 58, 6.0, seed + 3):  # distant tree line closes the horizon
        kind = "oak" if rng.random() < 0.55 else "pine"
        out.append((kind, x, y, {"oak": 20, "pine": 23}[kind] * rng.uniform(0.85, 1.2), True))
    _deck_side_woods(seed, rng, W, D, out)
    return out


def understory_plan(seed=8):
    """Native understory in the woods beyond the fences so no bare ground shows."""
    rng = random.Random(seed)
    W, D = Y.W, Y.D
    out = []
    for x, y in poisson(-12, W + 12, D + 0.9, D + 24, 1.25, seed):
        kind = ["inkberry", "fern", "azalea", "fern", "sweetspire", "hydrangea_ball"][rng.randrange(6)]
        out.append((kind, x, y, design.PALETTE[kind][0] * rng.uniform(0.8, 1.3), False))
    return out


def _deck_side_woods(seed, rng, W, D, out):
    for x, y in poisson(W + 1.6, W + 14, -4, D + 1.5, 4.5, seed + 1):
        kind = "oak" if rng.random() < 0.6 else "pine"
        out.append((kind, x, y, {"oak": 18, "pine": 21}[kind] * rng.uniform(0.85, 1.15), True))
    return out


def surround_z(x, y):
    o = bpy.data.objects.get("surround")
    if o is None:
        return float(Y.ground_z(x, y))
    hit, loc, *_ = o.ray_cast(Vector((x, y, 200)), Vector((0, 0, -1)))
    return loc.z if hit else float(Y.ground_z(x, y))


def place_plants(lite=False):
    if not plants:
        return
    coll = bpy.data.collections.new("plants")
    bpy.context.scene.collection.children.link(coll)
    path_pts = Y.stepping_stone_spots(Y.STEPS) + Y.stepping_stone_spots(Y.GATE_A_PATH)
    designed = design.planting_plan(path_pts)
    print("[build] plant schedule ->", design.write_schedule(designed), f"({len(designed)} plants)")
    items = woods_plan() + understory_plan() + designed
    if lite:  # thin only the background woods; keep every designed plant
        items = [t for t in items if not t[4]] + [t for t in items if t[4]][::3]
    rng = random.Random(9)
    n_var = {True: 3, False: 3}
    for kind, x, y, size, is_tree in items:
        seed = rng.randrange(n_var[is_tree])
        base = design.PALETTE[kind][0] if kind in design.PALETTE else None
        bucket = base if not is_tree else max(3, round(size / 3) * 3)
        maker = plants.make_tree if is_tree else plants.make_shrub
        try:
            c = variant(kind, maker, bucket, seed)
        except Exception as e:
            print(f"[build] {kind} failed: {e}")
            continue
        inside_yard = 0 <= x <= Y.W and 0 <= y <= Y.D
        z = Y.terrain_z_at(x, y) if inside_yard else surround_z(x, y)
        s = size / bucket
        instance(c, (x, y, z - 0.03), rng.uniform(0, 6.283), s, coll, f"{'T_' if is_tree else ''}{kind}")


def ground_layers(terrain, surround, lite=False):
    if plants:
        try:
            try:  # Zeon zoysia: shade-tolerant fine turf suited to Buford, GA under oaks and pines
                plants.add_lawn(terrain, "lawn", density=200.0 if lite else 600.0, seed=1, grass_type="zoysia")
            except TypeError:
                plants.add_lawn(terrain, "lawn", density=200.0 if lite else 600.0, seed=1)
            plants.add_lawn(surround, "neighbor_lawn", density=60.0 if lite else 160.0, seed=2)
            plants.add_groundcover(terrain, "pine_straw", "pine_straw", 300.0 if lite else 900.0, 3)
            plants.add_groundcover(surround, "leaf_litter", "leaf_litter", 40.0 if lite else 140.0, 4)
        except Exception as e:
            print("[build] lawn/groundcover failed:", e)
    if rocks:
        try:
            rocks.add_cobble_fill(terrain, "creek", density=90.0 if lite else 200.0, seed=1)
        except Exception as e:
            print("[build] cobbles failed:", e)


def place_stones():
    if not rocks:
        return
    coll = bpy.data.collections.new("stones")
    bpy.context.scene.collection.children.link(coll)
    rng = random.Random(21)
    lib = lib_collection()

    def lib_obj(maker, seed, *a):
        key = (maker.__name__, seed)
        if key not in LIB:
            o = maker(seed, *a)
            c = bpy.data.collections.new(f"lib_{maker.__name__}_{seed}")
            lib.children.link(c)
            _move_tree(o, c)
            o.location = (0, 0, 0)
            LIB[key] = c
        return LIB[key]

    # stepping stones: patio to fire pit, gate A to fire pit, bridge over the creek to the bench
    bridge = [(Y.BENCH[0] + rng.uniform(-0.1, 0.1), y, rng.uniform(0, 3)) for y in np.arange(Y.D - 4.05, Y.D - 1.05, 0.6)]
    for x, y, a in Y.stepping_stone_spots(Y.STEPS) + Y.stepping_stone_spots(Y.GATE_A_PATH, seed=4) + bridge:
        c = lib_obj(rocks.make_flagstone, rng.randrange(8), 0.55, 0.06)
        instance(c, (x, y, Y.terrain_z_at(x, y) - 0.025), a, rng.uniform(0.9, 1.15), coll, "flagstone")
    # boulders in designed groups of three, sunk a third into grade
    for x, y, size in design.boulder_groups():
        c = lib_obj(rocks.make_boulder, rng.randrange(6), 0.7)
        instance(c, (x, y, Y.terrain_z_at(x, y) - size * 0.33), rng.uniform(0, 6.28), size / 0.7, coll, "boulder")


def lawn_edging():
    """3/16 in black steel edging, 1/2 in proud of grade, along every lawn-to-bed edge."""
    import bmesh
    bm = bmesh.new()
    for run in design.lawn_edging_segments():
        for a, b in zip(run[:-1], run[1:]):
            za, zb = Y.terrain_z_at(*a), Y.terrain_z_at(*b)
            Y.beam(bm, (a[0], a[1], za - 0.035), (b[0], b[1], zb - 0.035), 0.005, 0.1, 0)
    return Y.finish(bm, "lawn_edging", [Y.mat("steel_black", (0.03, 0.03, 0.03), 0.4)])


def place_props(dusk):
    if not props:
        return
    coll = bpy.data.collections.new("props")
    bpy.context.scene.collection.children.link(coll)

    def put(o, loc, rot=0.0):
        root = o
        root.location = loc
        root.rotation_euler = (0, 0, rot)
        for ob in [root] + list(root.children_recursive):
            for c in list(ob.users_collection):
                c.objects.unlink(ob)
            coll.objects.link(ob)
        return root

    def safe(fn, *a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:
            print(f"[build] prop {fn.__name__} failed: {e}")
            return None

    fx, fy, fr = Y.FIRE
    fz = Y._fire_level() + 0.02
    o = safe(props.make_fire_pit, lit=True)
    if o:
        put(o, (fx, fy, fz))
    for k, a in enumerate((0.3, 1.5, 2.6, 3.8, 5.1)):
        o = safe(props.make_adirondack_chair)
        if o:
            put(o, (fx + 1.65 * math.cos(a), fy + 1.65 * math.sin(a), fz), a - math.pi / 2)
    o = safe(props.make_dining_set, seats=6)
    if o:
        put(o, (Y.HX0 + 4.0, 2.5, 0.02), 0.0)
    # tall planters with clipped boxwood at the pergola's front posts
    if plants:
        pot = Y.own_mat("planter_charcoal", (0.05, 0.05, 0.055), 0.5)
        for px in (Y.HX0 + 1.6, Y.HX0 + 6.4):
            bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.32, depth=0.75, location=(px + 0.55, 4.4, 0.395))
            pt = bpy.context.object
            pt.data.materials.append(pot)
            pt.modifiers.new("bevel", "BEVEL").width = 0.015
            for c in list(pt.users_collection):
                c.objects.unlink(pt)
            coll.objects.link(pt)
            try:
                instance(variant("boxwood", plants.make_shrub, design.PALETTE["boxwood"][0], 0), (px + 0.55, 4.4, 0.72), 0, 0.85, coll, "boxwood_pot")
            except Exception as e:
                print("[build] pot boxwood failed:", e)
    o = safe(props.make_bench, length=1.5)
    if o:
        put(o, (Y.BENCH[0], Y.BENCH[1], Y.terrain_z_at(*Y.BENCH)), 0.0)
    o = safe(props.make_catch_basin)
    if o:
        p = Y.CREEK[3]
        put(o, (p[0], p[1], Y.terrain_z_at(*p) + 0.005))
    o = safe(props.make_popup_emitter)
    if o:
        p = Y.OUTLET[-1]
        put(o, (p[0], p[1], Y.terrain_z_at(*p) + 0.003))
    # path lights along the stepping-stone walk and patio edge, uplights on key trees
    for p in Y.STEPS[4::9]:
        q = (p[0] + 0.55, p[1] - 0.35)
        o = safe(props.make_path_light, lit=True)
        if o:
            put(o, (q[0], q[1], Y.terrain_z_at(*q)))
    for q in ((Y.W - 6.2, 5.6), (Y.RAIN[0] + 0.2, Y.RAIN[1] + 0.3), (Y.W * 0.6 + 0.6, Y.D - 0.6),
              (Y.W * 0.25, Y.D - 0.45), (Y.W * 0.45, Y.D - 0.45), (Y.W * 0.8, Y.D - 0.45)):
        o = safe(props.make_uplight, lit=True, power=500)
        if o:
            put(o, (q[0], q[1], Y.terrain_z_at(*q)), 0)
    # string lights under the porch front beam and across to the oak
    F = Y.FLOOR
    pts = [(Y.PX0 + 0.1, Y.PY1 - 0.1, F - 0.4), (Y.PX1 - 0.1, Y.PY1 - 0.1, F - 0.4)]
    o = safe(props.make_string_lights, pts, sag=0.12, spacing=0.5, lit=True)
    if o:
        put(o, o.location[:])
    pts = [(Y.FIRE[0] - 2.2, Y.FIRE[1] + 1.4, Y._fire_level() + 3.0), (Y.W - 6.7, 6.6, 3.4),
           (Y.FIRE[0] + 1.9, Y.FIRE[1] + 2.0, Y._fire_level() + 3.1)]
    o = safe(props.make_string_lights, pts, sag=0.45, spacing=0.6, lit=True)
    if o:
        put(o, o.location[:])
    if dusk:   # warm interior glow behind every window
        g = bpy.data.materials.get("glass_window")
        for n in (g.node_tree.nodes if g and g.use_nodes else []):
            if n.type == "BSDF_PRINCIPLED":
                n.inputs["Emission Color"].default_value = (1.0, 0.70, 0.40, 1.0)
                n.inputs["Emission Strength"].default_value = 2.5
    # light poles for the fire-pit string lights
    for p in (pts[0], pts[2]):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.05, depth=p[2] - Y._fire_level() + 0.1,
                                            location=(p[0], p[1], (p[2] + Y._fire_level()) / 2))
        post = bpy.context.object
        post.data.materials.append(Y.mat("steel_black", (0.03, 0.03, 0.03), 0.4))
        for c in list(post.users_collection):
            c.objects.unlink(post)
        coll.objects.link(post)


# ----------------------------------------------------------------------------- render setup
def render_setup(res, samples, dusk=False):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.015
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.max_bounces = 8
    cy.diffuse_bounces = 3
    cy.glossy_bounces = 3
    cy.transmission_bounces = 6
    cy.transparent_max_bounces = 24
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    cy.blur_glossy = 1.0
    cy.sample_clamp_indirect = 8.0
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.threads_mode = "AUTO"
    vs = sc.view_settings
    try:
        vs.view_transform = "AgX"
        vs.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    vs.exposure = 2.0 if dusk else 0.75


def plan_labels(cams):
    """Scale bar and dimension notes for the orthographic plan view (meters and feet)."""
    coll = bpy.data.collections.get("plan_overlay") or bpy.data.collections.new("plan_overlay")
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    m = bpy.data.materials.get("plan_ink") or bpy.data.materials.new("plan_ink")
    m.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1, 1, 1, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 3.0
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1, 1, 1, 1)
    z = 25.0
    items = []
    for i in range(0, int(Y.W / 0.3048 / 10) + 1):  # 10 ft ticks along the house line
        x = i * 10 * 0.3048
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, -0.9, z))
        o = bpy.context.object
        o.scale = (0.05, 0.5 if i % 5 == 0 else 0.3, 0.01)
        items.append(o)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(Y.W / 2, -1.15, z))
    o = bpy.context.object
    o.scale = (Y.W, 0.04, 0.01)
    items.append(o)
    labels = [(f"{Y.W / 0.3048:.0f} ft ({Y.W:.1f} m) fence to fence", (Y.W / 2 - 5.5, -2.2, z)),
              (f"{Y.D / 0.3048:.0f} ft ({Y.D:.1f} m) house to back fence", (Y.W + 0.4, Y.D / 2, z))]
    # design notes, placed on the plan at real positions
    labels += [
        ("DRY CREEK SWALE  4-7 ft wide, 10 in deep, river rock over\nfilter fabric, 4 in perforated drain in gravel below", (Y.W * 0.30, Y.D - 3.0, z)),
        ("RAIN GARDEN\n~100 sq ft, 14 in deep", (Y.RAIN[0] + 2.0, Y.RAIN[1] - 0.4, z)),
        ("OVERFLOW: 4 in solid pipe\nto pop-up emitter (front yard)", (2.3, 2.3, z)),
        ("INLET: existing catch basin", (Y.CREEK[3][0] - 6.2, Y.CREEK[3][1] - 1.5, z)),
        ("FIRE PIT TERRACE\n15 ft dia, leveled", (Y.FIRE[0] - 2.0, Y.FIRE[1] - 3.3, z)),
        ("LAWN  regraded, 1.5 % cross-slope\ntoward rain garden", (8.0, 11.0, z)),
        ("PAVER PATIO\nover existing slab", (Y.HX0 + 3.2, 4.9, z)),
        ("SHADE GARDEN\npine straw", (Y.W - 3.6, 4.0, z)),
    ]
    # flow arrows along the creek (water runs from the high deck-side corner to the rain garden)
    for i in range(4, len(Y.CREEK) - 4, 14):
        a, b = Vector((*Y.CREEK[i], z)), Vector((*Y.CREEK[i + 3], z))
        d = (b - a).normalized()
        n = Vector((-d.y, d.x, 0))
        me = bpy.data.meshes.new("arrow")
        tip = b + d * 0.35
        me.from_pydata([tip, b + n * 0.28, b - n * 0.28, a + n * 0.07, a - n * 0.07, b + n * 0.07, b - n * 0.07], [],
                       [(0, 1, 2), (3, 5, 6, 4)])
        o = bpy.data.objects.new("arrow", me)
        bpy.context.scene.collection.objects.link(o)
        items.append(o)
    for txt, loc in labels:
        bpy.ops.object.text_add(location=loc)
        t = bpy.context.object
        t.data.body = txt
        t.data.size = 0.7 if " ft (" in txt else 0.42
        if "house to back" in txt:
            t.rotation_euler = (0, 0, math.pi / 2)
        items.append(t)
    for o in items:
        o.data.materials.append(m)
        o.visible_shadow = False
        for c in list(o.users_collection):
            c.objects.unlink(o)
        coll.objects.link(o)
    return coll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default="deck,patio,back,lawn,plan")
    ap.add_argument("--res", default="1600x1200")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--dusk", action="store_true")
    ap.add_argument("--lite", action="store_true", help="fewer plants and blades for fast iteration")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--no-plants", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "renders"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    site = Y.build_all()
    Y.setup_world(dusk=a.dusk)
    if not a.no_plants:
        ground_layers(site["terrain"], site["surround"], a.lite)
        place_plants(a.lite)
    place_stones()
    lawn_edging()
    place_props(a.dusk)
    print(f"[build] scene built in {time.time() - t0:.0f}s")
    res = tuple(int(v) for v in a.res.split("x"))
    render_setup(res, a.samples, a.dusk)
    os.makedirs(a.out, exist_ok=True)
    blend = os.path.join(HERE, "backyard.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    print("[build] saved", blend)
    if a.no_render:
        return
    sc = bpy.context.scene
    overlay = None
    for name in a.cams.split(","):
        cam = site["cams"][name]
        sc.camera = cam
        if name == "plan":
            overlay = overlay or plan_labels(site["cams"])
            sc.render.resolution_x = res[0]
            sc.render.resolution_y = int(res[0] * (Y.D + 4.5) / (Y.W + 4.0))
            cam.data.ortho_scale = Y.W + 4.0
            cam.location = (Y.W / 2, Y.D / 2 - 1.2, 60)
        else:
            sc.render.resolution_x, sc.render.resolution_y = res
        if overlay:
            overlay.hide_render = name != "plan"
        for ob in bpy.data.objects:  # plan view shows the ground plan, not tree canopies
            if ob.name.startswith("T_"):
                ob.hide_render = name == "plan"
        sc.render.filepath = os.path.join(a.out, f"{name}{'_dusk' if a.dusk else ''}{a.tag}.png")
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[build] rendered {name} in {time.time() - t:.0f}s -> {sc.render.filepath}")


if __name__ == "__main__":
    main()
