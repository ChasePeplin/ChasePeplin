"""Procedural PBR materials for the backyard scene (Blender 5.x, Cycles).

get(name) -> Material (created on first call, reused after). NAMES lists all names.

Coordinate conventions (everything in real metres, no UVs needed):
  * ground / pavement / mulch / gravel / concrete   -> world-space Position (x, y)
  * siding_*                                        -> world Z (laps align to world Z = 0)
  * fence, deck, brick_edging, cinder_block, roof,
    wood, rocks, teak, fire                         -> Object coordinates (unscaled local metres)
      fence_red_stain   : boards repeat along object X, vertical grain along Z, Z=0 at ground
      fence_red_stain_y : same but boards repeat along object Y
      deck_composite    : boards run along object X (seams in Y); deck_composite_y runs along Y
      roof_shingle      : author roof planes flat in local XY (courses along local Y), then rotate
      brick_edging/cinder_block: course length along object X or Y, vertical = Z
"""
import colorsys  # noqa: F401  (kept for callers tweaking colours)
import bpy

NAMES = [
    "soil_lawn", "red_clay", "mulch_pine_bark", "pine_straw", "gravel_pea",
    "river_rock", "granite_boulder", "flagstone", "paver_tumbled", "brick_edging",
    "fence_red_stain", "fence_red_stain_y", "fence_charcoal", "fence_charcoal_y", "steel_black", "deck_composite",
    "wood_pt_pine", "siding_greige", "siding_sage", "trim_white", "roof_shingle",
    "concrete_broom", "cinder_block", "glass_window", "screen_mesh", "water_still",
    "teak", "fire_glow", "deck_composite_y",
]


def _lin(c):
    """sRGB 0-255 -> linear float."""
    o = []
    for v in c[:3]:
        v = v / 255.0
        o.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return (*o, 1.0)


class _B:
    """Tiny node-graph builder."""

    def __init__(self, name):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        self.m = m
        self.nt = m.node_tree
        self.nt.nodes.clear()
        self.out = self.nt.nodes.new("ShaderNodeOutputMaterial")
        self.bsdf = self.nt.nodes.new("ShaderNodeBsdfPrincipled")
        self.nt.links.new(self.bsdf.outputs["BSDF"], self.out.inputs["Surface"])
        self._pos = self._obj = self._geo = self._oi = None

    # --- plumbing -----------------------------------------------------
    def n(self, t, ins=None, **props):
        node = self.nt.nodes.new(t)
        for k, v in props.items():
            setattr(node, k, v)
        for k, v in (ins or {}).items():
            self.setin(node.inputs[k], v)
        return node

    def setin(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif isinstance(v, (tuple, list)):
            if sock.type == "RGBA":
                sock.default_value = _lin(v)
            else:
                sock.default_value = tuple(v)
        else:
            sock.default_value = v

    @property
    def pos(self):
        if self._pos is None:
            self._pos = self.n("ShaderNodeNewGeometry").outputs["Position"]
        return self._pos

    @property
    def obj(self):
        if self._obj is None:
            self._obj = self.n("ShaderNodeTexCoord").outputs["Object"]
        return self._obj

    @property
    def rnd(self):
        if self._oi is None:
            self._oi = self.n("ShaderNodeObjectInfo").outputs["Random"]
        return self._oi

    @property
    def normal(self):
        return self.n("ShaderNodeNewGeometry").outputs["Normal"]

    def wall_uv(self):
        """Object-space (u, v) for coursed walls: u along the face (x or y by normal), v = z; top faces use (x, y)."""
        n = self.n("ShaderNodeTexCoord")
        x, y, z = self.sep(n.outputs["Object"])
        nx, ny, nz = self.sep(n.outputs["Normal"])
        ax = self.math("ABSOLUTE", nx)
        ay = self.math("ABSOLUTE", ny)
        top = self.math("GREATER_THAN", self.math("ABSOLUTE", nz), 0.7)
        uw = self.math("ADD", self.math("MULTIPLY", x, ay), self.math("MULTIPLY", y, ax))
        u = self.fmix(top, uw, x)
        v = self.fmix(top, z, y)
        return self.comb(u, v, 0.0)

    # --- ops -----------------------------------------------------------
    def map(self, vec, scale=(1, 1, 1), loc=(0, 0, 0), rot=(0, 0, 0)):
        return self.n("ShaderNodeMapping", {"Vector": vec, "Scale": scale, "Location": loc,
                                            "Rotation": rot}).outputs[0]

    def noise(self, vec, scale, detail=3.0, rough=0.5, dist=0.0, w=0.0, lac=2.0):
        return self.n("ShaderNodeTexNoise", {"Vector": vec, "Scale": scale, "Detail": detail,
                                             "Roughness": rough, "Distortion": dist, "Lacunarity": lac},
                      noise_dimensions="3D", noise_type="FBM", normalize=True).outputs["Factor"]

    def vor(self, vec, scale, out="Distance", feature="F1", rnd=1.0):
        n = self.n("ShaderNodeTexVoronoi", {"Vector": vec, "Scale": scale, "Randomness": rnd},
                   voronoi_dimensions="3D", feature=feature)
        return n.outputs[out]

    def ramp(self, fac, stops, interp="LINEAR"):
        n = self.n("ShaderNodeValToRGB", {"Fac": fac})
        n.color_ramp.interpolation = interp
        el = n.color_ramp.elements
        while len(el) < len(stops):
            el.new(0.5)
        for e, (p, c) in zip(el, stops):
            e.position = p
            e.color = _lin(c)
        return n.outputs["Color"]

    def fr(self, fac, stops):
        """float ramp: stops (pos, value) -> float socket."""
        n = self.n("ShaderNodeValToRGB", {"Fac": fac})
        el = n.color_ramp.elements
        while len(el) < len(stops):
            el.new(0.5)
        for e, (p, v) in zip(el, stops):
            e.position = p
            e.color = (v, v, v, 1)
        return self.sepc(n.outputs["Color"])[0]

    def sepc(self, col):
        n = self.n("ShaderNodeSeparateColor", {"Color": col})
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def sep(self, vec):
        n = self.n("ShaderNodeSeparateXYZ", {"Vector": vec})
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def comb(self, x, y, z):
        return self.n("ShaderNodeCombineXYZ", {"X": x, "Y": y, "Z": z}).outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.setin(n.inputs[0], fac)
        ia = [i for i in n.inputs if i.name == "A" and i.type == "RGBA"][0]
        ib = [i for i in n.inputs if i.name == "B" and i.type == "RGBA"][0]
        self.setin(ia, a)
        self.setin(ib, b)
        return [o for o in n.outputs if o.type == "RGBA"][0]

    def fmix(self, fac, a, b):
        n = self.n("ShaderNodeMix", data_type="FLOAT")
        self.setin(n.inputs[0], fac)
        ia = [i for i in n.inputs if i.name == "A" and i.type == "VALUE"][0]
        ib = [i for i in n.inputs if i.name == "B" and i.type == "VALUE"][0]
        self.setin(ia, a)
        self.setin(ib, b)
        return [o for o in n.outputs if o.type == "VALUE"][0]

    def vadd(self, a, b):
        return self.n("ShaderNodeVectorMath", {0: a, 1: b}, operation="ADD").outputs[0]

    def math(self, op, a, b=None, clamp=False):
        n = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.setin(n.inputs[0], a)
        if b is not None:
            self.setin(n.inputs[1], b)
        return n.outputs[0]

    def rng(self, v, a, b, c, d, clamp=True):
        n = self.n("ShaderNodeMapRange", {"Value": v, "From Min": a, "From Max": b,
                                          "To Min": c, "To Max": d}, clamp=clamp)
        return n.outputs["Result"]

    def bump(self, h, strength=1.0, dist=0.01, normal=None):
        ins = {"Height": h, "Strength": strength, "Distance": dist}
        if normal is not None:
            ins["Normal"] = normal
        return self.n("ShaderNodeBump", ins).outputs["Normal"]

    def white(self, w):
        return self.n("ShaderNodeTexWhiteNoise", {"W": w}, noise_dimensions="1D").outputs["Value"]

    def brick(self, vec, c1, c2, mortar, scale=1.0, msize=0.01, msmooth=0.0, bias=0.0,
              w=0.5, h=0.25, offset=0.5, freq=2, squash=1.0, sqfreq=2):
        n = self.n("ShaderNodeTexBrick",
                   {"Vector": vec, "Color1": c1, "Color2": c2, "Mortar": mortar, "Scale": scale,
                    "Mortar Size": msize, "Mortar Smooth": msmooth, "Bias": bias,
                    "Brick Width": w, "Row Height": h},
                   offset=offset, offset_frequency=freq, squash=squash, squash_frequency=sqfreq)
        return n.outputs["Color"], n.outputs["Factor"]

    def finish(self, base, rough=0.5, normal=None, **kw):
        b = self.bsdf
        self.setin(b.inputs["Base Color"], base)
        self.setin(b.inputs["Roughness"], rough)
        if normal is not None:
            self.nt.links.new(normal, b.inputs["Normal"])
        for k, v in kw.items():
            self.setin(b.inputs[k.replace("_", " ")], v)
        return self.m


# ---------------------------------------------------------------------------
# individual materials
# ---------------------------------------------------------------------------

def _soil_lawn(b):
    p = b.pos
    big = b.noise(p, 3.0, 4)
    mid = b.noise(p, 25.0, 4, 0.6)
    fine = b.noise(p, 250.0, 2)
    col = b.ramp(mid, [(0.3, (48, 34, 24)), (0.6, (72, 52, 36)), (0.85, (92, 68, 46))])
    green = b.ramp(big, [(0.35, (52, 66, 30)), (0.7, (40, 54, 24))])
    col = b.mix(b.rng(big, 0.35, 0.65, 0.0, 0.45), col, green)
    col = b.mix(b.rng(fine, 0.3, 0.7, 0.0, 0.25), col, (30, 22, 16))
    h = b.math("ADD", b.math("MULTIPLY", mid, 0.6), b.math("MULTIPLY", fine, 0.4))
    return b.finish(col, 0.92, b.bump(h, 0.6, 0.02))


def _red_clay(b):
    p = b.pos
    big = b.noise(p, 1.2, 4)
    mid = b.noise(p, 9.0, 5, 0.6)
    fine = b.noise(p, 180.0, 3)
    crumb = b.vor(p, 55.0, "Distance")
    # patchy crust cracks (only where the clay has dried)
    crack = b.vor(b.vadd(p, b.map(b.noise(p, 5.0, 2), (0.03, 0.03, 0.03))), 9.0, "Distance", "DISTANCE_TO_EDGE")
    dry = b.rng(b.noise(p, 1.5, 3), 0.5, 0.65, 0.0, 1.0)
    crackm = b.math("MULTIPLY", b.rng(crack, 0.0, 0.012, 1.0, 0.0), dry)
    # rills: wavy streaks that run along world Y (downhill)
    stretch = b.map(p, (22.0, 0.6, 1.0))
    warp = b.noise(p, 3.0, 3, 0.5, 0.4)
    rill = b.n("ShaderNodeTexWave", {"Vector": b.vadd(stretch, b.comb(b.math("MULTIPLY", warp, 6.0), 0, 0)),
                                       "Scale": 1.0, "Distortion": 3.0, "Detail": 4.0},
               wave_type="BANDS", bands_direction="X", wave_profile="SAW").outputs["Factor"]
    col = b.ramp(mid, [(0.25, (104, 52, 36)), (0.55, (136, 72, 48)), (0.8, (158, 92, 62))])
    col = b.mix(b.rng(big, 0.3, 0.7, 0.0, 0.6), col, (124, 62, 40))
    col = b.mix(b.rng(rill, 0.0, 1.0, 0.0, 0.22), col, (96, 40, 24))
    col = b.mix(b.rng(crumb, 0.15, 0.6, 0.3, 0.0), col, (104, 46, 28))
    col = b.mix(b.rng(fine, 0.4, 0.8, 0.0, 0.2), col, (200, 135, 96))   # dry pale grit
    col = b.mix(b.math("MULTIPLY", crackm, 0.5), col, (62, 26, 18))
    h = b.math("ADD", b.math("MULTIPLY", mid, 0.4),
               b.math("ADD", b.math("MULTIPLY", b.rng(crumb, 0.0, 0.7, 1.0, 0.0), 0.35),
                      b.math("ADD", b.math("MULTIPLY", rill, 0.3), b.math("MULTIPLY", crackm, -0.3))))
    h = b.math("ADD", h, b.math("MULTIPLY", fine, 0.15))
    return b.finish(col, 0.9, b.bump(h, 1.5, 0.03))

def _mulch(b):
    p = b.pos
    chips = []
    for sc, rot, seed in (((16, 42, 16), 0.6, 0), ((40, 15, 16), -0.9, 3), ((22, 55, 20), 2.1, 7)):
        v = b.map(p, sc, (seed, seed * 1.7, 0), (0, 0, rot))
        v = b.vadd(v, b.map(b.noise(p, 30.0, 2), (0.0, 0.0, 0.0)))
        d = b.vor(v, 1.0, "Distance")
        chips.append((b.rng(d, 0.0, 0.8, 1.0, 0.0), b.vor(v, 1.0, "Color")))
    fine = b.noise(p, 400.0, 3)
    big = b.noise(p, 6.0, 3)
    # stack three chip layers by max height
    h = b.math("MAXIMUM", b.math("MAXIMUM", chips[0][0], chips[1][0]), chips[2][0])
    r = b.sepc(chips[0][1])[0]
    r2 = b.sepc(chips[1][1])[0]
    base = b.ramp(b.math("ADD", b.math("MULTIPLY", r, 0.5), b.math("MULTIPLY", r2, 0.5)),
                  [(0.1, (38, 22, 14)), (0.5, (68, 40, 25)), (0.9, (100, 62, 38))])
    base = b.mix(b.rng(big, 0.3, 0.7, 0.0, 0.4), base, (52, 36, 26))
    ao = b.rng(h, 0.0, 0.5, 0.25, 1.0)
    col = b.mix(b.math("SUBTRACT", 1.0, ao), base, (22, 14, 10))
    hh = b.math("ADD", h, b.math("MULTIPLY", fine, 0.15))
    return b.finish(col, 0.9, b.bump(hh, 1.6, 0.05))


def _pine_straw(b):
    p = b.pos
    h = None
    for i, (rot, off) in enumerate(((0.3, 0), (1.5, 5), (-0.9, 11), (2.6, 17), (-2.0, 23))):
        v = b.map(p, (3.0, 420.0, 40.0), (off, off, 0), (0, 0, rot))
        n1 = b.noise(v, 1.0, 2, 0.6, 0.6)
        mask = b.noise(b.map(p, (1, 1, 1), (off, off, off)), 9.0, 2)
        mask = b.rng(mask, 0.42, 0.58, 0.0, 1.0)
        t = b.math("MULTIPLY", b.rng(n1, 0.3, 0.7, 0.0, 1.0), mask)
        h = t if h is None else b.math("ADD", h, t)
    h = b.math("MULTIPLY", h, 0.6)
    clump = b.noise(p, 14.0, 4)
    dark = b.noise(p, 40.0, 3)
    col = b.ramp(b.math("ADD", h, b.math("MULTIPLY", dark, 0.3)),
                 [(0.15, (62, 34, 20)), (0.4, (110, 62, 34)), (0.7, (148, 90, 48)), (1.0, (176, 118, 66))])
    col = b.mix(b.rng(clump, 0.35, 0.7, 0.0, 0.55), col, (72, 42, 26))
    return b.finish(col, 0.88, b.bump(b.math("ADD", h, b.math("MULTIPLY", clump, 0.25)), 1.4, 0.02))

def _gravel(b):
    p = b.pos
    warp = b.vadd(p, b.map(b.noise(p, 40.0, 2), (0.004, 0.004, 0.004)))
    d = b.vor(warp, 60.0, "Distance", rnd=1.0)
    e = b.vor(warp, 60.0, "Distance", "DISTANCE_TO_EDGE")
    r = b.sepc(b.vor(warp, 60.0, "Color"))
    tone = b.ramp(r[0], [(0.0, (112, 104, 94)), (0.3, (176, 158, 126)), (0.55, (208, 196, 170)),
                         (0.75, (150, 146, 140)), (1.0, (222, 216, 204))])
    # a second, smaller stone population
    d2 = b.vor(warp, 140.0, "Distance")
    r2 = b.sepc(b.vor(warp, 140.0, "Color"))[0]
    tone2 = b.ramp(r2, [(0.0, (120, 108, 94)), (0.5, (180, 165, 135)), (1.0, (205, 195, 175))])
    top = b.rng(e, 0.0, 0.06, 0.0, 1.0)
    h = b.math("MULTIPLY", b.rng(d, 0.0, 0.7, 1.0, 0.0), 1.0)
    h = b.math("ADD", h, b.math("MULTIPLY", b.rng(d2, 0, 0.7, 1, 0), 0.3))
    col = b.mix(0.28, tone, tone2)
    col = b.mix(b.math("SUBTRACT", 1.0, b.rng(e, 0.0, 0.035, 0.0, 1.0)), col, (36, 30, 24))
    col = b.mix(b.rng(b.noise(p, 20.0, 3), 0.4, 0.7, 0, 0.3), col, (95, 85, 70))
    return b.finish(col, 0.55, b.bump(h, 1.5, 0.015))


def _river_rock(b):
    # Per-object colour variation, local metres
    ro = b.rnd
    off = b.comb(b.math("MULTIPLY", ro, 31.0), b.math("MULTIPLY", ro, 17.0), b.math("MULTIPLY", ro, 7.0))
    p = b.vadd(b.obj, off)
    base = b.ramp(ro, [(0.0, (118, 110, 100)), (0.16, (168, 144, 106)), (0.32, (184, 166, 130)),
                       (0.48, (128, 126, 122)), (0.62, (92, 92, 92)), (0.78, (148, 110, 82)),
                       (0.9, (166, 160, 150)), (1.0, (140, 120, 98))])
    vn = b.noise(b.map(p, (9, 9, 9)), 1.0, 2, 0.5, 0.8)
    vein = b.rng(b.math("ABSOLUTE", b.math("SUBTRACT", vn, 0.5)), 0.0, 0.018, 1.0, 0.0)
    vein = b.math("MULTIPLY", vein, b.rng(ro, 0.55, 0.7, 0.0, 1.0))      # only some stones have quartz veins
    big = b.noise(p, 14.0, 4, 0.55)
    spec = b.noise(p, 400.0, 1)
    fine = b.noise(p, 70.0, 3)
    col = b.mix(b.rng(big, 0.35, 0.7, 0.0, 0.4), base, (84, 76, 68))
    col = b.mix(b.rng(fine, 0.4, 0.75, 0.0, 0.18), col, (205, 195, 180))
    col = b.mix(b.math("MULTIPLY", vein, 0.7), col, (224, 218, 206))
    col = b.mix(b.rng(spec, 0.5, 0.8, 0.0, 0.3), col, (52, 48, 44))
    dust = b.rng(b.noise(p, 5.0, 3), 0.5, 0.8, 0.0, 0.3)
    col = b.mix(dust, col, (126, 72, 48))       # red-clay dust staining
    h = b.math("ADD", b.noise(p, 90.0, 3), b.math("MULTIPLY", spec, 0.5))
    return b.finish(col, 0.58, b.bump(h, 0.45, 0.002))


def _granite(b):
    p = b.obj
    ro = b.rnd
    p = b.vadd(p, b.comb(b.math("MULTIPLY", ro, 23.0), 0.0, 0.0))
    z = b.sep(b.pos)[2]
    big = b.noise(p, 2.5, 4)
    grain = b.noise(p, 220.0, 2, 0.6)
    grain2 = b.vor(p, 140.0, "Color")
    gr = b.sepc(grain2)[0]
    base = b.ramp(big, [(0.3, (120, 116, 108)), (0.6, (150, 142, 128)), (0.85, (168, 150, 130))])
    spk = b.ramp(gr, [(0.0, (36, 35, 34)), (0.35, (36, 35, 34)), (0.36, (196, 188, 176)), (0.7, (196, 188, 176)),
                      (0.71, (170, 130, 112)), (1.0, (170, 130, 112))], "CONSTANT")
    col = b.mix(b.rng(grain, 0.4, 0.62, 0.0, 0.45), base, spk)
    # weathering stains toward the top, lichen patches
    lich_n = b.noise(p, 7.0, 5, 0.65)
    lich_m = b.rng(lich_n, 0.6, 0.68, 0.0, 1.0)
    up = b.rng(b.sep(b.normal)[2], 0.0, 0.8, 0.35, 1.0)
    lich_m = b.math("MULTIPLY", lich_m, up)
    lich_col = b.ramp(b.noise(p, 40.0, 3), [(0.3, (124, 138, 92)), (0.6, (164, 170, 130)), (0.85, (190, 140, 70))])
    col = b.mix(b.math("MULTIPLY", lich_m, 0.7), col, lich_col)
    dark = b.rng(b.noise(p, 3.0, 3, 0.5, 0.6), 0.55, 0.8, 0.0, 0.45)
    col = b.mix(dark, col, (58, 52, 46))
    h = b.math("ADD", b.math("MULTIPLY", b.noise(p, 25.0, 6, 0.65), 0.7), b.math("MULTIPLY", grain, 0.3))
    rough = b.rng(lich_m, 0.0, 1.0, 0.6, 0.95)
    return b.finish(col, rough, b.bump(h, 0.9, 0.01))


def _flagstone(b):
    ro = b.rnd
    off = b.comb(b.math("MULTIPLY", ro, 19.0), b.math("MULTIPLY", ro, 11.0), b.math("MULTIPLY", ro, 5.0))
    p = b.vadd(b.obj, off)
    tint = b.ramp(ro, [(0.0, (152, 128, 96)), (0.35, (128, 122, 112)), (0.65, (150, 112, 94)), (1.0, (160, 134, 100))])
    big = b.noise(p, 3.0, 4)
    bed = b.n("ShaderNodeTexWave", {"Vector": b.map(p, (0.6, 0.6, 22.0)), "Scale": 1.0, "Distortion": 5.0,
                                    "Detail": 3.0, "Detail Scale": 2.0}, wave_type="BANDS", bands_direction="Z").outputs["Factor"]
    fine = b.noise(p, 180.0, 3)
    grain = b.noise(p, 600.0, 1)
    col = b.mix(b.rng(big, 0.3, 0.7, 0.0, 0.55), tint, (146, 138, 128))
    col = b.mix(b.rng(bed, 0.2, 0.9, 0.0, 0.35), col, (124, 100, 86))
    stain = b.rng(b.noise(p, 6.0, 4), 0.55, 0.75, 0.0, 0.4)
    col = b.mix(stain, col, (96, 76, 60))
    col = b.mix(b.rng(grain, 0.5, 0.9, 0.0, 0.3), col, (210, 195, 172))
    h = b.math("ADD", b.math("MULTIPLY", b.noise(p, 20.0, 5, 0.6), 0.6), b.math("MULTIPLY", fine, 0.4))
    return b.finish(col, 0.85, b.bump(h, 1.6, 0.006))


def _paver(b):
    p = b.pos
    # two row patterns (ashlar-ish): even rows 45 cm, odd rows 30 cm; row height 15 cm
    rowh = 0.15
    jitter = b.map(p, (1, 1, 1), (0, 0, 0))
    cA, fA = b.brick(jitter, (112, 108, 100), (150, 126, 98), (150, 136, 110), 1.0, 0.012, 0.02, 0.0, 0.45, rowh,
                     0.5, 2)
    cB, fB = b.brick(jitter, (104, 100, 94), (142, 120, 94), (150, 136, 110), 1.0, 0.012, 0.02, 0.0, 0.30, rowh,
                     0.5, 2)
    row = b.math("FLOOR", b.math("DIVIDE", b.sep(p)[1], rowh))
    par = b.math("GREATER_THAN", b.math("FLOORED_MODULO", row, 2.0), 0.5)
    col = b.mix(par, cA, cB)
    fac = b.fmix(par, fA, fB)       # test shows Factor = 1 in brick? handled below
    # per-paver tonal variation via world position noise at paver scale + quantised
    wn = b.noise(p, 2.0, 3)
    col = b.mix(b.rng(wn, 0.3, 0.7, 0.0, 0.35), col, (120, 112, 100))
    fine = b.noise(p, 260.0, 3)
    pit = b.noise(p, 60.0, 4)
    col = b.mix(b.rng(fine, 0.45, 0.8, 0.0, 0.3), col, (96, 90, 82))
    # tumbled edge: rounded height falloff within 1.5cm of the mortar
    edge = b.rng(b.noise(p, 40.0, 2), 0, 1, 0.7, 1.3)
    h = b.math("ADD", b.math("MULTIPLY", fac, 1.0), b.math("MULTIPLY", pit, 0.15))
    return b.finish(col, 0.82, b.bump(h, 1.0, 0.012))


def _brick_edging(b):
    o = b.obj
    v = b.wall_uv()
    c, f = b.brick(v, (116, 58, 42), (92, 42, 32), (118, 108, 94), 1.0, 0.009, 0.01, 0.0, 0.057 + 0.009, 0.20,
                   0.0, 2)
    n1 = b.noise(o, 40.0, 4)
    ch = b.noise(o, 250.0, 2)
    col = b.mix(b.rng(n1, 0.3, 0.7, 0.0, 0.5), c, (78, 40, 32))
    col = b.mix(b.rng(b.noise(o, 8.0, 3), 0.6, 0.85, 0.0, 0.4), col, (150, 128, 100))   # old, sandy/weathered
    col = b.mix(b.rng(ch, 0.5, 0.8, 0.0, 0.25), col, (60, 40, 32))
    h = b.math("ADD", f, b.math("MULTIPLY", ch, 0.3))
    return b.finish(col, 0.82, b.bump(h, 1.0, 0.004))


def _fence(b, axis, stain_cols=((70, 20, 16), (104, 30, 22), (134, 46, 32)), opacity=(0.78, 0.94),
           fade=(118, 52, 38), chalk_col=(136, 96, 82)):
    o = b.obj
    x, y, z = b.sep(o)
    along = x if axis == "x" else y
    pitch = 0.14
    u = b.math("DIVIDE", along, pitch)
    idx = b.math("FLOOR", u)
    fr = b.math("FRACT", u)
    rnd = b.white(idx)
    rnd2 = b.white(b.math("ADD", idx, 91.0))
    d = b.math("MULTIPLY", b.math("MINIMUM", fr, b.math("SUBTRACT", 1.0, fr)), pitch)
    gap = b.rng(d, 0.0006, 0.0035, 1.0, 0.0)
    off = b.comb(b.math("MULTIPLY", rnd, 40.0), b.math("MULTIPLY", rnd2, 40.0), b.math("MULTIPLY", rnd, 13.0))
    pp = b.vadd(o, off)
    g1 = b.noise(b.map(pp, (45, 45, 3.0)), 1.0, 5, 0.6, 0.12)
    g2 = b.noise(b.map(pp, (220, 220, 7)), 1.0, 3, 0.6)
    ring = b.n("ShaderNodeTexWave", {"Vector": b.map(pp, (9, 9, 0.6)), "Scale": 1.0, "Distortion": 3.0, "Detail": 2.0},
               wave_type="BANDS", bands_direction="X").outputs["Factor"]
    wood = b.ramp(g1, [(0.25, (150, 108, 70)), (0.5, (178, 134, 92)), (0.8, (196, 156, 112))])
    wood = b.mix(b.rng(ring, 0.3, 0.8, 0.0, 0.3), wood, (112, 76, 48))
    stain = b.ramp(g2, [(0.15, stain_cols[0]), (0.5, stain_cols[1]), (0.85, stain_cols[2])])
    # semi-transparent: grain still reads through, stain thinner on high spots
    amt = b.math("SUBTRACT", b.fmix(rnd, *opacity), b.math("MULTIPLY", g1, 0.3))
    col = b.mix(amt, wood, stain)
    col = b.mix(b.rng(rnd2, 0.0, 1.0, 0.0, 0.2), col, fade)      # board-to-board fade variation
    chalk = b.rng(b.noise(pp, 6.0, 3), 0.45, 0.8, 0.0, 0.3)
    col = b.mix(chalk, col, chalk_col)                                 # sun-faded patches
    # bottom 30 cm: splash-back dirt
    low = b.rng(z, 0.0, 0.30, 1.0, 0.0)
    low = b.math("MULTIPLY", low, b.rng(b.noise(pp, 14.0, 3), 0.1, 0.8, 0.55, 1.0))
    col = b.mix(b.math("MULTIPLY", low, 0.8), col, (60, 42, 34))
    col = b.mix(gap, col, (22, 14, 10))
    h = b.math("ADD", b.math("MULTIPLY", g1, 0.4), b.math("MULTIPLY", g2, 0.2))
    h = b.math("SUBTRACT", b.math("ADD", h, b.math("MULTIPLY", rnd, 0.12)), gap)
    return b.finish(col, 0.78, b.bump(h, 1.2, 0.004))

def _steel(b):
    p = b.obj
    n = b.noise(p, 400.0, 1)
    return b.finish((40, 40, 43), b.fmix(b.rng(n, 0.3, 0.7, 0.0, 1.0), 0.36, 0.46), b.bump(n, 0.08, 0.001),
                    Specular_IOR_Level=0.6, Coat_Weight=0.15, Coat_Roughness=0.3)


def _deck(b, axis):
    o = b.obj
    x, y, z = b.sep(o)
    across = y if axis == "x" else x
    along = x if axis == "x" else y
    pitch = 0.145
    u = b.math("DIVIDE", b.math("ADD", across, 0.0), pitch)
    idx = b.math("FLOOR", u)
    fr = b.math("FRACT", u)
    rnd = b.white(idx)
    gapfac = b.rng(b.math("MULTIPLY", b.math("MINIMUM", fr, b.math("SUBTRACT", 1.0, fr)), pitch), 0.0, 0.0025, 1.0, 0.0)
    # each board has own offset along its length (staggered butt joints)
    off = b.math("MULTIPLY", rnd, 3.7)
    L = b.math("ADD", along, off)
    a, c = (L, across) if axis == "x" else (across, L)
    pp = b.comb(a, c, z) if True else None
    # grain streaks along the board
    sc = (3.0, 120.0, 120.0) if axis == "x" else (120.0, 3.0, 120.0)
    g = b.noise(b.map(pp, sc), 1.0, 5, 0.55, 0.2)
    g2 = b.noise(b.map(pp, tuple(v * 3 for v in sc)), 1.0, 2)
    base = b.ramp(rnd, [(0.0, (108, 94, 84)), (0.5, (120, 102, 88)), (1.0, (100, 90, 82))])
    col = b.mix(b.rng(g, 0.3, 0.7, 0.0, 0.4), base, (82, 70, 62))
    col = b.mix(b.rng(g2, 0.5, 0.8, 0.0, 0.2), col, (138, 120, 104))
    col = b.mix(b.rng(b.noise(o, 3.0, 2), 0.3, 0.8, 0.0, 0.25), col, (150, 142, 132))  # sun fade
    col = b.mix(gapfac, col, (18, 14, 12))
    h = b.math("SUBTRACT", b.math("MULTIPLY", g, 0.12), gapfac)
    return b.finish(col, 0.55, b.bump(h, 1.0, 0.003), Specular_IOR_Level=0.5)


def _wood_pt(b):
    o = b.obj
    ro = b.rnd
    p = b.vadd(o, b.comb(b.math("MULTIPLY", ro, 17.0), b.math("MULTIPLY", ro, 9.0), 0.0))
    g = b.noise(b.map(p, (45, 45, 4)), 1.0, 5, 0.55, 0.2)
    g2 = b.noise(b.map(p, (160, 160, 12)), 1.0, 2)
    ring = b.n("ShaderNodeTexWave", {"Vector": b.map(p, (14, 14, 1.0)), "Scale": 1.0, "Distortion": 4.0, "Detail": 2.0},
               wave_type="RINGS", rings_direction="Z").outputs["Factor"]
    base = b.ramp(g, [(0.2, (140, 128, 86)), (0.5, (164, 148, 100)), (0.85, (178, 158, 112))])
    col = b.mix(b.rng(ring, 0.3, 0.8, 0.0, 0.25), base, (118, 100, 66))
    green = b.rng(b.noise(o, 5.0, 3), 0.4, 0.8, 0.0, 0.3)
    col = b.mix(green, col, (116, 126, 84))
    weather = b.rng(b.noise(o, 9.0, 4), 0.5, 0.85, 0.0, 0.5)
    col = b.mix(weather, col, (138, 130, 116))     # silver-grey weathering
    col = b.mix(b.rng(g2, 0.45, 0.8, 0.0, 0.3), col, (92, 78, 58))
    h = b.math("ADD", g, b.math("MULTIPLY", g2, 0.5))
    return b.finish(col, 0.8, b.bump(h, 0.7, 0.003))


def _siding(b, color, color2):
    p = b.pos
    z = b.sep(p)[2]
    ex = 0.178
    u = b.math("DIVIDE", z, ex)
    fr = b.math("FRACT", u)
    idx = b.math("FLOOR", u)
    rnd = b.white(idx)
    # lap profile: bottom edge sticks out (fr=0) and recedes upward
    prof = b.math("SUBTRACT", 1.0, b.math("POWER", fr, 0.7))
    shadow = b.rng(fr, 0.0, 0.07, 1.0, 0.0)        # dark shadow line under the lower edge
    shadow = b.math("MULTIPLY", shadow, 0.45)
    # wood grain: streaks horizontal in either wall direction
    gv = b.map(b.vadd(p, b.comb(0.0, 0.0, b.math("MULTIPLY", rnd, 5.0))), (5.0, 5.0, 90.0))
    g = b.noise(gv, 1.0, 5, 0.6, 0.15)
    g2 = b.noise(b.map(p, (14.0, 14.0, 400.0)), 1.0, 2)
    col = b.mix(b.rng(g, 0.3, 0.7, 0.0, 0.07), color, color2)
    col = b.mix(b.rng(rnd, 0.0, 1.0, 0.0, 0.06), col, (255, 255, 255))   # board-to-board sheen differences
    dirt = b.rng(b.noise(p, 2.0, 3), 0.55, 0.9, 0.0, 0.12)
    col = b.mix(dirt, col, (110, 100, 86))
    low = b.rng(z, 0.0, 0.45, 0.35, 0.0)
    col = b.mix(low, col, (96, 84, 68))      # splash-back grime at foundation
    col = b.mix(shadow, col, (30, 26, 22))
    h = b.math("ADD", b.math("MULTIPLY", prof, 1.0), b.math("MULTIPLY", g, 0.12))
    h = b.math("ADD", h, b.math("MULTIPLY", g2, 0.03))
    return b.finish(col, 0.55, b.bump(h, 1.0, 0.012), Specular_IOR_Level=0.35)


def _trim(b):
    n = b.noise(b.obj, 150.0, 2)
    return b.finish((226, 225, 218), 0.3, b.bump(n, 0.08, 0.001), Specular_IOR_Level=0.6)


def _roof(b):
    o = b.obj
    x, y, z = b.sep(o)
    v = b.comb(x, y, 0.0)
    course = 0.143
    c1, f1 = b.brick(v, (66, 52, 44), (96, 76, 60), (20, 15, 12), 1.0, 0.004, 0.0, 0.0, 0.30, course, 0.5, 2)
    c2, f2 = b.brick(v, (58, 48, 42), (110, 88, 68), (20, 15, 12), 1.0, 0.004, 0.0, 0.0, 0.43, course, 0.37, 2)
    row = b.math("FLOOR", b.math("DIVIDE", y, course))
    par = b.math("GREATER_THAN", b.math("FLOORED_MODULO", row, 3.0), 0.5)
    col = b.mix(par, c1, c2)
    fac = b.fmix(par, f1, f2)
    gran = b.noise(o, 900.0, 1)
    gr = b.sepc(b.vor(b.map(o, (450, 450, 450)), 1.0, "Color"))[0]
    col = b.mix(b.rng(gr, 0.0, 1.0, 0.0, 0.5), col, (130, 120, 108))
    col = b.mix(b.rng(gran, 0.5, 0.8, 0.0, 0.35), col, (30, 26, 24))
    col = b.mix(b.rng(b.noise(o, 1.5, 3), 0.3, 0.8, 0.0, 0.3), col, (52, 62, 46))   # algae/aging streaks
    fry = b.fr(b.math("FRACT", b.math("DIVIDE", y, course)), [(0.0, 0.0), (0.12, 0.6), (1.0, 1.0)])
    h = b.math("ADD", b.math("MULTIPLY", fac, 0.5), b.math("MULTIPLY", fry, 0.5))
    h = b.math("ADD", h, b.math("MULTIPLY", gr, 0.08))
    return b.finish(col, 0.9, b.bump(h, 1.0, 0.008))

def _concrete(b):
    p = b.pos
    big = b.noise(p, 1.0, 4)
    mid = b.noise(p, 7.0, 5)
    fine = b.noise(p, 300.0, 3)
    broom = b.noise(b.map(p, (3.0, 900.0, 1.0)), 1.0, 2, 0.5)
    broom2 = b.noise(b.map(p, (2.0, 350.0, 1.0)), 1.0, 1)
    base = b.ramp(mid, [(0.3, (112, 110, 104)), (0.55, (130, 128, 122)), (0.8, (146, 143, 136))])
    col = b.mix(b.rng(big, 0.3, 0.7, 0.0, 0.6), base, (98, 90, 80))
    col = b.mix(b.rng(b.noise(p, 3.0, 3, 0.5, 0.5), 0.55, 0.8, 0.0, 0.5), col, (78, 68, 58))   # stains
    col = b.mix(b.rng(broom, 0.35, 0.65, 0.0, 0.18), col, (92, 90, 86))
    col = b.mix(b.rng(fine, 0.4, 0.8, 0.0, 0.25), col, (70, 68, 64))
    h = b.math("ADD", b.math("MULTIPLY", b.math("ADD", broom, broom2), 0.5), b.math("MULTIPLY", fine, 0.3))
    return b.finish(col, 0.92, b.bump(h, 1.2, 0.003))

def _cinder(b):
    o = b.obj
    v = b.wall_uv()
    c, f = b.brick(v, (130, 130, 127), (116, 116, 114), (150, 146, 138), 1.0, 0.010, 0.01, 0.0, 0.40, 0.20, 0.5, 2)
    fine = b.noise(o, 500.0, 3)
    coarse = b.vor(b.map(o, (180, 180, 180)), 1.0, "Distance")
    col = b.mix(b.rng(b.noise(o, 6.0, 3), 0.3, 0.7, 0.0, 0.3), c, (104, 104, 100))
    col = b.mix(b.rng(fine, 0.45, 0.8, 0.0, 0.3), col, (84, 84, 82))
    h = b.math("ADD", b.math("MULTIPLY", f, 0.6), b.math("MULTIPLY", b.math("ADD", fine, coarse), 0.25))
    return b.finish(col, 0.92, b.bump(h, 1.0, 0.004))


def _glass(b):
    n = b.noise(b.pos, 3.0, 2)
    col = b.mix(b.rng(n, 0.3, 0.7, 0.0, 1.0), (14, 20, 26), (24, 32, 38))
    return b.finish(col, 0.03, Metallic=0.0, IOR=1.5, Coat_Weight=1.0, Coat_Roughness=0.02, Specular_IOR_Level=1.0)


def _screen(b):
    # ~60% see-through mesh: opacity 40%
    tr = b.n("ShaderNodeBsdfTransparent")
    dark = b.bsdf
    dark.inputs["Base Color"].default_value = _lin((30, 30, 30))
    dark.inputs["Roughness"].default_value = 0.6
    n = b.noise(b.pos, 60.0, 2)
    mx = b.n("ShaderNodeMixShader", {"Fac": b.rng(n, 0.0, 1.0, 0.35, 0.45)})
    b.nt.links.new(tr.outputs[0], mx.inputs[1])
    b.nt.links.new(dark.outputs[0], mx.inputs[2])
    b.nt.links.new(mx.outputs[0], b.out.inputs["Surface"])
    return b.m


def _water(b):
    n = b.noise(b.pos, 40.0, 3)
    rip = b.bump(n, 0.015, 0.002)
    return b.finish((190, 160, 125), 0.015, rip, Transmission_Weight=1.0, IOR=1.333, Specular_IOR_Level=0.5)


def _teak(b):
    o = b.obj
    g = b.noise(b.map(o, (3.0, 70.0, 70.0)), 1.0, 5, 0.55, 0.3)
    g2 = b.noise(b.map(o, (8.0, 300.0, 300.0)), 1.0, 2)
    ring = b.n("ShaderNodeTexWave", {"Vector": b.map(o, (2, 40, 40)), "Scale": 1.0, "Distortion": 5.0, "Detail": 2.0},
               wave_type="BANDS", bands_direction="Y").outputs["Factor"]
    col = b.ramp(g, [(0.2, (104, 70, 42)), (0.5, (134, 96, 58)), (0.85, (158, 118, 76))])
    col = b.mix(b.rng(ring, 0.4, 0.9, 0.0, 0.35), col, (96, 58, 28))
    col = b.mix(b.rng(g2, 0.5, 0.8, 0.0, 0.15), col, (190, 160, 120))
    col = b.mix(b.rng(b.noise(o, 5.0, 2), 0.5, 0.9, 0.0, 0.25), col, (150, 135, 115))   # silvering
    return b.finish(col, 0.52, b.bump(g, 0.6, 0.002), Specular_IOR_Level=0.4)


def _fire(b):
    o = b.obj
    c = b.vor(o, 30.0, "Distance", "DISTANCE_TO_EDGE")
    n = b.noise(o, 9.0, 4)
    t = b.math("MULTIPLY", b.math("ADD", b.rng(c, 0.0, 0.08, 0.0, 1.0), b.math("MULTIPLY", n, 0.7)), 0.6)
    em = b.ramp(t, [(0.0, (60, 8, 2)), (0.45, (255, 70, 10)), (0.8, (255, 140, 40)), (1.0, (255, 190, 90))])
    b.finish((20, 10, 6), 0.8, Emission_Color=em, Emission_Strength=8.0)
    return b.m


_BUILD = {
    "soil_lawn": _soil_lawn, "red_clay": _red_clay, "mulch_pine_bark": _mulch, "pine_straw": _pine_straw,
    "gravel_pea": _gravel, "river_rock": _river_rock, "granite_boulder": _granite, "flagstone": _flagstone,
    "paver_tumbled": _paver, "brick_edging": _brick_edging,
    "fence_red_stain": lambda b: _fence(b, "x"), "fence_red_stain_y": lambda b: _fence(b, "y"),
    # proposed restain: semi-solid charcoal, so plantings read against a dark backdrop
    "fence_charcoal": lambda b: _fence(b, "x", ((30, 30, 29), (40, 39, 37), (52, 50, 47)), (1.05, 1.15), (48, 46, 43), (62, 60, 56)),
    "fence_charcoal_y": lambda b: _fence(b, "y", ((30, 30, 29), (40, 39, 37), (52, 50, 47)), (1.05, 1.15), (48, 46, 43), (62, 60, 56)),
    "steel_black": _steel, "deck_composite": lambda b: _deck(b, "x"), "deck_composite_y": lambda b: _deck(b, "y"),
    "wood_pt_pine": _wood_pt,
    "siding_greige": lambda b: _siding(b, (186, 174, 154), (168, 156, 136)),
    "siding_sage": lambda b: _siding(b, (130, 146, 118), (116, 132, 104)),
    "trim_white": _trim, "roof_shingle": _roof, "concrete_broom": _concrete, "cinder_block": _cinder,
    "glass_window": _glass, "screen_mesh": _screen, "water_still": _water, "teak": _teak, "fire_glow": _fire,
}


def get(name: str) -> bpy.types.Material:
    m = bpy.data.materials.get(name)
    if m is not None:
        return m
    if name not in _BUILD:
        raise KeyError(f"unknown material {name!r}; see materials.NAMES")
    return _BUILD[name](_B(name))


# ---------------------------------------------------------------------------
def _sky(sc, elevation=45.0, rotation=210.0):
    """Physical sky + sun for previews (no separate lamp)."""
    import math
    w = sc.world or bpy.data.worlds.new("W")
    sc.world = w
    w.use_nodes = True
    sky = w.node_tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(elevation)
    sky.sun_rotation = math.radians(rotation)
    sky.sun_disc = True
    sky.sun_size = math.radians(0.6)
    sky.sun_intensity = 0.6
    w.node_tree.links.new(sky.outputs[0], w.node_tree.nodes["Background"].inputs["Color"])
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.08
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    sc.view_settings.exposure = -0.2


def _selftest(res=(960, 540), samples=64, out=None, only=None, cam=None, el=None):
    import math
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out = out or os.path.join(here, "previews", "materials_grid.png")
    sc = bpy.context.scene
    names = only or NAMES
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    cols = min(6, len(names))
    sp = 1.5
    spy = 2.3
    for i, nm in enumerate(names):
        r, c = divmod(i, cols)
        x, y = c * sp, -r * spy
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, 0.5))
        ob = bpy.context.object
        ob.name = "sw_" + nm
        bpy.ops.object.shade_flat()
        ob.data.materials.append(get(nm))
        if nm in ("water_still", "screen_mesh", "glass_window", "fire_glow"):
            ob.scale.z = 0.6
            ob.location.z = 0.3
        t = bpy.data.curves.new("t_" + nm, "FONT")
        t.body = nm
        t.size = 0.13
        t.align_x = "CENTER"
        to = bpy.data.objects.new("lbl_" + nm, t)
        sc.collection.objects.link(to)
        to.location = (x, y - 0.68, 0.001)
        to.rotation_euler = (0, 0, 0)
        ob2 = bpy.data.materials.new("lblmat") if "lblmat" not in bpy.data.materials else bpy.data.materials["lblmat"]
        ob2.diffuse_color = (1, 1, 1, 1)
        ob2.use_nodes = True
        ob2.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
        to.data.materials.append(ob2)
    nr = (len(names) + cols - 1) // cols
    # ground
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, -0.001))
    g = bpy.context.object
    gm = bpy.data.materials.new("selftest_ground")
    gm.use_nodes = True
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.12, 0.12, 0.12, 1)
    g.data.materials.append(gm)
    _sky(sc)
    # camera
    cx = (cols - 1) * sp / 2
    cy = -(nr - 1) * spy / 2
    cd = bpy.data.cameras.new("cam")
    cd.lens = 40
    co = bpy.data.objects.new("cam", cd)
    sc.collection.objects.link(co)
    from mathutils import Vector
    if cam:
        co.location, co.rotation_euler = cam
    else:
        W = (cols - 1) * sp + 1.0
        D = max(W * 1.05, nr * spy * 1.5) + 2.0
        el = math.radians(el or (38 if nr > 1 else 32))
        co.location = (cx, cy - D * math.cos(el), 0.3 + D * math.sin(el))
        d = Vector((cx, cy, 0.3)) - co.location
        co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.camera = co
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "AgX"
    sc.render.filepath = out
    sc.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    print("wrote", out)


if __name__ == "__main__":
    _selftest()
