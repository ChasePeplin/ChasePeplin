# Backyard scene: module rules

Blender 5.3.1 as a Python module. Run scripts with:
`/tmp/claude-0/s/014740939640/scratchpad/bvenv/bin/python <script.py>`
(no GUI; `import bpy` works; render with Cycles CPU, 4 cores).

- Units: meters. Z up. Real-world scale is mandatory (a 6 ft fence = 1.83 m).
- Each module is plain Python importable from `backyard/` (`sys.path` includes it).
- Never reset or clear the scene inside a module function. Only add data.
- Functions return the objects they create. Place object origins at the base center (ground contact) so callers can set `location`.
- Deterministic: every random call uses `random.Random(seed)` or a node seed passed in.
- Materials: reuse by name. Use `bpy.data.materials.get(name)` first, create only if missing.
- Use only nodes that exist in Blender 5.x (no Musgrave node: use Noise Texture with `noise_type`). Principled BSDF input names: `Base Color`, `Roughness`, `Subsurface Weight`, `Transmission Weight`, `Coat Weight`, `Emission Color`, `Emission Strength`, `Alpha`. Introspect with `node.inputs.keys()` if unsure.
- No downloads of textures or add-ons. Everything procedural.
- Physically plausible PBR values: albedo 0.03 to 0.85, no pure black or pure white.
- Keep memory sane: use collection instances or Geometry Nodes instancing for repeated plants and leaves; do not realize millions of faces.
- Each module has a `_selftest()` run under `if __name__ == "__main__":` that builds a small preview scene and renders a PNG into `backyard/previews/<module>_*.png` at 960x540, 64 samples, denoised. That PNG is the proof the module works.
