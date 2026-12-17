# Backyard concept design (Buford, GA)

A procedural Blender 5.3 scene of the backyard as it could look 3 to 5 years after a full install. It is rendered with Cycles (path-traced global illumination), physical sky, and procedural materials and foliage.

## Files

- `renders/` holds the final images: `deck`, `patio`, `back`, `oak` (eye-level views matching the owner's photos), `plan` (top-down, true scale, with drainage notes), and `*_dusk` (landscape lighting on).
- `renders/backyard.blend` is the full scene. Open it in Blender 5.3 or newer. The cameras are `cam_deck`, `cam_patio`, `cam_back`, `cam_oak` and `cam_plan`.
- `PLANT_SCHEDULE.md` lists every plant, with quantities taken from the model.
- `site_dims.json` holds every site dimension, in feet.

## Dimensions: read this first

The site dimensions are **estimated from photos and video**: fence panel counts, door and window sizes, and cinder blocks. Expect an error of about ±10 %. To make the model 1:1:

1. Tape-measure the values in `site_dims.json`. The most important are fence to fence along the house, the house wall to the back fence (at both ends), the house width, and the porch width and depth.
2. Edit the file.
3. Run `python build.py`. All terrain, beds, the creek, planting and cameras regenerate from those numbers.

## Design

- **Drainage.** Water now runs down the wooded slope and across the back of the yard. A dry creek swale intercepts it along the back fence:
  - The swale is 4 to 7 ft wide and 10 in deep. It is river rock over filter fabric, with a 4 in perforated drain in a gravel trench below.
  - The swale starts at the high deck-side corner, at the existing catch basin.
  - It turns down the green-house side into a planted rain garden of about 100 sq ft and 14 in deep.
  - The rain garden overflows through a 4 in solid pipe to a pop-up emitter in the front yard.
  - The lawn is regraded with a 1.5 % cross-slope toward the rain garden.
- **Rooms.**
  - Dining under a cedar pergola on a paver patio laid over the old slab.
  - A lounge under the screened porch.
  - A fire-pit terrace reached by flagstone stepping stones.
  - A teak bench nook across a stone bridge over the creek.
- **Planting.** The beds are layered:
  - An evergreen screen at the fences: Yoshino cryptomeria, Nellie R. Stevens holly, and Little Gem magnolia. The magnolias screen the neighbor's house from the patio.
  - A flowering mid-layer: oakleaf hydrangea, Annabelle hydrangea, Encore azalea, inkberry and Itea.
  - Groundcover: autumn fern, hosta, Carex, and a continuous liriope edger.
  - Species are planted in drifts, not singly. The focal trees are Japanese maples, dogwoods, redbuds, and a river birch in the rain garden.
- **Lawn.** Zeon zoysia, which handles the part shade under the oaks and pines better than Bermuda. Its edges are black steel edging.
- **Fence.** Restained a semi-solid charcoal so the planting reads against it.

## Rebuilding

```
python3 -m venv bvenv && bvenv/bin/pip install bpy
bvenv/bin/python build.py --lite --res 960x720 --samples 32   # quick preview
bvenv/bin/python build.py --res 1600x1200 --samples 64        # final
bvenv/bin/python build.py --dusk --cams deck,patio             # lights on
```

Module roles:

- `yard.py`: site, terrain, house, porch, hardscape and cameras.
- `design.py`: the planting and boulder layout.
- `plants.py`, `materials.py`, `rocks.py`, `props.py`: procedural assets.
