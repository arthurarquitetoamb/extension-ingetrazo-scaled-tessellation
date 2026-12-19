# Scaled Tessellation

An IngeTrazo plugin that repeats a flat reference motif over a surface,
**scaling the motif independently to every face of that surface**.

Draw the motif once, as flat faces. Scaled Tessellation reads the whole
set of reference faces as one module -- a frame with its subcells, each
in its own material -- and stamps that module onto every face of the
selected target surface. **Flat reference faces spatialize**: the planar
drawing bends, stretches and settles onto curved, folded or faceted
geometry, following the surface instead of floating above it.

<img width="3840" height="2716" alt="Tessellation" src="https://github.com/user-attachments/assets/6f2f8358-f8e4-4c83-8faf-9456ce1174d2" />


## Multi-scale by design

There is no single cell size. Each target face is one cell, and the
reference module is fitted to that face's own proportions:

- Large faces receive large modules; small faces receive small ones,
  in the same operation, on the same surface.
- A surface that mixes scales -- a coarse grid beside a fine one, a
  wide panel next to narrow strips -- keeps every module aligned to
  its face, corner to corner, with no leftover gaps and no overflow.
- The motif keeps its internal proportions as a set: frame and
  subcells scale together, so the design reads at every size.
- Faces with subdivided or collinear edges, and non-quadrilateral
  faces, are read as cells too; the module is fitted inside them
  instead of being skipped.

This makes the plugin suited to panelized facades, perforated screens,
tiled vaults and any surface whose subdivision already carries the
design rhythm: draw the module flat, let the surface set the scale.

## Colour variation

Materials are read from the reference faces, named or unnamed, and
shown in the panel with their colours. Double-click a material row to
change its colour. **Material colors** then controls how colour varies
across the tessellation:

- **Original colors** -- every module keeps the reference materials.
- **Random colors** -- colour varies from cell to cell, breaking the
  repetition with a controlled scatter.
- **Smooth gradient** -- colour travels continuously across the cells
  between two colours you pick, **Gradient start** and **Gradient
  end**. Each material follows its own segment of the gradient, so a
  frame and its subcell stay distinguishable while both shift along
  the same ramp.
- **Contrast gradient** -- the same start and end colours, but each
  cell draws a random position within its material segment of the
  gradient range, stepped into a few high-contrast bands pushed away
  from the midpoint. Neighbouring cells scatter across the chosen
  colours instead of marching along them, so the field reads as a
  bold, irregular mosaic within the gradient instead of a soft drift.
  Generating again reshuffles the scatter.

Colour variation works together with the multi-scale fitting: as the
modules grow, shrink and bend over the surface, their colours scatter
or drift, so scale and colour reinforce each other across the field.

## How to use

1. Draw the reference module as flat loose faces, one face per material
   area (for example a frame face with a slot and a subcell face seated
   in it). Materials may be named or simply painted.
2. Select the reference faces together with exactly one Group holding
   the receiving surface. Alternatively, capture one or more Group
   objects as the source with **Use selected object(s) as source**, then
   select the target Group.
3. Optionally set **Cell separation** to inset each module and open a
   gap between neighbours.
4. Choose the colour behaviour under **Material colors**; for a
   gradient, pick the start and end colours and choose smooth for a
   continuous drift or contrast for a random scatter in stepped
   high-contrast bands between those colours.
5. Click **Generate Tessellation**.

The result is one Group per source material. Subcells of different
materials never occupy the same space: later materials are trimmed
against the volumes already claimed by earlier ones, so a subcell sits
in its slot without overlapping the frame. The reference geometry and
the target surface are preserved.

## Installation

Copy `scaled_tessellation.py` into the IngeTrazo plugins folder and
restart IngeTrazo. The **Scaled Tessellation** panel appears in the
plugins window.

## Requirements

- Tested with IngeTrazo 0.6.6.

## License

GPL-3.0-or-later. This program is free software: you can redistribute
it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.
