# Media

These are the animations at the top of the repository's README.

- `template_coronal.gif` shows the template's six channels (T2-weighted, b0, tensor, soma fraction, neurite fraction, blockface) in coronal planes, from the plane with the largest brain area to the back, then the front.
  `make -C code/figures template-animation` makes it with [code/figures/readme_animation.py](../../code/figures/readme_animation.py), reading the data folder (`LINC_DATA_TREE`).
- `tracers_rotation.gif` shows the four cases of the paper's Fig. 9 in the template as Fig. 9a draws them, MR243 (MM1), MR252 (MM2) and MR256 (MM3) on the left and MF191 (MF8) on the right, turning together: each case's label as regular sections, 0.5 mm thick every 1 mm along its own sectioning direction, and its injection site outlined in white. Each case is named with its injection site (area 10, pre-SMA, area 10d, area 11).
  The paper's analysis draws it from Fig. 9a's inputs, as it draws Fig. 9. `make -C code/figures tracers-animation PY_VIZ3D=$PY_VIZ3D` draws the charted sections' labels instead, as points, into `outputs/figures/tracers_rotation_charted.gif`, with [code/figures/tracer_sections3d.py](../../code/figures/tracer_sections3d.py) `--animation`.
