# Surface correction: TC-BBPD (S) against perifit v3 (nodal and bond weights)

The full report, with every set-up, table, figure and explanation, is `report/surface_comparison.pdf`
(source: `report/surface_comparison.tex`). This file is the short summary.

## Scripts
`PERIFIT_SRC` must point to the unpacked perifit package.

| Script | What it produces |
|---|---|
| `surface_compare.py 4 [--layer] [--trap]` | cantilever set-ups A–D |
| `surface_attrib.py 50` | error attribution by residual region |
| `surface_free.py 25 50 100` | set-up E (free surfaces only, both ends prescribed) |
| `surface_patch.py` | patch tests |
| `surface_strip.py check\|conv\|thick\|profile\|nu` | the periodic free-surface strip (set-up F) |
| `plot_surface.py` | all figures |

## Findings
1. **perifit's README graph is correct.** We reproduce it exactly. On that benchmark perifit's bond weights give the
   lowest displacement error: 0.35 % at 1/200, against 0.65 % for TC:S.
2. **That benchmark does not isolate the surface effect.** Its error adds up four parts that are not about surfaces:
   - the end shear, applied as point forces on one node column;
   - clamp errors;
   - the vertex grid's boundary nodes, which carry double volume;
   - for the bond weights, interior spurious forces from the global min-norm fit.

   These parts are up to 8× the net error and cancel by different amounts. The ranking flips with the boundary
   treatment: bond weights win with full volumes, TC wins with consistent volumes.
3. **No bug.** With consistent volumes, both the bond weights and TC:S store the exact energy of every uniform strain.
   They differ in their spurious forces, and so in how much the free surface relaxes:
   E_min = E_h(u_exact) − ½ rᵀK⁻¹r.
4. **The clean example is an infinite strip, periodic in x, whose only boundaries are its two free surfaces.** On a grid
   with correct volumes:
   - TC:S is 5–6× more accurate than the bond weights in tension and 2–5× in bending.
   - TC:PS is 8–9× more accurate in tension and 3–7× in bending.
   - perifit's nodal weights do not converge, because their bulk C11 is about +2.7 % too stiff.
   - Only on perifit's full-volume vertex grid are the bond weights ahead, by 15–20 %.
5. **TC's correction is closed form, local, and valid for any ν.** The strip study at ν = 0 to 0.45 gives the same
   accuracy for every ν. perifit's corrections are bond-based and therefore limited to ν = 1/3 in plane stress.
