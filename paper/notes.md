# Argument sheet and outline (draft for agreement)

Target: Computer Methods in Applied Mechanics and Engineering (CMAME), `elsarticle` `[3p,10pt,sort&compress]`.

## Working title

A per-node tensor surface correction for bond-based peridynamics: exact nodal energy at any Poisson's ratio

## Problem

Near free surfaces a peridynamic (PD) node loses part of its family, so its stiffness drops (the surface
effect). Bond-based PD (BB) has, in addition, a fixed Poisson's ratio (1/4 in 3D, 1/3 in 2D plane stress).

## Gap

- Existing surface corrections (volume/energy/force scaling, Le & Bobaru 2018 review; position-aware linear
  solid; perifit's nodal and bond weights, Shojaei et al. 2026, doi:10.1002/nme.70385) apply scalar factors to
  bonds or nodes. A scalar factor cannot make the energy of a truncated family exact for every homogeneous strain
  at once (one factor, several independent moduli). perifit's bond weights reach this target only by a global
  least-squares fit, which changes interior bonds and leaves spurious forces.
- These corrections are tied to BB, hence to its fixed Poisson's ratio. Free-ν BB variants (double-bond models,
  Scabbia et al. 2024; extended BB, Li et al. 2025) do not treat surfaces.

## Contribution (no adjectives)

1. A per-node correction energy (1/2) S_i^T Q_i S_i added to BB, where S_i is the node's weighted stretch tensor.
   An exact identity splits the nodal energy into the energy of a least-squares strain and a BB penalty on the
   non-affine part of the stretches.
2. The closed form Q_i = M_i^{-1} (C - M_i/2) M_i^{-1} gives **exact nodal energy** for every homogeneous strain at
   every node (interior, surface, corner), for any positive-definite C, hence **any Poisson's ratio** (free ν).
3. Stability: the energy is positive semi-definite iff C is positive definite, for any family and any damage
   pattern (Q_i kept at its reference value). Forces stay central; the model is variational.
4. Local and cheap: Q_i comes from node i's family only (3x3 in 2D, 6x6 in 3D); no global solve.
5. Interpretation: in the bulk the same structure is a transverse-coupling (TC) BB model with a rotation-invariant
   sin^2 kernel; OSB is the special case with a scalar (dilatation-only) fit, and coincides with the method in 1D.
6. A hybrid: the correction only in a boundary layer, plain BB (ν = 1/3) or OSB (any ν) in the bulk.

## Main claim and evidence

| Claim | Evidence |
|---|---|
| Exact nodal energy at every node | proof (identity); node-energy maps of a free plate (edges, corners: BB/TC −64%/−76%, OSB ±29%, corrected < 0.02%) |
| Correct effective E, ν of a free-edge plate | static patch test (E, ν to 0.05%) |
| More accurate than perifit on a clean surface test | periodic free-surface strip: TC:S 5–6x (tension), 2–5x (bending) smaller error than bond weights; nodal weights do not converge |
| Free ν | strip accuracy independent of ν in 0–0.45; perifit cannot be applied off ν = 1/3 |
| Benchmarks with ends do not rank surface corrections | perifit's cantilever (reproduced exactly; error attribution) and 1D bar (constant shift from clamp/load; ranking flips with m) |
| Correction can be confined to a boundary layer | hybrid example (NEW, to be computed) |
| Works in dynamic fracture (optional) | Kalthoff–Winkler, branching, 2D and 3D (existing results) |

## Numerical examples

1. Nodal energy at edges and corners + static patch test. Verification against exact homogeneous-strain energy.
   Data: existing (fig `surface.pdf`, patch-test table).
2. Periodic free-surface strip (tension, bending, Poisson contraction), three grids, thickness study, ν study
   (0–0.45). Verification against the exact plane-stress solution. Comparison with perifit v3 (nodal, bond).
   Data: existing (`surface_strip.py`).
3. perifit's own benchmarks: 2D cantilever (README, set-ups A–D) and 1D bar. Verification; shows why
   benchmarks with point loads/clamps mix effects. Data: existing.
4. Hybrid boundary layer (NEW): TC:S on nodes within ℓ = δ, 2δ, 3δ of the surface; BB (ν = 1/3) or OSB (ν = 0.3)
   elsewhere. Strip in tension/bending: error vs ℓ, fraction of corrected nodes, run time. Possibly also a
   coupling-interface patch test (spurious forces at the layer edge).
5. (Optional) Dynamic fracture: Kalthoff–Winkler (2D, 3D) and branching with TC:LPS vs OSB. Validation against
   experiment (crack angle ~70°, branching ~ position). Data: existing. Excludes all ν → 1/2 studies.

## Assumptions and limitations

- Linearized kinematics for the correction; Q_i from the reference family; crack faces created during a run are
  not corrected (same convention as fixed shape quantities).
- Corrects homogeneous strain only: bending of members thinner than about 3δ is not improved.
- Cost (RTX 3090 + 2x Xeon E5-2678 v3 box): TC/OSB 1.13–1.38 (GPU); CPU 0.9–1.25 in 2D, 1.4–1.8 in 3D (1–30 threads).
- Bonds fail in tension only (if fracture is included).
- Not covered: near-incompressible materials (not studied in this paper).

## Outline (one line per planned paragraph)

**Abstract** (~200 words, no numbers).

**Highlights** (3–5).

1. Introduction
   - PD and its uses in fracture; meshfree nonlocal model.
   - Surface effect: what it is, why it does not vanish with refinement.
   - Existing remedies grouped: volume/energy/force scaling (Madenci, Le & Bobaru), PALS, perifit (nodal, bond).
   - Their limits: scalar factors, global fits, tied to BB fixed ν.
   - Free-ν bond-type models (state-based, double-bond, extended BB) and that they leave surfaces untreated.
   - Contribution paragraph.
   - Roadmap.
2. Bond-based peridynamics and the surface effect
   - BB energy, micromodulus, homogeneous-strain moduli; fixed ν.
   - Nodal moment tensor M_i; surface truncation; why a scalar factor cannot fix it.
3. The per-node tensor correction
   - Nodal stretch tensor S_i (Mandel), correction energy, bond force (central, momentum balance).
   - Exact decomposition identity (least-squares strain + BB penalty).
   - Choice of Q_i: exact nodal energy, any C (free ν). [key result]
   - Properties: stability (PSD iff C PD, under damage), locality, cost, variational.
   - Bulk interpretation: the sin^2 transverse-coupling kernel (TC-BBPD); relation to OSB (scalar fit; 1D
     equivalence; surface nodes differ).
4. Discretization and implementation
   - Lattice, partial volumes, lattice-calibrated constants (L), profile (P).
   - Algorithm: precompute Q_i; two passes over bonds; storage.
   - Damage and critical stretch (only if fracture example kept).
5. Numerical examples
   5.1 Nodal energy and patch test
   5.2 Periodic free-surface strip, comparison with perifit
   5.3 perifit's cantilever and 1D bar
   5.4 Boundary-layer hybrid with BB or OSB bulk (new)
   5.5 Dynamic fracture (optional)
6. Discussion: limitations (thin members, crack faces, cost).
7. Conclusions.

Back matter: CRediT, competing interest, generative-AI declaration, data availability (code on request / repo?).

## Decisions (agreed with the user, 2026-11-20)

- Authors: Farshid Mossaiby alone (UI), corresponding author.
- Emphasis: "exact nodal energy" and "free Poisson's ratio" lead the title, highlights, abstract and
  contribution list, and are stated in prose with numbered equations in Section 3 (no theorem environments: user rule). No bold in prose.
- Dynamic fracture: one short section (Kalthoff–Winkler and branching, 2D and 3D, existing results), saying
  plainly that the correction moves crack angles by < 0.5°. No ν → 1/2 studies anywhere.
- Cite Shojaei et al. 2026 (IJNME, doi:10.1002/nme.70385) for perifit; use the periodic strip as the clean test.

## Hybrid example design (agreed)

- Purpose: both modularity (the correction bolted onto an existing BB/OSB code as a surface layer) and cost
  (accuracy kept, cost saved vs full TC).
- Models compared: full TC:S (reference method), hybrid TC:S layer + BB bulk, hybrid TC:S layer + OSB bulk,
  and the uncorrected bulk models.
  - BB bulk: the layer's target C is BB's own moduli (ν = 1/3 plane stress, 1/4 plane strain/3D), so the hybrid
    is surface-corrected BB with no material mismatch. In the bulk Q_i = 0, so the switch is exact BB.
  - OSB bulk: material ν; each node uses one energy.
- Interface: sharp node-wise switch; TC:S on nodes within ℓ = δ of an initial surface (exactly the nodes with
  truncated families). Spurious interface forces measured with a patch test.
- Geometries:
  1. Periodic strip, tension and bending (as Example 2).
  2. Plate with a circular hole under remote tension: exact Kirsch displacement prescribed on a δ-thick outer
     layer, so the hole is the only free surface and Kirsch is exact for the finite domain. Outputs: hoop stress
     concentration at the hole edge (from the nodal least-squares strain), relative L2 displacement error with grid
     convergence, hoop-stress profile along the ligament (θ = 90°) vs Kirsch.
  3. Kalthoff–Winkler in 3D (user, 2026-11-20) and branching in 2D: TC:S layer (ℓ = δ around initial boundaries,
     incl. notches) + BB or OSB bulk; crack path, broken bonds, run time vs full TC:LPS and pure OSB/BB. Needs a
     per-node model switch in `pdlat.c` (2D and 3D).

## Status (2026-11-20, evening)

- Static hybrids done (`results/hybrid/*.csv`); Examples 2, 4, 5 written with tables and gnuplot figures;
  strip sketch in TikZ; nu-study table (Table StripNu) from `results/surface/strip_nu_m4.csv`.
- Branching hybrids done: Table Branching in Example 6 (`python ana_hybrid.py`).
- Running: `results/pdlat/jobs_hybrid.txt` Kalthoff 3D part (15 runs, ~30 min each) and the last job of
  `jobs_3d_extra.txt` (osb:P at dx 0.25). When done: `python ana_hybrid.py`, fill the Kalthoff todo in Ex6.
- Open todos in main.tex: Kalthoff 3D table + damage figure; hybrid timings (idle machine); AI declaration;
  data availability. Long-sentence polish still partial (check-draft hints).

### pdlat.c hybrid design (implemented; force check 1e-8 in 2D and 3D)

- New param `hyb`: 0 off; 1 = TC:S layer + BB bulk; 2 = TC:S layer + OSB bulk. Runs on the model 0 path.
- Layer = nodes whose reference family is truncated (`all == 0`, independent of jitter). Other nodes: BB (q = 0)
  or OSB (theta_i, mnode_i).
- Bond force = sum of end contributions: TC/BB end c0 beta g (s/2 + phi.q_end); OSB end beta g t_end,
  t = (D K th/m) r + (aG/m)(e - th r/D). Same kk scaling in both branches.
- One s0 per run = bulk model's s0. Damage weights unchanged.
- Driver: TC|BB = consts of `tc:LS@<BB nu>` (nu = 1/4 in 3D, 1/3 plane stress) with hyb 1; TC|OSB = c, lam, mu of
  `tc:LS` (material nu) plus K, G, s0 of `osb`, hyb 2.
- Runs: Kalthoff-Winkler 3D (as report 9.5, dx 0.5, seeds 0-2) and branching 2D: TC|BB, TC|OSB vs tc:LS, osb.

## Work plan

1. Hybrid in the static strip code; patch test; strip results.
2. Hole solver (static, sparse) for BB, OSB, TC:S, perifit (ν = 1/3), hybrids; Kirsch reference.
3. Per-node switch in `pdlat.c`; Kalthoff and branching hybrid runs (seeds as in the report).
4. Draft the manuscript in `paper/` from this sheet; figures in gnuplot/TikZ.
