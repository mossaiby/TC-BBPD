# TC-BBPD: status and comparison with BB, OSB and NOSB peridynamics

*Last updated: 2026-11-19 (all runs in; fine repeats, ramped quench, 3D and CPU timings added; comparison table extended; converged 3D Kalthoff–Winkler with the compiled solver). Section numbers (§) refer to `TC-BBPD_derivation.md`. All planned runs have finished.*

**In one line:** TC-BBPD gives a free Poisson's ratio with stable, central-force elasticity at 1.1–1.3× OSB cost on a GPU (1.3–2.4× on a CPU). Its 2D fracture results match OSB, with a narrower damage band and no spurious far-edge cracks; its lower sensitivity to node placement holds on coarse grids only. 3D Kalthoff–Winkler converges to the 2D crack path (all models within 0.8° at δ = 0.75 mm). What remains is evidence (a quantitative anisotropic-fracture benchmark, jittered 3D repeats) and the novelty argument.

## 1. What the method is

- **Energy:** the BB energy plus a coupling energy over pairs of bonds at a node, weighted by sin²θ, where θ is the angle between the two bonds.
- **Class:** an ordinary state-based model, in the double-bond energy class of Scabbia et al. 2024.
- **Forces and kinematics:** forces are central and depend only on bond stretches. There is no rotation and no deformation gradient.
- **Exact rewriting (§8.1):** the node energy is the Cauchy energy of the least-squares strain fitted to the bond stretches, plus a BB penalty on the non-affine part.
- **Preferred variant:** `tc:LPS`, which adds lattice-calibrated constants, a micromodulus profile and a per-node tensor surface correction (§8).

## 2. Settled results

### Elasticity and stability
- **Poisson's ratio** is free over the whole admissible range.
- **Stability:** the dispersion relation is positive and there are no zero-energy modes (§4).
- **Surface correction:** every node, corners included, has the target stiffness to 1e-8 in 3D (§8.3, §10.2).
- **Under damage:** the node energy stays positive semi-definite for any damage pattern (§8.1).

### Fracture
- **Dissipated energy (§9.1):**
  - On a prescribed path, the measured fracture energy is within 11% of the target G₀; tc:LPS is within 1.4–5%.
  - It rises about 10% with crack speed.
  - On a free path it is 1.7–1.9 G₀, from branching and roughness.
- **Kalthoff–Winkler crack path (§8.6):**
  - TC, tc:LPS and OSB converge to the same angle: 67.1–67.6° beyond 25 mm from the notch, at δ = 0.75 mm.
  - On jittered coarse grids (dx = 0.5 mm), tc:LPS moves 0.25°, against 1.6° for TC and 2.8° for OSB.
  - On fine grids (§10.1) the advantage disappears: all three models spread 0.6–1.8° near the notch and ≤ 1° beyond 25 mm.
  - OSB breaks bonds along the far edge in 3 of 6 jittered runs, at both resolutions; TC and tc:LPS never do (12 runs). tc:LPS breaks 20–25% fewer bonds than OSB.
- **High Poisson's ratio:** damage spreads off the crack plane at high ν for OSB too, so this is not a TC artefact (§6.6).
  - pdlat Kalthoff–Winkler, m = 3, dx 0.5 and 0.25 mm, seeds 0–1 (report §9.4): at ν = 0.45 all TC variants keep the ν = 0.3 crack (65.8–66.7°, same broken bonds), while OSB doubles its band and breaks 2.3× as many bonds.
  - At ν = 0.49 every model pulverises the struck ligament: with E and G₀ fixed, s₀ (3.0e-3) falls below the impact shear strain v/c_s (5.8e-3). TC (all variants, S included) also spreads damage over 69–78% of the plate, against 4–9% for OSB; consistent with its stiff short-wave shear (report §8).
- **Damage-dependent coupling** has no measurable effect (§9.2).
- **3D (§10.2):**
  - Kalthoff–Winkler at δ = 3 mm: main cracks at 64–65° (tc:LPS), 62.5–64° (TC) and 61–63.6° (OSB), the same ordering as coarse 2D grids. The front is nearly straight: faces and mid-plane differ by ≤ 1.6°.
  - All three models also grow spurious secondary cracks towards the far edge at this resolution; tc:LPS damages 25–30% fewer nodes.
  - Refined with the compiled solver `kw3d.c` (verified against `dyn3d.py` to 1e-8) to δ = 1.5 and 0.75 mm (11.4 M nodes): the angles converge to 68.7–69.5 / 67.0–67.3 / 68.0–68.2° (3–25 / 25–50 / 50–80 mm), within 1.1° and 0.3° of 2D at the same δ, with the three models within 0.8°. The secondary cracks vanish at δ = 0.75 mm. tc:LPS keeps the narrowest damage zone (tc 1.26×, OSB 1.34× its volume).
  - Branching: all three branch once, symmetrically, at 72–74 mm, the same through the thickness to 0.6 mm.

### Extensions
- **Anisotropy (§11.1):**
  - Orthotropic elasticity is exact.
  - Toughness anisotropy steers cracks qualitatively: fibres at 30° steer the crack to 31–42° near the tip, and steep fibres arrest it.
- **J2 plasticity (§11.2):**
  - It acts on the fitted least-squares strain.
  - The energy balance has a 7.7% error at the first yield burst.
  - In Kalthoff–Winkler it turns the crack 8–10° at σy = 1000 MPa.
- **Thermal coupling (§11.3):** eigenstrain plus conduction, with cracks blocking heat flow. The transient check error is 7.7 K out of 300 K.
- **Quench demo (§11.3):**
  - The Al2O3 plate shows periodic, hierarchical edge cracks.
  - At ΔT = 280 K the spacing is 2.2–2.4 mm near the edge and doubles to 4.3 mm at 1.5 mm depth; at 180 K it is 3.0–3.7 mm. The longest cracks reach 2.5–3 mm.
  - This agrees qualitatively with Jiang et al. 2012.
  - Artefact: a damage band parallel to the edge, 0.1–0.5 mm in.
  - A 2 µs ramp of the edge temperature halves it: the damaged share of the first 0.5 mm falls from 0.49 to 0.19 (180 K) and from 0.90 to 0.50 (280 K). It also gives clearer, denser edge cracks (1.6–1.9 mm spacing at 280 K) with the same hierarchy and depth.
  - A 1–3-row band remains, probably because the bath row is bonded mechanically to the plate. Untested: a heat-only bath or a convective boundary.

### Performance
- **Store each bond once (§12.1):** memory per bond falls from 88 to 48 bytes.
- **GPU in float (§12.2):** TC costs 1.13–1.15× OSB in 2D (target met) and 1.25–1.30× in 3D, at about 5e9 bonds/s.
- **CPU, idle machine (§12.1–12.2):**
  - Serial: TC costs 1.3× OSB in 2D and 1.6–1.8× in 3D; storing each bond once is the fastest serial layout for all models.
  - On 8 cores, BB and OSB speed up 5–6.4×, TC 4.6–5.5×, so TC/OSB rises to 1.4–2.4 (two sweeps).
  - Kernels without the stored per-bond direction table gain 5–18% at 4 threads and nothing from 8 threads on. The gap comes from TC's extra arithmetic and per-node gather, which the GPU hides but the CPU does not.
  - The laptop GPU is 3–5× faster than all eight cores.
- **Adaptive coupling (§12.3):**
  - TC is applied only where it matters; elsewhere the model falls back to BB.
  - In Kalthoff–Winkler it is accurate: angles are within 0.1° of full TC:LPS at tol = 1e-3 and within 1.2° at 5e-2, and broken bonds agree to 0.3%.
  - It saves little here, because the impact waves eventually activate every node. Coupled work is 76–84% of full TC, about a 10–15% saving.
  - It pays off only when most of the domain stays quiet.

## 3. Open items

**Runs:**

| Run | Section | Status |
|---|---|---|
| CPU and OpenMP scaling on an idle machine | §12.1–12.2 | done |
| Fine-grid jitter repeats | §10.1 | done |
| 3D Kalthoff–Winkler and branching | §10.2 | done; spurious secondary cracks at δ = 3 mm |
| 3D Kalthoff–Winkler at δ = 1.5 and 0.75 mm (`kw3d.c`) | §10.2 | done; converged, secondary cracks gone |
| 3D `pdlat.c` runs: Kalthoff 5 variants × 3 seeds, branching at dx 0.5 / 0.25 mm | report §9.5 | done; seed 0 matches `kw3d.c` to 0.0° |
| 2D Kalthoff at ν = 0.45 / 0.49 | report §9.4 | done |
| 3D jittered branching (seeds 1–2) and TC:LP / OSB:P at δ = 0.75 mm (`results/pdlat/jobs_3d_extra.txt`) | report §9.5 | running |
| perifit v3 1D bar: BB, TC variants, OSB, OSB with perifit's weights (`bar1d.py`) | report §5.1, surface_comparison §8 | done. In 1D TC = BB and TC:S = OSB with ω = 1/r. Bar error is a clamp/load shift, ranking flips with m. perifit bond weights on OSB (ω = 1) leave 0.7–0.8% bulk error |
| Can OSB recover TC:S? (`osb_vs_tcs.py`) | report §3 | only in 1D or in the bulk (ω = c/r, matched penalty); at a mid-edge node OSB's C66 stays at half the target |
| Quench (thermal shock) | §11.3 | done; parallel-band artefact reduced, not removed |
| Quench with a 2 µs ramped edge temperature (artefact test) | §11.3 | done: band halved |
| Adaptive-coupling Kalthoff–Winkler analysis | §12.3 | done |

**Modelling gaps:**
- 3D fracture: Kalthoff–Winkler converged on regular grids; jittered 3D repeats (δ = 1.5 mm, seeds 0–2, `pdlat.c`) spread only 0.3–0.7°; branching refined to δ = 0.75 mm (seed 0) branches at 68.6–69.4 mm, as in 2D (report §9.5). Not yet done: jittered 3D branching, 3D at δ = 0.75 mm with all variants.
- The mixed-mode criterion (α) is empirical, not derived from the energy (§9.3).
- There is no quantitative benchmark for anisotropic fracture.
- Adaptive coupling cannot yet be combined with plasticity or thermal strain.
- The quench still has a thin damage band parallel to the edge after a 2 µs ramp; a heat-only bath or a convective (Robin) boundary is to be tested.
- Crack faces created during a run get no surface correction.
- The quasi-static `fracture_test.py` has not been rerun with tc:LPS.

**Novelty:**
- Under uniform strain the model behaves exactly like BB plus dilatation, so any advantage must show near surfaces and cracks.
- The sin² kernel, the damage calibration and the surface correction look new but are not confirmed.
- Li, Zhu, Du & Shao 2025 must be read in full first.

## 4. Comparison

The NOSB column is from the literature: NOSB was not run in this project. The BB, OSB and TC entries come from the runs here.

| | **BB-PD** | **OSB / LPS** | **NOSB (correspondence)** | **TC-BBPD (tc:LPS)** |
|---|---|---|---|---|
| Poisson's ratio | fixed (1/4 in 3D, 1/3 in 2D plane stress) | free | free (any constitutive law) | free |
| Forces | central, pairwise | central, family-dependent | non-central, through the deformation gradient F | central, family-dependent |
| Zero-energy modes | none | none | yes, needs stabilisation | none; the BB term acts as a built-in stabiliser with a fixed weight |
| Near surfaces | stiffness drops; ad hoc correction | stiffness drops plus a dilatation error | shape tensor badly conditioned | exact moduli at every node (§8.3) |
| Stability after damage | always | generally fine | the shape tensor can become singular; instabilities | energy stays positive semi-definite under any damage |
| Fracture calibration | clean critical stretch from G₀ | critical stretch with dilatation is ambiguous; several calibrations exist | awkward: bond breaking changes F and the shape tensor | analytic G₀ factor ρ; measured G within 1.4–5% |
| KW path, jitter sensitivity | wrong ν | 2.8° spread at dx 0.5, 0.1–0.9° on fine grids; spurious far-edge cracks in 3 of 6 jittered runs | depends on the stabilisation parameter | 0.25° spread at dx 0.5, 1.1–1.8° on fine grids; no far-edge cracks |
| Plasticity and anisotropy | not natural | plasticity possible (Mitchell); anisotropy hard | natural, any classical law | through an eigenstrain on the fitted strain; orthotropic stiffness tensor |
| Rigid rotations and large deformation | exact (stretch-only); no finite-strain law | exact (stretch-only); no finite-strain law | natural finite strain through F; objectivity depends on the stress update | exact (stretch-only, reference-direction kernel); small-strain constants, no finite-strain law yet |
| Damage width and bond breaking (2D KW) | n/a at the target ν | widest band (LPS 14–19% wider than TC); 20–25% more broken bonds than tc:LPS | not run here; literature reports diffuse damage without careful stabilisation | narrowest band of the free-ν models |
| Per-node state and memory | none; bond list only | 1 scalar (dilatation) | 2×2 / 3×3 shape tensor, its inverse, F, stress | 3 (2D) or 6 (3D) components of q, plus the surface-correction tensor; 48 B/bond (2D) and 72 B/bond (3D) with each bond stored once |
| Implementation effort | lowest | low | highest (stabilisation, inverses, constitutive update) | moderate: two passes, per-node tensor, one-off surface calibration |
| Maturity | most validated | widely used | widely used, known pathologies | new; 2D validated here, 3D Kalthoff–Winkler converged on regular grids |
| Cost per force evaluation | 1 pass, cheapest | 2 passes, scalar per node | 2 passes, tensor and inverse per node | 2 passes, 3 (2D) or 6 (3D) components per node; 1.13–1.30× OSB on the GPU; 1.3–1.8× serial and 1.4–2.4× on 8 CPU cores |

## 5. Pros and cons

### BB-PD
**Pros:**
- simplest and cheapest;
- stable;
- clean energy-based critical stretch;
- widely validated for brittle fracture.

**Cons:**
- Poisson's ratio is fixed, which rules out most metals, polymers and nearly incompressible materials;
- stiffness drops near surfaces;
- no natural way to add plasticity or anisotropy.

### OSB / LPS
**Pros:**
- free Poisson's ratio at modest cost;
- central forces;
- mature literature;
- plasticity formulations exist.

**Cons:**
- the dilatation is corrupted near surfaces and cracks;
- critical-stretch calibration including dilatation is not unique;
- the most jitter-sensitive model in the Kalthoff–Winkler study here, with spurious far-edge cracks;
- anisotropy is awkward.

### NOSB / correspondence
**Pros:**
- any classical constitutive model, including large deformation, plasticity and anisotropy, plugs straight in;
- easiest bridge to finite elements.

**Cons:**
- zero-energy modes need stabilisation, and the results depend on its parameter;
- the shape-tensor inversion becomes badly conditioned at surfaces and after damage;
- bond-breaking damage is not natural and can trigger instabilities;
- forces are non-central;
- the most expensive of the four.

### TC-BBPD
**Pros:**
- free Poisson's ratio with central, stretch-only forces;
- stable by construction, including under damage, with no tunable stabiliser;
- the surface-corrected form gives exact moduli at every node;
- analytic fracture-energy calibration, verified dynamically;
- the least jitter-sensitive crack path on coarse grids (not on fine grids), no spurious far-edge cracks and the narrowest damage band;
- plasticity, thermal strain and orthotropy all enter through one term;
- GPU cost close to OSB (1.13–1.30×);
- the adaptive BB fallback is accurate (≤ 1.2° in Kalthoff–Winkler), though it saves little under impact loading.

**Cons:**
- not strictly bond-based: the force depends on the neighbourhood;
- identical to OSB under uniform strain, so its advantages show only near surfaces and cracks;
- novelty is narrow: under uniform strain TC is Scabbia et al.'s double-bond class with a particular kernel, and Li et al. 2025's central-only (κ = 0) branch reparametrised; the case rests on the non-uniform behaviour (rotation-invariant kernel, stretch-only kinematics, one energy, damage calibration, surface correction);
- the mixed-mode criterion is empirical;
- the plasticity energy error is 7.7%;
- 3D fracture converged for one benchmark on regular grids only, and no quantitative anisotropic-fracture benchmark;
- costs more than BB and OSB: one extra pass and one tensor per node; on a CPU 1.3–2.4× OSB with poorer multi-core scaling, which recomputing the directions does not fix (on a GPU 1.13–1.30×).

## 6. Verdict

TC-BBPD keeps BB's robustness and central forces while matching OSB's elasticity. It also takes on what NOSB does best (constitutive extensions) without the zero-energy modes or matrix inversion.

Not proven yet:
- 3D robustness to node placement (only regular 3D grids so far; 3D Kalthoff–Winkler itself converges to the 2D path, §10.2);
- an advantage over OSB clear enough to publish. The node-placement advantage is a coarse-grid effect (§10.1); what remains in 2D is the narrower damage band, the absence of spurious far-edge cracks, and the exact surface moduli.
