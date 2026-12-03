# TC-BBPD: transverse-coupled bond-based peridynamics with a tensor surface correction

This repository holds the code, results and manuscript of the TC-BBPD paper (Farshid Mossaiby, prepared for CMAME).

TC-BBPD is a bond-based-like peridynamic model. The force in a bond also depends on the stretch of the bonds transverse to it. This removes the fixed Poisson's ratio of bond-based peridynamics and keeps central bond forces. A tensor surface correction, $\mathbf Q_i$ per node, makes every node store the exact elastic energy of a homogeneous strain, at free surfaces too. The correction can also be applied only in a boundary layer around a BB or OSB bulk.

## Layout

| Path | Contents |
|---|---|
| `paper/` | Manuscript (`main.tex`), highlights, bibliography and the compiled PDFs |
| `paper/Figures/` | gnuplot scripts (`*.plt`), TikZ schematics (`Example*-Geometry.tex`), figure data under `data/` |
| `pdlat.c`, `pdlat_run.py`, `run_pdlat.sh` | Matrix-free OpenMP lattice solver for TC-BBPD and OSB in 2D/3D, its Python driver and job runner (Example 6) |
| `dyn_tcbbpd.py`, `dyn3d.py`, `kw3d.c` | Earlier Python dynamics solvers and the first compiled 3D Kalthoff–Winkler solver |
| `surface_*.py`, `hybrid.py`, `bar1d.py` | Static examples 1–5: nodal energy, patch test, periodic strip, perifit benchmarks, hybrids, plate with a hole |
| `bench_cost.c`, `bench_gpu.cu`, `run_omp_scaling.sh` | CPU (serial and OpenMP) and GPU cost benchmarks |
| `finite_strain.py`, `rho_general.py` | Finite-deformation and general strain-energy form with checks and the finite-stretch strip; fracture factor rho for any profile |
| `general_kernel.py` | Correction for a general (non-quadratic) bond kernel: exact nodal energy, equality with the linear model under damage, forces, non-negativity |
| `review_runs.py`, `ritter_nodal.py`, `aniso3d_check.py` | Revision runs: Ritter et al.'s bond factors, nu = 0.49, irregular point clouds, orthotropic strip and 3D orthotropic nodal check, condition numbers (`results/review/`) |
| `ana_*.py`, `paper_figdata.py` | Post-processing: tables and figure data from the solver output |
| `run_all_paper.sh` | Reruns everything behind the paper and rebuilds it (see below) |
| `results/` | Logs, parameter files, tables and CSVs of all runs |
| `report/` | Internal technical reports (derivation checks, surface-correction comparison) |
| `external/perifit-main/` | perifit (MIT licence), used for the comparisons in Examples 2 and 3 |
| `TC-BBPD_derivation.md`, `TC-BBPD_status.md` | Derivation of the model and a running log of the study |

Raw solver states (`*.npz`, about 100 MB each for the 3D runs) are not in the repository. The run scripts regenerate them.

## Requirements

- Python 3.11 with numpy, scipy, matplotlib and sympy
- gcc with OpenMP (MSYS2/MinGW on Windows, or any Linux gcc)
- For the GPU benchmark only: CUDA and an NVIDIA GPU (`build_gpu.bat` targets `sm_86`)
- gnuplot with the STIX Two fonts, and a TeX distribution with `elsarticle` and `stix2`

## Building the solvers

```sh
gcc -O3 -march=native -ffp-contract=off -fopenmp -DDIM=2 pdlat.c -o pdlat2.exe -lm
gcc -O3 -march=native -ffp-contract=off -fopenmp -DDIM=3 pdlat.c -o pdlat3.exe -lm
gcc -O3 -march=native -DD=2 bench_cost.c -o bench2.exe -lm
gcc -O3 -march=native -DD=3 bench_cost.c -o bench3.exe -lm
gcc -O3 -march=native -fopenmp -DD=2 bench_cost.c -o bench2omp.exe -lm
gcc -O3 -march=native -fopenmp -DD=3 bench_cost.c -o bench3omp.exe -lm
```

`-ffp-contract=off` matters: with fused multiply-adds, a bond whose crossing point lies exactly at a notch tip can land on the other side of the pre-cut test. `pdlat_run.py` calls `pdlat<d><suffix>.exe`, where the suffix comes from the `PDLAT_EXE` environment variable. Copies such as `pdlat3w.exe` let a second job run while the first binary is busy.

## Reproducing the paper

```sh
sh run_all_paper.sh        # all stages
sh run_all_paper.sh 5      # only figure data, figures and the paper
```

The stages are:

1. static Examples 1–5;
2. CPU and GPU cost benchmarks;
3. Tables 5 and 6: 2D crack branching and 3D Kalthoff–Winkler at Δx = 0.5 mm, three grids each;
4. Fig. 12: 3D Kalthoff–Winkler at Δx = 0.25 mm, six models (11.4 million nodes, 12–20 h each);
5. figure data, gnuplot figures, schematics and the LaTeX build.

Timings in the paper come from an otherwise idle machine. Progress is written to `results/rerun/progress.log`.

## Licence

No licence has been chosen yet for this repository. `external/perifit-main/` keeps its own MIT licence.
