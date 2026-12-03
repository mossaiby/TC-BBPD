# Transverse-Coupled Bond-Based Peridynamics (TC-BBPD)

Derivation of a bond-based-like peridynamic model in which the force in a bond also depends on the stretch of the bonds **transverse** to it. This removes the fixed Poisson's ratio of standard BB-PD (ν = 1/4 in 3D and plane strain, ν = 1/3 in plane stress) while keeping central bond forces, frame invariance, a variational structure and roughly the cost of BB-PD.

Numerical checks are in `verify_tbpd.py`.

---

## 1. Why standard BB-PD is limited

Standard BB-PD uses $\mathbf f = c\,s\,\mathbf e$, with $s = (|\boldsymbol\xi+\boldsymbol\eta|-|\boldsymbol\xi|)/|\boldsymbol\xi|$. Under a homogeneous strain, $s=\mathbf n\cdot\boldsymbol\varepsilon\cdot\mathbf n$ with $\mathbf n=\boldsymbol\xi/|\boldsymbol\xi|$. Each bond only "sees" its own stretch, so the energy is

$$
W=\tfrac14\int_{\mathcal H} c\,r\,s^2\,dV,\qquad r=|\boldsymbol\xi|,
$$

and the isotropic moment $\int_{S^2} n_in_jn_kn_l\,d\Omega=\tfrac{4\pi}{15}(\delta_{ij}\delta_{kl}+\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk})$ forces $\lambda=\mu$ (the Cauchy relation). One scalar response per bond gives only one elastic constant. To get a second one, a bond must "know" what its neighbours are doing. The physically meaningful neighbours for Poisson-type coupling are the bonds **perpendicular** to it.

> **Why not use the bond's transverse displacement?** Transverse displacement includes rigid rotation, so a model built on it needs a separately defined local rotation. That makes it a micropolar or correspondence-type model. The formulation below uses only bond *stretches*, which do not change under rigid motion, so objectivity holds automatically (check 4 in the script).

## 2. The model

### 2.1 Transverse stretch of a bond

For a bond $\boldsymbol\xi$ at $\mathbf x$, define the **transverse stretch** as a $\sin^2$-weighted average of the stretches of the other bonds in the family:

$$
\boxed{\;s_\perp(\mathbf x,\boldsymbol\xi)=\frac{1}{N(\mathbf x)}\int_{\mathcal H_{\mathbf x}} \sin^2\theta(\boldsymbol\xi,\boldsymbol\xi')\;c(r')\,r'\,s(\boldsymbol\xi')\,dV'\;}
$$

- $\sin^2\theta = 1-(\mathbf n\cdot\mathbf n')^2$. Perpendicular bonds count fully and collinear bonds not at all, so the bond's own stretch is excluded automatically.
- The weight is $c\,r$, the same factor that appears in the bond energy. This choice makes the coupling symmetric, which gives the variational structure in §2.3.
- The normalisation is $N=\langle\sin^2\rangle\int_{\mathcal H}c\,r\,dV$, with $\langle\sin^2\rangle = 2/3$ in 3D and $1/2$ in 2D. It is a **scalar per node**: it does not depend on the bond direction. Under isotropic expansion $s\equiv e$ it gives $s_\perp = e$.

### 2.2 Strain-energy density

$$
\boxed{\;W(\mathbf x)=\frac14\int_{\mathcal H} c\,r\,s^2\,dV\;+\;\frac{\zeta}{4}\int_{\mathcal H} c\,r\,s\,s_\perp\,dV\;}
$$

$\zeta$ is a dimensionless **transverse-coupling parameter**. Setting $\zeta=0$ gives back standard BB-PD.

### 2.3 Bond force

The coupling term is a symmetric bilinear form in $s$. Its variation is therefore
$\delta W=\tfrac12\int c\,r\,(s+\zeta s_\perp)\,\delta s\,dV$. With $\delta s=\mathbf e\cdot\delta\mathbf Y/r$, the force state is

$$
\underline{\mathbf T}[\mathbf x]\langle\boldsymbol\xi\rangle=\tfrac12\,c\,\big(s+\zeta\,s_\perp(\mathbf x,\boldsymbol\xi)\big)\,\mathbf e ,
$$

and the **pairwise bond force** is

$$
\boxed{\;\mathbf f(\boldsymbol\eta,\boldsymbol\xi)=c\left[s+\frac{\zeta}{2}\Big(s_\perp(\mathbf x,\boldsymbol\xi)+s_\perp(\mathbf x',-\boldsymbol\xi)\Big)\right]\mathbf e\;}
$$

This is exactly the idea of "the bond feels its transverse bonds". The effective bond force is the standard one with the stretch replaced by $s+\zeta\bar s_\perp$, where $\bar s_\perp$ is the transverse stretch averaged over the bond's two end points.

Properties:

- The force acts along the deformed bond and $\mathbf f(-\boldsymbol\eta,-\boldsymbol\xi)=-\mathbf f$, so linear and angular momentum are balanced.
- Formally it is an **ordinary state-based** model, because $s_\perp$ depends on the whole family. Unlike correspondence models, it needs no shape tensor, no inversion and no deformation gradient.
- The model is hyperelastic: forces are $-\partial E/\partial \mathbf u$ (check 3, relative error about 1e-9).

## 3. Linearised elastic constants

### 3D

For a homogeneous strain $\boldsymbol\varepsilon$, using $\int n'_in'_j\,d\Omega=\tfrac{4\pi}{3}\delta_{ij}$ and $\int(\mathbf n\cdot\mathbf n')^2n'_in'_j\,d\Omega=\tfrac{4\pi}{15}(\delta_{ij}+2n_in_j)$:

$$
s_\perp=\tfrac25\,\mathrm{tr}\,\boldsymbol\varepsilon-\tfrac15\,s .
$$

Substituting this into $W$ with $m=\int_0^\delta c(r)\,r^3\,dr$ gives

$$
W=\frac{\pi m}{15}\Big[(1-\tfrac{\zeta}{5})\big((\mathrm{tr}\boldsymbol\varepsilon)^2+2\boldsymbol\varepsilon\!:\!\boldsymbol\varepsilon\big)+2\zeta(\mathrm{tr}\boldsymbol\varepsilon)^2\Big],
$$

$$
\lambda=\frac{2\pi m}{15}\Big(1+\frac{9\zeta}{5}\Big),\qquad
\mu=\frac{2\pi m}{15}\Big(1-\frac{\zeta}{5}\Big),\qquad
\kappa=\frac{2\pi m}{9}(1+\zeta),
$$

$$
\nu=\frac{5+9\zeta}{20+16\zeta}\quad\Longleftrightarrow\quad \zeta=\frac{5-20\nu}{16\nu-9}.
$$

For $\zeta\in(-1,5)$, $\nu$ covers $(-1,\tfrac12)$, which is **the full thermodynamically admissible range**. Some values: $\nu=0\Rightarrow\zeta=-5/9$, $\nu=0.3\Rightarrow\zeta=5/21$, $\nu=1/3\Rightarrow\zeta=5/11$.

For a constant micromodulus ($m=c\delta^4/4$):

$$
\boxed{\;c=\frac{18\kappa}{\pi\delta^4(1+\zeta)}=\frac{3E\,(9-16\nu)}{2\pi\delta^4(1-2\nu)(1+\nu)}\;}
$$

At $\nu=1/4$ this reduces to the classical $c=12E/(\pi\delta^4)$.

### 2D (thickness $t$, $m_2=\int_0^\delta c\,r^2\,dr$)

$$
s_\perp=\tfrac34\,\mathrm{tr}\,\boldsymbol\varepsilon-\tfrac12\,s,\qquad
\lambda=\frac{\pi m_2}{8}\Big(1+\frac{5\zeta}{2}\Big),\qquad
\mu=\frac{\pi m_2}{8}\Big(1-\frac{\zeta}{2}\Big),
$$

$$
\nu_{2D}=\frac{2+5\zeta}{6+3\zeta}\quad\Longleftrightarrow\quad\zeta=\frac{2(3\nu_{2D}-1)}{5-3\nu_{2D}},
\qquad
\boxed{\;c=\frac{2E_{2D}(5-3\nu_{2D})}{\pi t\delta^3(1-\nu_{2D}^2)}\;}
$$

For $\zeta\in(-1,2)$, $\nu_{2D}$ covers $(-1,1)$.

- **Plane stress:** $E_{2D}=E$, $\nu_{2D}=\nu$.
- **Plane strain:** $E_{2D}=E/(1-\nu^2)$, $\nu_{2D}=\nu/(1-\nu)$.

At $\nu_{2D}=1/3$ this gives the classical $9E/(\pi t\delta^3)$.

## 4. Stability: no new instabilities

Write the energy as a quadratic form in the bond stretches $s(\boldsymbol\xi)$, relative to the standard BB form $\tfrac14\int c\,r\,s^2$. The coupling kernel $\sin^2\theta$ contains only the angular harmonics $l=0$ and $l=2$. By Funk–Hecke its eigenvalues are $8\pi/3$ and $-8\pi/15$ in 3D. A Cauchy–Schwarz argument in the radial variable then gives the **only** generalised eigenvalues:

$$
\{\,1,\;1+\zeta,\;1-\zeta/5\,\}\ \text{(3D)},\qquad \{\,1,\;1+\zeta,\;1-\zeta/2\,\}\ \text{(2D)}.
$$

Hence, pointwise and for *any* deformation (not only homogeneous ones),

$$
W_{\text{TC}}\;\ge\;\min(1+\zeta,\;1-\zeta/5)\;W_{\text{BB}} .
$$

Whenever the macroscopic moduli are positive, the model is at least as stable as standard BB-PD. That means no zero-energy modes and a positive dispersion relation. The micro-stability bounds coincide exactly with the macroscopic bounds $\kappa>0,\ \mu>0$. Check 5 reproduces this spectrum.

## 5. Discrete implementation (O(n) per node)

Because $\sin^2\theta=1-n_an_bn'_an'_b$, the double sum factorises into two **moments per node**:

$$
S_0^i=\sum_k w_{ik}\,s_{ik},\qquad
\mathbf S_2^i=\sum_k w_{ik}\,s_{ik}\,\mathbf n_{ik}\otimes\mathbf n_{ik},\qquad
w_{ik}=c_{ik}\,r_{ik}\,V_k\,\mu_{ik}
$$

$$
s_\perp^{ij}=\frac{S_0^i-\mathbf n_{ij}\cdot\mathbf S_2^i\cdot\mathbf n_{ij}}{N_i},\qquad N_i=\langle\sin^2\rangle\sum_k c_{ik}\,r_{ik}\,V_k ,
$$

where $\mu_{ik}$ is the bond-intactness flag.

Algorithm per time step:

1. Loop over bonds and compute $s_{ij}$ (as in BB).
2. Loop over nodes and accumulate $S_0^i$ (scalar) and $\mathbf S_2^i$ (symmetric 3×3 or 2×2 tensor).
3. Loop over bonds:
   $\mathbf f_{ij}=c_{ij}\,[\,s_{ij}+\tfrac{\zeta}{2}(s_\perp^{ij}+s_\perp^{ji})\,]\,\mathbf e_{ij}$.

The cost is two passes over the bond list, the same structure as OSB-PD (pass 1: dilatation $\theta_i$; pass 2: force). The difference is that TC accumulates and reads $d(d+1)/2$ moments per node (3 in 2D, 6 in 3D; $S_0=\mathrm{tr}\,\mathbf S$ need not be stored) instead of one scalar. The moment form matches the direct double sum to machine precision (check 2).

Measured cost of one force evaluation (`bench_cost.c`, gcc -O3, single thread, full CSR families, regular grid; `bench_cost.py` gives the numpy equivalent):

| | OSB/BB | TC/BB | TC/OSB |
|---|---|---|---|
| 2D, m = 3–4, 0.16–0.64 M nodes | 1.8 | 2.3 | **1.3** |
| 3D, m = 3–4, 64–216 k nodes | 1.8 | 3.2 | **1.8–1.9** |
| numpy (`dyn_tcbbpd.py` style), 2D / 3D | 1.5 / 1.5 | 1.9 / 2.3 | 1.2 / 1.6 |

The extra cost is arithmetic (the $\mathbf n\cdot\mathbf S\cdot\mathbf n$ contractions at both ends of each bond), not memory traffic: storing $\mathbf n\otimes\mathbf n$ per bond or recomputing it from the reference positions gives the same time in 2D, and storing it is about 10 % faster in 3D (the table uses the stored version). Memory overhead is $d(d+1)/2$ doubles per node, small next to the bond list.

Practical notes:

- **$\mathbf n$ choice.** Use reference directions $\mathbf n$ in the $\sin^2$ weight, as in the derivation; the script does this. Using deformed directions also gives an objective model, but it is not the energy above.
- **Fixed vs. updated $N_i$.** Keeping $N_i$ fixed at its reference value preserves energy consistency. Recomputing it with intact bonds only is a modelling choice: it keeps $s_\perp$ a true average near cracks.
- **Surface effect.** Near boundaries $\mathbf S_2$ and $N_i$ are truncated, as in any PD model. Normalising by the *actual* $N_i$ removes the bias of $s_\perp$ under uniform expansion only. Inside the boundary layer the bias also depends on the bond direction, so scalar correction factors cannot remove it. §8.3 gives a per-node tensor correction that is exact for every homogeneous strain.
- **Folded form.** The two end contractions can be folded into one 3-vector per node, $\mathbf q_i$ (§8.1). `dyn_tcbbpd.py` uses this form.

## 6. Damage: critical-stretch calibration

### 6.1 Failure rule

Use the standard BB rule on the bond's own stretch: bond $ij$ breaks irreversibly ($\mu_{ij}\to0$) when $s_{ij}\ge s_0$. The transverse coupling enters only through the calibration of $s_0$, as the work needed to open a crack now includes the coupling energy.

### 6.2 Calibration (Silling–Askari critical state)

Assume that every bond crossing a plane $z=0$ is at $s=s_0$ and every other bond is at $s=0$. Then $G_0=\int_{-\delta}^{\delta}W(z)\,dz$. For a node at distance $z$ from the plane, let $\mathcal C$ be its set of crossing bonds and define

$$
A(z)=\int_{\mathcal C}c\,r\,dV,\qquad \mathbf M(z)=\int_{\mathcal C}c\,r\,\mathbf n\otimes\mathbf n\,dV .
$$

Then $s_\perp=s_0(A-\mathbf n\cdot\mathbf M\cdot\mathbf n)/N$ on the crossing bonds, and

$$
W(z)=\frac{s_0^2}{4}\Big[A+\frac{\zeta}{N}\big(A^2-\mathbf M:\mathbf M\big)\Big].
$$

By symmetry $\mathbf M=\mathrm{diag}(M_t,M_t,M_n)$ with $A=2M_t+M_n$ in 3D, and $\mathrm{diag}(M_t,M_n)$ with $A=M_t+M_n$ in 2D. For constant $c$, integrating over $z$ gives

$$
G_0=G_0^{\text{BB}}\,(1+\rho\,\zeta),\qquad
\rho_{3D}=\frac{115}{378}\approx0.304233\ \text{(exact)},\qquad
\rho_{2D}=1-\frac{1919-90\,\mathrm{G}}{840\,\pi}\approx0.304052154 ,
$$

where $\mathrm G\approx0.915966$ is Catalan's constant. The 2D constant was obtained symbolically in Mathematica (`rho2d.wls`) and agrees with a 40-digit numerical quadrature. It is close to the 3D value but not equal to it.

### 6.3 Critical stretch

With $c(\zeta)$ from §3 ($\kappa$ = bulk modulus, $\kappa_{2D}=\lambda+\mu$ in-plane):

$$
\boxed{\;s_0^{3D}=\sqrt{\frac{210\,(1+\zeta)\,G_0}{(378+115\,\zeta)\,\kappa\,\delta}}\;}
\qquad
\boxed{\;s_0^{2D}=\sqrt{\frac{\pi\,(1+\zeta)\,G_0}{3\,(1+\rho_{2D}\zeta)\,\kappa_{2D}\,\delta}}\;}
$$

Equivalently, in terms of the micromodulus: $G_0=\pi c\,\delta^5 s_0^2(1+\rho_{3D}\zeta)/10$ in 3D and $G_0=c\,t\,\delta^4 s_0^2(1+\rho_{2D}\zeta)/4$ in 2D.

Checks at $\zeta=0$:

- 3D: $s_0=\sqrt{5G_0/(9\kappa\delta)}$, the classical BB value.
- 2D plane stress: $\kappa_{2D}=3E/4$, so $s_0=\sqrt{4\pi G_0/(9E\delta)}$, the classical BB value.

Example: for $\nu=0.3$ in 3D, $\zeta=5/21$. The correct $s_0$ is about 7.4 % larger than the naive choice of reusing the BB formula $\sqrt{5G_0/(9\kappa\delta)}$ with the true $\kappa$.

### 6.4 Lattice verification (`verify_damage.py`)

The script uses the discrete moment form on a regular grid without partial-volume corrections, with the critical-state stretch field. It reports the lattice coupling ratio $G(\zeta{=}1)/G(0)-1$, which should approach $\rho$:

| | $m=\delta/h$ | lattice | continuum |
|---|---|---|---|
| 3D | 3, 4, 6, 8 | 0.311, 0.300, 0.308, 0.305 | 0.3042 |
| 2D | 6, 10, 20 | 0.305, 0.310, 0.307 | 0.3041 |

The ratio converges to $\rho$, with the oscillation typical of uncorrected PD lattice sums. $G(0)$ itself oscillates around the continuum value in the same way.

### 6.5 Implementation notes

- **Broken bonds leave the moments.** Set $\mu_{ij}=0$ in $w_{ij}$, so $S_0$ and $\mathbf S_2$ only contain intact bonds. Damage is irreversible.
- **Keep $N_i$ fixed** at its reference value. The calibration above assumes this, and it keeps the energy consistent. If $N_i$ is updated with intact bonds only, $s_\perp$ near a crack is amplified, which effectively raises the coupling, so $\rho$ would need recalibration.
- **Dissipated energy per broken bond.** It is the bond's own term $\tfrac14 c r s^2$ plus its coupling with the intact bonds at **both** ends. With $\zeta<0$ the coupling share can be negative, so do not use a per-bond energy criterion; the stretch criterion is unambiguous.
- **Force jump in neighbours.** Breaking a bond changes $s_\perp$ for all bonds of nodes $i$ and $j$ at once, so their forces jump. For $\zeta>0$ this tends to relax neighbours (lower $s_\perp$); for $\zeta<0$ it loads them. Cascades can therefore be more abrupt for $\zeta<0$ (low $\nu$). Use the usual remedies: limit breaks per step and damp quasi-static runs.
- **Same heuristic status as BB.** The critical-state calibration is the same idealisation as Silling–Askari. §6.6 gives a first quasi-static fracture check. Dynamic tests (Kalthoff–Winkler, crack branching) and the crack path are still open.
- **Fixed $N_i$ keeps the damaged energy positive semi-definite.** A broken bond enters every sum as $s=0$, so the damaged energy is the intact quadratic form restricted to the subspace where the broken stretches vanish. It therefore stays PSD for every $\zeta$ in the admissible range, whatever the damage pattern. This does not hold if $N_i$ is updated.

### 6.6 Fracture-simulation check (`fracture_test.py`)

**Set-up (2D, linearised, quasi-static).**
- **Geometry and units.** A strip $120h$ long and $2(H+\delta)$ high, with $H = 10h$ and $\delta = 3h$ ($m=3$). Units are $c=t=h=s_0=1$.
- **Loading.** Fixed grips: the layers $|y|>H$ get $u=(0,\pm\Delta)$. A pre-crack of length $15h$ lies on $y=0$, and bonds within $\delta$ of the grips cannot fail.
- **Breaking.** Equilibrium is solved directly. The most over-stretched bond is broken one at a time, and $\Delta$ is raised only when no bond is critical.
- **Measurement.** Under fixed grips no external work is done during a break, so the drop in stored energy is exactly the dissipation $D$. Crack length is $a = (\text{broken crossing bonds}) / (\text{crossing bonds per unit length})$. The measured fracture energy is $G_{\rm meas} = dD/da$, fitted over steady growth, $a \in [30,55]$.

The two modes differ only in which bonds may break: *prescribed path* lets only bonds that cross $y=0$ break; *free path* lets any bond break.

| $\zeta$ | $\nu_{2D}$ | $G_0$ (§6.3) | prescribed: $G_{\rm meas}/G_0$ | prescribed: $G_{\rm meas}/G_0^{BB}$ | free: $G_{\rm meas}/G_0$ | free: off-plane share of $D$ |
|---|---|---|---|---|---|---|
| −0.5 | −0.11 | 17.17 | 1.40 | 1.18 | 2.14 | 0.30 |
| 0    | 0.33  | 20.25 | 1.45 | 1.45 | 2.17 | 0.29 |
| 0.5  | 0.60  | 23.33 | 1.47 | 1.70 | 2.14 | 0.30 |
| 1.0  | 0.78  | 26.41 | 1.50 | 1.95 | — (path leaves $y=0$) | — |
| 1.5  | 0.90  | 29.49 | 1.46 | 2.13 | — (path leaves $y=0$) | — |

Here $G_0^{BB}=\delta^4/4 = 20.25$ is the value that would result from ignoring the coupling, i.e. setting $\rho=0$.

**What the results show.**
- **The $\zeta$-dependence is captured.** With the calibrated $G_0(\zeta)$, the ratio stays within $1.45\pm0.05$ for $\zeta \in[-0.5,1.5]$, a range in which $G_{\rm meas}$ itself changes by a factor of 1.8. Without the $(1+\rho\zeta)$ factor the ratio would drift from 1.18 to 2.13. The residual spread of about ±4 % is the size of the lattice oscillation in §6.4. Against the lattice $G_0$, the ratio goes from 1.34 to 1.49.
- **The absolute factor (about 1.45, prescribed path) is not a TC-BBPD effect.** Standard BB ($\zeta=0$) shows it too. It is the usual discrete-lattice result that quasi-static one-at-a-time bond breaking dissipates more than the critical-state energy: each snap also releases elastic energy from the surrounding bonds. On a free path, a process zone about $\delta$ wide (off-plane breaks up to $|y|=3.5h$) adds roughly 30 % more dissipation. Both factors depend on resolution and on the breaking algorithm. They are not a defect of the $\zeta$ calibration.
- **For large $\zeta$ (here $\zeta\ge1$, $\nu_{2D}\gtrsim0.75$) the free-path crack leaves the mid-plane.** It runs at $y\approx-2\ldots-6$, so this measure of $G$ is undefined. Two explanations remain open: a genuine path instability of strongly coupled, high-$\nu$ materials, or a coarse-lattice ($m=3$) artefact. Separating them needs larger $m$.

A T-stress from the fixed grips is ruled out (`fracture_test.py ... --sliding`, `--H=30`; logs in `results/tstress/`):
- **Sliding grips** ($u_x$ free, so no lateral constraint): at $\zeta=0.5$ the result is unchanged, $G_{\rm meas}/G_0=2.18$ with an off-plane share of 0.33. At $\zeta=1.0$ and 1.5 the off-plane share jumps to 0.86 and 0.82, and off-plane damage fills the whole breakable band (|y| up to 6.5).
- **A taller strip with fixed grips ($H=30$)** behaves the same way: off-plane share 0.91 at $\zeta=1$, and no steady growth at $\zeta=1.5$.

So above $\zeta\approx1$ the damage spreads off the plane whatever the boundary conditions. The one-at-a-time `argmax` tie-breaking was not changed in these runs.

**This is high-$\nu$ behaviour, not a TC artefact.** The dynamic strip of §9.1 at $\nu_{2D}=7/9$ (free path, $\lambda=1.5$) arrests for tc, tc:LPS *and* OSB: none of them reaches steady growth. At $\nu_{2D}=0.43$ on the free path, tc:LPS and OSB both leave the plane (off-plane share of the broken bonds 0.61 and 0.55; measured $G$ 2.7 and 2.0 $G_0$), and the original tc stalls. A strongly constrained high-$\nu$ material spreads damage off the plane in both families of models.

**Still open.** Larger $m$ to see the absolute factor converge, and 3D. Dynamic loading: see §6.7.

### 6.7 Dynamic benchmarks (`dyn_tcbbpd.py`, `plot_benchmarks.py`)

Explicit 2D velocity-Verlet solver with nonlinear stretch, partial-volume weights, fixed $N_i$ and the §6.3 critical stretch. Its forces match the independent stiffness assembly of `fracture_test.py` to about $10^{-7}$ (`python dyn_tcbbpd.py check`). Figures: `results/branching.png`, `results/kalthoff.png`.

| Benchmark | Variant | $\zeta$ | $\nu_{2D}$ | Result |
|---|---|---|---|---|
| Branching (glass, 100×40 mm, σ = 12 MPa, δ = 1 mm, m = 4) | BB | 0 | 1/3 | starts 7.5 µs, 1331 m/s, branches at x ≈ 65–68 mm (~22 µs) |
| | TC, plane stress | −0.157 | 0.22 | starts 7.4 µs, 1339 m/s, branches at x ≈ 65–69 mm (~22 µs) |
| Kalthoff–Winkler (steel, 16.5 m/s, δ = 1.5 mm, m = 3) | BB | 0 | 1/3 | crack angle 68.8° |
| | TC, plane stress | −0.049 | 0.30 | 68.1° |
| | TC, plane strain | +0.154 | 0.429 | 67.0° (experiment ≈ 70°) |

**Head-to-head with OSB-PD.** `OSBModel` in `dyn_tcbbpd.py` is 2D LPS with ω = 1 and fixed $m_i$, on the same grid, bonds, breaking rule and integrator. Its 2D bulk modulus is $K=E_{2D}/(2(1-\nu_{2D}))$ and its shear modulus $G=E_{2D}/(2(1+\nu_{2D}))$. Its critical stretch comes from the same critical-state principle as §6.2:

$$
s_0^{\rm OSB}=\sqrt{\frac{G_0}{\delta\,(4K I_1+8G I_2)}},\qquad I_1=\int_0^1\varphi^2=0.0881309,\quad I_2=\int_0^1\varphi(1-\varphi)=0.1665170,
$$

where $\varphi(z)=\tfrac4\pi\int_z^1 r^3\arccos(z/r)\,dr$ is the fraction of $m$ in the crossing bonds (numerical quadrature; $\int_0^1\varphi=4/(5\pi)$ as a check).

Checks (`python dyn_tcbbpd.py check_osb`):
- **Quadratic displacement field against the Navier equation** (m = 4): OSB is within 0.03 % and TC within 1.3 %. TC uses the analytic $c$; OSB normalises by the lattice $m_i$.
- **Critical time step:** within 5 % of TC's (370–391 ns at dx = 1 mm), so neither model needs a smaller step. The OSB runs use the same fraction of the critical step (0.41) as the BB/TC runs.

| Benchmark | Model | $\nu_{2D}$ | $s_0$ | Result | Damaged area (D > 0.35) |
|---|---|---|---|---|---|
| Branching | BB | 1/3 | 1.62e-3 | starts 7.5 µs, 1331 m/s, branches x ≈ 68.4 mm | 92 mm² |
| | TC | 0.22 | 1.65e-3 | 7.4 µs, 1339 m/s, x ≈ 68.9 mm | 91 mm² |
| | OSB | 0.22 | 1.56e-3 | 7.8 µs, 1371 m/s, x ≈ 69.4 mm | 99 mm² |
| Kalthoff–Winkler | TC, plane stress | 0.30 | 0.0105 | 68.1° | 194 mm² |
| | OSB, plane stress | 0.30 | 0.0101 | 67.9° | 217 mm² |
| | TC, plane strain | 0.429 | 0.0097 | 67.0° | 206 mm² |
| | OSB, plane strain | 0.429 | 0.0096 | **62.5°** (upper crack; lower 65.6°, see resolution study) | 236 mm² |

- **Branching:** the three models agree to within the measurement resolution (branch point ±1 mm, speed ±3 %).
- **Kalthoff–Winkler, plane stress (ν2D = 0.30):** TC and OSB give the same angle.
- **Kalthoff–Winkler, plane strain (ν2D = 0.43):** on this grid (m = 3, dx = 0.5 mm) the OSB crack is flatter. Measured 3–25 / 25–50 / 50–80 mm from the notch tip, the upper crack is at 67.0 / 65.4 / 65.6° for TC and 62.5 / 63.6 / 63.5° for OSB. The resolution study below shows that this gap closes as dx is refined. At ν2D ≤ 1/3 the bands agree to within 0.6° across BB, TC and OSB.
- **Damage band:** OSB leaves a 10–15 % larger damaged area in every case. Part of this is OSB's 2–5 % lower $s_0$; the rest is a wider band, consistent with the dilatation term loading bonds near the crack faces (§7, "damaged zones").
**Resolution study, plane strain** (`run_study.sh`, `study_kw.py`; results in `results/study/`). Each grid was run with both models. Seeds 1 and 2 move every node randomly by up to 0.15·dx after the notch is cut; bonds are unchanged. Angles are the mean of the upper crack and the mirrored lower crack.

| m | dx (mm) | δ (mm) | Grid | TC angle, 3–25 / 25–50 / 50–80 mm | OSB angle | TC − OSB | OSB/TC main-crack area |
|---|---|---|---|---|---|---|---|
| 3 | 0.5 | 1.5 | regular | 66.9 / 65.3 / 65.6° | 64.1 / 64.4 / 64.4° | +2.8 / +1.0 / +1.1° | 1.15 |
| 3 | 0.5 | 1.5 | jitter, seed 1 | 67.3 / 66.0 / 65.9° | 66.9 / 65.4 / 65.2° | +0.4 / +0.6 / +0.7° | 1.19 |
| 3 | 0.5 | 1.5 | jitter, seed 2 | 68.5 / 66.3 / 66.3° | 64.1 / 63.5 / 63.2° | +4.3 / +2.7 / +3.1° | 1.17 |
| 4 | 0.5 | 2.0 | regular | 66.8 / 65.5 / 65.7° | 64.1 / 64.4 / 64.6° | +2.7 / +1.1 / +1.1° | 1.17 |
| 4 | 0.375 | 1.5 | regular | 69.0 / 67.0 / 67.1° | 68.3 / 66.7 / 66.9° | +0.7 / +0.2 / +0.2° | 1.15 |
| 3 | 0.25 | 0.75 | regular | 70.1 / 67.6 / 67.6° | 68.4 / 67.1 / 67.2° | +1.7 / +0.4 / +0.4° | 1.14 |

- **The angle gap is a grid-spacing effect.**
  - Whenever dx = 0.5 mm, OSB is 1–3° flatter, whether m = 3 or 4 (δ = 1.5 or 2 mm).
  - At fixed δ = 1.5 mm, refining from dx = 0.5 to 0.375 mm (m = 3 → 4) removes it.
  - At dx = 0.25 mm, both models give about 67–67.6° beyond 25 mm from the tip, within 0.4° of each other.
  - Both models move toward 70° as dx shrinks; OSB moves more. TC is steeper than OSB in every run, and only near the tip does a gap of 0.7–1.7° remain on the fine grids.
- **OSB is more sensitive to how the nodes are placed at dx = 0.5 mm.**
  - The problem is symmetric, so the upper and lower cracks should match.
    - On the regular m = 3 grid, OSB's differ by 3.1° near the tip and TC's by 0.2°.
    - On the jittered grids TC's differ by up to 2.7° and OSB's by up to 8°.
  - On both jittered grids OSB also starts a second crack at the back edge (x = 100 mm) on the mid-line between 30 and 60 µs. That crack branches and, for seed 2, pulls the upper main crack down to about 61°.
  - TC shows neither effect on any grid, and neither model does once dx ≤ 0.375 mm.
- **The wider OSB damage band is a model property.**
  - OSB's damaged area along the main cracks (|y| > 27 mm, D > 0.35) is 14–19 % larger in every run, independent of m, dx and δ.
  - The band width itself scales with δ.
- So, for this benchmark at ν2D = 0.43:
  - The two models converge to the same crack path.
  - TC gets there on coarser grids and is less sensitive to node placement.
  - Neither is shown to be more accurate against the experimental ≈ 70°.
- These are 2D runs with a 0.35 damage threshold and one jitter amplitude. Repeats on the fine grids were not run.

- Branching uses Ha & Bobaru's $G_0=135$ J/m². With $G_0=3.8$ J/m² the two 12 MPa waves meeting on the mid-line already exceed $s_0$ and the whole ligament fails at about 4 µs.
- Branching also uses a δ-thick no-fail layer along the loaded edges, with the traction spread over it as a body force.
- Both benchmarks are reproduced and TC-BBPD runs stably through dynamic fracture. Because $|\zeta|<0.16$ here, the results barely differ from BB; they do not yet show behaviour that BB cannot produce.

## 7. Positioning and caveats

### 7.1 Where TC-BBPD sits: a double-bond ordinary state-based model

The bond force acts along the bond but depends on the whole family, so TC-BBPD is an **ordinary state-based** model in Silling's (2007) sense. "Bond-based" in the name refers to the cost and the stretch-only kinematics, not to the class.

Inserting the definition of $s_\perp$ (§2.1) into the energy (§2.2) gives a double sum over **pairs of bonds** of the same node:

$$
W_{\rm coupling}=\frac{\zeta}{4N}\iint_{\mathcal H\times\mathcal H} c\,r\,c'\,r'\,\sin^2\theta(\boldsymbol\xi,\boldsymbol\xi')\;s\,s'\;dV\,dV'
=\frac{\zeta}{4N}\big(S_0^2-\mathbf S:\mathbf S\big),
$$

with $S_0=\int c\,r\,s\,dV$ and $\mathbf S=\int c\,r\,s\,\mathbf n\otimes\mathbf n\,dV$. Because $S_0=\mathrm{tr}\,\mathbf S$, the coupling is twice the second invariant of the node's stretch tensor $\mathbf S$; in 2D it is $2\det\mathbf S$. The identity was checked numerically for random families in 2D and 3D (agreement to $10^{-16}$).

This is exactly the **double-bond** structure of Scabbia, Zaccariotto & Galvanetto (CMAME 427 (2024) 117059, doi 10.1016/j.cma.2024.117059; full text checked). Their Eq. (22) is

$$
W=\frac{1}{2m}\int_{\mathcal H}\underline k\langle\boldsymbol\xi\rangle\,\underline\omega\,\underline e^2\,dV'
+\frac{1}{2m^2}\iint_{\mathcal H\times\mathcal H}\underline\lambda\langle\boldsymbol\xi,\boldsymbol\zeta\rangle\,\underline\omega\langle\boldsymbol\xi\rangle\,\underline\omega\langle\boldsymbol\zeta\rangle\,|\boldsymbol\xi|\,|\boldsymbol\zeta|\,\underline e\langle\boldsymbol\xi\rangle\,\underline e\langle\boldsymbol\zeta\rangle\,dV'\,dV'' ,
$$

with a single-bond micromodulus $\underline k$ and a symmetric double-bond micromodulus $\underline\lambda\langle\boldsymbol\xi,\boldsymbol\zeta\rangle=\underline\lambda\langle\boldsymbol\zeta,\boldsymbol\xi\rangle$ (needed for the major symmetry, their App. A). With $\underline e=r\,s$, TC-BBPD is this energy with

$$
\underline k=\text{const (BB)},\qquad
\underline\omega\,\underline\omega'\,\underline\lambda\;\propto\;\frac{\zeta}{N}\,c\,c'\,\sin^2\theta(\boldsymbol\xi,\boldsymbol\zeta).
$$

So the **energy class is theirs**; TC-BBPD is a particular kernel choice inside it.

**How their kernels differ.** Scabbia et al. choose polynomial micromoduli in the bond components, fitted to the anisotropic elasticity tensor:
- 2D, Eq. (29): $\underline\lambda=\lambda_{xyxy}\,n_xn_y\,n'_xn'_y$, a single separable term. Eq. (28): $\underline k$ is a 4th-order polynomial in $\mathbf n$.
- 3D, Eq. (33): only the mixed (shear-type) products $n_in_j\,n'_kn'_l$ that the Cauchy relations restrict.
- Isotropic materials are handled as a special case of anisotropic ones (their Remark 2). For 2D isotropy, Eq. (30f) gives $\lambda_{xyxy}=64(C_{xyxy}-C_{xxyy})\neq0$ unless the Cauchy relation holds. The kernels stay tied to the $x,y$ axes: the response is isotropic for **homogeneous** deformation (their Fig. 8), but the kernel itself is not rotation-invariant.
- Their Eq. (17) shows that classical isotropic OSB-PD is the case of constant micromoduli, i.e. the dilatation term.
- The paper has **no damage or fracture**. Its conclusions call it the first step towards anisotropic fracture.

TC-BBPD's kernel $\sin^2\theta=1-(\mathbf n\cdot\mathbf n')^2$ depends only on the **angle between the two bonds**. It is rotation-invariant at the bond-pair level, so the model is isotropic for any deformation, not only homogeneous ones, and a crack sees the same kernel in every direction. In 2D it expands to $1-n_x^2n_x'^2-n_y^2n_y'^2-2\,n_xn_yn'_xn'_y$; the Scabbia 2D kernel keeps only (a multiple of) the last, axis-dependent product.

### 7.2 Comparison with related models

| Model | Kinematics | Coupling between bonds | Free $\nu$ | Relation to TC-BBPD |
|---|---|---|---|---|
| BB-PD (Silling 2000) | stretch | none | no (Cauchy relation; Trageser & Seleson 2020) | $\zeta=0$ |
| OSB-PD / LPS (Silling 2007; Madenci & Oterkus) | stretch | via dilatation $\theta$ | yes | Same class. A **constant** double-bond kernel gives $(\int c\,r\,s)^2\propto\theta^2$, i.e. BB + dilatation. |
| Double-bond OSB (Scabbia et al. 2024) | extension | general symmetric pair kernel $\underline\lambda$ | yes, fully anisotropic | **Same energy class.** Kernels are axis-aligned polynomials ($\lambda_{xyxy}n_xn_yn'_xn'_y$ in 2D), also for isotropic materials; no fracture. TC-BBPD = rotation-invariant $\sin^2\theta$ kernel + BB single-bond term. |
| Continuum-kinematics-inspired PD (Javili, McBride, Steinmann; refs [47–49] in Scabbia et al.) | lengths, areas, volumes of point pairs, triplets, quadruplets | multi-body (3- and 4-point) potentials | partly (some coefficients fixed, per Scabbia et al.) | Different kinematics: area and volume changes include angle changes. Not read in full. |
| BB-PD with bond transverse deformation (Li, Zhu, Du & Shao, IJRMMS 190 (2025) 106099; full text read) | stretch $\ell$, transverse deformation $\ell'=\boldsymbol\varepsilon:(\mathbf I-\mathbf n\otimes\mathbf n)$ (3D; $\mathbf t'\cdot\boldsymbol\varepsilon\cdot\mathbf t'$ in 2D) and shear $\boldsymbol\gamma=\mathbf n\cdot\boldsymbol\varepsilon\cdot(\mathbf I-\mathbf n\otimes\mathbf n)$, all from a **local strain tensor** $\boldsymbol\varepsilon$ at the node (implementation of their ref. 19, Li, Zhu & Ni, CMAME 358 (2020) 112625) | through $\boldsymbol\varepsilon$ | yes | **Closest idea and name.** Forces $\mathbf f=\tfrac{c}{\xi}(\ell+\alpha_v\ell')\mathbf n+\tfrac{\kappa}{\xi}\boldsymbol\gamma$: three constants $c,\alpha_v,\kappa$ for two elastic constants, with $\alpha_v=\nu/(1-\nu)$ (3D, plane strain) or $\nu$ (plane stress) set by analogy. Non-central. The energy is written per bond as a function of $\boldsymbol\varepsilon$ and used for $\mathbb C=\partial^2W/\partial\boldsymbol\varepsilon^2$; forces are not derived from it for non-uniform states. Angular momentum is shown only for uniform $\boldsymbol\varepsilon$ (their Eqs. 49–51). Their §4 rejects the central-only branch $\kappa=0$ because $\alpha_v<0$ for $\nu<1/4$ ("unrealistic"). Quasi-static only (implicit, FE coupling at the boundaries), per-bond normal/shear energy failure with $G_s=2.5G_c$. See §7.3 for the relation to TC-BBPD. |
| Unified BB-PD (Guan & Guo, Appl. Math. Model. 128 (2024) 609–629) | stretch + mean strain $\varepsilon_m$ | through $\varepsilon_m$ from a least-squares strain identification | yes, $(-1,1/2]$ | Central forces $[(1-\beta)c\,\varepsilon_m+\beta c\,s]\,\mathbf e$, but no energy functional; single-bond $s_0$. |
| Tensor-involved / unified BB-PD (Tian et al. 2024, arXiv 2410.10175) | full relative displacement $\boldsymbol\eta$ | none | yes | Different: non-central single-bond force $\mathbf f\propto\mathbb D:(\boldsymbol\xi\otimes\boldsymbol\xi)\,\boldsymbol\eta$. Has its own $\nu$-dependent $s_0$. |
| Conjugated bond-pair / conjugated-shear (Wang, Zhou et al.; Zhou & Yu 2021) | stretch + angle change of bond pairs | 3-body angular | yes | Different: couples rotations, not stretch products. |
| Rotation / micropolar / beam bonds (Gerstle; Diana & Casolo; Zhu & Ni 2017) | stretch + rotation or tangential displacement | via rotation DOFs | yes | Different: extra DOFs or a defined local rotation. |
| Compensation and bond-type schemes (Liu & Hong 2012; MBB-PD 2023) | stretch | ad hoc correction forces / bond classes | yes | Different: no single variational kernel. |
| Extended BB-PD (Huang et al. 2015; Li et al. 2020) | stretch | none; radial attenuation of the micromodulus | **no** | Not a free-$\nu$ model (per external report). The free-$\nu$ model of that group is the uni-bond dual-parameter PD (Huang et al., EFM 222 (2019) 106685), with non-central tangential stiffness. |

### 7.3 What is known and what appears new

**Known (not to be claimed):**
- force depending on the family's stretches with central forces (ordinary state-based PD);
- the double-sum, bond-pair form of the energy with a symmetric pair kernel, and its force and modulus states (Scabbia et al. 2024, Eqs. 21–26 and App. A). The §2.3 force is a special case of their Eq. (24);
- making the bond force depend on the bond's **transverse deformation** (Li, Zhu, Du & Shao 2025, from a local strain tensor; Hu & Madenci 2016 use "transverse" bonds in a different, through-thickness sense). The name "transverse stretch" should be presented as a bond-stretch-based, variational version of this idea, not as a new idea. Under uniform strain TC-BBPD's $s_\perp$ is a combination of their $\ell'$ and $\ell$: $s_\perp\propto 2\ell'+\ell$ in 3D and $3\ell'+\ell$ in 2D (constant micromodulus). So for homogeneous deformation TC-BBPD **is** their central-only branch $\kappa=0$, reparametrised. What differs: (a) $s_\perp$ is built from scalar bond stretches, so there is no strain reconstruction, no rotation to remove and no shear force; forces are central and balance linear and angular momentum for any deformation; (b) one energy functional for any (non-uniform, damaged) state, so dynamics conserve energy and §6.5 / §8.1 give positive semi-definiteness under damage; (c) they reject the $\kappa=0$ branch for $\nu<1/4$ because the coupling becomes negative; §4 shows that a negative coupling ($\zeta<0$, $\nu<1/4$ in 3D) is stable for all $\nu\in(-1,\tfrac12)$, so the rejection is unnecessary; (d) the fracture calibration $\rho$, the surface correction and dynamic fracture, none of which they have. Their advantage: an explicit shear failure mode ($G_s$) and compression (wing-crack) tests, which TC-BBPD has not done;
- the energy structure itself. §8.1 shows that the TC energy at a node is exactly the Cauchy energy of the least-squares strain fitted to the bond stretches, plus a BB penalty on the non-affine part of the stretches. This is the structure of stabilised correspondence models (a strain-based energy plus a penalty on non-uniform deformation) and of least-squares-strain BB variants (Guan & Guo 2024). TC-BBPD's distinguishing points are therefore the kinematics and the weight, not the structure: the strain is fitted from scalar stretches only (no rotation), the forces are central, the penalty weight is fixed by the BB term, and the original form needs no inverse. The surface correction of §8.3 is the same idea, used near surfaces with an explicit inverse;
- two independent elastic constants. For homogeneous strain, isotropy makes any quadratic energy in $\mathbf S$ reduce to the usual $(\lambda,\mu)$ form, so TC-BBPD is **elastically equivalent** to BB + dilatation models under uniform deformation. $\nu(\zeta)$ and $c(\zeta)$ (§3) are a new parametrisation, not new elastic behaviour.

**Not found in the literature searched (candidate contributions):**
1. A **rotation-invariant** double-bond kernel: $\sin^2\theta$ of the angle between the two bonds ("transverse stretch"). Scabbia et al. use axis-aligned polynomial kernels; classical OSB uses a constant one. The $\sin^2\theta$ kernel excludes the bond itself, vanishes between collinear bonds, is isotropic for any deformation, and gives the spectrum $\{1,\,1+\zeta,\,1-\zeta/5\}$ of §4 and the O(n) moment evaluation of §5.
2. **Damage for a double-bond model.** Scabbia et al. treat elasticity only. The fracture-energy factor $G_0=G_0^{BB}(1+\rho\zeta)$ with $\rho_{3D}=115/378$ and $\rho_{2D}=1-(1919-90\,\mathrm G)/(840\pi)$ (§6.2) and the fracture checks of §6.6–6.7 were not found anywhere. Dilatation-including critical-stretch calibrations exist for classical OSB models (Madenci & Oterkus 2014; Zhang & Qiao, IJF 211 (2018) and EFM 232 (2020); Karpenko, Oterkus & Oterkus, IJF 226 (2020)) and a $\nu$-dependent $s_0$ exists for the non-central Ti-PD (Tian et al. 2024). Multi-neighbour CPD fracture (Tian & Zhou 2021; Friebertshäuser et al. 2022) uses fitted or borrowed OSB values. None integrates the $\sin^2\theta$ pair energy across the crack plane, which is what gives $\rho$.
3. The fixed-$N$ argument that damage keeps the energy positive semi-definite (§6.5), generalised in §8.1 to any coupling matrix $\mathbf Q_i$. Probably known informally.
4. The node-wise tensor surface correction of §8.3 for a double-bond model, with exact moduli at every node and stability for any family and damage pattern. Its closeness to stabilised-correspondence constructions has to be checked before it is claimed.

**Differences only appear in non-uniform and damaged states.** Near surfaces and crack faces, the sin² kernel, a constant (dilatation) kernel and the axis-aligned Scabbia kernel weight the surviving bonds differently. A paper should cite Scabbia et al. 2024 as the general framework and show an advantage of the sin² choice there. A first TC-versus-LPS comparison is in §6.7: equal results at ν2D ≤ 0.3, At ν2D = 0.43, LPS gives a 1–3° flatter Kalthoff–Winkler crack at dx = 0.5 mm. The gap closes with grid refinement, so it is a slower-convergence effect, not a different converged path. LPS also gives grid-dependent asymmetry and spurious back-edge cracks on jittered coarse grids. Its damage band is 14–19 % wider at every resolution. Still needed: TC-BBPD versus LPS and versus the Scabbia isotropic kernel at the same $\nu$ (ideally far from 1/3), comparing surface effects, crack paths for cracks at several angles to the grid axes, and dissipated energy.

**Search limits.** The search (Nov 2026) used web search, the arXiv text of Tian et al., the full text of Scabbia et al. 2024 and an external literature report covering the 40 entries of `references_to_check.md` plus five additions. Li, Zhu, Du & Shao 2025 was then read in full (Nov 2026), and the Scabbia et al. Eqs. (28)–(30) were re-checked against `report/orientation.py` (identical constants at $\nu_{2D}=0.2,0.3,0.43$). Still to be read in full before a publication claim: Tian & Zhou 2021 (fracture calibration), Friebertshäuser et al. 2022 and de Villiers et al. 2025 (CPD, open access). A Li & Zhu CMAME 2024 paper cited by the report could not be found.

### 7.4 Caveats

- **Not strictly bond-based.** The bond force depends on the neighbourhood. This is the price of a free Poisson's ratio, since any strictly pairwise central-force model obeys the Cauchy relation.
- **Constant ζ only.** The derivation is for constant $\zeta$ and isotropic, small-strain linearisation. §8 allows a non-constant $c(r)$ and a per-node $\mathbf Q_i$; with a general target $\mathbf C$ the same construction gives anisotropic elasticity. The nonlinear model itself is objective and hyperelastic for any deformation.

## 8. Phase 1: folded form, lattice-consistent constants, surface correction

Implemented in `dyn_tcbbpd.py` as options of the TC variants: `tc:L`, `tc:LP`, `tc:LPS` (and the same for `tc-strain`).
- **L:** lattice-calibrated $c_0,\zeta$.
- **P:** parabolic micromodulus $c(r)=c_0\,(1-r^2/\delta^2)$.
- **S:** surface correction.

Any option also replaces the continuum $s_0$ by the lattice critical-state value (§8.4). Checks: `python dyn_tcbbpd.py check_navier | check_G | check_energy | check_patch | check_dt`.

### 8.1 Folded form and an exact node-level decomposition

**Folded form.** In Mandel notation, $\boldsymbol\phi(\mathbf n)=(n_x^2,\ n_y^2,\ \sqrt2\,n_xn_y)$, so $\mathbf n\cdot\boldsymbol\varepsilon\cdot\mathbf n=\boldsymbol\phi\cdot\boldsymbol\varepsilon$. With $\mathbf S_i=\sum_k w_{ik}\,s_{ik}\,\boldsymbol\phi_{ik}$ (3 numbers per node), the coupling energy is $\tfrac12\,\mathbf S_i^{\mathsf T}\mathbf Q_i\,\mathbf S_i$ with

$$
\mathbf Q_i^{\rm TC}=\frac{\zeta}{2N_i}\begin{pmatrix}0&1&0\\1&0&0\\0&0&-1\end{pmatrix},
\qquad
\mathbf f_{ij}=c_{ij}\big[s_{ij}+\boldsymbol\phi_{ij}\cdot(\mathbf q_i+\mathbf q_j)\big]\mathbf e_{ij},\quad \mathbf q_i=\mathbf Q_i\mathbf S_i .
$$

- **Same force as §5,** checked against the old `dyn_tcbbpd.py` (max difference $1\times10^{-16}$).
- **Cost:** one 3-vector per node and one dot product per bond end; about 14 % faster in numpy.
- **Hyperelastic for any symmetric $\mathbf Q_i$:** forces equal $-\partial E/\partial\mathbf u$ to $4$–$6\times10^{-10}$ for every variant below, with 10 % of bonds broken (`check_energy`).

**Decomposition.** Let $\mathbf M_i=\sum_k w_{ik}\boldsymbol\phi_{ik}\boldsymbol\phi_{ik}^{\mathsf T}$, and let $\tilde{\boldsymbol\varepsilon}_i=\mathbf M_i^{-1}\mathbf S_i$ be the $w$-weighted least-squares strain fitted to the bond stretches ($s\approx\mathbf n\cdot\tilde{\boldsymbol\varepsilon}\cdot\mathbf n$). Splitting $s=\boldsymbol\phi\cdot\tilde{\boldsymbol\varepsilon}+r$ with $\sum w\,r\,\boldsymbol\phi=0$ gives, exactly and for any $\mathbf Q_i$:

$$
\boxed{\;W_i=\frac14\sum_k w_{ik}\big(s_{ik}-\mathbf n_{ik}\cdot\tilde{\boldsymbol\varepsilon}_i\cdot\mathbf n_{ik}\big)^2+\frac12\,\tilde{\boldsymbol\varepsilon}_i:\mathbf C_i:\tilde{\boldsymbol\varepsilon}_i,\qquad \mathbf C_i=\tfrac12\mathbf M_i+\mathbf M_i\mathbf Q_i\mathbf M_i\;}
$$

$\mathbf C_i$ is the node's stiffness under homogeneous strain. The identity was checked for random families in 2D and 3D (difference $\le 1.4\times10^{-16}$).

So TC-BBPD has two parts:
- the Cauchy energy of a least-squares strain fitted to the bond stretches;
- a BB-type penalty on the non-affine part of the stretches, with the fixed weight $\tfrac14 c\,r$.

Consequences:

- **Stability for any profile and any discrete family.** $W_i\ge0$ for every deformation iff $\mathbf C_i$ is positive definite, and then the only zero modes are rigid motions.
  - This extends §4 from the continuum, constant-$c$ case to non-constant $c(r)$, truncated surface families and the lattice.
  - With broken bonds and $\mathbf Q_i$ fixed at its reference value, $\mathbf M_{\rm intact}\preceq\mathbf M_{\rm ref}$ gives $\mathbf M_{\rm intact}^{-1}\succeq\mathbf M_{\rm ref}^{-1}$, so the damaged energy stays PSD. This is the §6.5 result, now for any $\mathbf Q_i$.
- **Positioning (§7).** Stabilised correspondence models and least-squares-strain BB variants (Guan & Guo 2024) share this structure: a strain-based energy plus a penalty on the non-affine deformation. Here:
  - the fit uses only the scalar stretches (3 components in 2D, no rotation);
  - the forces stay central;
  - the penalty weight is fixed by the BB term;
  - the original form needs no matrix inverse.

  §7.3 is updated accordingly.

### 8.2 Lattice-calibrated constants (L) and micromodulus profile (P)

$c_0$ and $\zeta$ are chosen so that the interior lattice node has exactly the target $C_{11}$ and $C_{12}$. Both parts of $\mathbf C_i$ are linear in $c_0$, so

$$
\zeta=\frac{\nu B_{11}-B_{12}}{T_{12}-\nu T_{11}},\qquad c_0=\frac{C_{11}^t}{B_{11}+\zeta T_{11}},
$$

with $\mathbf B=\tfrac12\mathbf M$ and $\mathbf T=\mathbf M\mathbf Q^{\rm TC}(\zeta{=}1)\mathbf M$. The partial-volume rule is the one in `make_bonds`, and the profile is cut at $r=\delta$.

For a quadratic displacement field on a centrosymmetric lattice, the Navier residual at an interior node is exactly the error of that node's homogeneous moduli (the long-wave limit). The test therefore measures the lattice moduli. Entries are error % / isotropy ratio $2C_{66}/(C_{11}-C_{12})$, which is 1 when exact:

| ν2D | m | tc (analytic) | tc:L | tc:LP | tc:LPS | OSB |
|---|---|---|---|---|---|---|
| 0.30 | 3 | 1.93 % / 0.927 | 1.33 % / 0.928 | 0.91 % / 0.950 | 0 / 1 | 0.24 % |
| 0.30 | 4 | 1.26 % / 0.982 | 0.33 % / 0.982 | 0.14 % / 0.992 | 0 / 1 | 0.04 % |
| 0.30 | 6 | 0.57 % / 0.987 | 0.23 % / 0.987 | 0.09 % / 0.995 | 0 / 1 | 0.04 % |
| 0.43 | 3 | 1.95 % / 0.935 | 0.96 % / 0.936 | 0.66 % / 0.956 | 0 / 1 | 0.19 % |
| 0.43 | 4 | 1.26 % / 0.984 | 0.24 % / 0.984 | 0.10 % / 0.993 | 0 / 1 | 0.03 % |
| 0.43 | 6 | 0.58 % / 0.989 | 0.17 % / 0.989 | 0.07 % / 0.995 | 0 / 1 | 0.03 % |

- **L** removes the $C_{11},C_{12}$ error; what is left is the lattice anisotropy of $C_{66}$.
- **P** roughly halves that anisotropy, because it gives more weight to the short, better-sampled bonds.
- **S** (§8.3) makes it exactly zero by construction.
- **OSB** is nearly exact here because it normalises by the lattice $m_i$.

### 8.3 Surface correction (S)

Choose $\mathbf Q_i$ per node so that every node, interior or surface, has exactly the target stiffness $\mathbf C$:

$$
\boxed{\;\mathbf Q_i=\mathbf M_i^{-1}\big(\mathbf C-\tfrac12\mathbf M_i\big)\mathbf M_i^{-1}\;}\qquad\Longrightarrow\qquad
W_i=\frac14\sum_k w_{ik}\big(s_{ik}-\mathbf n\cdot\tilde{\boldsymbol\varepsilon}_i\cdot\mathbf n\big)^2+\frac12\,\tilde{\boldsymbol\varepsilon}_i:\mathbf C:\tilde{\boldsymbol\varepsilon}_i .
$$

- **Reference family, no runtime cost.** $\mathbf M_i$ uses the reference family and is fixed; like $N_i$, it includes pre-cracked bonds. $\mathbf Q_i$ is precomputed (6 numbers per node), and the corrected kernel measured the same time as the uncorrected one.
- **Stable whenever $\mathbf C$ is positive definite,** for any family shape and any damage pattern (§8.1). Eigenvalue check on a free 20×14 plate, m = 3, for ν2D = −0.5, 0, 0.3, 0.45 and 0.9, intact and with 30 % of bonds broken at random: exactly 3 zero modes, all others positive. The uncorrected model passes the same test.
- **Direction-aware.** It is a tensor correction, so it removes the direction-dependent bias inside the boundary layer, which scalar per-bond factors cannot (point 2.2 of the external review).
- **Small change in the interior.** The lattice $\mathbf M$ is not exactly isotropic, so $\mathbf Q_{\rm bulk}$ differs from $\mathbf Q^{\rm TC}$ by the small $C_{66}$ correction of §8.2. In the continuum limit $\mathbf Q_{\rm bulk}\to\mathbf Q^{\rm TC}$.
- **The $\sin^2\theta$ bond-pair picture holds only in the bulk.** At surface nodes the model is the decomposition above with a general $\mathbf Q_i$.
- **Crack faces created during a run are not corrected,** because $\mathbf M_i$ is fixed. This is the same convention as fixed $N_i$ (§6.5).

**Static patch test** (`check_patch`).
- **Set-up:** a 60×30 plate with m = 3 ($\delta/W=0.1$), free lateral edges and $u_x=\varepsilon_0x$ on grip layers of width $\delta$. The continuum answer is uniform uniaxial stress.
- **$E_{\rm eff}$:** the reaction divided by the strain fitted in the middle third.
- **$\nu_{\rm eff}$:** $-\varepsilon_{yy}/\varepsilon_{xx}$ in the middle third.
- **Edge dev.:** the RMS deviation of $\mathbf u$ from the linear fit, divided by $\varepsilon_0W$.

| ν2D | variant | $E_{\rm eff}/E$ | $\nu_{\rm eff}$ | edge dev. |
|---|---|---|---|---|
| 0.30 | tc | 1.021 | 0.285 | 1.2e-3 |
| 0.30 | tc:L | 0.977 | 0.302 | 1.3e-3 |
| 0.30 | tc:LP | 0.983 | 0.301 | 6.0e-4 |
| 0.30 | **tc:LPS** | **1.000** | **0.299** | 5.6e-4 |
| 0.30 | OSB | 1.061 | 0.286 | 1.9e-3 |
| 0.43 | tc | 1.021 | 0.419 | 1.6e-3 |
| 0.43 | tc:L | 0.977 | 0.432 | 1.6e-3 |
| 0.43 | tc:LP | 0.983 | 0.431 | 8.7e-4 |
| 0.43 | **tc:LPS** | **1.000** | **0.428** | 5.3e-4 |
| 0.43 | OSB | 1.068 | 0.418 | 2.4e-3 |

With S, the free-edge plate reproduces the continuum $E$ and $\nu$ to 0.05 %. Without it, the surface layer shifts $E$ by 2–7 % and $\nu$ by up to 5 %; OSB is affected the most.

### 8.4 Lattice critical stretch

$s_0$ follows from the §6.2 critical state evaluated on the lattice (`lattice_G`), with the actual $c_0$, profile, partial volumes and bulk $\mathbf Q$. The crack runs between two node rows, and per unit length $G=\sum_{\rm rows}V\,W_{\rm row}/h$. A 45° crack along $y=x+h/2$ serves as a check.

The table gives the lattice $G$ divided by the continuum value $c\,\delta^4s_0^2(1+\rho_{2D}\zeta)/4$, both with the analytic constants (`check_G`):

| ν2D | m | 0° | 45° | tc:LPS, 45°/0° | $s_0$(tc:LPS) / $s_0$(tc) |
|---|---|---|---|---|---|
| 0.22 | 3 | 1.036 | 1.050 | 1.010 | 1.127 |
| 0.22 | 4 | 1.022 | 1.028 | 1.002 | 1.107 |
| 0.30 | 4 | 1.021 | 1.028 | 1.001 | 1.107 |
| 0.43 | 3 | 1.033 | 1.050 | 1.007 | 1.125 |
| 0.43 | 4 | 1.020 | 1.028 | 1.000 | 1.107 |
| 0.43 | 6 | 1.009 | 1.013 | 1.002 | 1.102 |

- **Analytic constants:** the lattice stores 2–4 % more energy than the calibration assumes for a crack along a row, and 3–5 % more for a 45° crack.
- **tc:LPS:** the dependence of $G$ on crack direction drops to ≤ 1 % at m = 3 and ≤ 0.2 % at m ≥ 4.
- **Parabolic profile:** it raises $s_0$ by about 11 %, as expected, because $G$ weights long bonds more than the moduli do. In the continuum, switching from constant to parabolic changes $\int g\,q^3/\int g\,q^2$ from 3/4 to 5/8, i.e. $s_0\times1.095$, before $\rho$ and lattice effects.

### 8.5 Time step

The parabolic profile stiffens the short bonds. Critical step $2/\omega_{\max}$ for the Kalthoff–Winkler material, dx = 1 mm, m = 3:

| | tc-strain | :L | :LP | :S | :LPS |
|---|---|---|---|---|---|
| critical dt (ns) | 371 | 379 | 292 | 352 | 256 |

Phase-1 variants therefore take their step from $\omega_{\max}$, with the same fraction (0.41) as all other runs. tc:LPS needs about 1.45× more steps than tc.

### 8.6 Dynamic benchmarks with tc:LPS (`compare_phase1.py`, `results/phase1/`)

Same set-ups and measurements as §6.7, one run each (KW: m = 3, dx = 0.5 mm, regular grid; branching: m = 4, dx = 0.25 mm). The damage index is weighted by $c\,\beta$, so with the parabolic profile the long bonds count less, and damaged areas are not comparable with the constant-$c$ runs. The table therefore uses the number of bonds broken after the start (pre-cut bonds subtracted).

| | tc (§6.7) | tc:LPS | OSB |
|---|---|---|---|
| KW plane strain, $s_0$ | 0.0097 | 0.0109 | 0.0096 |
| KW initiation | 26.1 µs | 26.2 µs | 25.8 µs |
| KW angle, upper crack, 3–25 / 25–50 / 50–80 mm | 67.0 / 65.4 / 65.6° | 67.5 / 66.1 / 66.2° | 62.5 / 63.6 / 63.5° |
| KW angle, lower crack | 66.8 / 65.2 / 65.5° | 69.8 / 67.3 / 67.3° | 65.6 / 65.1 / 65.3° |
| KW bonds broken by 75 µs | 10 715 | 9 114 (−15 %) | 12 301 (+15 %) |
| Branching: initiation / tip speed | 7.4 µs / 1339 m/s | 7.9 µs / 1345 m/s | 7.8 µs / 1371 m/s |
| Branching: branch point | 68.9 mm | 69.1 mm | 69.4 mm |
| Branching: bonds broken by 36 µs | ≈ 22 400 | ≈ 20 100 (−10 %) | ≈ 24 100 |

- **No change in the qualitative results.** Branching location, tip speed and the KW path are the same to within the measurement resolution of §6.7. tc:LPS initiates the branching crack 0.5 µs later, consistent with its 11 % higher $s_0$ and the same $G_0$.
- **KW angle.** The mean of the upper and lower cracks moves 1.2–1.8° towards the experimental 70° (68.7 / 66.7 / 66.8°). However, the upper and lower cracks differ by 1–2.3°, against ≤ 0.2° for tc on the same grid; OSB differs by up to 3.1°. One run cannot say whether this is a systematic shift or node-placement sensitivity, and the §6.7 jitter study suggests a ±1–3° spread at this resolution.
- **Narrower damage band.** 10–15 % fewer bonds break for the same crack length; tc lies between tc:LPS and OSB.
- **Cost.** Wall time is about the same per step; the step count is about 1.45× higher (§8.5).

**Resolution and jitter study** (`study_kw.py`, `results/study/summary.txt`).
- **Grids:** m = 3 at dx = 0.5 and 0.25 mm; m = 4 at dx = 0.5 and 0.375 mm.
- **Jitter:** seeds 1 and 2 move every node by up to 0.15 dx and keep the connectivity.
- **Angles** are the mean of the upper and lower cracks, in the bands 3–25 / 25–50 / 50–80 mm.

| | tc | tc:LPS | OSB |
|---|---|---|---|
| m3, dx 0.5, 3–25 mm band, seeds 0 / 1 / 2 | 66.9 / 67.3 / 68.5° | 68.7 / 68.6 / 68.8° | 64.1 / 66.9 / 64.1° |
| spread over the three seeds (3–25 / 25–50 mm) | 1.6 / 0.9° | **0.25 / 0.5°** | 2.8 / 2.4° |
| m3, dx 0.25 (δ = 0.75 mm), seed 0 | 70.1 / 67.6 / 67.6° | 69.0 / 67.3 / 67.5° | 68.4 / 67.1 / 67.2° |
| m4, dx 0.375 (δ = 1.5 mm), seed 0 | 69.0 / 67.0 / 67.1° | 70.7 / 67.6 / 67.7° | 68.3 / 66.7 / 66.9° |
| upper − lower crack, seeds 1, 2 (3–25 mm) | −0.9, +2.7° | −3.2, −0.6° | +1.9, −8.0° |

- **All three models converge to the same path.** At δ = 0.75 mm they agree to within 1.7° near the notch and 0.5° beyond 25 mm (67.1–67.6°). The coarse-grid differences between the models in §6.7 and in the table above are resolution effects.
- **tc:LPS is the most robust to node placement.** Its mean angle moves by 0.25° over three grids at dx = 0.5 mm, against 1.6° for tc and 2.8° for OSB. On the jittered grids OSB also breaks bonds along the far edge of the specimen (163–209 nodes). This raises its broken-bond count to 1.6–1.9 times that of tc:LPS.
- **The symmetric pair still differs.** On jittered grids the upper and lower cracks of tc:LPS differ by up to 3.2° near the notch, and those of OSB by up to 8°. A single crack is therefore not a converged measurement at dx = 0.5 mm. The fine-grid repeats (§10.1) test this at δ = 0.75 mm.

### 8.7 Status of phase 1

Done:
- folded kernel (§8.1);
- lattice $c_0,\zeta$ (§8.2);
- parabolic profile (§8.2);
- tensor surface correction (§8.3);
- lattice $s_0$ (§8.4);
- stability for these variants, proven (§8.1) and checked numerically;
- dynamic re-runs at one resolution (§8.6).

Done in later phases:
- **dissipation with tc:LPS**, measured dynamically instead of quasi-statically (§9.1);
- **resolution and jitter study** (§8.6, table above), with fine-grid repeats in §10.1;
- **3D**, with 6-component Mandel vectors (§10.2).

Not done:
- **Quasi-static dissipation test with tc:LPS.** `fracture_test.py` still uses its own constant-$c$ assembly.
- **Surface correction on crack faces created during a run.** By design, these faces are not corrected.

## 9. Phase 2: dissipation, damage-dependent coupling, mixed-mode criterion

### 9.1 Dissipated energy of a running crack (`energy_test.py`, `results/energy/`)

**Set-up (2D, explicit dynamics, nonlinear stretch).**
- **Material and grid.** Glass ($E$ = 72 GPa, $\rho$ = 2440 kg/m³, $G_0$ = 135 J/m²); dx = 0.25 mm, m = 3 unless stated.
- **Geometry.** A strip 100 mm long and $2H$ = 10 mm high, with grip layers above and below and a pinned right end. A pre-crack 10 mm long lies on $y=0$.
- **Loading.** The initial state $u=(0,\varepsilon y)$, $v=0$ is exact equilibrium without the pre-crack, and the grips and the right end stay there. So no external work is done and $D(t)=E_0-U-K$ is exactly the energy taken by broken bonds. An intact strip keeps $|U+K-E_0|/E_0$ at Verlet round-off.
- **Load level.** Far behind the tip both halves are stress free, so the energy released per unit crack length is $C_{22}\varepsilon^2H$. It is set to $\lambda G_0$.
- **Measurement.** $G_{\rm meas}=dD/da$, fitted over 30–80 % of the free length. The crack length $a$ is the number of broken crossing bonds divided by the crossing bonds per unit length.
- **Path.** *Prescribed:* only bonds crossing $y=0$ may break. *Free:* any bond may break, except within δ of the grips and the pinned end.

**Prescribed path, λ = 2** ($G_{\rm meas}/G_0$, crack speed 2300–2550 m/s):

| $\nu$ (3D, plane stress) | tc | tc:LPS | OSB |
|---|---|---|---|
| 0.22 | 0.988 | 0.975 | 0.907 |
| 1/3 | 1.064 | 0.978 | 1.038 |
| 0.43 | 1.111 | 1.053 | 1.072 |
| 0.43, m = 4 | 1.045 | 1.014 | 1.092 |

**Crack-speed dependence** ($\nu$ = 0.43, prescribed, m = 3):

| λ | tc | tc:LPS | OSB |
|---|---|---|---|
| 1.3 | 1.019 (1700 m/s) | 1.007 (1540 m/s) | 1.047 (1320 m/s) |
| 2 | 1.111 (2340 m/s) | 1.053 (2360 m/s) | 1.072 (2330 m/s) |
| 3 | 1.115 (2640 m/s) | 1.105 (2610 m/s) | 1.176 (2560 m/s) |

**Free path, $\nu$ = 0.22, λ = 2:** $G_{\rm meas}/G_0$ is 1.94 (tc), 1.68 (tc:LPS) and 1.92 (OSB). The off-plane share of the broken bonds is 0.48, 0.30 and 0.53.

**What the results show.**
- **The critical-state calibration gives the right dissipation in dynamics.** On the prescribed path at λ = 2 every model dissipates within 11 % of $G_0$, and tc:LPS within 1.4–5 %. tc:LPS is the closest and the least sensitive to $\nu$: its spread is 0.08 over $\nu$ = 0.22–0.43, against 0.12 (tc) and 0.17 (OSB). This settles the main risk of the plan. The quasi-static factor of 1.45 in §6.6 belongs to one-at-a-time breaking, not to the calibration.
- **$G$ rises with crack speed** by 10 % from λ = 1.3 to 3, and falls from m = 3 to m = 4. Both are the usual lattice-dynamics trends: kinetic energy radiated at each snap, and a finer horizon discretisation.
- **The free path costs more.** It dissipates 1.7–1.9 $G_0$ through the process zone (off-plane breaks). tc:LPS has the narrowest zone, consistent with the narrower damage bands in §8.6.
- **High $\nu$:** see the addition to §6.6. At $\nu_{2D}=7/9$ all three models arrest.

### 9.2 Damage-dependent coupling (`+f<p>`)

$f_i=\phi_i^{\,p}$, where $\phi_i$ is the intact fraction of node $i$'s family (weights $c\beta rV$), multiplies $\mathbf q_i$. The node energy becomes $W_i=(1-f_i)W_i^{BB}+f_iW_i^{TC}$, a convex combination of two PSD energies, so stability is kept for any damage state. The forces remain $-\partial E/\partial u$ for a fixed damage state.

| | none | p = 1 | p = 2 |
|---|---|---|---|
| $G_{\rm meas}/G_0$, $\nu$ 0.43, prescribed | 1.053 | 1.060 | 1.054 |
| $G_{\rm meas}/G_0$, $\nu$ 0.22, free (off-plane share) | 1.68 (0.30) | 1.66 (0.30) | 1.68 (0.31) |
| KW angle, tc:LPS m3 dx 0.5, 3–25 / 25–50 / 50–80 mm | 67.5 / 66.1 / 66.2° | 69.6 / 67.2 / 67.0° | 69.4 / 66.7 / 66.7° |

Fading the coupling in damaged neighbourhoods has no measurable effect on the dissipation and moves the KW angle by 1–2°. That is within the coarse-grid seed spread of §8.6, so the bond-level coupling in damaged zones is not a source of error. The option is kept as a safeguard for heavily damaged families. It is off by default.

### 9.3 Mixed-mode criterion with the transverse stretch (`+a<α>`)

A bond breaks when $s+\alpha\,s_\perp\ge s_0(1+\alpha\kappa)$. Here $s_\perp=\tfrac12(\mathbf t\cdot\boldsymbol\varepsilon_I\mathbf t+\mathbf t\cdot\boldsymbol\varepsilon_J\mathbf t)$, with $\boldsymbol\varepsilon_i=\mathbf M_i^{-1}\mathbf S_i$ the least-squares strain of the *current* family. A node that has lost more than 70 % of its family contributes 0. $\kappa=0.266$ is the energy-weighted $s_\perp/s$ of the crossing bonds in the lattice critical state (0.257–0.266 for m = 3, 4 and tc, tc:LPS), so the critical-state $G_0$ is kept on average.

| α | −0.3 | 0 | +0.3 | +0.6 |
|---|---|---|---|---|
| $G_{\rm meas}/G_0$ ($\nu$ 0.43, prescribed) | 0.959 | 1.053 | 1.162 | — |
| KW angle, 3–25 / 25–50 / 50–80 mm | 67.2 / 65.6 / 65.4° | 67.5 / 66.1 / 66.2° | 72.4 / 68.7 / 68.2° | 71.6 / 68.6 / 67.6° |

- **The calibration is only right on average.** A running crack has a different $s_\perp/s$ from the critical state, so $G$ shifts by −9 % / +10 % for α = ∓0.3. A dynamic $\kappa$ would have to be calibrated from §9.1.
- **Path effect.** A positive α (transverse tension promotes failure) steepens the KW crack by 2–5° near the notch and about 2° further out. A negative α has almost no effect. The criterion is a usable knob for mixed-mode behaviour, but it is empirical: it is not derived from the energy.

## 10. Phase 3: resolution and 3D

### 10.1 Fine-grid repeats

Jittered repeats (seeds 1 and 2, nodes moved by up to 0.15 dx) at m = 3, dx = 0.25 mm (δ = 0.75 mm) and m = 4, dx = 0.375 mm (δ = 1.5 mm), for tc, tc:LPS and OSB (`run_fine_repeats.sh`; analysis `study_kw.py`, `results/study/summary.txt`, `kw_study.png`). Angles are the mean of the upper and lower cracks.

| | tc | tc:LPS | OSB |
|---|---|---|---|
| m3 dx 0.25, 3–25 mm band, seeds 0 / 1 / 2 | 70.1 / 69.3 / 69.4° | 69.0 / 69.3 / 68.2° | 68.4 / 69.3 / 68.4° |
| m3 dx 0.25, 25–50 mm band, seeds 0 / 1 / 2 | 67.6 / 67.5 / 67.5° | 67.3 / 67.3 / 67.3° | 67.1 / 66.9 / 67.1° |
| m3 dx 0.25, seed spread (3–25 / 25–50 mm) | 0.8 / 0.1° | 1.1 / 0.0° | 0.9 / 0.2° |
| m4 dx 0.375, 3–25 mm band, seeds 0 / 1 / 2 | 69.0 / 69.1 / 68.5° | 70.7 / 70.8 / 69.0° | 68.3 / 68.2 / 68.3° |
| m4 dx 0.375, seed spread (3–25 / 25–50 mm) | 0.6 / 0.3° | 1.8 / 1.0° | 0.1 / 0.3° |
| largest \|upper − lower\|, 3–25 mm (m3 dx 0.25 / m4 dx 0.375) | 0.7 / 1.1° | 2.1 / 2.1° | 1.8 / 0.4° |
| jittered runs with far-edge damage (of 4) | 0 | 0 | 1 (m4 s1: 283 nodes, 1.4× the broken bonds of s0) |

- **The seed spread shrinks with resolution for every model.** Beyond 25 mm all three are within 0.3° over the seeds at δ = 0.75 mm (67.3 ± 0.3° overall), and within 1.0° at m = 4. Near the notch the spread is 0.6–1.8°.
- **tc:LPS loses its robustness advantage on fine grids.** Its 0.25° spread at dx = 0.5 mm (§8.6) against 2.8° for OSB does not persist: at dx = 0.25 mm the three models have the same spread (0.8–1.1°), and at m = 4 tc:LPS has the largest (1.8°, from seed 2, whose upper and lower cracks differ by 2.1°). The coarse-grid advantage is real but is a resolution effect, not a converged property.
- **The upper/lower asymmetry also shrinks**: from up to 3.2° (tc:LPS) and 8° (OSB) at dx = 0.5 mm to at most 2.1° and 1.8°.
- **OSB still produces spurious far-edge damage on one jittered fine grid** (m4, seed 1), so this failure mode is not only a coarse-grid effect. tc and tc:LPS never showed it in 12 jittered runs.
- **tc:LPS keeps the narrowest damage band**: OSB breaks 1.24–1.28× as many bonds (1.74× with far-edge damage), tc 1.12–1.15×.

### 10.2 3D solver (`dyn3d.py`)

`dyn3d.py` is a dimension-generic version of the 2D code: Mandel vectors with 3 (2D) or 6 (3D) components, the folded kernel, the lattice constants (L), the profile (P), the surface correction (S) and the lattice $s_0$. OSB uses $W=\tfrac12K\theta^2+\tfrac{aG}{2m}\sum\beta\omega V e_d^2$ with $a$ = 8 (2D) or 15 (3D). `python dyn3d.py check` gives:

| check | result |
|---|---|
| d = 2 against `dyn_tcbbpd.py` (accelerations, same grid) | 2e-8 (tc), 8e-9 (tc:LPS), 4e-9 (OSB) |
| moduli at the centre of a 9³ box, m = 3, error in C11, C12, C44 | tc 6.9 %, tc:L 1.5 %, tc:LP 2.9 %, **tc:LPS 3e-8**, OSB 0.6 % |
| moduli at a corner node | tc / tc:L / tc:LP / OSB 48–77 % error; **tc:LPS 1e-8** |
| forces = −dE/du, damaged families | 3e-9 to 3e-8 |
| stiffness eigenvalues, 6³ box, ν = 0, 0.3, 0.45, intact and 30 % broken | 6 rigid modes, no negative eigenvalue |
| lattice $s_0$, Kalthoff steel, dx = 1 mm, m = 3 | tc 0.00547, tc:LPS 0.00616, OSB 0.00539 |

- **The surface correction carries over exactly to 3D.** Every node, corners included, has the target $\mathbf C$ to round-off.
- **Uncorrected constants are less accurate in 3D.** For tc, C11–C44 are off by up to 7 % even at the centre node, so the lattice calibration and the surface correction matter more in 3D than in 2D.

**Runs** (`run_3d.py`, which starts each job when 3.5 GB is free, at most 2 at a time). Kalthoff, 100 × 200 × 9 mm, dx = 1 mm, m = 3 (178 200 nodes, 13.3 M bonds), and branching, 100 × 40 × 4 mm, dx = 0.5 mm, for tc:LPS, tc and OSB (`results/3d/`, mid-plane damage in `damage_3d.png`). All six ran to the end.

**Kalthoff–Winkler in 3D** (δ = 3 mm, 9 layers through the thickness). Main-crack angle in the 3–25 / 25–50 / 50–80 mm bands, upper and lower cracks, from all layers together and from the faces and the mid-plane separately:

| | upper crack | lower crack | faces − mid-plane, 3–25 mm | nodes with damage > 0.35 | of which at the far edge, opposite the impact (x > 85 mm, \|y\| < 30 mm) |
|---|---|---|---|---|---|
| tc:LPS | 65.0 / 64.3 / 65.0° | 64.4 / 63.8 / 64.4° | −1.1° | 3538 | 435 |
| tc | 64.0 / 63.1 / 64.0° | 62.5 / 62.6 / 64.0° | −1.6° | 4730 | 653 |
| OSB | 60.9 / 62.2 / 63.6° | 60.9 / 62.1 / 63.6° | −0.7° | 4986 | 770 |

- **Same ordering as on coarse 2D grids.** At δ = 3 mm the angles are 1–3° below δ = 1.5 mm in 2D, and tc:LPS > tc > OSB by 1–4°, as in the 2D m = 4, dx = 0.5 mm runs (§8.6). The upper and lower cracks agree to within 1.5° in every model.
- **The crack front is nearly straight through the thickness.** The faces lag the mid-plane by at most 1.6°; tc:LPS, whose surface correction makes the faces as stiff as the interior, differs by 1.1°.
- **All three models also grow a second, spurious crack system.** Cracks start about 10 mm ahead of each notch tip on the inner side (x ≈ 60 mm, |y| ≈ 27 mm) and curve towards the far edge, opposite the impact. In tc:LPS they meet at y = 0 and run to the back edge as one crack; in tc and OSB they reach the back edge separately. The Kalthoff experiments show no such cracks. The likely cause is resolution: the notch is 1.5 mm wide, half of δ, and the plate has only 9 layers. tc:LPS damages the fewest nodes (25–30% fewer than tc and OSB). The refined grids below confirm this: the secondary cracks are gone at δ = 0.75 mm.

**Compiled lattice solver (`kw3d.c`, driver `kw3d_run.py`, runner `run_kw3d_fine.sh`).** At dx = 0.5 mm (1.4 M nodes) the Python solver's bond lists do not fit in this laptop's 15 GB, so the refined runs use a matrix-free OpenMP solver for the same model. On the regular grid every bond is one of a fixed set of lattice offsets (178 for m = 3; 92 for the parabolic profile, whose $g=0$ bonds are dropped). The solver therefore stores only one intact/broken bit per bond and per node, and recomputes $\boldsymbol\xi$, $r$, $\beta$, $g$ and $\mathbf n$ from the offset. Each node sums over its own bonds ("pull" layout), so both ends of a bond compute bit-identical stretches and breaking stays symmetric. The surface-correction tensor $\mathbf Q_i$ is stored only for nodes with an incomplete family; interior nodes share the bulk value. Geometry, pre-cut bonds, $\beta$ (rounded to float32 as in `dyn3d.py`), the lattice constants, the power-iteration time step and the boundary condition are the same as in `dyn3d.py`. Build with `gcc -O3 -march=native -ffp-contract=off -fopenmp`: without `-ffp-contract=off`, fused multiply-adds move a bond whose crossing point lies exactly at the notch tip to the other side of the pre-cut test.

- **Verification against `dyn3d.py`** (`python kw3d_run.py check`, dx = 1 mm, 3 mm thick, random displacement): the largest acceleration error is 1.4e-8 (tc), 1.6e-8 (tc:LPS) and 2.2e-11 (OSB), relative to the largest acceleration, with the same 2127 pre-cut bonds. The tc and tc:LPS residue is Python's float32 storage.
- **Same result on the dx = 1 mm grid:** the tc:LPS angles match the Python run to 0.1°, and OSB to 0.8° in the first band (its power-iteration time step differs by 0.3%). The numbers of damaged nodes differ by 15–20%, because they depend on individual bond breaks.
- **Memory and cost:** at dx = 0.25 mm (11.4 M nodes; 488 M bonds for tc and OSB, 254 M for tc:LPS) a run takes 2–2.5 GB. The dx = 1 mm runs take 30–40 s, against hours in Python. At dx = 0.25 mm on 16 threads tc:LPS took 2.3 h (3521 steps); the tc and OSB times (2.9–3.0 h for 2395–2626 steps) were measured while other jobs ran and are upper bounds.

**Grid refinement at fixed m = 3** (9 mm plate; δ = 3 / 1.5 / 0.75 mm with 9 / 18 / 36 layers; `results/3d/kalthoff_*_dx*_c.npz`). The upper and lower cracks are identical to 0.1° at dx = 0.5 and 0.25 mm, so one value is given. The notch keeps the 1.5 mm-wide gap of removed nodes; its effective width (node gap) is 3 / 2.5 / 2 mm, and at dx ≤ 0.5 mm no bond crosses it, so no bonds are pre-cut.

| | dx (δ) | all layers, 3–25 / 25–50 / 50–80 mm | faces − mid-plane, 3–25 mm | damage > 0.35: volume | of which at the far edge |
|---|---|---|---|---|---|
| tc:LPS | 1 mm (3 mm) | 65.0 / 64.3 / 65.0° | −1.1° | 3538 mm³ | 435 mm³ |
| | 0.5 mm (1.5 mm) | 68.6 / 66.6 / 66.9° | −1.3° | 1550 mm³ | 198 mm³ |
| | 0.25 mm (0.75 mm) | **69.5 / 67.3 / 68.0°** | −0.7° | 502 mm³ | **0** |
| tc | 1 mm | 64.0 / 63.1 / 64.0° | −1.6° | 4730 mm³ | 653 mm³ |
| | 0.5 mm | 67.8 / 66.0 / 66.7° | −1.1° | 2184 mm³ | 416 mm³ |
| | 0.25 mm | **69.0 / 67.3 / 68.2°** | −0.8° | 631 mm³ | **0** |
| OSB | 1 mm | 60.9 / 62.2 / 63.6° | −0.7° | 4986 mm³ | 770 mm³ |
| | 0.5 mm | 67.4 / 65.7 / 66.4° | −1.1° | 2140 mm³ | 264 mm³ |
| | 0.25 mm | **68.7 / 67.0 / 68.0°** | −0.2° | 674 mm³ | **0** |

(The dx = 1 mm rows are the Python runs above, upper crack.)

- **The 3D crack path converges, and to the 2D path.** From δ = 3 to 1.5 mm the angles rise by 2–6°, from 1.5 to 0.75 mm by only 0.7–1.3°. At δ = 0.75 mm the three models agree to 0.8° near the notch and 0.3° beyond 25 mm. The 2D plane-strain runs at the same δ (§10.1, seed 0) give 68.4–70.1° and 67.1–67.6° in the first two bands; the 3D values are within 1.1° and 0.3° of these.
- **The spurious secondary cracks were a resolution effect.** The far-edge damage falls from 435–770 mm³ (δ = 3 mm) to 198–416 mm³ (1.5 mm) and to zero in every model at 0.75 mm.
- **The front straightens with refinement.** The faces lag the mid-plane by 0.2–0.8° at δ = 0.75 mm, against 0.7–1.6° at δ = 3 mm.
- **tc:LPS keeps the narrowest damage band at every resolution**: tc damages 1.26× and OSB 1.34× its volume at δ = 0.75 mm (1.41× and 1.38× at 1.5 mm). The damaged volume falls by a factor of 2.2–2.3 from δ = 3 to 1.5 mm and 3.1–3.5 from 1.5 to 0.75 mm. A band one horizon wide would give a factor of 2; the extra drop is the loss of the secondary cracks.
- **The ordering seen on coarse grids disappears.** At δ = 3 mm tc:LPS > tc > OSB by up to 4°; at 0.75 mm the spread is within the 2D seed-to-seed scatter (0.8–1.1°, §10.1).

**Branching in 3D** (δ = 1.5 mm, 8 layers). The crack tip is the largest x with damage > 0.35 within |y| < 18 mm, at the 20, 28, 36 and 46 µs snapshots:

| | tip x at 20 / 28 / 36 / 46 µs | mean speed 20–28 / 28–36 / 36–46 µs | branch point: all / face / mid-plane | nodes with damage > 0.35 |
|---|---|---|---|---|
| tc:LPS | 67.2 / 78.7 / 89.7 / 99.7 mm | 1440 / 1380 / 1000 m/s | 72.2 / 72.8 / 72.2 mm | 3696 |
| tc | 68.3 / 80.3 / 90.8 / 99.7 mm | 1500 / 1300 / 900 m/s | 73.2 / 73.2 / 73.8 mm | 4124 |
| OSB | 67.7 / 78.7 / 91.3 / 99.7 mm | 1380 / 1560 / 850 m/s | 72.8 / 72.8 / 72.8 mm | 4104 |

- **All three models branch once, symmetrically, at 72–74 mm**, with the same tip speeds to within 10%. The branch point is the same through the thickness to within 0.6 mm. The 2D runs branched at 69 mm with δ = 1 mm (§8.6); the shift is consistent with the larger δ.
- **tc:LPS again has the narrowest damage zone** (10% fewer damaged nodes).
- **Cost.** tc:LPS took 1.35–1.48 times as many steps as tc and OSB, from its smaller stable time step (§8.5). The wall times are not comparable: the jobs shared the machine with up to six others.

## 11. Phase 4: anisotropy, plasticity, thermal coupling

### 11.1 Orthotropic elasticity and toughness (`aniso_test.py`, `aniso_crack.py`)

**Elasticity.** The target $\mathbf C$ in the surface correction (§8.3) is any positive-definite $\mathbf C$. `C_ortho(E1, E2, ν12, θ, G12)` builds an orthotropic one, rotated to the fibre angle θ in Mandel form (`mandel_rot`), and refuses a non-PD compliance. Variants: `tc:LPS+r<E2/E1>+t<θ>`.
- **Moduli.** Every node has exactly $\mathbf C$ (error 1e-15) for $E_2/E_1$ from 0.02 to 10 and any θ. The plate energy under homogeneous strain is exact.
- **Stability.** For $E_2/E_1$ = 0.1 and 0.02, intact and up to 60 % broken, the stiffness has 3 rigid modes and no negative eigenvalue beyond round-off (2e-10). $|K-K^T|/|K|$ = 3e-8. Stability needs only $\mathbf C$ PD (§8.1). The input $E_2/E_1$ = 50 with ν12 = 0.3 is rejected because its $\mathbf C$ is not PD.

**Elastic anisotropy alone gives some fracture anisotropy.** With one scalar $s_0$, the lattice critical-state $G$ for a crack along x varies with the fibre angle (m = 3):

| θ | 0 | 30 | 60 | 90° |
|---|---|---|---|---|
| $G(\theta)/G(0)$, $E_2/E_1$ = 0.1 | 1 | 1.05 | 1.23 | 1.36 |
| $G(\theta)/G(0)$, $E_2/E_1$ = 3 | 1 | 0.89 | 0.72 | 0.64 |

**Toughness anisotropy** (`+x<G_T/G_L>+p<p>`). The critical stretch depends on the bond direction, $s_0(\mathbf n)=s_{0m}\sqrt{1+(\kappa_a-1)|\mathbf n\cdot\mathbf a|^p}$, with $\mathbf a$ the fibre direction. $\kappa_a$ is found by bisection so that the lattice critical states give $G$ across the fibres / $G$ along the fibres = $x$ exactly. With p = 2 the ratio saturates (about 2.4 at m = 3), so large ratios need a sharper weight: p = 16 for $x$ = 5. An unreachable target is an error.

**Crack path in an orthotropic plate** (60 × 60 mm, dx = 0.25 mm, edge pre-crack 10 mm along x, fixed grips, $E_2/E_1$ = 0.1, $G_T$ = 5 $G_L$, p = 16; angle of the damaged band ahead of the tip):

| fibres | λ = 2 | λ = 4 |
|---|---|---|
| isotropic | 0° (straight) | — |
| 0° | 0° | — |
| 30° | +41.7° (short: 33 damaged nodes) | +30.7° near the tip, +14° overall, heavy damage |
| 60° | no growth | +44° (short: 35 damaged nodes) |
| 90° | no growth | no growth (4 damaged nodes) |
| 30°, elastic anisotropy only ($x$ = 1, p = 2) | −8.3° | — |

- **Toughness anisotropy steers the crack towards the fibres.** At 30° the crack runs at 31–42° near the tip, against −8° from the elastic anisotropy alone.
- **Steep fibres arrest the crack.** At 60° and 90° growth along the fibres needs a large kink from the mode-I direction, and crossing them costs 5 $G_L$. The crack stops, or grows a short way at the higher load. This is the expected qualitative behaviour, but there is no quantitative comparison yet. A fair test needs a specimen with mode mixity and data such as laminate or wood splitting.
- **Caveat.** These are single runs on one grid, and the λ = 4 run at 30° fragments heavily.

### 11.2 J2 plasticity on the least-squares strain (`+y<σy MPa>+h<H MPa>`, `plastic_test.py`)

**Formulation.** The node strain is $\boldsymbol\varepsilon_i=\mathbf M_i^{-1}\mathbf S_i$. A plastic strain $\boldsymbol\varepsilon^p_i$ enters through the folded form, $\mathbf q_i=\mathbf Q_i\mathbf S_i-\mathbf M_i^{-1}\mathbf C\boldsymbol\varepsilon^p_i$, which is the eigenstrain form of the node energy:

$$W_i=\tfrac14\sum w\,(s-\boldsymbol\phi\cdot\boldsymbol\varepsilon_i)^2+\tfrac12(\boldsymbol\varepsilon_i-\boldsymbol\varepsilon^p_i):\mathbf C:(\boldsymbol\varepsilon_i-\boldsymbol\varepsilon^p_i).$$

The node stress is $\mathbf C(\boldsymbol\varepsilon_i-\boldsymbol\varepsilon^p_i)$. A 2D von Mises radial return with linear isotropic hardening runs once per force evaluation. The plastic work is accumulated with the midpoint stress.
- **Homogeneous path** (loading, reversal, unloading; strains up to 6e-3): every node, boundary nodes included, follows the single-point return map to $2\times10^{-3}\sigma_y$. Interior forces vanish (1e-12), and the plastic strain is uniform to 2e-6. Boundary nodes are exact because of the surface correction.
- **Forces = −dE/du** with a frozen plastic state: 1e-7.
- **Energy balance** $U+K+W_p=E_0$ in a free plate that yields almost everywhere: the error is 7.7 %, all of it at the first yield burst, and constant afterwards. The update is first-order in dt.

**Kalthoff–Winkler with plasticity** (tc:LPS, m = 3, dx = 0.5 mm, H = 0):

| σy | angle 3–25 / 25–50 / 50–80 mm | $W_p$ | yielded area | max. equivalent plastic strain |
|---|---|---|---|---|
| elastic | 67.5 / 66.1 / 66.2° | — | — | — |
| 2000 MPa | 67.8 / 66.4 / 66.4° | 22 J/m | 7 mm² | 0.006 |
| 1000 MPa | 56.5 / 59.8 / 58.6° | 2730 J/m | 2283 mm² | 0.025 |

At the actual strength of the steel (about 2 GPa) plasticity stays at the notch tip and leaves the path unchanged, so the elastic benchmarks are representative. At half the strength the plastic work is comparable to the fracture energy, and the crack turns 8–10° towards the impact direction. That is the direction of the experimental transition towards shear failure, which is not reached here.

### 11.3 Thermal coupling (`thermal.py`)

**Mechanics.** A node eigenstrain $\boldsymbol\varepsilon^*_i=\alpha\Delta T_i(1,1,0)$ (Mandel) enters exactly as $\boldsymbol\varepsilon^p$ above. Bonds break on the mechanical stretch $s-\alpha(\Delta T_i+\Delta T_j)/2$.

**Heat.** Bond-based conduction on the same bonds, $\rho c\,\dot T_i=\sum_j\kappa_0\beta\mu(T_j-T_i)V/r$. $\kappa_0$ is chosen so that a quadratic $T$ gives the exact Laplacian at interior nodes. Broken bonds do not conduct, so cracks insulate. The time step is explicit, with sub-steps when the heat step is smaller than the mechanical one.

| check | result |
|---|---|
| uniform ΔT = 300 K, free body, $u=\alpha\Delta T\,x$ | force-free to 2e-12 |
| linear $T$, compatible displacement | interior force 6e-3 $E\alpha|g|dx^2$; boundary layer 0.46 (LS strain of a quadratic $u$) |
| forces = −dE/du with an eigenstrain field and broken bonds | 2e-8 |
| conduction, quadratic $T$, interior | exact (2e-14) |
| transient, slab quenched on one side, against erfc | 7.7 K of 300 K (2.6 %) |

**Quench demo** (Al2O3 plate 50 × 10 mm, dx = 0.1 mm, edges held at $T_0-\Delta T$ with ΔT = 180 and 280 K; diffusivity scaled so that the quench fits in 50 µs; edge-crack count, spacing and depth against Jiang et al. 2012).
- **First attempt failed.** All 21 424 bonds of the Dirichlet layer broke in the first step: the jump of $\alpha\Delta T/2$ = 1.05e-3 exceeds $s_0$ = 6.4e-4. The layer then insulated the plate. The bath layer is now unbreakable.
- **Second run** (bath unbreakable; `results/thermal/quench_dT*.npz`, `quench_damage.png`). Periodic edge cracks form on all four edges within about 3 µs and stop growing by 15 µs, while the plate keeps cooling. The pattern is hierarchical: as the depth increases, every other crack stops.

Cracks crossing a line at depth $d$ from the long edges (both edges, $1<x<49$ mm; mean spacing in brackets):

| ΔT | d = 0.8 mm | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 mm |
|---|---|---|---|---|---|---|
| 180 K | 32 (3.0 mm) | 24 (3.7) | 24 (3.7) | 20 (3.9) | 12 (5.6) | 0 |
| 280 K | 44 (2.2) | 40 (2.4) | 20 (4.3) | 20 (4.3) | 8 (12.8) | 0 |

- **Trend.** Higher ΔT gives denser short cracks (2.2 against 3.0–3.7 mm spacing). At 280 K the spacing doubles between 1.0 and 1.5 mm, the period-doubling hierarchy of quench experiments (Jiang et al. 2012). The longest cracks reach 2.5–3 mm in both runs. This is qualitative agreement only: the diffusivity is scaled by 2.5e4 and only one grid was run.
- **Artefact: a damage band parallel to the edge.** It lies 0.1–0.5 mm in from the bath row, with row-mean damage 0.16–0.49 at 180 K and 0.43–0.85 at 280 K (both long edges, 1 < x < 49 mm). Real quenched plates do not crack parallel to the surface. Two likely causes: the instantaneous temperature step, which puts a gradient steeper than δ into the first rows, and a bath row that is attached mechanically and contracts with the step. A ramped or convective (Robin) boundary condition should remove it.
- **Ramp test** (`python thermal.py quench dT 2.5e4 0.1 2`: the edge temperature falls linearly to $T_0-\Delta T$ over 2 µs instead of instantly; `results/thermal/quench_dT*_ramp2us.npz`). Row-mean damage over 1 < x < 49 mm, both long edges averaged, by depth (0.1 mm rows), and crossings as in the table above:

| | rows 0.1 / 0.2 / 0.3 / 0.4 / 0.5 mm | share of 0.1–0.5 mm with damage > 0.35 | crossings at d = 0.8 / 1.0 / 1.5 / 2.0 / 2.5 mm | broken bonds |
|---|---|---|---|---|
| 180 K step | 0.46 / 0.49 / 0.40 / 0.27 / 0.16 | 0.49 | 32 / 24 / 24 / 20 / 12 | 45 650 |
| 180 K ramp | 0.35 / 0.26 / 0.18 / 0.11 / 0.07 | 0.19 | 44 / 40 / 24 / 20 / 4 | 34 720 |
| 280 K step | 0.65 / 0.83 / 0.85 / 0.63 / 0.43 | 0.90 | 44 / 40 / 20 / 20 / 8 | 84 090 |
| 280 K ramp | 0.51 / 0.50 / 0.38 / 0.26 / 0.18 | 0.50 | 56 / 48 / 36 / 32 / 24 | 58 650 |

  - **The ramp shrinks the parallel band but does not remove it.** The damaged share of the first 0.5 mm falls by 45–60%, the band peak moves from 0.2–0.3 mm to the first row, and 25–30% fewer bonds break. A band of 1–3 rows remains, at about half the step value.
  - **The edge cracks become clearer.** Without the band to absorb the energy, more cracks run through the first millimetre (spacing 1.6–1.9 mm at 280 K and 2.1–2.3 mm at 180 K, against 2.2–2.4 and 3.0–3.7 mm). The hierarchy remains: at 280 K the count halves between 0.5 and 1.5 mm (84 → 36). Maximum depth is unchanged at 2.5–3 mm.
  - **The rest of the band is probably the bath row.** It is attached mechanically and contracts with the full ΔT, so the first material rows are pulled along the edge. The next test is a bath that carries heat only (no mechanical bonds to the plate) or a convective (Robin) boundary.
- **Analysis bug, fixed.** The in-run counter grouped damaged columns 0.3–0.6 mm from the edge. That is inside the parallel band, so it reported 3 and 15 "cracks" through the full 9.8 mm width. `thermal.py` now counts crossings row by row, as in the table.

## 12. Phase 5: performance

All timings are one force evaluation of the benchmark kernels (`bench_cost.c`, `bench_gpu.cu`), with the same lattice, constants and random displacement for BB, OSB (two passes) and TC (two passes, folded form). The first CPU timings in 12.1 were taken under load. The idle-machine sweep supersedes them (`run_omp_scaling.sh`, `results/omp_scaling.txt`; Ryzen 7 5800U, 8 cores / 16 threads; 3 repeats per point, minimum taken).

### 12.1 Store each bond once (`bench_cost.c`)

Each bond is stored once ($i<j$), and its force is added to $i$ and subtracted from $j$. This replaces the per-node lists that store every bond twice (CSR).
- **Memory per bond:** 88 → 48 bytes (2D), 136 → 72 bytes (3D).
- **Forces:** they match CSR to 3e-11 (2D) and 4e-12 (3D), relative to the largest force. This is rounding error: the two layouts compute $\mathbf\xi+\boldsymbol\eta$ from opposite ends, and $l-r_0$ loses digits for small displacements. With 100 times larger displacements the difference drops to 7e-14.

| case | TC speed-up | TC/OSB, CSR → store-once |
|---|---|---|
| 2D L = 300, m = 3 | 1.68 | 2.53 → 1.04 |
| 2D L = 300, m = 4 | 1.35 | 1.90 → 1.77 |
| 3D L = 40, m = 3 | 1.59 | 3.82 → 3.29 |
| 3D L = 40, m = 4 | 1.76 | 3.22 → 3.57 |

TC gains 1.35–1.76× in every case, because its per-bond work (geometry and $\mathbf n\otimes\mathbf n$) is halved. The BB and OSB speed-ups varied between 0.65 and 4 under load and are not reported.

**Idle machine, serial build** (larger cases, ms per force evaluation):

| case | BB CSR / once | OSB CSR / once | TC CSR (folded) / once | TC/OSB, store-once |
|---|---|---|---|---|
| 2D 1000², m = 3 (28 M bonds) | 94.8 / 56.6 | 171.7 / 114.3 | 200.5 / 154.3 | 1.35 |
| 2D 1000², m = 4 (48 M bonds) | 162.4 / 97.0 | 292.2 / 196.1 | 339.9 / 256.5 | 1.31 |
| 3D 60³, m = 3 (25 M bonds) | 93.2 / 68.2 | 165.4 / 121.1 | 275.9 / 213.9 | 1.77 |
| 3D 40³, m = 4 (15 M bonds) | 55.7 / 38.8 | 99.0 / 72.8 | 165.8 / 119.6 | 1.64 |

Storing each bond once is the fastest serial layout for all three models (1.3–1.7×). Serial TC costs 1.3× OSB in 2D and 1.6–1.8× in 3D, where the per-bond work on six components is larger.

### 12.2 OpenMP and GPU

**OpenMP** (`-fopenmp`). The CSR kernels are pull-type, one node per thread with no races, so they are bitwise identical to the serial build. The store-once kernels use atomic scatter and still match CSR to round-off. Threads are spread one per core up to 8; 16 uses SMT. Fastest kernel of each model at each thread count, in ms (TC: the fastest of stored $\mathbf n\otimes\mathbf n$, folded, on-the-fly and store-once):

| case | threads | BB | OSB | TC | TC/OSB | TC speed-up vs 1 thread (4 / 8 / 16) |
|---|---|---|---|---|---|---|
| 2D 1000², m = 3 | 1 / 4 / 8 / 16 | 94.8 / 25.2 / 19.6 / 18.8 | 172.4 / 45.7 / 28.1 / 29.7 | 199.1 / 60.9 / 43.7 / 47.8 | 1.15 / 1.33 / 1.56 / 1.61 | 3.3 / 4.6 / 4.2 |
| 2D 1000², m = 4 | 1 / 4 / 8 / 16 | 162.8 / 42.5 / 31.8 / 34.6 | 288.4 / 76.4 / 47.7 / 51.3 | 326.0 / 102.2 / 71.3 / 83.0 | 1.13 / 1.34 / 1.49 / 1.62 | 3.2 / 4.6 / 3.9 |
| 3D 60³, m = 3 | 1 / 4 / 8 / 16 | 93.0 / 25.1 / 17.0 / 17.1 | 165.6 / 44.8 / 26.1 / 27.4 | 274.5 / 102.4 / 57.3 / 49.7 | 1.66 / 2.29 / 2.20 / 1.81 | 2.7 / 4.8 / 5.5 |
| 3D 40³, m = 4 | 1 / 4 / 8 / 16 | 55.3 / 15.1 / 8.5 / 8.9 | 99.4 / 26.9 / 15.6 / 16.2 | 165.5 / 54.4 / 30.1 / 27.6 | 1.66 / 2.02 / 1.93 / 1.70 | 3.0 / 5.5 / 6.0 |

The fastest TC kernel is the folded one up to 4 threads and the on-the-fly one from 8 threads on. With 2 threads every model scales by 1.85–1.97.

- **BB and OSB scale to 5–6.4× on 8 cores; TC to 4.6–5.5×.** TC/OSB therefore grows from 1.13–1.66 on one thread to 1.5–2.2 on 8.
- **The stored $\mathbf n\otimes\mathbf n$ table is the CPU bottleneck.** The stored and folded TC kernels read 3 (2D) or 6 (3D) doubles per bond. They stop scaling at 4 threads (68–113 ms at 4, 77–145 ms at 8 and 16), which points to memory bandwidth. Recomputing $\mathbf n$ from $X$ (on the fly) is the slowest kernel serially but the fastest from 8 threads on, as on the GPU. The follow-up below tests whether that closes the gap to OSB.
- **Atomic scatter is expensive at low thread counts.** Store-once kernels with OpenMP are 2.2–2.9× slower on one thread than the serial store-once build, and catch up only at 16 threads. A coloured or owner-computes scatter would avoid the atomics.
- **CPU against GPU.** For 2D m = 3, TC takes 43.7 ms on 8 cores; the GPU result above (0.34 ms for 0.8 M bonds) scales to about 12 ms for 28 M bonds. The laptop GPU is still 3–5× faster than all eight cores, and TC/OSB is lower there (1.13–1.30 against 1.5–2.2).

**Follow-up: TC kernels without the stored direction table** (`results/omp_scaling2.txt`, same idle-gated sweep). Three kernels were added to `bench_cost.c`, all matching the folded CSR kernel to round-off (1e-16, 1e-9 and 1e-12):
- *folded, recomputed:* folded form, CSR pull, $\mathbf n\otimes\mathbf n$ recomputed from $X$; per bond it reads the same data as OSB (index, $r_0$, $1/r_0$);
- *folded, float table:* the table stored in float, half the traffic;
- *store-once, recomputed:* each bond once, atomic scatter, no table.

Fastest TC kernel (any of the seven) against the fastest OSB kernel, ms:

| case | threads | OSB | TC, old kernels only | TC, all kernels | TC/OSB, old → all | fastest TC kernel |
|---|---|---|---|---|---|---|
| 2D 1000², m = 3 | 4 / 8 / 16 | 46.8 / 31.5 / 32.6 | 63.3 / 46.7 / 52.1 | 60.0 / 46.7 / 52.1 | 1.35 → 1.28 / 1.48 / 1.60 | folded recomputed / unfolded recomputed / same |
| 2D 1000², m = 4 | 4 / 8 / 16 | 77.8 / 51.5 / 56.1 | 105.7 / 73.2 / 88.5 | 99.5 / 73.2 / 88.5 | 1.36 → 1.28 / 1.42 / 1.58 | folded recomputed / unfolded recomputed / same |
| 3D 60³, m = 3 | 4 / 8 / 16 | 44.7 / 25.7 / 26.9 | 101.8 / 61.3 / 49.1 | 86.7 / 61.3 / 49.0 | 2.28 → 1.94 / 2.39 / 1.82 | float table / unfolded recomputed / folded recomputed |
| 3D 40³, m = 4 | 4 / 8 / 16 | 26.8 / 15.0 / 16.4 | 54.1 / 30.3 / 27.7 | 45.7 / 29.4 / 27.0 | 2.02 → 1.71 / 1.96 / 1.65 | float table / folded recomputed / same |

Serially and on 1–2 threads the old kernels stay fastest (store-once serially, folded CSR threaded), so nothing changes there. Between this sweep and the first one, the same kernels differ by up to 0.2 in TC/OSB.

- **Removing the table helps only at 4 threads** (1.05–1.18×; the float table is best in 3D there). From 8 threads on, the existing unfolded on-the-fly kernel was already free of the table, and the new kernels match it to within 3%.
- **The CPU gap to OSB is not the direction table.** With no per-bond table at all, TC still costs 1.4–1.6× OSB in 2D and 1.7–2.4× in 3D on 8–16 threads. What remains is TC's own work: 3 (2D) or 6 (3D) extra products per bond in each pass, and the gather of $\mathbf q_j$ (3 or 6 doubles per neighbour, against 2 for OSB). The GPU hides most of this (1.13–1.30), because it has far more arithmetic throughput per byte than the CPU.
- **Remaining CPU options, not tried:** float arithmetic with SIMD across bonds (as on the GPU), storing $\mathbf q$ in float, and a coloured scatter instead of atomics for the store-once layout.

**GPU** (`bench_gpu.cu`, RTX 3050 Ti laptop, 4 GB, CUDA 13.3; build with `build_gpu.bat`).
- **Layout.** ELL storage (slot k of node i at k·n + i, so a warp reads 32 consecutive nodes), one thread per node, pull form, no atomics. Only the neighbour index is stored per bond; $r_0$ and $\mathbf n\otimes\mathbf n$ are recomputed from $X$. $\mathbf q$ is stored per node (AoS), 5 % faster than component-major.
- **Precision.** The stretch numerator is computed as $l-r_0=(2\mathbf d\cdot\boldsymbol\eta+\boldsymbol\eta\cdot\boldsymbol\eta)/(l+r_0)$, which avoids cancellation. This is required in single precision.

| case (float) | BB | OSB | TC (ms) | TC/OSB | error vs host double |
|---|---|---|---|---|---|
| 2D 300², m = 3 | 0.14 | 0.30 | 0.34 | 1.13 | 3e-7 |
| 2D 1000², m = 4 (48 M bonds) | 2.1 | 5.0 | 5.7 | 1.15 | 4e-7 |
| 3D 40³, m = 3 | 0.53 | 1.21 | 1.53 | 1.27 | 6e-7 |
| 3D 60³, m = 3 (25 M bonds) | 1.66 | 3.96 | 5.14 | 1.30 | 7e-7 |
| 3D 40³, m = 4 | 1.12 | 2.57 | 3.20 | 1.25 | 9e-7 |

- **Target.** TC/OSB ≤ 1.2 is met in 2D (1.13–1.15). In 3D it is 1.25–1.30, because of the extra gather of the six $\mathbf q_j$ values per bond.
- **Throughput.** TC runs at 5e9 bonds/s in 3D, about 300 times the loaded single-thread CPU.
- **Double precision** works (error 3e-13) but is 13–20 times slower, since this GPU runs double at 1/64 of the float rate. On consumer GPUs, float with the cancellation-free stretch is the practical choice. The double ratios are TC/OSB 1.34–1.48.

### 12.3 Adaptive coupling (`+c<tol>`, `adapt_test.py`)

**Rule.** A node becomes active, and stays active, once one of its intact bonds has $|s|>\mathrm{tol}\cdot s_0$, with $s_0$ the smallest finite critical stretch. Inactive nodes have $\mathbf q_i=0$, and a bond with two inactive ends is plain BB. For fixed flags the energy is $W_i=\tfrac14\sum ws^2+a_i\,\tfrac12\mathbf S_i\cdot\mathbf Q_i\mathbf S_i$ with $a_i\in\{0,1\}$. With the surface-corrected $\mathbf Q_i$ both choices are PSD (§8.1). The time step is computed with full coupling. Adaptive coupling cannot be combined with plasticity or eigenstrain yet.

**Checks.**
- **Limits.** All nodes active gives exactly full TC; none active gives exactly BB with the same $c$.
- **Forces = −dE/du** for a random active set with 20 % broken bonds: 2e-8 (tc:LPS), 3e-7 (tc).
- **Stability.** Random active sets (30–70 %), up to 60 % broken bonds, tc:LPS, tc-strain and tc: no negative eigenvalue beyond rigid-mode round-off.
- **Pulse into a quiet plate** (200 × 100 mm, peak strain 0.3 $s_0$, 40 µs; compared with full TC):

| tol | max $|u-u_{\rm full}|/|u_{\rm full}|$ | energy error at 40 µs | mean active fraction |
|---|---|---|---|
| 0 (full) | — | 1.8e-3 | 1 |
| 1e-3 | 1.1e-3 | 1.9e-3 | 0.63 |
| 1e-2 | 1.5e-2 | 1.6e-2 | 0.61 |
| 5e-2 | 0.29 | 3.0e-2 | 0.08 |

**GPU cost against the active fraction** (3D 60³, m = 3, active region contiguous). Cost is linear from BB to TC: 1.91 / 2.65 / 3.49 / 4.21 / 5.29 ms (float) at 0 / 0.25 / 0.5 / 0.75 / 1.

**What the results show.** An inactive node has BB's Poisson's ratio, so the error is set by tol relative to the *elastic* strains of interest, not to $s_0$. At tol = 5e-2 the decaying pulse is carried by BB material and arrives with the wrong wave speeds (29 % error). At tol = 1e-3 nodes switch on with the wave front, and the saving comes only from material the waves have not yet reached.
- **Useful for:** large 3D domains under impact, at early times.
- **Not useful for:** quasi-static loading, which strains the whole body.

**Kalthoff–Winkler** (tc:LPS, dx = 0.5 mm, m = 3; `run_adapt.sh`, `results/adapt/`; compared with the phase-1 full-TC run). Angles are for the upper and lower cracks in the 3–25 / 25–50 / 50–80 mm bands.

| tol | upper crack | lower crack | broken by 75 µs | nodes with damage changed by > 0.05 | coupled work (time average) |
|---|---|---|---|---|---|
| full | 67.5 / 66.1 / 66.2° | 69.8 / 67.3 / 67.3° | 9114 | — | 1 |
| 1e-3 | 67.5 / 66.1 / 66.3° | 69.8 / 67.4 / 67.4° | 9123 | 349 | 0.84 |
| 1e-2 | 68.2 / 66.7 / 66.4° | 69.6 / 67.3 / 67.5° | 9119 | 974 | 0.82 |
| 5e-2 | 68.4 / 66.4 / 66.4° | 68.6 / 66.8 / 66.6° | 9143 | 1279 | 0.76 |

- **Accuracy.** At tol = 1e-3 the path is unchanged (≤ 0.1°). At 1e-2 and 5e-2 the angles move by up to 1.2°, within the seed-to-seed jitter of §8.6. Broken-bond counts agree to 0.3%. Damage differs at 0.4–1.6% of the 79 600 nodes. The maximum displacement difference is of the order of the maximum displacement. Where these nodes lie was not checked.
- **Saving is small here.** The impact waves reach every node during the run: the active fraction is 1.000 at the end for every tol. Averaged over the 90 µs run, the pass-1 work is 76–84% of full TC. With the linear GPU cost above, that is a 10–15% saving in force-evaluation time. This confirms the limitation stated above: adaptive coupling pays off only when most of the domain stays quiet, for example large 3D bodies at early times. For Kalthoff–Winkler the full model is the better choice.

### 12.4 Status after phases 2–5

- **Settled:**
  - the dynamic dissipation matches $G_0$ (§9.1);
  - the coupling in damaged zones is harmless (§9.2);
  - all models converge to the same KW path; tc:LPS is the most robust to node placement on coarse grids only (§8.6, §10.1);
  - 3D runs: Kalthoff and branching behave as in 2D, with a nearly straight front through the thickness. The 3D Kalthoff path converges under refinement (δ = 3 → 0.75 mm, up to 11.4 M nodes, compiled solver `kw3d.c`) to the 2D path: 68.7–69.5° near the notch and 67.0–67.3° beyond 25 mm, with the three models within 0.8°. The spurious secondary cracks at δ = 3 mm vanish at δ = 0.75 mm (§10.2);
  - on the CPU, TC costs 1.3–1.8 times OSB serially and 1.4–2.4 times on 8 cores; removing the stored direction table does not close this gap (§12.2);
  - the surface-corrected form is exact in 3D (§10.2), handles orthotropic $\mathbf C$ (§11.1) and takes plastic and thermal eigenstrains through the same term (§11.2–11.3);
  - on a GPU, TC costs 1.13–1.30 times OSB in float (§12.2).
- **Pending runs:** none. Follow-ups: jittered repeats of the fine 3D grid, a 3D branching study with `kw3d.c`, and a heat-only bath for the quench (§11.3).
- **Open modelling questions:**
  - a dynamic $\kappa$ for the mixed-mode criterion (§9.3);
  - a quantitative anisotropic fracture benchmark (§11.1);
  - adaptive coupling with eigenstrains (§12.3).

## 13. Revision: finite deformation, general energy, damage proof, review comparisons

### 13.1 Finite deformation and a general strain-energy function (`finite_strain.py`)

With the Green bond strain $s^{\rm G}=(|\boldsymbol\xi+\boldsymbol\eta|^2-\xi^2)/(2\xi^2)$, a homogeneous $\mathbf F$ gives $s^{\rm G}=\mathbf n\cdot\mathbf E\,\mathbf n=\boldsymbol\phi\cdot\mathbf E$ exactly, $\mathbf E=\tfrac12(\mathbf F^{\mathsf T}\mathbf F-\mathbf I)$. The whole linear argument (§8.1, §8.3) carries over with $\mathbf E$ for $\boldsymbol\varepsilon$, so the nodal energy is the St Venant–Kirchhoff energy at every node. More generally

$$
W_i=\tfrac14\sum_j w_{ij}\gamma_{ij}^2+\Psi(\tilde{\mathbf E}_i)
=\tfrac14\sum_j w_{ij}s_{ij}^2-\tfrac14\mathbf S_i\cdot\mathbf M_i^{-1}\mathbf S_i+\Psi(\mathbf M_i^{-1}\mathbf S_i),
$$

$$
\mathbf f_{ij}=c\,g\,\beta\,V_iV_j\,[s^{\rm G}_{ij}+\boldsymbol\phi_{ij}\cdot(\mathbf q_i+\mathbf q_j)]\,(\boldsymbol\xi+\boldsymbol\eta)/\xi,\qquad
\mathbf q_i=\mathbf M_i^{-1}\boldsymbol\Sigma(\tilde{\mathbf E}_i)-\tfrac12\tilde{\mathbf E}_i ,
$$

with $\boldsymbol\Sigma=\partial\Psi/\partial\mathbf E$ (2nd Piola–Kirchhoff, Mandel). Quadratic $\Psi$ gives $\mathbf q_i=\mathbf Q_i\mathbf S_i$.

Checks (free boxes 14×10 and 9×8×7, m = 3): nodal energy = Ψ(E) to 1e-13 for SVK and compressible neo-Hooke at |F − I| up to 0.3; with the exact stretch λ − 1 the nodal energy is off by O(strain) (3–5 % at 0.05, 33–50 % at 0.3); objectivity 1e-14; forces vs central differences 1e-9.

Periodic strip under finite uniaxial stretch (SVK target, ν = 0.3, m = 4, H/dx = 100): energy error −0.040 % at λ = 1.001 and −0.037 % at λ = 1.3 with the Green strain; −0.12 → −20 % with λ − 1; −0.14 → −24 % linearised (`results/surface/strip_finite.csv`).

### 13.2 Non-negativity under any damage without invertibility

With fixed $\mathbf Q_i$ and intact set $\mathcal A_i$:
$W_i=\tfrac14[\sum_{\mathcal A}w s^2-\mathbf S\cdot\mathbf M^{-1}\mathbf S]+\tfrac12\mathbf S\cdot\mathbf M^{-1}\mathbf C\mathbf M^{-1}\mathbf S$.
Cauchy–Schwarz with $\mathbf y=\mathbf M^{-1}\mathbf S$: $\mathbf S\cdot\mathbf y\le(\sum_{\mathcal A}ws^2)^{1/2}(\mathbf y\cdot\mathbf M^{a}\mathbf y)^{1/2}\le(\sum_{\mathcal A}ws^2)^{1/2}(\mathbf y\cdot\mathbf M\mathbf y)^{1/2}$, so the bracket is ≥ 0. $W_i=0$ iff all intact stretches vanish: the null space is that of BB on the same intact bonds. Checked: 30–90 % random breakage and x-bonds only on half a box (rank $\mathbf M^a$ = 1): min $W_i\ge0$; stiffness null-space dimension equal to BB's (73 in 2D, 454 in 3D damaged; 3 and 6 intact).

Rank condition: $\mathbf M_i$ invertible unless all bond directions lie on one cone $\mathbf n\cdot\mathbf A\mathbf n=0$; 3 directions in 2D, 6 in general position in 3D. cond($\mathbf M_i$), m = 3 lattice: 2.08 bulk / ≤ 2.50 edge / ≤ 8.23 corner (2D); 2.53 / ≤ 3.21 face / ≤ 10.9 edge / ≤ 12.1 corner (3D); λmin ≥ 6.5 % of bulk. Irregular cloud: ≤ 3.34 (`review_runs.py cond`).

### 13.3 General profile

ζ does not depend on g; $\mu^{\rm BB}=\tfrac{\pi}{8}\int c g\xi^2d\xi$ (2D), $\tfrac{2\pi}{15}\int cg\xi^3d\xi$ (3D). Critical state: $\int A\,dz=\pi\int cg\xi^4$ (3D), $2\int cg\xi^3$ (2D). ρ (`rho_general.py`, mpmath): constant 0.304232804 (= 115/378) 3D, 0.304052154 2D; parabolic 0.299689200 (= 3857/12870 to 12 digits) 3D, 0.297772007 2D.

### 13.4 Review comparisons (`review_runs.py`, `ritter_nodal.py`, results in `results/review/`)

- **Ritter et al. (2022)** half-bond factor $(\delta/d)^{3}$ (2D, constant profile), d = ray distance to the surface. Free plate (Example 1): outermost row stays −50 % (uniaxial) / −52 % (shear), worst corner −65 / −76 %; no bonds exist in the lost directions. Strip n = 200: BB −1.83/−2.65 → −1.66/−2.14 (perifit convention); BB:L −0.475/−1.418 → −0.300/−0.905. Hole a/dx = 30: BB:L 0.450 → 0.251 % (TC:S 0.104 %), edge hoop 3.19 (exact 2.886, fit 2.738). Irregular cloud: unstable gains (one a/dx = 10 cloud: 1.16 → 2.43 %).
- **ν = 0.49 plane strain** (ν' = 0.961). The L calibration ties c to C11 and locks in bending (TC:S +15 % at H/dx = 25). c from μ (`c_from_mu`) fixes it: −1.06 → −0.033 % over H/dx 25–200; tension −0.004 %.
- **Orthotropic strip** (E2/E1 = 0.1, θ = 0–90°): TC:S stiffness error −0.034 to −0.002 % at H/dx = 200, first order.
- **Irregular clouds** (one random node per cell, Voronoi volumes): nodal energy of TC:S exact to 1e-13; see `results/review/cloud.csv`.

### 13.5 General bond kernel (`general_kernel.py`)

BB with a general pair potential of the deformed length, written in the Green bond strain (|ξ+η| = ξ√(1+2s), so any length kernel is a function of s): $W_i^{\rm BB}=\tfrac12\sum_j\pi_{ij}(s_{ij})$, linear kernel $\pi=\tfrac12 w s^2$, PMB with exact stretch $\pi=\tfrac12 w(\sqrt{1+2s}-1)^2$.

Fit as before with fixed reference weights: $\tilde{\mathbf E}_i=\mathbf M_i^{-1}\mathbf S_i$, $a_{ij}=\boldsymbol\phi_{ij}\cdot\tilde{\mathbf E}_i$, $\gamma_{ij}=s_{ij}-a_{ij}$ (any positive fixed weights work; exactness needs only that an affine $s$ is fitted exactly). Corrected energy, $\mathcal A$ intact, $\mathcal B$ broken:

$$
W_i=\tfrac12\sum_{\mathcal A}D_{ij}(s_{ij},a_{ij})+\tfrac12\sum_{\mathcal B}\pi_{ij}(a_{ij})+\Psi(\tilde{\mathbf E}_i),\qquad
D(s,a)=\pi(s)-\pi(a)-\pi'(a)(s-a).
$$

- Homogeneous F, intact: $\gamma=0$, $\tilde{\mathbf E}=\mathbf E$, $W_i=\Psi(\mathbf E)$ at every node, whatever the kernel.
- Linear kernel: identical to the paper's $\tfrac14\sum_{\mathcal A}ws^2+\tfrac12\mathbf S\cdot\mathbf Q\mathbf S$, also under damage, by the identity
  $W_i=\tfrac14\sum_{\mathcal A}w\gamma^2+\tfrac14\sum_{\mathcal B}w a^2+\tfrac12\tilde{\mathbf E}\cdot\mathbf C\tilde{\mathbf E}$
  (uses $\sum_{\mathcal A}w\gamma\boldsymbol\phi=(\mathbf M-\mathbf M^a)\tilde{\mathbf E}$). Three non-negative terms: a second, shorter proof of §13.2.
- Convex π ≥ 0 and Ψ ≥ 0: every term ≥ 0 (Bregman divergence), so $W_i\ge0$ under any deformation and any damage, with no inverse of $\mathbf M^a$.
- Force: $\partial W_i/\partial s_{ij}=\tfrac12[\pi'_{ij}(s_{ij})-\pi'_{ij}(a_{ij})]+w_{ij}\boldsymbol\phi_{ij}\cdot\mathbf q_i$,
  $\mathbf q_i=\mathbf M_i^{-1}\big[\boldsymbol\Sigma(\tilde{\mathbf E}_i)-\tfrac12\sum_{\mathcal A}\pi''_{ij}(a_{ij})\gamma_{ij}\boldsymbol\phi_{ij}+\tfrac12\sum_{\mathcal B}\pi'_{ij}(a_{ij})\boldsymbol\phi_{ij}\big]$;
  bond force $=(\partial W_i/\partial s+\partial W_j/\partial s)(\boldsymbol\xi+\boldsymbol\eta)/\xi^2$, central, equal and opposite. Linear kernel, intact: $\mathbf q_i=\mathbf Q_i\mathbf S_i$.
- Simpler alternative $W_i=\tfrac12\sum_{\mathcal A}\pi(s)-\tfrac12\sum_{\mathcal H}\pi(a)+\Psi$ (BB minus the reference-family BB energy of the fitted strain, plus Ψ): also exact and also equal to the paper for the linear kernel, but its non-affine part contains $\tfrac12\sum\pi'(a)\gamma$, which vanishes only for a quadratic π, so no positivity proof. No failure seen: random damage gives min $W_i$ = 0, and Hessians at uniaxial pre-stretch 0.1–0.3 match the Bregman form to 3 digits.

Checks (12×9 free plate, m = 3, kernels linear / PMB exact stretch / quartic $s^2/2+2s^4$, SVK and neo-Hooke): nodal energy = Ψ(E) to 4e-15 at |F − I| ≤ 0.3 (BB alone 79–90 % off at the worst node); linear kernel = paper to 1e-17 intact and 50 % broken; forces vs central differences ≤ 1.1e-9; min $W_i$ ≥ 0 over 200 random deformations with 0–90 % damage. Domain: π'(s) → −∞ as s → −1/2 for PMB, so no finite convex extension exists. Regularized: below s_c = −3/8 (half length) π is replaced by its 2nd-order Taylor polynomial at s_c (convex, C², defined for all s). Checked with 90 fitted strains below s_c: W_i ≥ 0, forces vs central differences 5e-10.

### 13.6 Cloud and ν = 0.49 hole results (box, `results/review/cloud.csv`, `nu49.csv`)

Cloud hole, mean of 3 seeds, a/dx = 10/20/30 [%]: BB:L 1.13/0.572/0.383; BB:L+Ritter 1.48 (0.97–2.43)/0.409/0.250; OSB 0.975/0.556/0.408; BB+TC:S 0.713/0.250/0.144; OSB+TC:S 0.729/0.267/0.151; TC:S 0.730/0.260/0.143. Layer 4.9/2.3/1.5 %. BB+TC:S ≈ TC:S on clouds (on grids TC:S is clearly best). Max nodal energy error near the hole: TC:S ≤ 3e-15, BB:L 54–56 %.
ν = 0.49 hole (plane strain), a/dx = 10/20/30 [%]: OSB 1.49/0.765/0.564; OSB+TC:S 0.723/0.147/0.061; OSB+TC:S_μ 0.519/0.178/0.093; TC:S 2.35/0.771/0.399; TC:S_μ 0.515/0.157/0.065.
