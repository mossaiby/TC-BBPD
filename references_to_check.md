# TC-BBPD: papers to check before a novelty claim

Status: **read** = full text checked by us; **ext** = checked by the external literature report (Nov 2026), not re-verified here; **conf** = bibliographic data confirmed by our own web search; **partial** = abstract or snippets only; **to read** = not yet checked.
[S#] = reference number in Scabbia et al. 2024.

Corrections to the external report are marked **⚠**.

## Tier 1: closest prior art

| # | Reference | Mechanism and relation to TC-BBPD | Status |
|---|---|---|---|
| 1 | F. Scabbia, M. Zaccariotto, U. Galvanetto, A general ordinary state-based peridynamic formulation for anisotropic materials, *CMAME* 427 (2024) 117059. doi:10.1016/j.cma.2024.117059 | Double-bond energy class that contains TC-BBPD (§7.1). Axis-aligned polynomial kernels; no fracture. | **read** |
| 1a | **W.-J. Li, Q.-Z. Zhu, Y.-L. Du, J.-F. Shao**, An extended bond-based peridynamic model with bond transverse deformation effects for quasi-brittle rocks, *Int. J. Rock Mech. Min. Sci.* 190 (2025) 106099. doi:10.1016/j.ijrmms.2025.106099 | **Closest in name and idea.** Force (c/ξ)(ℓ + α_v ℓ')n + (κ/ξ)γ; ℓ' = ε:(I−n⊗n) and γ from a local strain tensor at the node (their ref. 19). Non-central, three constants, α_v = ν/(1−ν) by analogy; κ = 0 branch rejected for ν < 1/4. Quasi-static, FE coupling at boundaries, normal/shear energy failure. Under uniform strain TC = their κ = 0 branch (see derivation §7.3). | **read** (Nov 2026) |
| 1b | W.-J. Li, Q.-Z. Zhu, *CMAME* 432 (2024) 117417 *(title to confirm)* | Predecessor of #1a, per the report. | **not found** by our search; confirm before citing |
| 1c | Y.L. Hu, E. Madenci, Bond-based peridynamic modeling of composite laminates with arbitrary fiber orientation and stacking sequence, *Compos. Struct.* 153 (2016) 139–175. doi:10.1016/j.compstruct.2016.05.063; also AIAA 2016-1722 (Bond-based peridynamics with an arbitrary Poisson's ratio) | In-plane normal/shear plus *transverse normal and transverse shear* bonds. **⚠** In the composite paper, "transverse" means through-thickness (between plies), not a bond-pair transverse stretch. Check the AIAA paper for the in-plane meaning claimed by the report. | conf (Compos. Struct.); AIAA to read |
| 2 | J. Guan, L. Guo, A unified bond-based peridynamic model without limitation of Poisson's ratio, *Appl. Math. Model.* 128 (2024) 609–629. doi:10.1016/j.apm.2024.01.015 | Central force f = [(1−β)c ε_m + β c s] e. ε_m comes from a least-squares strain identification technique (SIT); non-variational; single-bond s0. | conf (authors, date); volume/pages ext |
| 3 | A. Javili, A.T. McBride, P. Steinmann, Continuum-kinematics-inspired peridynamics. Mechanical problems, *JMPS* 131 (2019) 125–146. doi:10.1016/j.jmps.2019.06.016 [S47] | 1-, 2-, 3-neighbour (length, area, volume) potentials; non-central 2-neighbour forces; area change mixes stretch and shear. | ext |
| 4 | A. Javili, S. Firooz, A.T. McBride, P. Steinmann, *Comput. Mech.* 66(4) (2020) 795–824. doi:10.1007/s00466-020-01885-3; arXiv:2004.14223 [S48] | Implementation of #3. | ext |
| 4a | **K. Friebertshäuser, C. Wieners, K. Weinberg**, Dynamic fracture with continuum-kinematics-based peridynamics, *AIMS Mater. Sci.* 9(6) (2022) 791–807. doi:10.3934/matersci.2022049; arXiv:2209.09667 | **New.** Fracture for CPD; 2/3-neighbour terms switched off with the bond; critical stretch borrowed from the Madenci–Oterkus OSB formula. | ext (arXiv open; worth reading) |
| 4b | **J. de Villiers et al.**, continuum-kinematics-inspired PD for transverse isotropy, *CMAME* (2025), PII S0045782525000520 (open: eprints.soton.ac.uk/498269) | **New** (found by our search). Its introduction cites Scabbia 2024 and "Li et al. (2024)". | to read |
| 5 | D.-L. Tian, X.-P. Zhou, A continuum-kinematics-inspired peridynamic model of anisotropic continua: Elasticity, damage, and fracture, *IJMS* 199 (2021) 106413. doi:10.1016/j.ijmecsci.2021.106413 [S49] | Directional micromoduli, critical stretches and energies fitted with 8th-order Fourier series. | ext (abstract level); **library PDF still needed** |
| 6 | D. Huang, G. Lu, C. Wang, P. Qiao, An extended peridynamic approach for deformation and fracture analysis, *Eng. Fract. Mech.* 141 (2015) 196–211. doi:10.1016/j.engfracmech.2015.04.036 | Single-bond BB with radial attenuation; ν fixed. **Not a ν competitor.** | ext |
| 7 | S. Li, Y. Jin, X. Huang, L. Zhai, *Math. Probl. Eng.* 2020 (2020) 9568015. doi:10.1155/2020/9568015 | As #6; ν fixed. | ext |
| 7a | X. Huang, S. Li, Y. Jin, D. Yang, G. Su, X. He, *Eng. Fract. Mech.* 222 (2019) 106685 (uni-bond dual-parameter PD) | Normal + tangential bond stiffness c_n(ν), c_t(ν); non-central. | ext |
| 8 | W. Liu, J.-W. Hong, Discretized peridynamics for linear elastic solids, *Comput. Mech.* 50(5) (2012) 579–590. doi:10.1007/s00466-012-0690-1 | Lattice-calibrated micromoduli + compensation forces for ν ≠ 1/4. | ext |
| 9 | A. Masoumi, M. Salehi, M. Ravandi, *Eng. Anal. Bound. Elem.* 149 (2023) 261–281. doi:10.1016/j.enganabound.2023.01.030; arXiv:2208.01266 | Bond classes + local imaginary element (MBB-PD). | ext |
| 10 | H. Tian, J. Shao, C. Liu, S. Liu, X. Guo, Tensor-involved peridynamics, arXiv:2410.10175; *Eng. Fract. Mech.* 325 (2025) | Non-central single-bond force; ν-dependent s0 (Eqs. 58, 63) tested on Ha & Bobaru. | partial (main formulas read) |
| 11 | H. Zhang, P. Qiao, *Eng. Fract. Mech.* 206 (2019) 147–171. doi:10.1016/j.engfracmech.2018.10.003 [S56] | OSB orthotropic: harmonic bond stiffness + isotropic dilatation; 3 directional s0. | ext |
| 12 | N. Prakash, *J. Peridyn. Nonlocal Model.* 4(2) (2022) 257–302. doi:10.1007/s42102-021-00078-7 [S46] | Least-squares single-bond micromoduli; still bound by Cauchy relations. | ext |
| 13 | J. Trageser, P. Seleson, arXiv:1905.12761 (2019) [S45] | Cauchy relations for all single-bond kernels. Motivation. | ext |

## Tier 2: damage and critical-stretch calibration (for §6)

| # | Reference | Note | Status |
|---|---|---|---|
| 14 | S. Silling, E. Askari, *Comput. Struct.* 83 (2005) 1526–1535. doi:10.1016/j.compstruc.2004.11.026 [S75] | BB s0; basis of §6.2. | to cite |
| 15 | E. Madenci, E. Oterkus, *Peridynamic Theory and Its Applications*, Springer (2014). doi:10.1007/978-1-4614-8465-3 [S87] | OSB s0: 3D √(G0/[(3G+(3/4)⁴(K−5G/3))δ]); 2D plane stress √(G0/[(6G/π+16(K−2G)/(9π²))δ]). | ext; compare with §6.3 |
| 15a | **O. Karpenko, S. Oterkus, E. Oterkus**, An in-depth investigation of critical stretch based failure criterion in ordinary state-based peridynamics, *Int. J. Fract.* 226 (2020) 97–119. doi:10.1007/s10704-020-00481-z | **New.** Seven bond-force-after-failure variants, COD vs FEM, horizon/grid effects. | conf |
| 15b | **H. Zhang, P. Qiao**, *Int. J. Fract.* 211 (2018) 217–235. doi:10.1007/s10704-018-0285-8; and *Eng. Fract. Mech.* 232 (2020) 107040. doi:10.1016/j.engfracmech.2020.107040 | **New.** General-influence-function OSB s0. | ext |
| 16 | Y. Zhang, P. Qiao, A new bond failure criterion for ordinary state-based peridynamic mode II fracture analysis, *Int. J. Fract.* 215 (2019) 105–128. doi:10.1007/s10704-018-00341-x | Critical-skew (mode II) criterion; not a mode I s0. | ext |
| 17 | Q. Le, F. Bobaru, *Comput. Mech.* 61(4) (2018) 499–518. doi:10.1007/s00466-017-1469-1 [S72] | Surface corrections. | to read |

## Tier 3: rotation, conjugated-bond and beam models (cite as alternatives)

| # | Reference |
|---|---|
| 19 | W. Gerstle, N. Sau, S. Silling, *Nucl. Eng. Des.* 237 (2007) 1250–1258. doi:10.1016/j.nucengdes.2006.10.002 [S50] |
| 20 | V. Diana, S. Casolo, *IJSS* 160 (2019) 201–231. doi:10.1016/j.ijsolstr.2018.10.026 [S51] |
| 21 | V. Diana, S. Casolo, *IJMS* 160 (2019) 140–155. doi:10.1016/j.ijmecsci.2019.06.036 [S53] |
| 22 | Q.-Z. Zhu, T. Ni, Peridynamic formulations enriched with bond rotation effects, *Int. J. Eng. Sci.* 121 (2017) 118–129. doi:10.1016/j.ijengsci.2017.09.004 |
| 23 | W.-J. Li, Q.-Z. Zhu, T. Ni, A local strain-based implementation strategy for the extended peridynamic model with bond rotation, *CMAME* 358 (2020) 112625. doi:10.1016/j.cma.2019.112625 |
| 24 | H.-T. Yu, X.-Z. Chen, Y.-Q. Sun, *CMAME* 372 (2020) 113405. doi:10.1016/j.cma.2020.113405 |
| 25 | X.-P. Zhou, X.-L. Yu, *Eng. Fract. Mech.* 256 (2021) 107944. doi:10.1016/j.engfracmech.2021.107944 |
| 26 | Y. Wang, X. Zhou, Y. Shou, *IJMS* 128–129 (2017) 614–643. doi:10.1016/j.ijmecsci.2017.05.019 (2D); Y. Wang, X. Zhou, Y. Wang, Y. Shou, *IJSS* 134 (2018) 89–115. doi:10.1016/j.ijsolstr.2017.10.022 (3D); X. Zhou, Y. Wang, Y. Shou, M. Kou, *Eng. Fract. Mech.* 188 (2018) 151–183 |
| 27 | E. Madenci, A. Barut, N. Phan, *J. Peridyn. Nonlocal Model.* 3(3) (2021) 211–254. doi:10.1007/s42102-020-00049-4 |
| 28 | G. Shen, Y. Xia, P. Hu, G. Zheng, *Eur. J. Mech. A Solids* 86 (2021) 104174 [S52]; G. Shen, B. Xu, Y. Xia, W. Li, G. Zheng, *Comput. Mech.* 71(6) (2023) 1065–1079. doi:10.1007/s00466-023-02274-2 [S54] |
| 29 | E. Madenci, A bond-based peridynamic modeling with arbitrary Poisson's ratio, IMECE 2020 |

Tier 3 details are from the external report and were not re-verified.

## Tier 4: foundations and benchmarks (to cite)

| # | Reference |
|---|---|
| 30 | S. Silling, *JMPS* 48(1) (2000) 175–209. doi:10.1016/S0022-5096(99)00029-0 [S11] |
| 31 | S. Silling, M. Epton, O. Weckner, J. Xu, E. Askari, *J. Elasticity* 88(2) (2007) 151–184. doi:10.1007/s10659-007-9125-1 [S12] |
| 32 | S. Silling, *J. Elasticity* 99(1) (2010) 85–111. doi:10.1007/s10659-009-9234-0 [S66] |
| 33 | S. Silling, R. Lehoucq, *J. Elasticity* 93(1) (2008) 13–37. doi:10.1007/s10659-008-9163-3 [S70] |
| 34 | J. Trageser, P. Seleson, *J. Peridyn. Nonlocal Model.* 2(3) (2020) 278–288. doi:10.1007/s42102-019-00021-x [S15] |
| 35 | Q. Le, W. Chan, J. Schwartz, *IJNME* 98(8) (2014) 547–561. doi:10.1002/nme.4642 [S68] |
| 36 | Y. Ha, F. Bobaru, *Int. J. Fract.* 162 (2010) 229–244. doi:10.1007/s10704-010-9442-4 [S17]. G0 = 135 J/m², E = 72 GPa, ν = 0.22, ρ = 2440 kg/m³ (Table 1, per the report) |
| 37 | Y. Ha, F. Bobaru, *Eng. Fract. Mech.* 78(6) (2011) 1156–1168. doi:10.1016/j.engfracmech.2010.11.020 [S18] |
| 38 | F. Bobaru, G. Zhang, *Int. J. Fract.* 196 (2015) 59–98. doi:10.1007/s10704-015-0056-8 [S19] |
| 39 | S. Silling, in: *Computational Fluid and Solid Mechanics 2003*, Elsevier, 641–644. doi:10.1016/B978-008044046-0.50157-3 [S16] |
| 40 | J.F. Kalthoff, S. Winkler, Failure mode transition at high rates of shear loading, in: C.Y. Chiem, H.-D. Kunze, L.W. Meyer (Eds.), *Impact Loading and Dynamic Behavior of Materials*, Vol. 1, DGM, Oberursel (1988) 185–195 |

## Corrections to the external report's description of TC-BBPD

- **⚠** "O(N·M) rank-3 reduction": the moments are a scalar S0 and a **second-order** tensor S (§5), not rank 3. Cost ≈ 2× BB.
- **⚠** "G0(c1, c2)": the calibration is G0 = G0^BB (1 + ρζ) (§6.2); there are no c1, c2.
- **⚠** "exact orthogonal pairing / 90° pairs": the kernel is sin²θ over all pairs, not a pairing with orthogonal bonds.
- **⚠** Scabbia et al. 2024 is marked "abstract + reviews" in the report; we read the full text.
- **OK** Positivity range: the 2D spectrum {1, 1+ζ, 1−ζ/2} gives ν2D ∈ (−1, 1), i.e. ν ∈ (−1, 1) in plane stress and ν ∈ (−1, 1/2) in plane strain; 3D gives ν ∈ (−1, 1/2). Consistent with §4.

## Still to read (in order)

1. ~~#1a Li, Zhu, Du, Shao 2025~~: read in full (Nov 2026). ε is a local strain tensor (ref. 19 of theirs: #23 here), forces are non-central, the κ = 0 remark is confirmed (their §4).
2. #5 Tian & Zhou 2021 (library PDF): directional s0 and energy calibration.
3. #4a Friebertshäuser et al. 2022 (open arXiv) and #4b de Villiers et al. 2025 (open eprint).
4. #15, #15a, #15b: compare OSB s0 with §6.3 at matching ν.
5. #1b: find the Li & Zhu CMAME 2024 paper, or drop it.
