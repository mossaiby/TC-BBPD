(* Closed form of the 2D TC-BBPD fracture-energy coupling constant rho2D.  c = t = delta = 1. *)
a[r_, z_] := ArcCos[z/r];
A2[z_] = Simplify[Integrate[2 r^2 a[r, z], {r, z, 1}, Assumptions -> 0 < z < 1], 0 < z < 1];
Mn2[z_] = Simplify[Integrate[r^2 (a[r, z] + Sin[a[r, z]] Cos[a[r, z]]), {r, z, 1}, Assumptions -> 0 < z < 1], 0 < z < 1];
Print["A2 = ", A2[z]]; Print["Mn2 = ", Mn2[z]];
N2 = Pi/3;
IA = Integrate[A2[z], {z, 0, 1}];
IB = Integrate[Expand[(2 A2[z] Mn2[z] - 2 Mn2[z]^2)/N2], {z, 0, 1}];
rho = FullSimplify[IB/IA];
Print["IA = ", IA]; Print["rho2D = ", rho]; Print["N = ", N[rho, 30]];
