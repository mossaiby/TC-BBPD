# Example 3: perifit's 1D bar, relative L2 displacement error vs number of nodes (data: python paper_figdata.py).
# Top: BB and TC with perifit's corrections.  Bottom: OSB variants.  Left m = 3, right m = 4.
# Run from this folder:  gnuplot Example3-Bar.plt      Include at width=\textwidth.
if (!exists("fmt")) fmt = "eps"               # gnuplot -e "fmt='pdf'" <script> writes the PDF
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 6.5in,4.8in", fmt)
set output "Example3-Bar." . fmt
set encoding utf8
set minussign                                 # true minus sign in tic labels
set datafile separator ","

#set grid
set logscale x
set logscale y
set format y "10^{/*0.7 %L}"
set xr [20:500]
set yr [3e-4:30]                              # headroom for the legends
set xtics (25, 50, 100, 200, 400)
set mxtics 1

# row 1: BB / TC
c1(k) = word("bb bb_L bb_LP tc_S tc_PS perifit_nodal", k)
t1(k) = word("'BB, {/:Italic c} = 2/{/:Italic δ}^2 (perifit)' 'BB:L = TC:L' 'BB:LP = TC:LP' 'TC:S' 'TC:PS' 'BB + perifit nodal weights'", k)
l1(k) = word("gray40 blue web-green red orange black", k)
d1(k) = word("1 1 1 1 1 2", k) + 0
p1(k) = word("6 4 12 8 10 2", k) + 0
# row 2: OSB
c2(k) = word("osbf osbf_N osb osb_P osb_W", k)
t2(k) = word("'OSB, analytic Ω' 'OSB, analytic Ω + perifit nodal' 'OSB, own Ω_{/:Italic i}' 'OSB:P, own Ω_{/:Italic i}' 'OSB, {/:Italic ω} = 1/{/:Italic ξ}, own Ω_{/:Italic i} (= TC:S)'", k)
l2(k) = word("gray40 web-green dark-violet magenta red", k)
d2(k) = word("1 2 1 1 1", k) + 0
p2(k) = word("6 2 4 10 8", k) + 0

W = 6.5; H = 4.8
x0 = 0.60; pw = 2.78; gap = 0.18
y0 = 0.45; ph = 1.85; rgap = 0.35

set multiplot
do for [i = 1:2] {
  do for [j = 1:2] {
    m = (j == 1 ? 3 : 4)
    set lmargin at screen (x0 + (j - 1) * (pw + gap)) / W
    set rmargin at screen (x0 + (j - 1) * (pw + gap) + pw) / W
    set bmargin at screen (y0 + (2 - i) * (ph + rgap)) / H
    set tmargin at screen (y0 + (2 - i) * (ph + rgap) + ph) / H
    set title sprintf("%s, {/:Italic m} = %d", (i == 1 ? "BB and TC" : "OSB"), m) offset 0, -0.5
    if (j == 1) { set ylabel "relative {/:Italic L}^2 displacement error"; set format y "10^{/*0.7 %L}" } else { unset ylabel; set format y "" }
    if (i == 2) { set xlabel "number of nodes, {/:Italic N}"; set format x "%g" } else { unset xlabel; set format x "" }
    if (j == 1) { set key top left Left reverse font ',8' spacing 1.0 samplen 2.5 } else { unset key }   # legend of each row inside its left panel
    f = sprintf("data/ex3_bar_m%d.csv", m)
    set label 1 "slope −1" at 60, 0.06 / 60 * 0.45 font ',8' tc rgb "gray50"
    if (i == 1) {
      plot for [k = 1:6] f using 1:(column(c1(k))) title t1(k) w lp lt 1 dt d1(k) lw 1.5 pt p1(k) ps 0.6 lc rgb l1(k),\
           0.06 / x notitle w l lt 1 dt (6,3,1.5,3) lw 1 lc rgb "gray60"
    } else {
      plot for [k = 1:5] f using 1:(column(c2(k))) title t2(k) w lp lt 1 dt d2(k) lw 1.5 pt p2(k) ps 0.6 lc rgb l2(k),\
           0.06 / x notitle w l lt 1 dt (6,3,1.5,3) lw 1 lc rgb "gray60"
    }
  }
}
unset multiplot
