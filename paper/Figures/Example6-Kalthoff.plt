# Example 6: 3D Kalthoff-Winkler, final damage averaged through the 9 mm thickness (m = 3, dx = 0.25 mm, lattice).
# Data: python paper_figdata.py ex6.  Impact on the left edge between the notches; damage relative to the plate before the notches are cut.
# Run from this folder:  gnuplot Example6-Kalthoff.plt      Include at width=\textwidth.
if (!exists("fmt")) fmt = "eps"               # gnuplot -e "fmt='pdf'" <script> writes the PDF
W = 6.5; H = 2.72                             # inches
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size %gin,%gin", fmt, W, H)
set output "Example6-Kalthoff." . fmt
set encoding utf8
set minussign                                 # true minus sign in tic labels
set datafile separator ","

set palette rgbformulae 33,13,10              # rainbow: blue (no damage) to red (full damage)
set cbrange [0:1]
unset key
set border lw 0.5
set tics scale 0.5 front
set size ratio -1
set xr [0:100]
set yr [-100:100]
set xtics 0, 50, 100 offset 0, 0.3
set ytics -100, 50, 100 offset 0.4, 0

models = "tc_LS tc_LPS osb osb_P tc_LS_in_osb tc_LS_in_bb"
titles = "'TC:LS' 'TC:LPS' 'OSB' 'OSB:P' 'OSB+TC:S' 'BB+TC:S, {/:Italic ν} = 1/4'"

x0 = 0.45; pw = 0.87; gap = 0.15              # panel left, width, gap (in)
ph = 2 * pw
yb = 0.74                                     # panel bottom (in); room for x tics, x label and the colour bar

set multiplot
do for [j = 1:6] {
  set lmargin at screen (x0 + (j - 1) * (pw + gap)) / W
  set rmargin at screen (x0 + (j - 1) * (pw + gap) + pw) / W
  set bmargin at screen yb / H
  set tmargin at screen (yb + ph) / H
  set title word(titles, j) offset 0, -0.7
  set xlabel "{/:Italic x} [mm]" offset 0, 0.7
  if (j == 1) {
    set format y "%g"
    set ylabel "{/:Italic y} [mm]" offset 1.6, 0
  } else {
    set format y ""
    unset ylabel
  }
  if (j == 6) {
    cw = 2.4                                  # colour bar width (in), centred under the panels
    set colorbox horizontal user origin screen (x0 + 3 * pw + 2.5 * gap - cw / 2) / W, screen 0.27 / H size screen cw / W, screen 0.09 / H
    set cbtics 0, 0.25, 1 font ',8' offset 0, 0.4 scale 0.5
    set cblabel "damage" offset 0, 0.6
  } else { unset colorbox }
  plot sprintf("data/ex6_kw_%s.csv", word(models, j)) using 1:2:3 with image
}
unset multiplot
