# Example 6: 3D Kalthoff-Winkler, final damage averaged through the 9 mm thickness (m = 3, dx = 0.5 mm, lattice).
# Data: python paper_figdata.py ex6.  Impact on the left edge between the notches; damage relative to the plate before the notches are cut.
# Run from this folder:  gnuplot Example6-Kalthoff.plt      Include at width=\textwidth.
if (!exists("fmt")) fmt = "eps"               # gnuplot -e "fmt='pdf'" <script> writes the PDF
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 6.5in,2.22in", fmt)
set output "Example6-Kalthoff." . fmt
set encoding utf8
set minussign                                 # true minus sign in tic labels
set datafile separator ","

set palette defined (0 "#ffffff", 0.15 "#fee0d2", 0.3 "#fc9272", 0.5 "#ef3b2c", 0.75 "#cb181d", 1 "#a50f15")   # white-to-red ramp
set cbrange [0:1]
unset key
unset xtics
unset ytics
set border lw 0.5
set size ratio -1
set xr [0:100]
set yr [-100:100]

models = "tc_LS tc_LPS osb osb_P tc_LS_in_osb tc_LS_in_bb"
titles = "'TC:LS' 'TC:LPS' 'OSB' 'OSB:P' 'OSB+TC:S' 'BB+TC:S,\n{/:Italic ν} = 1/4'"

W = 6.5; H = 2.22                             # inches
x0 = 0.10; pw = 0.90; gap = 0.06              # panel left, width, gap (in)
ph = 2 * pw
yb = 0.08


set multiplot
do for [j = 1:6] {
  set lmargin at screen (x0 + (j - 1) * (pw + gap)) / W
  set rmargin at screen (x0 + (j - 1) * (pw + gap) + pw) / W
  set bmargin at screen yb / H
  set tmargin at screen (yb + ph) / H
  set title word(titles, j) offset 0, -0.6
  if (j == 6) {
    set colorbox user origin screen (x0 + 6 * (pw + gap) + 0.02) / W, screen yb / H size screen 0.10 / W, screen ph / H
    set cbtics 0.5 font ',8'
    set cblabel "damage" offset -0.5, 0
  } else { unset colorbox }
  plot sprintf("data/ex6_kw_%s.csv", word(models, j)) using 1:2:3 with image
}
unset multiplot
