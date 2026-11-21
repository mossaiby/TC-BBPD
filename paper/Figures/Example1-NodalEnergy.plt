# Example 1: error of the nodal energy on a free 24 x 16 plate, m = 3 (data: python paper_figdata.py).
# Rows: uniaxial strain, shear.  Columns: BB (nu = 1/3), OSB, TC, TC:S (nu = 0.3).
# Corner / mid-edge values under each map are those of data/ex1_labels.csv.
# Run from this folder:  gnuplot Example1-NodalEnergy.plt     Include at width=\textwidth.
if (!exists("fmt")) fmt = "eps"               # gnuplot -e "fmt='pdf'" <script> writes the PDF
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 6.5in,2.6in", fmt)
set output "Example1-NodalEnergy." . fmt
set encoding utf8
set minussign                                 # true minus sign in tic labels
set datafile separator ","

set palette defined (-40 "#eb6834", 0 "#f7f6f3", 40 "#2a78d6")
set cbrange [-40:40]
unset key
unset xtics
unset ytics
set border 0
set size ratio -1
set xr [0:24]
set yr [0:16]

models = "bb osb tc tcs"
titles = "'BB ({/:Italic ν} = 1/3)' 'OSB' 'TC, uncorrected' 'TC:S'"
cases  = "uniaxial shear"
rowlab = "'uniaxial strain' 'shear'"
corner = "−64 +9 −63 0  −75 −28 −76 0"
midedg = "−48 −11 −48 0  −51 −16 −51 0"

W = 6.5; H = 2.6                              # inches
x0 = 0.42; pw = 1.30; gap = 0.07              # panel left, width, gap (in)
ph = pw * 16.0 / 24.0
yb = 0.25; rowgap = 0.32                      # bottom of lower row, gap between rows (in)

set multiplot
do for [i = 1:2] {
  do for [j = 1:4] {
    set lmargin at screen (x0 + (j - 1) * (pw + gap)) / W
    set rmargin at screen (x0 + (j - 1) * (pw + gap) + pw) / W
    set bmargin at screen (yb + (2 - i) * (ph + rowgap)) / H
    set tmargin at screen (yb + (2 - i) * (ph + rowgap) + ph) / H
    unset title
    if (i == 1) { set title word(titles, j) offset 0, -0.6 }
    unset label
    k = (i - 1) * 4 + j
    set label 1 sprintf("corner %s%%,  mid-edge %s%%", word(corner, k), word(midedg, k)) at 12, -2.2 center font ',8'
    if (j == 1) { set label 2 word(rowlab, i) at -1.6, 8 center rotate by 90 }
    if (i == 1 && j == 4) {
      set colorbox user origin screen (x0 + 4 * (pw + gap) + 0.05) / W, screen yb / H size screen 0.10 / W, screen (2 * ph + rowgap) / H
      set cbtics 20 font ',8'
      set cblabel "nodal energy error [%]" offset -0.5, 0
    } else { unset colorbox }
    plot sprintf("data/ex1_%s_%s.csv", word(models, j), word(cases, i)) using 1:2:3 skip 1 with image
  }
}
unset multiplot
