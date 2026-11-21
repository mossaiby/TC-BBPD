# Example 2: periodic strip, absolute stiffness error vs nodes across the thickness (data: python paper_figdata.py).
# Columns: three grids; rows: tension, bending.  Filled markers: too stiff; open markers: too soft.
# Run from this folder:  gnuplot Example2-Strip.plt      Include at width=\textwidth.
if (!exists("fmt")) fmt = "eps"               # gnuplot -e "fmt='pdf'" <script> writes the PDF
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 6.5in,4.0in", fmt)
set output "Example2-Strip." . fmt
set encoding utf8
set minussign                                 # true minus sign in tic labels
set datafile separator ","

#set grid
set logscale x
set logscale y
set format y "10^{/*0.7 %L}"
set xr [20:500]
set yr [0.003:300]                            # headroom for the legend in the first panel
set xtics (25, 50, 100, 200, 400)
set mxtics 1

grids  = "cell vertex trap"
gtitle = "'cell-centred grid' 'vertex grid, full volumes (perifit)' 'vertex grid, consistent volumes'"
cases  = "tension bending"

# column, title, colour, dash, point type (open; filled = pt + 1)
col(k) = word("2 3 5 6", k) + 0
tit(k) = word("'BB' 'perifit nodal' 'TC:S' 'TC:PS'", k)
clr(k) = word("gray40 dark-violet red blue", k)
pt(k)  = word("6 8 4 10", k) + 0
NK = 4
dsh(k) = (k <= 2 ? 2 : 1)
pos(x) = x > 0 ? x : 1/0
neg(x) = x <= 0 ? -x : 1/0

W = 6.5; H = 4.0
x0 = 0.62; pw = 1.80; gap = 0.18
y0 = 0.45; ph = 1.45; rgap = 0.30

set multiplot
do for [i = 1:2] {
  do for [j = 1:3] {
    set lmargin at screen (x0 + (j - 1) * (pw + gap)) / W
    set rmargin at screen (x0 + (j - 1) * (pw + gap) + pw) / W
    set bmargin at screen (y0 + (2 - i) * (ph + rgap)) / H
    set tmargin at screen (y0 + (2 - i) * (ph + rgap) + ph) / H
    if (i == 1) { set title word(gtitle, j) offset 0, -0.5 } else { unset title }
    if (j == 1) { set ylabel sprintf("%s: absolute stiffness error [%%]", word(cases, i)) } else { unset ylabel }
    if (j == 1) { set format y "10^{/*0.7 %L}" } else { set format y "" }
    if (i == 2) { set xlabel "nodes across the thickness, {/:Italic H}/Δ{/:Italic x}"; set format x "%g" } else { unset xlabel; set format x "" }
    f = sprintf("data/ex2_%s_%s.csv", word(grids, j), word(cases, i))
    # lines, filled markers (too stiff), open markers (too soft) with a white fill of the same shape
    if (i == 1 && j == 1) {
      set key top left Left reverse maxrows 4 width -1 font ',8' spacing 1.0 samplen 2.5
      plot for [k = 1:NK] keyentry title tit(k) w lp lt 1 dt dsh(k) lw 1.5 pt pt(k) ps 0.7 lc rgb clr(k),\
           for [k = 1:NK] f using 1:(abs(column(col(k)))) notitle w l lt 1 dt dsh(k) lw 1.5 lc rgb clr(k),\
           for [k = 1:NK] f using 1:(pos(column(col(k)))) notitle w p pt pt(k) + 1 ps 0.7 lc rgb clr(k),\
           for [k = 1:NK] f using 1:(neg(column(col(k)))) notitle w p pt pt(k) + 1 ps 0.7 lc rgb "white",\
           for [k = 1:NK] f using 1:(neg(column(col(k)))) notitle w p pt pt(k) ps 0.7 lw 1.2 lc rgb clr(k)
    } else {
      unset key
      plot for [k = 1:NK] f using 1:(abs(column(col(k)))) notitle w l lt 1 dt dsh(k) lw 1.5 lc rgb clr(k),\
           for [k = 1:NK] f using 1:(pos(column(col(k)))) notitle w p pt pt(k) + 1 ps 0.7 lc rgb clr(k),\
           for [k = 1:NK] f using 1:(neg(column(col(k)))) notitle w p pt pt(k) + 1 ps 0.7 lc rgb "white",\
           for [k = 1:NK] f using 1:(neg(column(col(k)))) notitle w p pt pt(k) ps 0.7 lw 1.2 lc rgb clr(k)
    }
  }
}
unset multiplot
