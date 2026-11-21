# Example 5: plate with a circular hole (data: hybrid.py hole, nu = 1/3, m = 4).
# Left: relative L2 displacement error vs a/dx.  Right: hoop stress along the ligament (x = 0+, y > a), a/dx = 30.
# Run from this folder:  gnuplot Example5-Hole.plt
if (!exists("fmt")) fmt = "eps"               # gnuplot -e "fmt='pdf'" <script> writes the PDF
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 6.5in,2.7in", fmt)
set output "Example5-Hole." . fmt
set encoding utf8
set minussign                                 # true minus sign in tic labels
set datafile separator ","

set multiplot layout 1,2
#set grid
set logscale x
set logscale y
set format y "%g"
set xr [8:36]
set yr [0.08:8]
set xtics (10, 20, 30)
set ytics (0.1, 0.3, 1, 3)
set mytics 1
set xlabel "nodes per hole radius, {/:Italic a}/Δ{/:Italic x}"
set ylabel "displacement error [%]"
set key top right font ',9' spacing 1.0 samplen 2.5
plot "data/ex5_uerr_nu13.csv" using 1:2 title "BB" w lp lt 1 dt (3,3) lw 2 pt 6 ps 0.66 lc "gray40",\
     "" using 1:9 title "BB, perifit nodal" w lp lt 1 dt (7,5) lw 2 pt 2 ps 0.72 lc "black",\
     "" using 1:3 title "BB, lattice constants" w lp lt 1 dt (7,5) lw 2 pt 4 ps 0.66 lc "blue",\
     "" using 1:4 title "OSB" w lp lt 1 dt (7,5) lw 2 pt 8 ps 0.66 lc "dark-violet",\
     "" using 1:6 title "BB+TC:S" w lp lt 1 dt 1 lw 2 pt 5 ps 0.54 lc "web-green",\
     "" using 1:7 title "OSB+TC:S" w lp lt 1 dt 1 lw 2 pt 9 ps 0.66 lc "orange",\
     "" using 1:5 title "TC:S" w lp lt 1 dt 1 lw 2 pt 7 ps 0.42 lc "red"

unset logscale
set format y "%g"
set xr [1:1.6]
set yr [1.4:3.0]
set xtics auto
set ytics auto
set xlabel "distance from the hole centre, {/:Italic y}/{/:Italic a}"
set ylabel "hoop stress, {/:Italic σ}_{/:Italic θ}/{/:Italic σ}_0"
set key top right font ',9' spacing 1.0 samplen 2.5
plot "data/ex5_hoop_n30.csv" using 1:11 title "Kirsch" w l lt 1 dt (10,5,2.5,5) lw 2 lc "black",\
     "" using 1:10 title "Kirsch, nodal fit" w p pt 6 ps 0.72 lc "gray40",\
     "" using 1:4 title "OSB" w lp lt 1 dt (7,5) lw 2 pt 8 ps 0.54 lc "dark-violet",\
     "" using 1:7 title "OSB+TC:S" w lp lt 1 dt 1 lw 2 pt 9 ps 0.54 lc "orange",\
     "" using 1:5 title "TC:S" w lp lt 1 dt 1 lw 2 pt 7 ps 0.36 lc "red"
unset multiplot
