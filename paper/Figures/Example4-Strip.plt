# Example 4: stiffness error of the periodic strip, boundary-layer hybrids (data: hybrid.py strip, nu = 1/3, m = 4).
# Run from this folder:  gnuplot Example4-Strip.plt
if (!exists("fmt")) fmt = "eps"               # gnuplot -e "fmt='pdf'" <script> writes the PDF
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,9' size 6.5in,2.7in", fmt)
set output "Example4-Strip." . fmt
set encoding utf8
set minussign                                 # true minus sign in tic labels
set datafile separator ","

#set grid
set logscale x
set logscale y
set format y "10^{/*0.7 %L}"
set xr [20:250]
set yr [0.005:100]
set xtics (25, 50, 100, 200)
set xlabel "nodes across the thickness, {/:Italic H}/Δ{/:Italic x}"
set multiplot layout 1,2
set ylabel "absolute stiffness error [%]"
set title "tension" font ',9'
set key top right font ',9' spacing 1.0 samplen 2.5
plot "data/ex4_tension_nu13.csv" using 1:3 title "BB, lattice constants" w lp lt 1 dt (7,5) lw 2 pt 4 ps 0.72 lc "blue",\
     "" using 1:4 title "OSB" w lp lt 1 dt (7,5) lw 2 pt 8 ps 0.72 lc "dark-violet",\
     "" using 1:6 title "BB+TC:S" w lp lt 1 dt 1 lw 2 pt 5 ps 0.60 lc "web-green",\
     "" using 1:7 title "OSB+TC:S" w lp lt 1 dt 1 lw 2 pt 9 ps 0.72 lc "orange",\
     "" using 1:5 title "TC:S" w lp lt 1 dt 1 lw 2 pt 7 ps 0.48 lc "red"
unset ylabel
set title "bending" font ',9'
unset key
plot "data/ex4_bending_nu13.csv" using 1:3 title "BB, lattice constants" w lp lt 1 dt (7,5) lw 2 pt 4 ps 0.72 lc "blue",\
     "" using 1:4 title "OSB" w lp lt 1 dt (7,5) lw 2 pt 8 ps 0.72 lc "dark-violet",\
     "" using 1:6 title "BB+TC:S" w lp lt 1 dt 1 lw 2 pt 5 ps 0.60 lc "web-green",\
     "" using 1:7 title "OSB+TC:S" w lp lt 1 dt 1 lw 2 pt 9 ps 0.72 lc "orange",\
     "" using 1:5 title "TC:S" w lp lt 1 dt 1 lw 2 pt 7 ps 0.48 lc "red"
unset multiplot
