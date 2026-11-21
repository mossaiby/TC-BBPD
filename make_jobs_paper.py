"""Job lists for the paper's dynamic-fracture results (Example 6), in the format of run_pdlat.sh.

  results/pdlat/jobs_paper_tables.txt   Tables 5 and 6: 2D branching (dx 0.25, m 4) and 3D Kalthoff-Winkler
                                        (dx 0.5, m 3, 9 mm), seeds 0-2, every row read by ana_hybrid.py
  results/pdlat/jobs_paper_fig12.txt    Fig. 12: 3D Kalthoff-Winkler at dx 0.25, lattice (seed 0), the six panels
Also prints the output tags, so that the old results can be moved aside before the rerun.
Usage: python make_jobs_paper.py"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "results", "pdlat")

KW = ["tc", "tc:LS", "tc:LPS", "tc:LS|osb", "osb", "osb:P", "tc:LS@0.25", "tc:LS|bb", "tc:L@0.25"]
BR = ["tc:LS", "tc:LS|osb", "osb", "tc:LS@0.3333333333333333", "tc:LS|bb", "tc:L@0.3333333333333333"]
FIG12 = ["tc:LS", "tc:LPS", "osb", "osb:P", "tc:LS|osb", "tc:LS|bb"]


def tag(v, d, c, m, dx, s, th="9"):
    """Same tag as run_pdlat.sh."""
    t = f"{c}_{v.replace(':', '_').replace('|', '_in_', 1).replace('@', '_nu', 1)}_d{d}_m{m}_dx{dx}"
    if d == "3":
        t += f"_t{th}"
    return f"{t}_s{s}"


def write(name, lines):
    with open(os.path.join(P, name), "w", newline="\n") as f:
        f.write("\n".join(" ".join(x) for x in lines) + "\n")
    for x in lines:
        print(tag(*x))


tables = [(v, "2", "branching", "4", "0.25", str(s)) for v in BR for s in range(3)]
tables += [(v, "3", "kalthoff", "3", "0.5", str(s), "9") for v in KW for s in range(3)]
write("jobs_paper_tables.txt", tables)
write("jobs_paper_fig12.txt", [(v, "3", "kalthoff", "3", "0.25", "0", "9") for v in FIG12])
