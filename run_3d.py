"""Phase 3 step 2 launcher: 3D Kalthoff-Winkler (dx 1 mm, m 3, 9 mm thick) and 3D branching (dx 0.5 mm, m 3,
4 mm thick) for TC, TC:LPS and OSB.  Starts a job only when enough physical memory is free (Windows),
at most MAXJOBS at a time.  Logs in results/3d/."""
import ctypes
import os
import subprocess
import sys
import time

JOBS = [("kalthoff", v, "3", "1.0", "9") for v in ("tc:LPS", "tc", "osb")] + \
       [("branching", v, "3", "0.5", "4") for v in ("tc:LPS", "tc", "osb")]
NEED_GB, MAXJOBS = 3.5, 2


def free_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30


os.makedirs("results/3d", exist_ok=True)
running, queue = [], list(JOBS)
while queue or running:
    running = [p for p in running if p.poll() is None]
    if queue and len(running) < MAXJOBS and free_gb() > NEED_GB:
        case, v, m, dx, t = queue.pop(0)
        log = open(f"results/3d/{case}_{v.replace(':', '_')}.log", "w")
        print(time.strftime("%H:%M"), "start", case, v, f"(free {free_gb():.1f} GB)", flush=True)
        running.append(subprocess.Popen([sys.executable, "-u", "dyn3d.py", case, v, m, dx, t], stdout=log,
                                        stderr=subprocess.STDOUT))
        time.sleep(300)                      # let it allocate before judging free memory again
        continue
    time.sleep(60)
print(time.strftime("%H:%M"), "all 3D jobs done", flush=True)
