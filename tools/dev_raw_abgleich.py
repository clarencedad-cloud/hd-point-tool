"""Developer-poses.csv (LCC-Ausgabe, t x y z qw qx qy qz) gegen Roh-poses.csv (t,x,y,z,qx,qy,qz,qw) abgleichen.
Gibt die Abweichung entlang des Laufwegs aus und schreibt eine Tabelle dev->raw (je Zeitpunkt), mit der ein
Punkt im Developer-/Splat-Rahmen lokal in den Rohrahmen zurückgerechnet werden kann."""
import sys, numpy as np

def load_dev(p):
    return np.array([[float(v) for v in l.split()] for l in open(p) if l.strip() and l[0] != '#'])

def quat_to_R(w, x, y, z):
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

dev = load_dev(sys.argv[1])
raw = np.loadtxt(sys.argv[2], delimiter=',')
print('dev', dev.shape, f'{dev[0,0]:.3f}..{dev[-1,0]:.3f}', '| raw', raw.shape, f'{raw[0,0]:.3f}..{raw[-1,0]:.3f}')
m = (dev[:, 0] >= raw[0, 0]) & (dev[:, 0] <= raw[-1, 0])
D = dev[m]
rp = np.stack([np.interp(D[:, 0], raw[:, 0], raw[:, k]) for k in (1, 2, 3)], 1)
d = np.linalg.norm(rp - D[:, 1:4], axis=1)
print(f'Abweichung Position: median {np.median(d):.3f} m, 95% {np.percentile(d,95):.3f} m, max {d.max():.3f} m')
for q in np.linspace(0, len(D) - 1, 8).astype(int):
    print(f'  t+{D[q,0]-dev[0,0]:7.1f}s  dev {np.round(D[q,1:4],2)}  raw {np.round(rp[q],2)}  diff {d[q]:.3f}')
if len(sys.argv) > 3:
    np.savez(sys.argv[3], dev=D, raw_pos=rp, raw=raw)
    print('gespeichert', sys.argv[3])
