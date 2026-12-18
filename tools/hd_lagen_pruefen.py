"""Vergleicht die von LCC registrierten HD-Bildlagen (COLMAP images.bin) mit den Soll-Lagen aus views.json.
Aufruf: hd_lagen_pruefen.py <images.bin> <views.json | lagen.csv> <dev_poses_neu.csv> <dev_poses_alt.csv>"""
import sys, struct, json, numpy as np

def read_images(path, prefix='hd_'):
    out = {}
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        for _ in range(n):
            iid, = struct.unpack('<I', f.read(4))
            q = np.array(struct.unpack('<4d', f.read(32)))
            t = np.array(struct.unpack('<3d', f.read(24)))
            f.read(4)
            name = b''
            while (c := f.read(1)) != b'\0': name += c
            name = name.decode()
            npts, = struct.unpack('<Q', f.read(8))
            f.seek(24 * npts, 1)
            if prefix in name:
                w, x, y, z = q
                R = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                              [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                              [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
                out[name] = (-R.T @ t, R[2])          # Kamerazentrum, Blickrichtung (Welt)
    return out

def load_dev(p):
    return np.array([[float(v) for v in l.split()] for l in open(p) if l.strip() and l[0] != '#'])

imgs = read_images(sys.argv[1])
if sys.argv[2].endswith('.csv'):   # Drohnen-Lagen: bild,quelle,x,y,z,blick_x,blick_y,blick_z
    import csv
    views = {r['bild']: {'pos': [float(r[k]) for k in 'xyz'], 'dir': [float(r['blick_' + k]) for k in 'xyz']} for r in csv.DictReader(open(sys.argv[2]))}
else:
    views = {v['name']: v for v in json.load(open(sys.argv[2]))['views']}
neu, alt = load_dev(sys.argv[3]), load_dev(sys.argv[4])
# Rahmenversatz neuer Lauf vs. alter Lauf (Splat, aus dem gerendert wurde), über gemeinsame Zeitstempel
ti = np.interp(neu[:, 0], alt[:, 0], np.arange(len(alt)))
ok = (neu[:, 0] >= alt[0, 0]) & (neu[:, 0] <= alt[-1, 0])
alt_i = np.array([np.interp(neu[ok, 0], alt[:, 0], alt[:, k]) for k in (1, 2, 3)]).T
d = neu[ok, 1:4] - alt_i
print(f'Rahmen neu-alt: Median {np.round(np.median(d, 0), 3)}  |d| Median {np.median(np.linalg.norm(d, axis=1)):.3f} m')
punkt = np.mean([v['pos'] for v in views.values()], 0)
near = np.linalg.norm(neu[ok, 1:4] - punkt, axis=1) < 3
if near.any(): print(f'  in 3 m um den Punkt: Median {np.round(np.median(d[near], 0), 3)}')
errs, angs = [], []
for name in sorted(imgs):
    key = name.split('/')[-1].replace('_0.jpg', '.jpg')
    if key not in views: continue
    C, fwd = imgs[name]
    v = views[key]; P = np.array(v['pos'])
    soll = np.array(v['dir']) if 'dir' in v else np.array(v['target']) - P
    soll = soll / np.linalg.norm(soll)
    e = np.linalg.norm(C - P); a = np.degrees(np.arccos(np.clip(fwd @ soll, -1, 1)))
    errs.append(e); angs.append(a)
    print(f'{key}: Ist {np.round(C, 3)}  Soll {np.round(P, 3)}  Abstand {e:.3f} m  Winkel {a:.1f}°')
print(f'\n{len(errs)} Bilder: Abstand Median {np.median(errs):.3f} m, max {np.max(errs):.3f} m; Winkel Median {np.median(angs):.1f}°, max {np.max(angs):.1f}°')
