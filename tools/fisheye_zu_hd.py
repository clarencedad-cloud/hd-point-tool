"""Drohnen-Fisheye (COLMAP THIN_PRISM_FISHEYE) -> Perspektivbilder für HD Enhancement.
Wählt Bilder einer Flugsequenz in Zeitreihenfolge aus (Start am Kontrollpunkt), rechnet sie entlang der optischen Achse
in Lochkamera-Bilder um und schreibt eine Liste mit den bekannten Lagen (zur späteren Kontrolle).

Aufruf: fisheye_zu_hd.py --sparse <ordner> --bilder <bildwurzel> --filter <video/cam1> --cp X Y --out <ordner>
        [--radius 6] [--max 150] [--schritt 0.3] [--winkel 6] [--hfov 100] [--size 2400 1800]"""
import argparse, os, sys, csv, numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from colmap_lesen import read_cameras, read_images

ap = argparse.ArgumentParser()
ap.add_argument('--sparse', required=True); ap.add_argument('--bilder', required=True)
ap.add_argument('--filter', required=True); ap.add_argument('--cp', type=float, nargs=2, required=True)
ap.add_argument('--out', required=True); ap.add_argument('--radius', type=float, default=6)
ap.add_argument('--max', type=int, default=150); ap.add_argument('--schritt', type=float, default=0.3)
ap.add_argument('--winkel', type=float, default=6); ap.add_argument('--hfov', type=float, default=100)
ap.add_argument('--size', type=int, nargs=2, default=[2400, 1800])
a = ap.parse_args()

cams = read_cameras(os.path.join(a.sparse, 'cameras.bin'))
ims = read_images(os.path.join(a.sparse, 'images.bin'), a.filter)
ims.sort(key=lambda i: int(os.path.splitext(os.path.basename(i['name']))[0]))
cp = np.array(a.cp)

# Start: letztes Bild am Boden in der Nähe des Punkts (vor dem Abheben)
boden = [k for k, i in enumerate(ims) if i['C'][2] < 0.2 and np.linalg.norm(i['C'][:2] - cp) < 1.0]
k0 = boden[-1] if boden else 0
sel, last = [], None
for i in ims[k0:]:
    if np.linalg.norm(i['C'][:2] - cp) > a.radius: continue
    if last is not None:
        dpos = np.linalg.norm(i['C'] - last['C'])
        dang = np.degrees(np.arccos(np.clip(((i['R'] @ last['R'].T).trace() - 1) / 2, -1, 1)))
        if dpos < a.schritt and dang < a.winkel: continue
    sel.append(i); last = i
    if len(sel) >= a.max: break
print(f'{len(ims)} Bilder im Filter, Start bei {ims[k0]["name"]}, ausgewählt {len(sel)}')

W, H = a.size
f = (W / 2) / np.tan(np.radians(a.hfov / 2))
uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
x, y = (uu - W / 2) / f, (vv - H / 2) / f           # Strahlen der Lochkamera (z = 1), Achse = Fisheye-Achse
r = np.sqrt(x * x + y * y); th = np.arctan(r)
s = np.where(r > 1e-9, th / np.maximum(r, 1e-9), 1.0)
ud, vd = x * s, y * s
maps = {}
def karte(cid):
    if cid not in maps:
        fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 = cams[cid]['params']
        r2 = ud * ud + vd * vd; t2 = r2
        rad = k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4
        du = ud * rad + 2 * p1 * ud * vd + p2 * (r2 + 2 * ud * ud) + sx1 * r2
        dv = vd * rad + 2 * p2 * ud * vd + p1 * (r2 + 2 * vd * vd) + sy1 * r2
        maps[cid] = (((ud + du) * fx + cx - 0.5).astype(np.float32), ((vd + dv) * fy + cy - 0.5).astype(np.float32))
    return maps[cid]

os.makedirs(a.out, exist_ok=True)
liste = open(os.path.join(a.out, '..', os.path.basename(a.out.rstrip('\\/')) + '_lagen.csv'), 'w', newline='')
w = csv.writer(liste); w.writerow(['bild', 'quelle', 'x', 'y', 'z', 'blick_x', 'blick_y', 'blick_z'])
for n, i in enumerate(sel, 1):
    src = cv2.imread(os.path.join(a.bilder, i['name'].replace('/', os.sep)))
    mx, my = karte(i['cam'])
    dst = cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    name = f'hd_{n:04d}.jpg'
    cv2.imwrite(os.path.join(a.out, name), dst, [cv2.IMWRITE_JPEG_QUALITY, 95])
    w.writerow([name, i['name'], *np.round(i['C'], 4), *np.round(i['R'][2], 4)])
    if n % 25 == 0: print(n, name, np.round(i['C'], 2))
liste.close()
print('fertig', a.out, f'f = {f:.1f} px, 35-mm-äquivalent {36 * f / W:.1f} mm')
