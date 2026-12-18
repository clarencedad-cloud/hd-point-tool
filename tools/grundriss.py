"""Grundriss (Draufsicht) eines Splat-PLY mit Farbe aus f_dc plus Laufweg aus Developer-poses.csv als PNG."""
import sys, numpy as np
from PIL import Image, ImageDraw
ply, poses, out = sys.argv[1], sys.argv[2], sys.argv[3]
zmax = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0   # nur Splats unterhalb dieser Höhe (Decke weglassen)
with open(ply, 'rb') as f:
    hdr = []
    while True:
        l = f.readline().decode('ascii').strip(); hdr.append(l)
        if l == 'end_header': break
    start = f.tell()
props = [l.split()[2] for l in hdr if l.startswith('property')]
count = int([l for l in hdr if l.startswith('element vertex')][0].split()[2])
A = np.memmap(ply, dtype=np.float32, mode='r', offset=start, shape=(count, len(props)))
ix = [props.index(p) for p in ('x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity')]
S = np.asarray(A[:, ix])
S = S[(S[:, 2] < zmax) & (1 / (1 + np.exp(-S[:, 6])) > 0.3)]
col = np.clip(0.5 + 0.28209479 * S[:, 3:6], 0, 1)
x0, x1 = np.percentile(S[:, 0], [0.5, 99.5]); y0, y1 = np.percentile(S[:, 1], [0.5, 99.5])
px = 40  # Pixel pro Meter
W, H = int((x1 - x0) * px) + 1, int((y1 - y0) * px) + 1
acc = np.zeros((H, W, 3)); cnt = np.zeros((H, W))
u = ((S[:, 0] - x0) * px).astype(int); v = ((y1 - S[:, 1]) * px).astype(int)
ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
np.add.at(acc, (v[ok], u[ok]), col[ok]); np.add.at(cnt, (v[ok], u[ok]), 1)
img = np.where(cnt[..., None] > 0, acc / np.maximum(cnt, 1)[..., None], 0.08)
im = Image.fromarray((img * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
P = np.array([[float(t) for t in l.split()] for l in open(poses) if l.strip() and l[0] != '#'])
pts = [((p[1] - x0) * px, (y1 - p[2]) * px) for p in P]
d.line(pts, fill=(255, 60, 60), width=2)
for k in range(0, len(P), 250):  # Zeitmarken alle 50 s
    x, y = pts[k]; d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 220, 0)); d.text((x + 6, y - 6), f'{P[k,0]-P[0,0]:.0f}s', fill=(255, 255, 0))
if len(sys.argv) > 5:   # optional: Drohnenlagen (npz aus colmap_lesen.py), Farbe nach Höhe: blau tief -> cyan hoch
    dz = np.load(sys.argv[5]); m = np.array(['cam1' in s for s in dz['name']]); Cd = dz['C'][m]
    for c in Cd[::3]:
        h = np.clip(c[2] / 11, 0, 1); x, y = (c[0] - x0) * px, (y1 - c[1]) * px
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(0, int(80 + 175 * h), 255))
# Meterraster
for gx in range(int(np.ceil(x0)), int(x1) + 1, 5):
    d.line([((gx - x0) * px, 0), ((gx - x0) * px, H)], fill=(70, 70, 120)); d.text(((gx - x0) * px + 2, 2), f'x{gx}', fill=(150, 150, 255))
for gy in range(int(np.ceil(y0)), int(y1) + 1, 5):
    d.line([(0, (y1 - gy) * px), (W, (y1 - gy) * px)], fill=(70, 70, 120)); d.text((2, (y1 - gy) * px + 2), f'y{gy}', fill=(150, 150, 255))
im.save(out); print(out, im.size, 'x', round(x0, 1), round(x1, 1), 'y', round(y0, 1), round(y1, 1))
