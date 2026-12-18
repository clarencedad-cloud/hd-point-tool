"""Kameralagen für synthetische HD-Bilder erzeugen (Splat-/Developer-Rahmen, Z oben).
Erste Ansicht direkt über dem Kontrollpunkt, dann ein Gang Richtung Ziel mit leichtem Seitenschwenk."""
import json, sys, argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--cp', type=float, nargs=3, required=True, help='Kontrollpunkt (Splat-Rahmen)')
ap.add_argument('--ziel', type=float, nargs=3, required=True, help='Blickziel (Splat-Rahmen)')
ap.add_argument('--n', type=int, default=30)
ap.add_argument('--weg', type=float, default=2.5, help='Gangstrecke in m Richtung Ziel')
ap.add_argument('--seite', type=float, default=0.6, help='Seitenschwenk-Amplitude in m')
ap.add_argument('--hoehe', type=float, default=0.3, help='Höhe über dem Punkt')
ap.add_argument('--hfov', type=float, default=90)
ap.add_argument('--size', type=int, nargs=2, default=[2000, 1500])
ap.add_argument('--dir', default='hd_bilder')
ap.add_argument('--out', required=True)
a = ap.parse_args()
cp = np.array(a.cp); ziel = np.array(a.ziel)
fwd = ziel - cp; fwd[2] = 0; fwd /= np.linalg.norm(fwd)
side = np.array([-fwd[1], fwd[0], 0])
views = []
for k in range(a.n):
    s = k / (a.n - 1)
    pos = cp + fwd * a.weg * s + side * a.seite * np.sin(2 * np.pi * s) + np.array([0, 0, a.hoehe])
    tgt = ziel + side * 0.8 * np.sin(2 * np.pi * s + 1.0)   # Blick wandert leicht über das Motiv
    views.append({'name': f'hd_{k+1:03d}.jpg', 'pos': [round(float(v), 4) for v in pos], 'target': [round(float(v), 4) for v in tgt]})
json.dump({'width': a.size[0], 'height': a.size[1], 'hfov': a.hfov, 'dir': a.dir, 'views': views}, open(a.out, 'w'), indent=1)
print(a.out, len(views), 'Ansichten; erste', views[0]['pos'], 'letzte', views[-1]['pos'])
