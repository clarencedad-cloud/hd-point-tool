"""Bestimmt die Einbaulage (Rotation Kamera <- Scannerkörper) der PortalCam-Kameras.
Vergleicht die Kameralagen aus developer_data/raw/sparse/images.bin mit der Roh-poses.csv des Scans.
Aufruf: rig_bestimmen.py <developer_data> <rohscan-ordner> <out.json>"""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from colmap_lesen import read_cameras, read_images

dev, roh, out = sys.argv[1:4]
cams = read_cameras(os.path.join(dev, 'raw', 'sparse', 'cameras.bin'))
P = np.loadtxt(os.path.join(roh, 'project_data', 'poses.csv'), delimiter=',', comments='#')
T = P[:, 0]

def rot_q(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def mittel_rot(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
    return R

ims = read_images(os.path.join(dev, 'raw', 'sparse', 'images.bin'), 'camera_')
erg = {}
for k in range(4):
    Xs, Ts = [], []
    for im in ims:
        if f'camera_{k}/' not in im['name'].replace('\\', '/'): continue
        t = float(os.path.splitext(os.path.basename(im['name']))[0])
        i = np.searchsorted(T, t)
        if i <= 0 or i >= len(T) or min(abs(T[i]-t), abs(T[i-1]-t)) > 0.02: continue
        j = i if abs(T[i]-t) < abs(T[i-1]-t) else i-1
        Rwb = rot_q(*P[j, 4:8])
        Xs.append(im['R'] @ Rwb)                       # Kamera <- Körper
        Ts.append(im['C'] - P[j, 1:4])
    if not Xs: continue
    X = mittel_rot(np.array(Xs))
    abw = [np.degrees(np.arccos(np.clip((np.trace(X.T @ x) - 1) / 2, -1, 1))) for x in Xs]
    erg[k] = dict(model=cams[k]['model'], w=cams[k]['w'], h=cams[k]['h'], params=cams[k]['params'].tolist(),
                  R_cam_koerper=X.tolist(), n=len(Xs), abw_median_grad=float(np.median(abw)), abw_p95_grad=float(np.percentile(abw, 95)),
                  achse_im_koerper=(X.T @ [0, 0, 1]).tolist())
    print(f'camera_{k}: n={len(Xs)}  Streuung median {np.median(abw):.2f}°  p95 {np.percentile(abw,95):.2f}°  Blickachse im Körper {np.round(X.T@[0,0,1],3)}')
json.dump(erg, open(out, 'w'), indent=1)
print('gespeichert', out)
