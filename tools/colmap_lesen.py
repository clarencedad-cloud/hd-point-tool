"""COLMAP-Binärmodell lesen (cameras.bin, images.bin ohne 2D-Punkte). Als Modul oder Skript.
Skript: colmap_lesen.py <sparse-ordner> [namensfilter] [out.npz]  -> Kameras + Bildlagen (Zentrum, Blickrichtung)."""
import struct, sys, numpy as np

MODELS = {0: ('SIMPLE_PINHOLE', 3), 1: ('PINHOLE', 4), 2: ('SIMPLE_RADIAL', 4), 3: ('RADIAL', 5), 4: ('OPENCV', 8),
          5: ('OPENCV_FISHEYE', 8), 6: ('FULL_OPENCV', 12), 7: ('FOV', 5), 8: ('SIMPLE_RADIAL_FISHEYE', 4),
          9: ('RADIAL_FISHEYE', 5), 10: ('THIN_PRISM_FISHEYE', 12), 11: ('RAD_TAN_THIN_PRISM_FISHEYE', 16)}

def read_cameras(path):
    cams = {}
    with open(path, 'rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        for _ in range(n):
            cid, mid, w, h = struct.unpack('<iiQQ', f.read(24))
            name, k = MODELS[mid]
            cams[cid] = dict(model=name, w=w, h=h, params=np.array(struct.unpack(f'<{k}d', f.read(8 * k))))
    return cams

def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def read_images(path, filt=None):
    out = []
    with open(path, 'rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        for _ in range(n):
            iid, = struct.unpack('<I', f.read(4))
            q = struct.unpack('<4d', f.read(32)); t = np.array(struct.unpack('<3d', f.read(24)))
            cid, = struct.unpack('<i', f.read(4))
            name = bytearray()
            while (c := f.read(1)) != b'\0': name += c
            name = name.decode()
            npts, = struct.unpack('<Q', f.read(8)); f.seek(24 * npts, 1)
            if filt and filt not in name: continue
            R = qvec2rot(q)
            out.append(dict(id=iid, name=name, cam=cid, R=R, t=t, C=-R.T @ t, fwd=R[2], up=-R[1], npts=npts))
    return out

if __name__ == '__main__':
    d = sys.argv[1]; filt = sys.argv[2] if len(sys.argv) > 2 else None
    cams = read_cameras(d + '/cameras.bin')
    for k, c in cams.items(): print('Kamera', k, c['model'], c['w'], c['h'], np.round(c['params'], 4))
    ims = read_images(d + '/images.bin', filt)
    print(len(ims), 'Bilder', '(Filter %s)' % filt if filt else '')
    for im in ims[:3]: print(' ', im['name'], im['cam'], np.round(im['C'], 2), np.round(im['fwd'], 2))
    if len(sys.argv) > 3:
        np.savez(sys.argv[3], name=np.array([i['name'] for i in ims]), cam=np.array([i['cam'] for i in ims]),
                 C=np.array([i['C'] for i in ims]), R=np.array([i['R'] for i in ims]), t=np.array([i['t'] for i in ims]),
                 npts=np.array([i['npts'] for i in ims]))
        print('gespeichert', sys.argv[3])
