"""Kopf und Stichprobe eines Gaussian-Splat-PLY lesen (binary_little_endian, nur float-Properties)."""
import sys, numpy as np
path = sys.argv[1]; n_sample = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
with open(path, 'rb') as f:
    hdr = []
    while True:
        l = f.readline().decode('ascii', 'replace').strip(); hdr.append(l)
        if l == 'end_header': break
    props = [l.split()[2] for l in hdr if l.startswith('property')]
    types = [l.split()[1] for l in hdr if l.startswith('property')]
    count = int([l for l in hdr if l.startswith('element vertex')][0].split()[2])
    assert all(t == 'float' for t in types), set(types)
    start = f.tell()
    stride = 4 * len(props)
    idx = np.sort(np.random.default_rng(0).choice(count, min(n_sample, count), replace=False))
    mm = np.memmap(path, dtype=np.float32, mode='r', offset=start, shape=(count, len(props)))
    S = np.asarray(mm[idx])
print('vertices', count, 'props', len(props), props[:12], '...')
xyz = S[:, :3]
for k, a in enumerate('xyz'):
    q = np.percentile(xyz[:, k], [1, 5, 50, 95, 99])
    print(a, np.round(q, 2))
# Histogramm Höhe (z) grob
h, e = np.histogram(xyz[:, 2], bins=30, range=tuple(np.percentile(xyz[:, 2], [0.5, 99.5])))
for c, lo in zip(h, e[:-1]):
    print(f'  z {lo:7.2f} {"#" * int(60 * c / h.max())}')
