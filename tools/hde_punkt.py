"""Künstlichen HD-Enhancement-Kontrollpunkt in eine KOPIE eines PortalCam-Rohdatenordners schreiben.

Format, abgeleitet aus echten Scans (top7, Bosch-HD-Scan):
  project_data/control_points.csv  (CRLF, Leerzeichen-getrennt)
    #VERSION 1.0.3
    #timestamp id type label x y z qw qx qy qz
    <t> <id> 100 <label> <x> <y> <z> <qw> <qx> <qy> <qz>
  - type ist bei allen bekannten Punkten 100 (auch bei HD-Punkten "HDE_n").
  - x..qz = exakte Kopie einer poses.csv-Zeile (poses.csv: t,x,y,z,qx,qy,qz,qw),
    der Zeitstempel liegt ~0,4-0,6 s nach dieser Zeile.
  project_data/photo/<id>_<label>/camera_<k>_<t_us>.jpg  (k = 0..3, t_us ~0,1-0,5 s nach t)

Aufruf:
  python hde_punkt.py <scan_kopie> --pose-time <sek seit Scanstart> [--label HDE_1] [--photos <ordner mit camera_0..3>]
  python hde_punkt.py <scan_kopie> --xyz x y z --quat qw qx qy qz --time <abs. t> ...   (Punkt abseits des Laufwegs)
"""
import argparse, os, shutil, sys, re
import numpy as np

HEADER = "#VERSION 1.0.3\r\n#timestamp id type label x y z qw qx qy qz\r\n"


def read_points(csv):
    if not os.path.exists(csv) or os.path.getsize(csv) == 0:
        return []
    return [l.split() for l in open(csv, encoding="ascii").read().splitlines() if l.strip() and not l.startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan", help="Scan-Ordner (KOPIE!), enthält project_data/")
    ap.add_argument("--label", default=None, help="Punktname, Standard HDE_<id>")
    ap.add_argument("--type", type=int, default=100)
    ap.add_argument("--pose-time", type=float, help="Sekunden seit Scanstart; Lage = poses.csv-Zeile davor")
    ap.add_argument("--at", type=float, help="absoluter Zeitstempel des Punkts; Lage = letzte poses.csv-Zeile <= at-0,5 s")
    ap.add_argument("--xyz", type=float, nargs=3)
    ap.add_argument("--quat", type=float, nargs=4, metavar=("QW", "QX", "QY", "QZ"))
    ap.add_argument("--time", type=float, help="absoluter Zeitstempel (bei --xyz)")
    ap.add_argument("--photos", help="Ordner mit 4 Bildern camera_0..3*.jpg (werden umbenannt kopiert)")
    ap.add_argument("--allow-original", action="store_true")
    a = ap.parse_args()

    pd = os.path.join(a.scan, "project_data")
    if not a.allow_original and not re.search(r"(test|kopie|copy)", os.path.abspath(a.scan), re.I):
        sys.exit("Sicherheitsstopp: Pfad sieht nicht nach Kopie aus (test/kopie/copy im Pfad). --allow-original zum Erzwingen.")
    P = np.loadtxt(os.path.join(pd, "poses.csv"), delimiter=",")
    csv = os.path.join(pd, "control_points.csv")
    pts = read_points(csv)
    new_id = max([int(p[1]) for p in pts], default=0) + 1
    label = a.label or f"HDE_{new_id}"

    if a.at is not None:
        i = int(np.searchsorted(P[:, 0], a.at - 0.5)) - 1
        row = P[max(i, 0)]
        t = a.at
        x, y, z, qx, qy, qz, qw = row[1:8]
    elif a.pose_time is not None:
        i = int(np.searchsorted(P[:, 0], P[0, 0] + a.pose_time))
        row = P[min(i, len(P) - 1)]
        t = row[0] + 0.5
        x, y, z, qx, qy, qz, qw = row[1:8]
    else:
        if not (a.xyz and a.quat and a.time):
            sys.exit("--pose-time oder --xyz/--quat/--time angeben")
        x, y, z = a.xyz; qw, qx, qy, qz = a.quat; t = a.time
    if not (P[0, 0] <= t <= P[-1, 0]):
        print(f"WARNUNG: Zeitstempel {t:.6f} liegt außerhalb des Laufwegs {P[0,0]:.3f}..{P[-1,0]:.3f}")

    line = f"{t:.6f} {new_id} {a.type} {label} {x:.6f} {y:.6f} {z:.6f} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}\r\n"
    old = open(csv, "rb").read().decode("ascii") if os.path.exists(csv) else ""
    if not old.strip():
        old = HEADER
    with open(csv, "wb") as f:
        f.write((old + line).encode("ascii"))
    print("Zeile:", line.strip())

    if a.photos:
        dst = os.path.join(pd, "photo", f"{new_id}_{label}")
        os.makedirs(dst, exist_ok=True)
        t_us = int(round((t + 0.11) * 1e6))
        for k in range(4):
            src = [f for f in os.listdir(a.photos) if f.startswith(f"camera_{k}_") and f.lower().endswith(".jpg")]
            if not src:
                print(f"WARNUNG: kein camera_{k}_*.jpg in {a.photos}"); continue
            name = f"camera_{k}_{t_us + k * 3}.jpg"
            shutil.copy2(os.path.join(a.photos, src[0]), os.path.join(dst, name))
            print("Foto:", os.path.join(dst, name))


if __name__ == "__main__":
    main()
