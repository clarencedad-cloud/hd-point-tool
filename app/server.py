"""HD-Punkt-Werkzeug: lokale Oberfläche zum Eintragen künstlicher HD-Enhancement-Punkte
in eine KOPIE von PortalCam-Rohdaten (XGRIDS / LCC Studio).

Start:  python hd-punkte/app/server.py      ->  http://localhost:5191
Nur Standardbibliothek + numpy + Pillow. Schreibt nie in Originaldaten (siehe ist_kopie()).
Meldungen auf Deutsch oder Englisch, je nach Header X-Lang der Oberfläche.
"""
import io, json, os, re, shutil, subprocess, sys, threading, time, datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np
from PIL import Image

PORT = int(os.environ.get("PORT", 5191))
HIER = os.path.dirname(os.path.abspath(__file__))
HEADER = "#VERSION 1.0.3\r\n#timestamp id type label x y z qw qx qy qz\r\n"
MARKER = ".hd_arbeitskopie"          # liegt in jeder Kopie, die das Werkzeug selbst anlegt
BILD_ENDUNGEN = (".jpg", ".jpeg")

_lokal = threading.local()


def _(de, en):
    """Meldung in der Sprache der aktuellen Anfrage."""
    return en if getattr(_lokal, "lang", "de") == "en" else de

# ---------------------------------------------------------------- Hilfen

def norm(p):
    return os.path.normpath(os.path.expandvars(os.path.expanduser((p or "").strip().strip('"'))))


def scan_ordner(p):
    """Akzeptiert den Scan-Ordner oder dessen project_data; gibt den Scan-Ordner zurück."""
    p = norm(p)
    if os.path.basename(p).lower() == "project_data":
        p = os.path.dirname(p)
    if not os.path.isfile(os.path.join(p, "project_data", "poses.csv")):
        raise ValueError(_(f"Kein PortalCam-Rohdatenordner (project_data/poses.csv fehlt): {p}",
                           f"Not a PortalCam raw data folder (project_data/poses.csv missing): {p}"))
    return p


def gesperrt(p):
    a = os.path.abspath(p).lower()
    return a.startswith("w:\\") or "\\lccstudio\\data" in a


def ist_kopie(p):
    if gesperrt(p):
        return False
    if os.path.exists(os.path.join(p, MARKER)):
        return True
    return bool(re.search(r"(test|kopie|copy)", os.path.abspath(p), re.I))


def lade_posen(scan):
    return np.loadtxt(os.path.join(scan, "project_data", "poses.csv"), delimiter=",", ndmin=2)


def lies_punkte(scan):
    csv = os.path.join(scan, "project_data", "control_points.csv")
    if not os.path.exists(csv) or os.path.getsize(csv) == 0:
        return []
    out = []
    for l in open(csv, encoding="ascii", errors="replace").read().splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        f = l.split()
        if len(f) >= 11:
            ordner = os.path.join(scan, "project_data", "photo", f"{f[1]}_{f[3]}")
            n = len(os.listdir(ordner)) if os.path.isdir(ordner) else 0
            out.append({"t": float(f[0]), "id": int(f[1]), "typ": int(f[2]), "label": f[3],
                        "pos": [float(f[4]), float(f[5]), float(f[6])], "fotos": n})
    return out


def stillstand(P, v_max=0.06, min_dauer=2.0):
    """Abschnitte, in denen der Scanner fast stand: gute Kandidaten für einen HD-Punkt."""
    t, xyz = P[:, 0], P[:, 1:4]
    dt = np.gradient(t)
    v = np.linalg.norm(np.gradient(xyz, axis=0), axis=1) / np.maximum(dt, 1e-3)
    k = max(1, int(round(1.0 / max(np.median(dt), 1e-3))))
    v = np.convolve(v, np.ones(k) / k, mode="same")
    ruhig = v < v_max
    segs, i = [], 0
    while i < len(ruhig):
        if ruhig[i]:
            j = i
            while j + 1 < len(ruhig) and ruhig[j + 1]:
                j += 1
            if t[j] - t[i] >= min_dauer:
                m = (i + j) // 2
                segs.append({"i": int(m), "von": float(t[i] - t[0]), "bis": float(t[j] - t[0]),
                             "dauer": float(t[j] - t[i]), "pos": [float(c) for c in xyz[m]]})
            i = j + 1
        else:
            i += 1
    return segs


def zeit_aus_name(n):
    m = re.match(r"(\d{9,11}(?:\.\d+)?)", n)
    if not m:
        return None
    v = m.group(1)
    return float(v) if "." in v else (float(v) / 1e6 if len(v) > 12 else float(v))


def bilder_in(ordner):
    return sorted(f for f in os.listdir(ordner) if f.lower().endswith(BILD_ENDUNGEN))


def exif_info(pfad):
    try:
        im = Image.open(pfad)
        ex = im.getexif().get_ifd(0x8769)
        f35 = ex.get(0xA405)
        return {"breite": im.width, "hoehe": im.height,
                "f35": float(f35) if f35 else None,
                "brennweite": float(ex.get(0x920A)) if ex.get(0x920A) else None}
    except Exception as e:
        return {"fehler": str(e)}

# ---------------------------------------------------------------- Kopie im Hintergrund

JOBS = {}


def kopie_job(jid, src, dst, lang):
    _lokal.lang = lang
    job = JOBS[jid]
    try:
        dateien = []
        for wurzel, _d, files in os.walk(src):
            for f in files:
                q = os.path.join(wurzel, f)
                dateien.append((q, os.path.getsize(q)))
        job["gesamt"] = sum(s for _q, s in dateien)
        frei = shutil.disk_usage(os.path.dirname(dst) or dst).free
        if frei < job["gesamt"] * 1.02:
            raise RuntimeError(_(f"Zu wenig Platz am Ziel: {frei/1e9:.1f} GB frei, {job['gesamt']/1e9:.1f} GB nötig",
                                 f"Not enough space at the target: {frei/1e9:.1f} GB free, {job['gesamt']/1e9:.1f} GB needed"))
        os.makedirs(dst, exist_ok=False)
        for q, s in dateien:
            z = os.path.join(dst, os.path.relpath(q, src))
            os.makedirs(os.path.dirname(z), exist_ok=True)
            with open(q, "rb") as fi, open(z, "wb") as fo:
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    fo.write(b)
                    job["fertig"] += len(b)
            shutil.copystat(q, z)
        open(os.path.join(dst, MARKER), "w", encoding="utf-8").write(
            f"Arbeitskopie von {src}\nangelegt {datetime.datetime.now():%Y-%m-%d %H:%M}\n")
        job["status"] = "fertig"
    except Exception as e:
        job["status"] = "fehler"
        job["meldung"] = str(e)

# ---------------------------------------------------------------- API

def api_dialog(d):
    """Öffnet den Windows-Ordnerdialog (eigener Prozess, damit Tk im Hauptthread läuft)."""
    code = ("import tkinter as tk, tkinter.filedialog as fd, sys\n"
            "r=tk.Tk(); r.withdraw(); r.attributes('-topmost',True)\n"
            "if sys.argv[3]=='video':\n"
            "    p=fd.askopenfilename(title=sys.argv[1], initialdir=sys.argv[2] or None,"
            " filetypes=[('360-Video','*.insv *.mp4 *.mov'),('*','*.*')])\n"
            "else:\n"
            "    p=fd.askdirectory(title=sys.argv[1], initialdir=sys.argv[2] or None)\n"
            "print(p or '')")
    start = d.get("start") or ""
    if start and not os.path.isdir(start):
        start = os.path.dirname(start)
    r = subprocess.run([sys.executable, "-c", code, d.get("titel", "Ordner"), start, d.get("art", "ordner")],
                       capture_output=True, text=True, timeout=600)
    return {"pfad": os.path.normpath(r.stdout.strip()) if r.stdout.strip() else ""}


def api_scan(d):
    scan = scan_ordner(d["pfad"])
    P = lade_posen(scan)
    schritt = max(1, len(P) // 4000)
    idx = np.arange(0, len(P), schritt)
    return {
        "scan": scan, "name": os.path.basename(scan), "kopie": ist_kopie(scan), "gesperrt": gesperrt(scan),
        "start": float(P[0, 0]), "dauer": float(P[-1, 0] - P[0, 0]), "zeilen": int(len(P)),
        "posen": [[int(i), round(float(P[i, 0] - P[0, 0]), 2), round(float(P[i, 1]), 3),
                   round(float(P[i, 2]), 3), round(float(P[i, 3]), 3)] for i in idx],
        "stillstand": stillstand(P),
        "punkte": lies_punkte(scan),
    }


def api_kopie(d):
    src = scan_ordner(d["quelle"])
    ziel_basis = norm(d["ziel"])
    if not os.path.isdir(ziel_basis):
        raise ValueError(_(f"Zielordner gibt es nicht: {ziel_basis}", f"Target folder does not exist: {ziel_basis}"))
    dst = os.path.join(ziel_basis, os.path.basename(src))
    if os.path.exists(dst):
        raise ValueError(_(f"Am Ziel liegt schon ein Ordner {os.path.basename(src)}. Bitte anderen Zielordner wählen.",
                           f"A folder {os.path.basename(src)} already exists at the target. Please choose another target folder."))
    if os.path.abspath(dst).lower().startswith(os.path.abspath(src).lower()):
        raise ValueError(_("Ziel darf nicht im Original liegen.", "The target must not be inside the original."))
    if gesperrt(dst):
        raise ValueError(_("Dieser Zielort ist gesperrt (Server W: oder LCC-Datenordner).",
                           "This target is locked (server W: or LCC data folder)."))
    jid = str(int(time.time() * 1000))
    JOBS[jid] = {"status": "läuft", "fertig": 0, "gesamt": 0, "ziel": dst}
    threading.Thread(target=kopie_job, args=(jid, src, dst, getattr(_lokal, "lang", "de")), daemon=True).start()
    return {"job": jid, "ziel": dst}


def api_job(d):
    return JOBS.get(d["job"], {"status": "unbekannt"})


KAMERA_INDEX = {}


def kamera_ordner(quelle):
    """Findet den Ordner mit camera_0..3 (Developer-Daten raw/images/map_0, Merge raw/images/scanN/map_0)."""
    quelle = norm(quelle)
    if not os.path.isdir(quelle):
        return None
    for o in [quelle, os.path.join(quelle, "map_0"), os.path.join(quelle, "images", "map_0"),
              os.path.join(quelle, "raw", "images", "map_0"),
              os.path.join(quelle, "output", "developer_data", "raw", "images", "map_0"),
              os.path.join(quelle, "developer_data", "raw", "images", "map_0")] + \
             [os.path.join(quelle, x) for x in os.listdir(quelle) if os.path.isdir(os.path.join(quelle, x))]:
        if os.path.isdir(os.path.join(o, "camera_0")):
            return o
    return None


def kamera_index(k_ordner):
    """Zeitstempel aller Kamerabilder, einmal eingelesen und zwischengespeichert."""
    if k_ordner not in KAMERA_INDEX:
        idx = {}
        for k in range(4):
            c = os.path.join(k_ordner, f"camera_{k}")
            paare = []
            if os.path.isdir(c):
                for f in os.listdir(c):
                    if f.lower().endswith(BILD_ENDUNGEN):
                        tz = zeit_aus_name(f)
                        if tz is not None:
                            paare.append((tz, f))
            paare.sort()
            idx[k] = (np.array([p[0] for p in paare]), [p[1] for p in paare])
        KAMERA_INDEX[k_ordner] = idx
    return KAMERA_INDEX[k_ordner]


def naechste_bilder(k_ordner, t):
    erg = []
    for k, (ts, namen) in kamera_index(k_ordner).items():
        if len(ts) == 0:
            erg.append({"kamera": k, "pfad": None, "abstand": None})
            continue
        i = int(np.searchsorted(ts, t))
        kand = [j for j in (i - 1, i) if 0 <= j < len(ts)]
        j = min(kand, key=lambda j: abs(ts[j] - t))
        erg.append({"kamera": k, "pfad": os.path.join(k_ordner, f"camera_{k}", namen[j]),
                    "abstand": round(float(ts[j] - t), 3)})
    return erg


def api_kameras(d):
    """Scannerbilder zum Zeitpunkt t (für die Vorschau in Schritt 2)."""
    k_ordner = kamera_ordner(d["ordner"])
    if not k_ordner:
        raise ValueError(_("Keine Scannerbilder gefunden (Ordner mit camera_0 … camera_3 erwartet).",
                           "No scanner images found (expected a folder with camera_0 … camera_3)."))
    idx = kamera_index(k_ordner)
    out = {"ordner": k_ordner, "anzahl": {k: len(v[0]) for k, v in idx.items()}}
    if d.get("t") is not None:
        out["bilder"] = naechste_bilder(k_ordner, float(d["t"]))
    if d.get("start") is not None:      # Abdeckung des Scans prüfen
        ts = np.concatenate([v[0] for v in idx.values() if len(v[0])]) if any(len(v[0]) for v in idx.values()) else np.array([])
        s, e = float(d["start"]), float(d["ende"])
        out["abdeckung"] = float(np.mean((ts >= s) & (ts <= e))) if len(ts) else 0.0
    return out


RIG_DATEI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig_portalcam.json")
POSEN_CACHE = {}


def rot_q(qx, qy, qz, qw):
    x, y, z, w = qx, qy, qz, qw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def posen_cache(scan):
    if scan not in POSEN_CACHE:
        POSEN_CACHE[scan] = lade_posen(scan)
    return POSEN_CACHE[scan]


def fisheye_projektion(d, params, w, h):
    """OPENCV_FISHEYE: Richtungen (N,3) im Kamerasystem -> Pixel (u, v) und Winkel zur Achse."""
    fx, fy, cx, cy, k1, k2, k3, k4 = params
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    r = np.sqrt(x * x + y * y) + 1e-12
    th = np.arctan2(r, z)
    th2 = th * th
    thd = th * (1 + k1 * th2 + k2 * th2 ** 2 + k3 * th2 ** 3 + k4 * th2 ** 4)
    u = fx * thd * x / r + cx
    v = fy * thd * y / r + cy
    return u, v, th


def fisheye_quellen(d):
    """Lädt camera_0 und camera_1 zur Zeit t samt Kalibrierung und Lage (Kamera <- Welt).
    Gibt die Quellen und die waagerechte Blickrichtung des Scanners nach vorn zurück."""
    import cv2
    rig = json.load(open(RIG_DATEI, encoding="utf-8"))
    scan = scan_ordner(d["scan"])
    k_ordner = kamera_ordner(d["ordner"])
    if not k_ordner:
        raise ValueError(_("Keine Scannerbilder.", "No scanner images."))
    t = float(d["t"])
    bilder = {b["kamera"]: b for b in naechste_bilder(k_ordner, t)}
    P = posen_cache(scan)
    reduz = {"1": cv2.IMREAD_COLOR, "2": cv2.IMREAD_REDUCED_COLOR_2, "4": cv2.IMREAD_REDUCED_COLOR_4,
             "8": cv2.IMREAD_REDUCED_COLOR_8}[str(d.get("reduz", "2"))]
    quellen = []
    for k in (0, 1):
        b = bilder.get(k)
        if not b or not b["pfad"] or abs(b["abstand"]) > 2:
            continue
        tb = t + b["abstand"]
        j = int(np.clip(np.searchsorted(P[:, 0], tb), 1, len(P) - 1))
        j = j if abs(P[j, 0] - tb) < abs(P[j - 1, 0] - tb) else j - 1
        Rwb = rot_q(*P[j, 4:8])
        r = rig[str(k)]
        img = cv2.imdecode(np.fromfile(b["pfad"], np.uint8), reduz)
        s = img.shape[1] / r["w"]
        par = np.array(r["params"], float)
        par[:4] *= s
        quellen.append((img, par, np.array(r["R_cam_koerper"]) @ Rwb.T))
    if not quellen:
        raise ValueError(_("Für diese Stelle gibt es keine Fisheye-Bilder (camera_0/1).",
                           "No fisheye images (camera_0/1) for this spot."))
    Rwb = rot_q(*P[int(np.clip(np.searchsorted(P[:, 0], t), 0, len(P) - 1)), 4:8])
    vorn = Rwb @ np.array([0, 0, -1.0])          # camera_2 schaut entlang Körper -z
    vorn[2] = 0
    vorn = vorn / (np.linalg.norm(vorn) + 1e-9)
    return quellen, vorn


def fisheye_abtasten(quellen, dw, form):
    """Farbe für Weltrichtungen dw (N,3) aus den Fisheyes, an der Naht weich überblendet."""
    import cv2
    acc = np.zeros((len(dw), 3), np.float32)
    wsum = np.zeros(len(dw), np.float32)
    grenze = np.radians(98)
    for img, par, Rcw in quellen:
        dc = dw @ Rcw.T
        u, v, th = fisheye_projektion(dc, par, img.shape[1], img.shape[0])
        ok = (th < grenze) & (u >= 0) & (v >= 0) & (u < img.shape[1] - 1) & (v < img.shape[0] - 1)
        wgt = np.clip((grenze - th) / np.radians(12), 0, 1) * ok
        samp = cv2.remap(img, u.reshape(form).astype(np.float32), v.reshape(form).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(-1, 3)
        acc += samp * wgt[:, None]
        wsum += wgt
    out = (acc / np.maximum(wsum, 1e-6)[:, None])
    out[wsum < 1e-3] = (38, 21, 26)
    return out.reshape(form + (3,)).astype(np.uint8)


def api_panorama(d):
    """360°-Panorama (equirektangular, 2:1) an der Stelle t. Bildmitte = Blickrichtung des Scanners nach vorn."""
    import cv2
    quellen, vorn = fisheye_quellen(d)
    oben = np.array([0, 0, 1.0])
    rechts = np.cross(vorn, oben)
    W = int(d.get("breite", 2048))
    H = W // 2
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    cl = np.cos(LAT)
    dw = (cl * np.cos(LON))[..., None] * vorn + (cl * np.sin(LON))[..., None] * rechts + np.sin(LAT)[..., None] * oben
    out = fisheye_abtasten(quellen, dw.reshape(-1, 3), (H, W))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


# ====================================================================================================
# 360°-Video (Insta360 .insv mit zwei Fisheye-Spuren, oder fertiges 2:1-Panorama-Video)
# ====================================================================================================
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = shutil.which("ffmpeg")
VIDEO_ENDUNGEN = (".insv", ".mp4", ".mov")
VIDEO_INFO = {}
OHNE_FENSTER = 0x08000000 if os.name == "nt" else 0
# Insta360-Fisheye (aus der Kalibrierung des Drohnenflugs im alten Merge, THIN_PRISM ~ equidistant)
INSTA_LINSE = {"f_rel": 1102.0 / 3840}          # equidistant; Bildkreis ~198°. Feinheiten: linsen_kalib()
# Lage der Objektive (Kamera <- Welt). Spur 1 ist Spur 0 um 180° um die Bild-Hochachse gedreht (im Merge gemessen).
DREH_180 = np.diag([-1.0, 1.0, -1.0])
ANORDNUNG = {
    "oben_unten": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]),    # Spur 0 schaut nach unten (Drohne)
    "vorn_hinten": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0.0]]),   # Spur 0 schaut nach vorn (in der Hand)
}


def ffmpeg_noetig():
    if not FFMPEG:
        raise ValueError(_("ffmpeg fehlt. Bitte einmal  pip install imageio-ffmpeg  ausführen.",
                           "ffmpeg is missing. Please run  pip install imageio-ffmpeg  once."))


def video_info(p):
    ffmpeg_noetig()
    p = norm(p)
    if not os.path.isfile(p) or not p.lower().endswith(VIDEO_ENDUNGEN):
        raise ValueError(_(f"Kein Video (.insv, .mp4, .mov): {p}", f"Not a video (.insv, .mp4, .mov): {p}"))
    schluessel = (p, os.path.getmtime(p))
    if schluessel not in VIDEO_INFO:
        r = subprocess.run([FFMPEG, "-hide_banner", "-i", p], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", creationflags=OHNE_FENSTER)
        m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
        dauer = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0
        spuren = []
        for z in r.stderr.splitlines():
            if "Stream #" in z and "Video:" in z:
                g = re.search(r", (\d{3,5})x(\d{3,5})[ ,\[]", z)
                f = re.search(r"([\d.]+) fps", z)
                if g:
                    spuren.append({"w": int(g.group(1)), "h": int(g.group(2)), "fps": float(f.group(1)) if f else 0})
        if not spuren:
            raise ValueError(_("In der Datei wurde keine Videospur gefunden.", "No video track found in the file."))
        if len(spuren) >= 2 and spuren[0]["w"] == spuren[0]["h"] == spuren[1]["w"] == spuren[1]["h"]:
            art = "dual"
        elif abs(spuren[0]["w"] / spuren[0]["h"] - 2) < 0.02:
            art = "equirect"
        else:
            raise ValueError(_("Dieses Video ist weder eine Insta360-Doppelfisheye-Datei noch ein 360°-Panorama (2:1).",
                               "This video is neither an Insta360 dual-fisheye file nor a 360° panorama (2:1)."))
        VIDEO_INFO[schluessel] = {"pfad": p, "name": os.path.basename(p), "dauer": dauer, "spuren": spuren, "art": art,
                                  "groesse_gb": os.path.getsize(p) / 1e9}
    return VIDEO_INFO[schluessel]


def video_bild(p, spur, t, breite=None):
    """Ein Einzelbild der Spur zur Zeit t (Sekunden) als BGR-Array."""
    info = video_info(p)
    s = info["spuren"][spur]
    w = breite or s["w"]
    h = int(round(s["h"] * w / s["w"] / 2)) * 2
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}", "-i", p,
           "-map", f"0:v:{spur}", "-frames:v", "1"]
    if breite:
        cmd += ["-vf", f"scale={w}:{h}"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    r = subprocess.run(cmd, capture_output=True, creationflags=OHNE_FENSTER)
    if len(r.stdout) < w * h * 3:
        raise ValueError(_(f"Bild bei {t:.1f} s ließ sich nicht lesen.", f"Could not read the frame at {t:.1f} s."))
    return np.frombuffer(r.stdout[: w * h * 3], np.uint8).reshape(h, w, 3)


KALIB_DATEI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "linsen_kalib.json")
KALIB = {}
KALIB_SPERRE = threading.Lock()


def _kalib_drehung(r):
    import cv2
    return cv2.Rodrigues(np.radians(r))[0]


def linsen_kalib(p):
    """Beide Objektive so nachstellen, dass sie im Überlappungsring dasselbe zeigen (Mittelpunkte, Brennweite,
    Restdrehung). Einmal je Video, ein paar Sekunden, danach aus linsen_kalib.json."""
    import cv2
    info = video_info(p)
    schl = f'{info["name"]}|{os.path.getsize(info["pfad"])}'
    with KALIB_SPERRE:
        if not KALIB and os.path.isfile(KALIB_DATEI):
            try:
                KALIB.update(json.load(open(KALIB_DATEI, encoding="utf-8")))
            except Exception:
                pass
        if schl in KALIB:
            return KALIB[schl]
        W = 1920
        zeiten = [info["dauer"] * a for a in (0.15, 0.35, 0.55, 0.75)]
        bilder = [[cv2.GaussianBlur(cv2.cvtColor(video_bild(p, k, t, W), cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
                   for k in (0, 1)] for t in zeiten]
        rng = np.random.default_rng(1)
        th = np.radians(rng.uniform(82, 98, 30000))
        ph = rng.uniform(0, 2 * np.pi, 30000)
        d0 = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)

        def proj(d, f, cx, cy, k1):
            r = np.hypot(d[:, 0], d[:, 1])
            t = np.arctan2(r, d[:, 2])
            s = np.where(r > 1e-9, t * (1 + k1 * t ** 2) / np.maximum(r, 1e-9), 0)
            return (f * s * d[:, 0] + cx).astype(np.float32), (f * s * d[:, 1] + cy).astype(np.float32)

        def kosten(q):
            fs, k1, cx0, cy0, cx1, cy1, rx, ry, rz = q
            f = INSTA_LINSE["f_rel"] * W * fs
            u0, v0 = proj(d0, f, W / 2 + cx0, W / 2 + cy0, k1)
            u1, v1 = proj(d0 @ (DREH_180 @ _kalib_drehung([rx, ry, rz])).T, f, W / 2 + cx1, W / 2 + cy1, k1)
            ok = (np.hypot(u0 - W / 2, v0 - W / 2) < 0.975 * W / 2) & (np.hypot(u1 - W / 2, v1 - W / 2) < 0.975 * W / 2)
            if ok.sum() < 2000:
                return 1e9
            fehler = []
            for b0, b1 in bilder:
                a = cv2.remap(b0, u0[ok, None], v0[ok, None], cv2.INTER_LINEAR)[:, 0]
                b = cv2.remap(b1, u1[ok, None], v1[ok, None], cv2.INTER_LINEAR)[:, 0]
                fehler.append(np.mean(np.abs((a - a.mean()) / (a.std() + 1e-6) - (b - b.mean()) / (b.std() + 1e-6))))
            return float(np.mean(fehler))

        q = np.zeros(9)
        q[0] = 1.0
        schritte = np.array([0.02, 0.01, 8, 8, 8, 8, 0.5, 0.5, 0.5])
        start = best = kosten(q)
        for _r in range(6):
            besser = True
            while besser:
                besser = False
                for i in range(9):
                    for s in (1, -1):
                        z = q.copy()
                        z[i] += s * schritte[i]
                        k = kosten(z)
                        if k < best - 1e-5:
                            q, best, besser = z, k, True
                            break
            schritte /= 2
        erg = {"fs": q[0], "k1": q[1], "c": [[q[2] / W, q[3] / W], [q[4] / W, q[5] / W]], "dreh": list(q[6:9]),
               "naht_vorher": round(start, 3), "naht_nachher": round(best, 3)}
        erg = json.loads(json.dumps(erg, default=float))
        if best > 0.6 * start or best > 0.5:            # Kalibrierung hat nichts gebracht: Standardwerte behalten
            erg = {"fs": 1.0, "k1": 0.0, "c": [[0, 0], [0, 0]], "dreh": [0, 0, 0],
                   "naht_vorher": round(start, 3), "naht_nachher": round(start, 3)}
        KALIB[schl] = erg
        try:
            json.dump(KALIB, open(KALIB_DATEI, "w", encoding="utf-8"), indent=1)
        except Exception:
            pass
        return erg


def linsen_parameter(w, kal=None, k=0):
    kal = kal or {"fs": 1.0, "k1": 0.0, "c": [[0, 0], [0, 0]]}
    f = INSTA_LINSE["f_rel"] * kal["fs"] * w
    cx, cy = kal["c"][k]
    return np.array([f, f, w / 2 + cx * w, w / 2 + cy * w, kal["k1"], 0, 0, 0], float)


def linsen_lagen(R0, kal):
    return [R0, DREH_180 @ _kalib_drehung(kal["dreh"]) @ R0]


def video_quelle(p, t, anordnung, breite):
    """Quelle zum Abtasten: ('fisheye', [(bild, parameter, R)]) oder ('equirect', bild)."""
    info = video_info(p)
    if info["art"] == "equirect":
        return ("equirect", video_bild(p, 0, t, breite * 2 if breite else None))
    R0 = ANORDNUNG.get(anordnung, ANORDNUNG["oben_unten"])
    ergebnis = [None, None]

    def hole(k):
        ergebnis[k] = video_bild(p, k, t, breite)
    th = [threading.Thread(target=hole, args=(k,)) for k in (0, 1)]
    [x.start() for x in th]
    [x.join() for x in th]
    if any(e is None for e in ergebnis):
        raise ValueError(_(f"Bild bei {t:.1f} s ließ sich nicht lesen.", f"Could not read the frame at {t:.1f} s."))
    kal = linsen_kalib(p)
    Rs = linsen_lagen(R0, kal)
    return ("fisheye", [(ergebnis[k], linsen_parameter(ergebnis[k].shape[1], kal, k), Rs[k]) for k in (0, 1)])


def quelle_abtasten(quelle, dw, form):
    import cv2
    art, q = quelle
    if art == "fisheye":
        return fisheye_abtasten(q, dw, form)
    H, W = q.shape[:2]
    lon = np.arctan2(-dw[:, 1], dw[:, 0])        # Welt: x vorn, -y rechts, z oben (wie im Scanner-Panorama)
    lat = np.arcsin(np.clip(dw[:, 2], -1, 1))
    u = ((lon / (2 * np.pi) + 0.5) * W - 0.5).reshape(form).astype(np.float32)
    v = ((0.5 - lat / np.pi) * H - 0.5).reshape(form).astype(np.float32)
    return cv2.remap(q, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def equirect_richtungen(W):
    H = W // 2
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(H) + 0.5) / H * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    cl = np.cos(LAT)
    vorn, rechts, oben = np.array([1, 0, 0.0]), np.array([0, -1, 0.0]), np.array([0, 0, 1.0])
    dw = (cl * np.cos(LON))[..., None] * vorn + (cl * np.sin(LON))[..., None] * rechts + np.sin(LAT)[..., None] * oben
    return dw.reshape(-1, 3), (H, W)


def lochkamera_richtungen(yaw, pitch, hfov, w, h):
    """Weltrichtungen der Pixel einer Lochkamera (yaw/pitch in Grad im Panoramarahmen, x vorn, -y rechts, z oben)."""
    y, p = np.radians(yaw), np.radians(pitch)
    achse = np.array([np.cos(p) * np.cos(y), -np.cos(p) * np.sin(y), np.sin(p)])
    hilf = np.array([np.cos(y), -np.sin(y), 0.0]) if abs(pitch) > 89 else np.array([0, 0, 1.0])
    if abs(pitch) > 89:
        hilf = hilf if pitch > 0 else -hilf        # im Zenit: Bild-oben = vorn
    rechts = np.cross(achse, hilf)
    rechts /= np.linalg.norm(rechts)
    hoch = np.cross(rechts, achse)
    f = (w / 2) / np.tan(np.radians(hfov) / 2)
    uu, vv = np.meshgrid(np.arange(w) - w / 2 + 0.5, np.arange(h) - h / 2 + 0.5)
    d = achse * f + rechts * uu[..., None] - hoch * vv[..., None]
    d = d.reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True), (h, w)


def api_videoinfo(d):
    i = dict(video_info(d["pfad"]))
    return i


def api_videopano(q):
    import cv2
    quelle = video_quelle(q["pfad"], float(q["t"]), q.get("anordnung", "oben_unten"), 1920)
    dw, form = equirect_richtungen(int(q.get("breite", 2048)))
    out = quelle_abtasten(quelle, dw, form)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


# ---------- Etappe 3: flache HD-Bilder aus dem 360°-Video schneiden
RICHTUNGEN = {
    "oben": [(0, 90)],
    "oben_ring": [(0, 90)] + [(a, 50) for a in range(0, 360, 60)],
    "rundum": [(0, 90)] + [(a, 45) for a in range(0, 360, 90)] + [(a, 0) for a in range(0, 360, 45)]
              + [(a, -45) for a in range(45, 360, 90)] + [(0, -90)],
    "unten": [(0, -90)],
    "unten_schraeg": [(a, -45) for a in range(0, 360, 60)],
    "unten_alles": [(0, -90)] + [(a, -45) for a in range(0, 360, 60)],
    "waende": [(a, 15) for a in range(0, 360, 45)] + [(a, 50) for a in range(45, 360, 90)],
}
# Kamera aus der Hand: die Naht liegt links/rechts (90°/270°). Bilder um 0/45/135/180/225/315° kommen bei 90° Bildwinkel
# ganz aus einem Objektiv und decken den Horizont trotzdem lückenlos ab: kein Überblenden, keine Doppelbilder.
HAND_YAW = (0, 45, 135, 180, 225, 315)
RICHTUNGEN_HAND = {
    "oben": [(0, 90)],
    "oben_ring": [(0, 90)] + [(a, 50) for a in HAND_YAW],
    "rundum": [(0, 90)] + [(a, 45) for a in (0, 180)] + [(a, 0) for a in HAND_YAW] + [(a, -45) for a in (0, 180)] + [(0, -90)],
    "unten": [(0, -90)],
    "unten_schraeg": [(a, -45) for a in HAND_YAW],
    "unten_alles": [(0, -90)] + [(a, -45) for a in HAND_YAW],
    "waende": [(a, 15) for a in HAND_YAW] + [(a, 50) for a in (0, 180)],
}


def richtungen(name, anordnung, art="dual"):
    tab = RICHTUNGEN_HAND if (art == "dual" and anordnung == "vorn_hinten") else RICHTUNGEN
    return tab.get(name)


def exif_bild(rgb, ziel, f35, k):
    im = Image.fromarray(rgb)
    ex = im.getexif()
    ex[0x010F] = "design4real"
    ex[0x0110] = "HD-Punkt-Werkzeug (360°-Video)"
    ts = (datetime.datetime(2026, 1, 1, 12, 0, 0) + datetime.timedelta(seconds=k)).strftime("%Y:%m:%d %H:%M:%S")
    ex[0x0132] = ts
    ifd = ex.get_ifd(0x8769)
    ifd[0x9003] = ts
    ifd[0x920A] = float(f35)
    ifd[0xA405] = int(round(f35))
    ifd[0xA002], ifd[0xA003] = im.width, im.height
    ifd[0xA20E] = im.width / 3.6
    ifd[0xA20F] = im.width / 3.6
    ifd[0xA210] = 3
    im.save(ziel, quality=93, exif=ex)


def schnitt_job(jid, d, lang):
    import cv2
    _lokal.lang = lang
    job = JOBS[jid]
    try:
        p = d["pfad"]
        info = video_info(p)
        von, bis, abst = float(d["von"]), float(d["bis"]), float(d["abstand"])
        richt = richtungen(d.get("richtungen", "oben"), d.get("anordnung", "oben_unten"), info["art"])
        hfov = float(d.get("hfov", 90))
        w, h = 2400, 1800
        f35 = 18.0 / np.tan(np.radians(hfov) / 2)
        anordnung = d.get("anordnung", "oben_unten")
        ziel = job["ziel"]
        os.makedirs(ziel, exist_ok=False)
        zeiten = list(np.arange(von, bis + 1e-6, abst))
        job["gesamt"] = len(zeiten) * len(richt)
        # Abtastkarten je Richtung einmal vorrechnen (Bilder kommen in voller Auflösung)
        karten = []
        if info["art"] == "dual":
            R0 = ANORDNUNG.get(anordnung, ANORDNUNG["oben_unten"])
            kal = linsen_kalib(p)
            Rs = linsen_lagen(R0, kal)
            s = info["spuren"][0]
            grenze = np.radians(98)
            for (yaw, pitch) in richt:
                dw, form = lochkamera_richtungen(yaw, pitch, hfov, w, h)
                teile = []
                for k in (0, 1):
                    par = linsen_parameter(s["w"], kal, k)
                    u, v, th = fisheye_projektion(dw @ Rs[k].T, par, s["w"], s["h"])
                    ok = (th < grenze) & (np.hypot(u - par[2], v - par[3]) < 0.975 * s["w"] / 2)   # im Bildkreis
                    g = (np.clip((grenze - th) / np.radians(12), 0, 1) * ok).astype(np.float32)
                    if g.max() > 0:
                        teile.append([k, u.reshape(form).astype(np.float32), v.reshape(form).astype(np.float32),
                                      g.reshape(form), ok.all()])
                ganz = [t for t in teile if t[4]]
                if ganz:                                 # ein Objektiv deckt das ganze Bild ab: nur dieses, keine Naht
                    teile = [max(ganz, key=lambda t: t[3].sum())]
                    teile[0][3] = None
                else:
                    summe = sum(t[3] for t in teile)
                    for t in teile:
                        t[3] = (t[3] / np.maximum(summe, 1e-6))[..., None]
                teile = [t[:4] for t in teile]
                karten.append(teile)
            spuren = sorted({t[0] for teile in karten for t in teile})
        else:
            s = info["spuren"][0]
            for (yaw, pitch) in richt:
                dw, form = lochkamera_richtungen(yaw, pitch, hfov, w, h)
                lon = np.arctan2(-dw[:, 1], dw[:, 0])
                lat = np.arcsin(np.clip(dw[:, 2], -1, 1))
                u = ((lon / (2 * np.pi) + 0.5) * s["w"] - 0.5).reshape(form).astype(np.float32)
                v = ((0.5 - lat / np.pi) * s["h"] - 0.5).reshape(form).astype(np.float32)
                karten.append([[0, u, v, None]])
            spuren = [0]
        n = 0
        for i, t in enumerate(zeiten):
            if job.get("abbruch"):
                raise RuntimeError(_("Abgebrochen.", "Cancelled."))
            bilder = {k: video_bild(p, k, t) for k in spuren}
            for j, teile in enumerate(karten):
                rand = cv2.BORDER_WRAP if info["art"] == "equirect" else cv2.BORDER_CONSTANT
                if len(teile) == 1:
                    k, u, v, _g = teile[0]
                    bgr = cv2.remap(bilder[k], u, v, cv2.INTER_LINEAR, borderMode=rand)
                else:
                    acc = sum(cv2.remap(bilder[k], u, v, cv2.INTER_LINEAR, borderMode=rand).astype(np.float32) * g
                              for k, u, v, g in teile)
                    bgr = np.clip(acc, 0, 255).astype(np.uint8)
                exif_bild(bgr[:, :, ::-1].copy(), os.path.join(ziel, f"hd_{i + 1:04d}_{j + 1:02d}.jpg"), f35, n)
                n += 1
                job["fertig"] = n
                job["letztes"] = os.path.join(ziel, f"hd_{i + 1:04d}_{j + 1:02d}.jpg")
        job["status"] = "fertig"
    except Exception as e:
        job["status"] = "fehler"
        job["fehler"] = str(e)


def api_hdausvideo(d):
    info = video_info(d["pfad"])
    von, bis, abst = float(d["von"]), float(d["bis"]), float(d["abstand"])
    if not (0 <= von < bis <= info["dauer"] + 0.5) or abst <= 0:
        raise ValueError(_("Bitte einen gültigen Zeitabschnitt wählen (Start vor Ende).",
                           "Please choose a valid time range (start before end)."))
    richt = richtungen(d.get("richtungen", "oben"), d.get("anordnung", "oben_unten"), info["art"])
    if not richt:
        raise ValueError("richtungen")
    anzahl = (int((bis - von) / abst + 1e-6) + 1) * len(richt)
    if anzahl > 1000:
        raise ValueError(_(f"Das wären {anzahl} Bilder; LCC nimmt höchstens 1000 pro Punkt. Abschnitt kürzen oder Abstand vergrößern.",
                           f"That would be {anzahl} images; LCC accepts at most 1000 per point. Shorten the range or increase the interval."))
    if anzahl < 10:
        raise ValueError(_(f"Das wären nur {anzahl} Bilder; LCC braucht mindestens etwa 20.",
                           f"That would be only {anzahl} images; LCC needs at least about 20."))
    basis = norm(d.get("ziel") or os.path.dirname(info["pfad"]))
    if gesperrt(basis):
        raise ValueError(_("Dorthin wird nicht geschrieben (Server oder LCC-Datenordner).",
                           "Not writing there (server or LCC data folder)."))
    frei = shutil.disk_usage(basis).free
    if frei < anzahl * 2.5e6 + 1e9:
        raise ValueError(_(f"Zu wenig Platz in {basis}: {frei/1e9:.1f} GB frei.", f"Not enough space in {basis}: {frei/1e9:.1f} GB free."))
    stem = os.path.splitext(info["name"])[0]
    ziel = os.path.join(basis, f"{stem}_hd_{int(von)}-{int(bis)}s_{d.get('richtungen', 'oben')}_{datetime.datetime.now():%H%M%S}")
    jid = f"s{int(time.time() * 1000)}"
    JOBS[jid] = {"status": "läuft", "fertig": 0, "gesamt": anzahl, "ziel": ziel}
    threading.Thread(target=schnitt_job, args=(jid, d, getattr(_lokal, "lang", "de")), daemon=True).start()
    return {"job": jid, "ziel": ziel, "anzahl": anzahl}


def api_jobabbruch(d):
    if d["job"] in JOBS:
        JOBS[d["job"]]["abbruch"] = True
    return {"ok": True}


# ---------- Etappe 4: passende Stelle im Laufweg automatisch suchen
SUCH_CACHE = {}
BLICK_GROESSE, BLICK_MAXGRAD = 480, 75          # Fisheye nach oben bis 75° vom Zenit: Decke + obere Wände
BLICK_F = (BLICK_GROESSE / 2) / np.radians(BLICK_MAXGRAD)


def blick_nach_oben(quelle, groesse=BLICK_GROESSE):
    """Equidistanter Blick nach oben: eine Drehung um die Senkrechte bleibt eine Bilddrehung."""
    import cv2
    uu, vv = np.meshgrid(np.arange(groesse) - groesse / 2 + 0.5, np.arange(groesse) - groesse / 2 + 0.5)
    th = np.hypot(uu, vv) / BLICK_F
    ph = np.arctan2(vv, uu)
    dw = np.stack([np.sin(th) * np.cos(ph), -np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    return cv2.cvtColor(quelle_abtasten(quelle, dw, (groesse, groesse)), cv2.COLOR_BGR2GRAY)


def merkmale(grau):
    import cv2
    g = cv2.createCLAHE(2.0, (8, 8)).apply(grau)
    maske = np.zeros_like(g)
    cv2.circle(maske, (g.shape[1] // 2, g.shape[0] // 2), int(g.shape[0] * 0.48), 255, -1)
    orb = cv2.ORB_create(1500)
    return orb.detectAndCompute(g, maske)


def vergleich(a, b):
    import cv2
    ka, da = a
    kb, db = b
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0, None
    paare = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    gut = [m for m, *n in paare if n and m.distance < 0.8 * n[0].distance]
    if len(gut) < 8:
        return 0, None
    pa =np.float32([ka[m.queryIdx].pt for m in gut])
    pb = np.float32([kb[m.trainIdx].pt for m in gut])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=6)
    if M is None or inl is None or inl.sum() < 8:
        return 0, None
    # Wo liegt der Zenit des Vergleichsbilds im Scannerbild? Mittig = senkrecht darunter = richtige Stelle.
    c = BLICK_GROESSE / 2
    z = M @ np.array([c, c, 1.0])
    return int(inl.sum()), (z[0] - c, z[1] - c)


RING_W, RING_UNTEN, RING_OBEN = 1440, -25, 35       # waagerechter Rundumstreifen (Breitengrade in Grad)


def ring_richtungen(W=RING_W):
    H = int(round(W * (RING_OBEN - RING_UNTEN) / 360))
    lon = (np.arange(W) + 0.5) / W * 2 * np.pi - np.pi
    lat = np.radians(RING_OBEN) - (np.arange(H) + 0.5) / H * np.radians(RING_OBEN - RING_UNTEN)
    LON, LAT = np.meshgrid(lon, lat)
    dw = np.stack([np.cos(LAT) * np.cos(LON), -np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1)
    return dw.reshape(-1, 3), (H, W)


def ring_streifen(quelle, W=RING_W):
    import cv2
    dw, form = ring_richtungen(W)
    return cv2.cvtColor(quelle_abtasten(quelle, dw, form), cv2.COLOR_BGR2GRAY)


def ring_merkmale(grau):
    import cv2
    g = cv2.createCLAHE(2.0, (8, 8)).apply(grau)
    maske = np.full_like(g, 255)
    maske[g < 3] = 0                                   # Lücken ohne Bild
    return cv2.ORB_create(2500).detectAndCompute(g, maske)


def ring_vergleich(a, b):
    """Gleiche Stelle = gleicher Streifen, nur seitlich verschoben (andere Blickrichtung). Zählt Paare mit
    gemeinsamer Verschiebung; die Senkrechte darf kaum abweichen."""
    import cv2
    ka, da = a
    kb, db = b
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0, None
    paare = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    gut = [m for m, *n in paare if n and m.distance < 0.8 * n[0].distance]
    if len(gut) < 8:
        return 0, None
    pa = np.float32([ka[m.queryIdx].pt for m in gut])
    pb = np.float32([kb[m.trainIdx].pt for m in gut])
    dx = (pb[:, 0] - pa[:, 0]) % RING_W
    dy = pb[:, 1] - pa[:, 1]
    tol = RING_W / 90                                   # 4°
    d = np.abs(dx[:, None] - dx[None, :])
    d = np.minimum(d, RING_W - d)
    nah = (d < tol) & (np.abs(dy[:, None] - dy[None, :]) < 12)
    zahl = nah.sum(1) * (np.abs(dy) < 25)
    i = int(np.argmax(zahl))
    return int(zahl[i]), float(dx[i] / RING_W * 360)


def such_job(jid, d, lang):
    _lokal.lang = lang
    job = JOBS[jid]
    try:
        scan = scan_ordner(d["scan"])
        k_ordner = kamera_ordner(d["ordner"])
        ring = d.get("modus", "ring") == "ring"
        bild = (lambda q: ring_merkmale(ring_streifen(q))) if ring else (lambda q: merkmale(blick_nach_oben(q)))
        ref = bild(video_quelle(d["pfad"], float(d["t"]), d.get("anordnung", "oben_unten"), 1920))
        P = posen_cache(scan)
        schl = (scan, k_ordner, ring)
        if schl not in SUCH_CACHE:
            ts0 = kamera_index(k_ordner)[0][0]
            kand = [t for t in np.arange(P[0, 0], P[-1, 0], 1.5)
                    if len(ts0) and np.min(np.abs(ts0 - t)) < 0.8]
            job["gesamt"] = len(kand)
            liste = []
            for i, t in enumerate(kand):
                if job.get("abbruch"):
                    raise RuntimeError(_("Abgebrochen.", "Cancelled."))
                try:
                    quellen, _v = fisheye_quellen({"scan": scan, "ordner": k_ordner, "t": t, "reduz": "4"})
                    liste.append((t, bild(("fisheye", quellen))))
                except Exception:
                    pass
                job["fertig"] = i + 1
            SUCH_CACHE[schl] = liste
        liste = SUCH_CACHE[schl]
        job["gesamt"] = job["fertig"] = len(liste)
        werte = []
        for t, m in liste:
            if ring:
                inl, dreh = ring_vergleich(ref, m)
                if inl:
                    werte.append((float(inl), inl, 0.0, t))
                continue
            inl, off = vergleich(ref, m)
            if not inl:
                continue
            winkel = np.hypot(*off) / BLICK_F                     # Versatz des Zenits als Winkel (rad)
            werte.append((inl * np.exp(-(winkel / 0.25) ** 2), inl, winkel, t))
        werte.sort(reverse=True)
        treffer = []
        for w, inl, winkel, t in werte:
            j = int(np.clip(np.searchsorted(P[:, 0], t), 0, len(P) - 1))
            pos = P[j, 1:4]
            if all(abs(t - x["t"]) > 6 and np.linalg.norm(pos - np.array(x["pos"])) > 1.0 for x in treffer):
                treffer.append({"t": float(t), "trel": float(t - P[0, 0]), "wert": round(float(w), 1), "merkmale": inl,
                                "versatz_grad": round(float(np.degrees(winkel)), 1), "pos": pos.tolist()})
            if len(treffer) >= 6:
                break
        if treffer:
            beste = treffer[0]["wert"]
            for x in treffer:
                x["anteil"] = round(x["wert"] / beste, 2)
        job["treffer"] = treffer
        job["status"] = "fertig"
    except Exception as e:
        job["status"] = "fehler"
        job["fehler"] = str(e)


def api_stellensuche(d):
    scan_ordner(d["scan"])
    video_info(d["pfad"])
    jid = f"f{int(time.time() * 1000)}"
    JOBS[jid] = {"status": "läuft", "fertig": 0, "gesamt": 0}
    threading.Thread(target=such_job, args=(jid, d, getattr(_lokal, "lang", "de")), daemon=True).start()
    return {"job": jid}


def api_blickoben(q):
    """Kleiner Blick nach oben an einer Scannerstelle (für die Trefferliste)."""
    import cv2
    quellen, _v = fisheye_quellen({"scan": q["scan"], "ordner": q["ordner"], "t": q["t"], "reduz": "4"})
    if q.get("modus", "decke") == "ring":
        dw, form = ring_richtungen(720)
    else:
        dw, form = lochkamera_richtungen(0, 90, 110, 240, 240)
    out = fisheye_abtasten(quellen, dw, form)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()



def api_devsuche(d):
    """Sucht in den LCC-Studio-Projekten (nur lesend) nach Developer-Bildern, die zeitlich zu diesem Scan passen."""
    s, e = float(d["start"]), float(d["ende"])
    basis = os.path.join(os.environ.get("LOCALAPPDATA", ""), "LccStudio", "DATA")
    treffer = []
    if os.path.isdir(basis):
        for proj in os.listdir(basis):
            o = os.path.join(basis, proj, "output", "developer_data", "raw", "images", "map_0")
            c0 = os.path.join(o, "camera_0")
            if not os.path.isdir(c0):
                continue
            ts = [zeit_aus_name(f) for f in os.listdir(c0)]
            ts = np.array([x for x in ts if x is not None])
            if len(ts) and np.mean((ts >= s - 5) & (ts <= e + 5)) > 0.8:
                treffer.append({"pfad": o, "projekt": proj, "bilder": int(len(ts)),
                                "geaendert": os.path.getmtime(o)})
    treffer.sort(key=lambda x: -x["geaendert"])
    return {"treffer": treffer}


def api_punktfotos(d):
    """Sucht zu jeder der 4 Kameras das zeitlich nächste Bild."""
    quelle = norm(d["ordner"])
    t = float(d["t"])
    if not os.path.isdir(quelle):
        raise ValueError(_(f"Ordner gibt es nicht: {quelle}", f"Folder does not exist: {quelle}"))
    # Fall A: Ordner mit Unterordnern camera_0..3 (Developer-Daten raw/images/map_0 bzw. Merge raw/images/scanN/map_0)
    k_ordner = kamera_ordner(quelle)
    if k_ordner:
        erg = naechste_bilder(k_ordner, t)
        # Kameras ohne brauchbares Bild (> 3 s daneben) durch die nächstliegende brauchbare ersetzen
        gut = [e for e in erg if e["pfad"] and abs(e["abstand"]) <= 3]
        for e in erg:
            if (not e["pfad"] or abs(e["abstand"]) > 3) and gut:
                ersatz = min(gut, key=lambda g: abs(g["kamera"] - e["kamera"]))
                e["hinweis"] = _(f"camera_{e['kamera']} hat dort kein Bild (nächstes {e['abstand']} s daneben), Kopie von camera_{ersatz['kamera']}",
                                 f"camera_{e['kamera']} has no image there (nearest is {e['abstand']} s off), using a copy of camera_{ersatz['kamera']}")
                e["pfad"], e["ersatz"] = ersatz["pfad"], ersatz["kamera"]
        return {"art": "developer", "ordner": k_ordner, "bilder": erg}
    # Fall B: ein Ordner mit camera_0..3*.jpg
    fs = bilder_in(quelle)
    erg = []
    for k in range(4):
        m = [f for f in fs if f.lower().startswith(f"camera_{k}")]
        erg.append({"kamera": k, "pfad": os.path.join(quelle, m[0]) if m else None, "abstand": None})
    if all(e["pfad"] for e in erg):
        return {"art": "ordner", "ordner": quelle, "bilder": erg}
    # Fall C: beliebige Bilder -> die ersten vier
    if fs:
        erg = [{"kamera": k, "pfad": os.path.join(quelle, fs[min(k, len(fs) - 1)]), "abstand": None} for k in range(4)]
        return {"art": "beliebig", "ordner": quelle, "bilder": erg,
                "hinweis": _("Keine camera_0..3-Struktur gefunden, die ersten Bilder des Ordners werden verwendet.",
                             "No camera_0..3 structure found, the first images of the folder are used.")}
    raise ValueError(_("In diesem Ordner wurden keine Bilder gefunden.", "No images found in this folder."))


def api_liste(d):
    """Bilder eines Ordners (für das Vergleichsbild in Schritt 2)."""
    o = norm(d["ordner"])
    if os.path.isfile(o):
        o = os.path.dirname(o)
    if not os.path.isdir(o):
        raise ValueError(_(f"Ordner gibt es nicht: {o}", f"Folder does not exist: {o}"))
    fs = bilder_in(o)
    if not fs:
        raise ValueError(_("In diesem Ordner sind keine JPG-Bilder.", "This folder contains no JPG images."))
    return {"ordner": o, "bilder": [os.path.join(o, f) for f in fs]}


def api_hdbilder(d):
    o = norm(d["ordner"])
    if not os.path.isdir(o):
        raise ValueError(_(f"Ordner gibt es nicht: {o}", f"Folder does not exist: {o}"))
    fs = bilder_in(o)
    if not fs:
        raise ValueError(_("Keine JPG-Bilder in diesem Ordner.", "No JPG images in this folder."))
    info = exif_info(os.path.join(o, fs[0]))
    mb = sum(os.path.getsize(os.path.join(o, f)) for f in fs) / 1e6
    groessen = {}
    for f in fs[:: max(1, len(fs) // 20)]:
        i = exif_info(os.path.join(o, f))
        groessen[f"{i.get('breite')}x{i.get('hoehe')}"] = 1
    return {"ordner": o, "anzahl": len(fs), "mb": round(mb, 1), "exif": info,
            "formate": list(groessen), "vorschau": [os.path.join(o, f) for f in fs[:: max(1, len(fs) // 12)][:12]]}


def exif_setzen(src_ordner, dst_ordner, f35):
    os.makedirs(dst_ordner, exist_ok=False)
    t0 = datetime.datetime(2026, 1, 1, 12, 0, 0)
    for k, f in enumerate(bilder_in(src_ordner)):
        im = Image.open(os.path.join(src_ordner, f))
        ex = im.getexif()
        ex[0x010F] = ex.get(0x010F) or "design4real"
        ex[0x0110] = ex.get(0x0110) or "HD-Punkt-Werkzeug"
        ts = (t0 + datetime.timedelta(seconds=2 * k)).strftime("%Y:%m:%d %H:%M:%S")
        ex[0x0132] = ex.get(0x0132) or ts
        ifd = ex.get_ifd(0x8769)
        ifd[0x9003] = ifd.get(0x9003) or ts
        ifd[0x920A] = float(f35)
        ifd[0xA405] = int(round(f35))
        ifd[0xA002], ifd[0xA003] = im.width, im.height
        ifd[0xA20E] = im.width / 3.6; ifd[0xA20F] = im.width / 3.6; ifd[0xA210] = 3
        im.convert("RGB").save(os.path.join(dst_ordner, os.path.splitext(f)[0] + ".jpg"), quality=95, exif=ex)


def api_schreiben(d):
    scan = scan_ordner(d["scan"])
    if not ist_kopie(scan):
        raise ValueError(_("Sicherheitsstopp: Das ist keine Arbeitskopie. Bitte zuerst in Schritt 1 eine Kopie anlegen.",
                           "Safety stop: this is not a working copy. Please create a copy in step 1 first."))
    P = lade_posen(scan)
    i = int(d["index"])
    if not 0 <= i < len(P):
        raise ValueError(_("Ungültige Posen-Zeile.", "Invalid pose row."))
    row = P[i]
    t = float(row[0]) + 0.5                    # Zeitstempel ~0,5 s nach der Posen-Zeile, wie bei echten Punkten
    x, y, z, qx, qy, qz, qw = row[1:8]
    pd = os.path.join(scan, "project_data")
    csv = os.path.join(pd, "control_points.csv")
    pts = lies_punkte(scan)
    if any(abs(p["t"] - t) < 1e-3 for p in pts):
        raise ValueError(_("An dieser Stelle gibt es schon einen Punkt.", "There already is a point at this spot."))
    new_id = max([p["id"] for p in pts], default=0) + 1
    label = f"HDE_{new_id}"
    fotos = d.get("fotos") or []
    if len(fotos) != 4 or not all(f and os.path.isfile(f) for f in fotos):
        raise ValueError(_("Es werden vier Punktfotos gebraucht (Schritt 3).", "Four point photos are required (step 3)."))

    hd_ziel = None
    hd = d.get("hd") or {}
    if hd.get("ordner") and hd.get("f35"):
        src = norm(hd["ordner"])
        hd_ziel = src.rstrip("\\/") + f"_lcc_f{str(hd['f35']).replace('.', '_')}"
        if os.path.exists(hd_ziel):
            raise ValueError(_(f"Den Ordner gibt es schon: {hd_ziel}", f"This folder already exists: {hd_ziel}"))
        exif_setzen(src, hd_ziel, float(hd["f35"]))

    line = f"{t:.6f} {new_id} 100 {label} {x:.6f} {y:.6f} {z:.6f} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}\r\n"
    alt = open(csv, "rb").read().decode("ascii") if os.path.exists(csv) else ""
    if not alt.strip():
        alt = HEADER
    if not alt.endswith("\r\n"):
        alt += "\r\n"
    if os.path.exists(csv):
        shutil.copy2(csv, csv + f".vor_{label}")
    with open(csv, "wb") as f:
        f.write((alt + line).encode("ascii"))

    dst = os.path.join(pd, "photo", f"{new_id}_{label}")
    os.makedirs(dst, exist_ok=True)
    t_us = int(round((t + 0.11) * 1e6))
    namen = []
    for k, q in enumerate(fotos):
        n = f"camera_{k}_{t_us + k * 3}.jpg"
        if q.lower().endswith(BILD_ENDUNGEN):
            shutil.copy2(q, os.path.join(dst, n))
        else:
            Image.open(q).convert("RGB").save(os.path.join(dst, n), quality=95)
        namen.append(n)
    return {"zeile": line.strip(), "label": label, "id": new_id, "csv": csv, "fotoordner": dst,
            "fotos": namen, "hd_ordner": hd_ziel or (norm(hd["ordner"]) if hd.get("ordner") else None),
            "punkte": lies_punkte(scan)}


def api_entfernen(d):
    """Nimmt den zuletzt eingetragenen HD-Punkt wieder heraus (nur in Arbeitskopien)."""
    scan = scan_ordner(d["scan"])
    if not ist_kopie(scan):
        raise ValueError(_("Sicherheitsstopp: keine Arbeitskopie.", "Safety stop: not a working copy."))
    pd = os.path.join(scan, "project_data")
    csv = os.path.join(pd, "control_points.csv")
    zeilen = open(csv, "rb").read().decode("ascii").split("\r\n")
    daten = [i for i, l in enumerate(zeilen) if l.strip() and not l.startswith("#")]
    if not daten:
        raise ValueError(_("Keine Punkte vorhanden.", "No points present."))
    f = zeilen[daten[-1]].split()
    if not f[3].startswith("HDE_"):
        raise ValueError(_(f"Der letzte Punkt ({f[3]}) ist kein HD-Punkt und wird nicht angefasst.",
                           f"The last point ({f[3]}) is not an HD point and is left untouched."))
    if f[3] != d.get("label"):
        raise ValueError(_(f"Nur der zuletzt eingetragene Punkt ({f[3]}) kann entfernt werden.",
                           f"Only the most recent point ({f[3]}) can be removed."))
    del zeilen[daten[-1]]
    open(csv, "wb").write("\r\n".join(zeilen).encode("ascii"))
    ordner = os.path.join(pd, "photo", f"{f[1]}_{f[3]}")
    if os.path.isdir(ordner):
        os.rename(ordner, ordner + f".entfernt_{int(time.time())}")   # nicht löschen, nur beiseitelegen
    return {"punkte": lies_punkte(scan)}


API = {"dialog": api_dialog, "scan": api_scan, "kopie": api_kopie, "job": api_job,
       "kameras": api_kameras, "devsuche": api_devsuche, "liste": api_liste,
       "videoinfo": api_videoinfo, "hdausvideo": api_hdausvideo, "jobabbruch": api_jobabbruch, "stellensuche": api_stellensuche,
       "punktfotos": api_punktfotos, "hdbilder": api_hdbilder, "schreiben": api_schreiben,
       "entfernen": api_entfernen}

# ---------------------------------------------------------------- HTTP

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def senden(self, code, body, typ="application/json; charset=utf-8", cache=False):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", typ)
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self.senden(200, open(os.path.join(HIER, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path == "/bild":
            q = parse_qs(u.query)
            p = norm(q.get("p", [""])[0])
            w = int(q.get("w", ["360"])[0])
            if not p.lower().endswith(BILD_ENDUNGEN + (".png",)) or not os.path.isfile(p):
                return self.senden(404, {"fehler": "kein Bild"})
            im = Image.open(p)
            im.draft("RGB", (w, w))          # JPEG direkt verkleinert dekodieren: viel schneller
            im = im.convert("RGB")
            im.thumbnail((w, w))
            b = io.BytesIO()
            im.save(b, "JPEG", quality=82)
            return self.senden(200, b.getvalue(), "image/jpeg", cache=True)
        if u.path in ("/videopano", "/blickoben"):
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            _lokal.lang = q.get("lang", "de")
            try:
                return self.senden(200, (api_videopano if u.path == "/videopano" else api_blickoben)(q), "image/jpeg", cache=True)
            except Exception as e:
                return self.senden(400, {"fehler": str(e)})
        if u.path == "/panorama":
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            _lokal.lang = q.get("lang", "de")
            try:
                return self.senden(200, api_panorama(q), "image/jpeg", cache=True)
            except Exception as e:
                return self.senden(400, {"fehler": str(e)})
        self.senden(404, {"fehler": "nicht gefunden"})

    def do_POST(self):
        u = urlparse(self.path)
        name = u.path.removeprefix("/api/")
        _lokal.lang = "en" if (self.headers.get("X-Lang") or "").lower().startswith("en") else "de"
        if name not in API:
            return self.senden(404, {"fehler": _("unbekannt", "unknown")})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            d = json.loads(self.rfile.read(n) or b"{}")
            self.senden(200, API[name](d))
        except Exception as e:
            self.senden(400, {"fehler": str(e)})


if __name__ == "__main__":
    print(f"HD-Punkt-Werkzeug: http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
