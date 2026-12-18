"""EXIF (Brennweite, Kamera, Aufnahmezeit) in gerenderte JPGs schreiben, damit sie wie Kamerafotos aussehen."""
import sys, os, glob, datetime
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
f35 = float(sys.argv[3]) if len(sys.argv) > 3 else 18.0     # 35-mm-äquivalent; 18 mm = 90° horizontal
os.makedirs(dst, exist_ok=True)
t0 = datetime.datetime(2026, 11, 26, 12, 0, 0)
for k, p in enumerate(sorted(glob.glob(os.path.join(src, '*.jpg')))):
    im = Image.open(p).convert('RGB')
    ex = Image.Exif()
    ex[0x010F] = 'design4real'            # Make
    ex[0x0110] = 'SplatRender'            # Model
    ts = (t0 + datetime.timedelta(seconds=2 * k)).strftime('%Y:%m:%d %H:%M:%S')
    ex[0x0132] = ts
    ifd = ex.get_ifd(0x8769)
    ifd[0x9003] = ts                      # DateTimeOriginal
    ifd[0x920A] = f35                     # FocalLength in mm (gedachter Vollformat-Sensor, 36 mm breit)
    ifd[0xA405] = int(round(f35))         # FocalLengthIn35mmFilm
    ifd[0xA002] = im.width; ifd[0xA003] = im.height
    # Sensorbreite 36 mm über FocalPlaneXResolution (Pixel pro cm)
    ifd[0xA20E] = im.width / 3.6; ifd[0xA20F] = im.width / 3.6; ifd[0xA210] = 3
    im.save(os.path.join(dst, os.path.basename(p)), quality=95, exif=ex)
    print(os.path.basename(p), im.size, ts)
