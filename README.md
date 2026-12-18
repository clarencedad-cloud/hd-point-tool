# HD Point Tool

Add XGRIDS **HD Enhancement** points to a scan *after* the capture, so that XGRIDS **LCC Studio** accepts extra photos for it, for example from a 360° drone flying up to a church vault the scanner could not resolve.

Built by [design4real](https://design4real.de). Open source under the MIT license. Not affiliated with or endorsed by XGRIDS.

---

## The problem

XGRIDS scanners capture everything within a few metres sharply. High ceilings, vaults or façades are often too far away. In the finished Gaussian splat, they stay blurry.

LCC Studio has a feature for this, **HD Enhancement**: you can add extra photos to a scan, and LCC places them into the model. But LCC only accepts these photos at **HD points**. You normally set those in the XGRIDS app *while* you scan, by pressing a button at the spot where you will take the photos.

If you did not set an HD point, or only notice afterwards that an area is blurry, LCC Studio offers no place to put new photos. You would have to scan again.

## What this tool does

The HD Point Tool **creates that HD point afterwards**, in a copy of the raw scan data. LCC Studio then treats it exactly like a point set during the scan.

The idea: pick a spot on the scanner's path close to where the extra photos were taken, for example the spot where a 360° drone took off. Then write an HD point there. LCC Studio does the rest: it finds the photos' exact positions itself from image features, even several metres away from the point. In our test, images up to 11 m above the point were placed correctly.

The tool guides you through five steps in a local web interface (German or English):

**1 · Raw data and working copy**
Select the raw data folder of the scan. If it is an original, the tool first makes a complete copy and only ever works on that copy. The original is never changed: the tool refuses to write to any folder it did not create itself as a working copy.

**2 · Pick a spot on the scan path**
The tool shows the scanner's path as a map with a time slider, and the images the scanner cameras saw at each moment. It also shows a 360° all-round view built from the scanner's fisheye cameras. Spots where the scanner stood still are marked, because they are particularly stable.

*Optional, if you filmed with a 360° camera (drone or handheld):* load the 360° video (Insta360 `.insv` or `.mp4`) next to the scanner view. Move to the moment the camera was at the take-off spot, then press **Find matching spot**. The tool walks along the scanner path and compares the 360° view at every spot with the video frame, using distinctive image features (ORB + RANSAC). Where many features match and are all shifted sideways by the same amount, the scanner stood in the same place, only turned. It lists the best matching spots with a score. You pick one.

**3 · Point photos**
Every HD point needs four small photos from the scanner cameras (`camera_0` to `camera_3`); otherwise LCC does not list it. The tool takes them automatically from the scanner's developer data at the chosen moment.

**4 · HD images**
Choose the folder with the extra photos (about 20 to 1000 images). Or let the tool cut them from the 360° video: it extracts flat, distortion-free images (2400×1800) in the directions you need, for example straight up and a ring at 50° for a vault, one set every 0.5 seconds of video (adjustable). The tool checks count, format and focal length. If the focal length is missing in the EXIF data, LCC cannot use the images, so the tool writes it into a copy of the folder.

**5 · Write the HD point**
The tool adds a line `HDE_n` to `project_data/control_points.csv` and creates the photo folder `project_data/photo/<id>_HDE_n`. The point's position is the scanner's position at that moment, taken from `poses.csv`. The previous CSV is kept as a backup, and the most recently added point can be removed again.

**Then, in XGRIDS LCC Studio**
Generate Model → Single Model → select the working copy as scan data → tick *HD Enhancement*. LCC now lists the new point `HDE_n`. Assign the HD image folder to it and start processing as usual. In LCC's report, `hdImageCount` shows how many images were used.

## Which scanners?

Developed and tested with the **XGRIDS PortalCam** and LCC Studio 2.7.0. In our tests, LCC accepted all images: 30 rendered test images, and 150 drone images of a church vault, with a residual image pose error of 1.5 cm.

It should also work with other XGRIDS scanners whose data LCC Studio processes, such as the **Lixel K2** or **L3**. The parts the tool relies on are the same: the raw-data layout (`project_data`, `poses.csv`, `control_points.csv`) and the developer data, which is standard **COLMAP** format. This is not tested yet. Points to check:

- The 360° all-round view and the spot search use the PortalCam's camera layout (`app/rig_portalcam.json`). For another scanner, measure its layout with `tools/rig_bestimmen.py`.
- The tool expects four scanner cameras (`camera_0` to `camera_3`) for the point photos.

Reports from other devices are very welcome. Please open an issue.

## What you need

- Windows, Python 3.10 or newer
- `pip install -r requirements.txt` (numpy, Pillow, OpenCV, imageio-ffmpeg)
- For steps 2 and 3: the **developer data** of an LCC run of the scan (COLMAP format, available with the XGRIDS premium subscription). The tool finds it automatically in LCC Studio's data folder.
- Disk space: the working copy is as large as the raw scan (often 5–15 GB). LCC processing needs a lot of space on C: as well; our drone test needed 88 GB.

## Start

```
python app/server.py
```

Then open http://localhost:5191, or double-click `app/HD-Punkt-Werkzeug starten.bat`. Everything runs locally; no data leaves your computer.

## Files

| Path | Content |
|---|---|
| `app/server.py` | Local server: reads scan data, searches spots, cuts images, writes the HD point |
| `app/index.html` | The interface (German / English) |
| `app/rig_portalcam.json` | Camera layout of the PortalCam |
| `app/linsen_kalib.json` | Lens calibration of our Insta360 / drone camera |
| `tools/` | Helper scripts used during development (reading COLMAP, measuring the camera layout, EXIF, checks) |

## License

MIT, see [LICENSE](LICENSE).
