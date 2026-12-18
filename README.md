# HD Point Tool

Add XGRIDS **HD Enhancement** points to PortalCam / Lixel scans *after* the capture, so XGRIDS **LCC Studio** accepts extra photos – for example from a 360° drone flying up to a church vault the scanner could not resolve.

Built by [design4real](https://design4real.de). Not affiliated with or endorsed by XGRIDS.

## What it does
1. Loads a **copy** of a PortalCam raw-data folder (the original is never written to).
2. Shows the scanner's path and its camera images (from the developer data in COLMAP format, XGRIDS premium subscription).
3. Loads a 360° video (Insta360 `.insv` or `.mp4`) and finds the spot on the scan path where the 360° camera was, by comparing images (ORB features + RANSAC).
4. Cuts flat HD images (2400×1800, with focal-length EXIF) from the 360° video.
5. Writes a new HD point (`HDE_n`) into `control_points.csv` of the copy, plus its photo folder.

Then open XGRIDS LCC Studio → Generate Model → Single Model, select the copy as scan data, tick *HD Enhancement* and assign the HD image folder to the new point.

## Requirements
- Windows, Python 3.10+
- `pip install -r requirements.txt`

## Start
```
python app/server.py
```
Then open http://localhost:5191 (or double-click `app/HD-Punkt-Werkzeug starten.bat`). Everything runs locally; no data leaves the computer. The interface is in German and English.

## Notes
- Always work on a copy of the raw data. The tool refuses to write to folders it did not create as a working copy.
- `app/rig_portalcam.json` and `app/linsen_kalib.json` hold the camera calibration we measured on our devices; yours may differ (see `tools/rig_bestimmen.py`).
- Tested with PortalCam data and LCC Studio 2.7.0. Data formats may change with future XGRIDS releases.

## License
MIT – see [LICENSE](LICENSE).
