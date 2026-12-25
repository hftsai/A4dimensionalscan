# A4SCAN

When the user supplies photos of an object on an A4SCAN sheet:

1. Run `uv run a4scan.py <photos>` (options in README.md). Never estimate dimensions by eye.
2. Open every `check_N.jpg`. Green (base) and red (top) outlines must hug the object in all photos. If not, fix the cause (`--threshold`, `--fill-holes`, other sheet, better photos) before reporting numbers.
3. Report the dimensions, `height_source`, `prism_match` and every warning. Ask whether the printed 0-100 ruler was checked, unless `--ruler` was given.
4. `object.step` is a straight extrusion. If `prism_match` < 0.95, or the photos show steps, chamfers, curved sides or blind holes, write a CadQuery model for the part using the measured values, and ask the user for caliper readings of anything the photos cannot show. Say which dimensions are measured and which are assumed.
5. Every STEP gets a Chinese `.txt` description beside it. `a4scan.py` writes `description.txt` itself; a custom CadQuery script must write its own from the model parameters (see `pen/pen_model.py`), including accuracy, print-scale status, and estimated or missing features.

Pasted chat images are often downscaled and lose EXIF; ask for the original files when accuracy matters.

After changing `layout.py` or `a4scan.py`: `uv run make_sheet.py`, then `uv run test_synthetic.py` (about a minute).
