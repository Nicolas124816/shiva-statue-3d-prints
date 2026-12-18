# Shiva Statue 3D Prints

3D-printable statue models for a Bambu Lab P1S: the Shiva & Shakti sculpture made
print-ready at 5 cm and 20 cm, plus an original seated Shiva statue built from a photo.

## What's here

### Shiva & Shakti sculpture (start here)

| File | What it is |
| --- | --- |
| `Shiva_Shakti_5cm_lowsupport.3mf` | **Recommended 5 cm print.** Bambu Studio project, ready to slice: P1S, 0.08 mm layers, orange PLA, slim tree supports that are easier to remove. |
| `Shiva_Shakti_5cm_lowsupport.stl` | The model inside that project: hair-curl tips and droopy prong ends trimmed so it needs about half the support. |
| `Shiva_Shakti_5cm_print.stl` | Earlier 5 cm version (thin spots thickened to at least about 1.2 mm). Needs many more supports. |
| `Shiva_Shakti_5cm_print.3mf` | Bambu Studio project for the earlier 5 cm version. |
| `Shiva_Shakti_20cm_print.stl` | 20 cm tall version (about 152 × 130 × 200 mm), watertight. |
| `Shiva_Shakti_5cm_preview.png`, `Shiva_Shakti_20cm_preview.png`, `Shiva_Shakti_5cm_thickened_closeup.png` | Rendered preview images. |

### Original seated Shiva statue (made from a photo)

| File | What it is |
| --- | --- |
| `shiva_statue_5cm.stl`, `shiva_statue_20cm.stl` | Refined statue at 5 cm and 20 cm tall. |
| `seated_statue_145mm.stl` | First rough version, 145 mm tall. |
| `preview_5cm.png`, `preview_20cm.png`, `preview_20cm_closeup.png`, `statue_preview*.png` | Rendered preview images. |
| `statue_model.py`, `statue_model_v2.py` | Python scripts that generated these models. |

## How to view the models on a Mac

### Quickest: look at the preview images
Double-click any `.png` file to open it in Preview, or select it in Finder and press
the **Space bar** for a Quick Look.

### Rotate the 3D model: Bambu Studio (already installed)
- **`.3mf` files:** double-click to open in Bambu Studio. If a different app opens,
  right-click the file and choose **Open With → BambuStudio**.
- **`.stl` files:** open Bambu Studio and use **File → Import → Import 3MF/STL/STEP/SVG/OBJ…**,
  or drag the file onto the Bambu Studio window.
- In the 3D view: **left-drag** to rotate, **right-drag** (or two-finger drag) to pan,
  **scroll** to zoom. The small cube in the bottom-left corner jumps to front, top and
  side views.

### Quick Look on an STL (may be slow)
Selecting an `.stl` in Finder and pressing **Space** can show a 3D preview on recent
versions of macOS, but these files are large (20–100 MB), so it may take a while or
show nothing. Bambu Studio is the reliable option.

## How to print (5 cm, orange PLA)

1. Double-click `Shiva_Shakti_5cm_lowsupport.3mf`.
2. Click **Slice plate** (top right).
3. Click **Print plate**, check that filament 1 maps to the orange PLA slot in the AMS
   (A2), then click **Send**.

About 1 h 40 min and roughly 9 g of PLA. Remove supports gently with flush cutters,
especially around the raised arm, the trident and the hair.

## Notes

- The Shiva & Shakti sculpture is based on a downloaded model
  (`Shiva_and_Shakti_Sculpture_3D.stl`). Check its license before sharing these
  files publicly.
- The largest file (`Shiva_Shakti_20cm_print.stl`, about 98 MB) is just under GitHub's
  100 MB per-file limit. If you push this repo to GitHub you'll get a size warning,
  but it will upload.
