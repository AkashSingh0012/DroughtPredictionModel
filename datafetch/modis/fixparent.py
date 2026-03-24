from pathlib import Path

path = Path(r"D:\DroughtPrediction\DroughtPredictionModel\datafetch\modis\modis_ndvi_fetch.py")
c = path.read_text(encoding="utf-8")

# modis_ndvi_fetch.py is at:
# DroughtPredictionModel/datafetch/modis/modis_ndvi_fetch.py
# parents[0]=modis  parents[1]=datafetch  parents[2]=DroughtPredictionModel
c = c.replace(
    "PROJECT_ROOT = _HERE.parents[2]",
    "PROJECT_ROOT = _HERE.parents[2]   # DroughtPredictionModel/"
)

# Verify the path resolves correctly
import sys
sys.path.insert(0, str(Path(r"D:\DroughtPrediction\DroughtPredictionModel")))
here = Path(r"D:\DroughtPrediction\DroughtPredictionModel\datafetch\modis")
root = here.parents[2]
print(f"parents[2] resolves to: {root}")
expected = Path(r"D:\DroughtPrediction\DroughtPredictionModel")
if root == expected:
    print("Correct!")
else:
    print(f"WRONG — expected {expected}")
    # Need parents[1] instead
    root = here.parents[1]
    print(f"parents[1] resolves to: {root}")
    if root == expected:
        c = c.replace("_HERE.parents[2]", "_HERE.parents[1]")
        print("Fixed to parents[1]")

path.write_text(c, encoding="utf-8")
print("Done")