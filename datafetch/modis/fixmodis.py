from pathlib import Path

path = Path(r"D:\DroughtPrediction\DroughtPredictionModel\datafetch\modis\modis_ndvi_fetch.py")
c = path.read_text(encoding="utf-8")

# Fix: earthaccess bounding_box expects (South, West, North, East)
# India: South=5, West=65, North=35, East=98
c = c.replace(
    "INDIA_BBOX   = (5, 65, 35, 98)",
    "INDIA_BBOX   = (5, 65, 35, 98)   # (South, West, North, East) — correct order"
)

# The actual bug: bounding_box in earthaccess.search_data uses (W, S, E, N)
# so we need to reorder when calling search_data
c = c.replace(
    "        bounding_box  = INDIA_BBOX,",
    "        bounding_box  = (INDIA_BBOX[1], INDIA_BBOX[0], INDIA_BBOX[3], INDIA_BBOX[2]),  # (W, S, E, N)"
)

path.write_text(c, encoding="utf-8")
print("Fixed. Verify:")
for line in c.split("\n"):
    if "bounding_box" in line or "INDIA_BBOX" in line:
        print(" ", line.strip())