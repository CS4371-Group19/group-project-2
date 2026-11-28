
import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import min, max, count

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "task1" / "cache"
DATA_DIR = ROOT / "task1" / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

JSONL_FILE = DATA_DIR / "chicago_incidents.jsonl"
OUTPUT_DIR = DATA_DIR / "raw_incidents.parquet"

# Only select actual API response files.
# Exclude metadata files ending in .meta.json.
json_files = sorted(
    [
        f for f in CACHE_DIR.glob("incidents_*.json")
        if not f.name.endswith(".meta.json")
    ],
    key=lambda f: int(f.stem.split("_")[1])
)

if not json_files:
    raise FileNotFoundError("No incident JSON files found.")

print(f"Found {len(json_files)} actual API batches.")

# Combine cached JSON arrays into one JSON Lines file.
print("Combining cached records...")

total = 0

with open(JSONL_FILE, "w", encoding="utf-8") as output:

    for file in json_files:

        print(f"Processing {file.name}...")

        with open(file, "r", encoding="utf-8") as source:
            records = json.load(source)

        for record in records:
            output.write(json.dumps(record) + "\n")
            total += 1

print(f"Combined records: {total:,}")

# Start Spark
spark = (
    SparkSession.builder
    .appName("Group19-Chicago-Raw-Data")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("Reading JSON Lines with Spark...")

df = spark.read.json(str(JSONL_FILE))

print("Counting records...")

actual_count = df.count()

print(f"Spark record count: {actual_count:,}")

print("Checking date range...")

df.select(
    count("*").alias("records"),
    min("date").alias("earliest_date"),
    max("date").alias("latest_date")
).show(truncate=False)

if actual_count != total:
    raise ValueError(
        f"Record mismatch: Python={total}, Spark={actual_count}"
    )

print("Saving raw Parquet...")

df.write.mode("overwrite").parquet(str(OUTPUT_DIR))

print("\nRAW PARQUET CREATED SUCCESSFULLY")
print(f"Records: {actual_count:,}")
print(f"Output: {OUTPUT_DIR}")

spark.stop()
