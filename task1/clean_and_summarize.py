import os
import sys
import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType
from pyspark.sql.window import Window

from shapely.geometry import Point, shape
from shapely.ops import unary_union

# Ensure Spark workers use this project's virtual environment
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "task1" / "data"
CACHE_DIR = ROOT / "task1" / "cache"

RAW_PARQUET = DATA_DIR / "raw_incidents.parquet"
BOUNDARY_FILE = CACHE_DIR / "chicago_boundaries.geojson"

OUTPUT_PARQUET = DATA_DIR / "neighbourhood_month.parquet"
SUMMARY_FILE = DATA_DIR / "t1_summary.txt"

# --------------------------------------------------
# CRIME CATEGORY MAPPING
# --------------------------------------------------

PERSONS = [
    "ASSAULT",
    "BATTERY",
    "CRIMINAL SEXUAL ASSAULT",
    "HOMICIDE",
    "HUMAN TRAFFICKING",
    "INTIMIDATION",
    "KIDNAPPING",
    "OFFENSE INVOLVING CHILDREN",
    "ROBBERY",
    "SEX OFFENSE",
    "STALKING",
]

PROPERTY = [
    "ARSON",
    "BURGLARY",
    "CRIMINAL DAMAGE",
    "CRIMINAL TRESPASS",
    "DECEPTIVE PRACTICE",
    "MOTOR VEHICLE THEFT",
    "THEFT",
]


# --------------------------------------------------
# VALIDATE INPUT FILES
# --------------------------------------------------

if not RAW_PARQUET.exists():
    raise FileNotFoundError(
        f"Raw Parquet dataset not found: {RAW_PARQUET}"
    )

if not BOUNDARY_FILE.exists():
    raise FileNotFoundError(
        f"Chicago boundary file not found: {BOUNDARY_FILE}"
    )


# --------------------------------------------------
# LOAD CHICAGO BOUNDARIES
# --------------------------------------------------

print("Loading Chicago community-area boundaries...")

with open(BOUNDARY_FILE, "r", encoding="utf-8") as f:
    geojson = json.load(f)

features = geojson.get("features", [])

if len(features) != 77:
    raise ValueError(
        f"Expected 77 community areas, found {len(features)}"
    )

polygons = [
    shape(feature["geometry"])
    for feature in features
    if feature.get("geometry")
]

chicago_boundary = unary_union(polygons)

print(f"Loaded {len(polygons)} boundary polygons.")


# --------------------------------------------------
# SPARK SESSION
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("Group19-Chicago-Cleaning")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# --------------------------------------------------
# GEOGRAPHIC VALIDATION FUNCTION
# --------------------------------------------------

def inside_chicago(latitude, longitude):
    if latitude is None or longitude is None:
        return False

    try:
        point = Point(float(longitude), float(latitude))
        return chicago_boundary.covers(point)
    except (ValueError, TypeError):
        return False


inside_chicago_udf = F.udf(
    inside_chicago,
    BooleanType()
)


# --------------------------------------------------
# LOAD RAW DATA
# --------------------------------------------------

print("\nReading raw incident Parquet...")

df = spark.read.parquet(str(RAW_PARQUET))

starting_count = df.count()

print(f"Starting records: {starting_count:,}")

cleaning_counts = []


def record_step(name, dataframe):
    count = dataframe.count()
    cleaning_counts.append((name, count))
    print(f"{name}: {count:,} records")
    return dataframe


# --------------------------------------------------
# STEP 1: REMOVE DUPLICATE REPORTS
# --------------------------------------------------

print("\nStep 1: Removing duplicate reports...")

df = df.dropDuplicates(["id"])

df = record_step(
    "After removing duplicate reports",
    df
)


# --------------------------------------------------
# STEP 2: REMOVE MISSING OR INVALID DATES
# --------------------------------------------------

print("\nStep 2: Validating dates...")

df = df.withColumn(
    "incident_timestamp",
    F.to_timestamp("date")
)

df = df.filter(
    F.col("incident_timestamp").isNotNull()
)

df = record_step(
    "After removing missing or invalid dates",
    df
)


# --------------------------------------------------
# STEP 3: VALIDATE NEIGHBOURHOOD AND COORDINATES
# --------------------------------------------------

print("\nStep 3: Validating neighbourhoods and coordinates...")

df = (
    df.withColumn(
        "latitude_num",
        F.col("latitude").cast("double")
    )
    .withColumn(
        "longitude_num",
        F.col("longitude").cast("double")
    )
)

df = df.filter(
    F.col("community_area").isNotNull()
    & (F.trim(F.col("community_area")) != "")
    & F.col("community_area").cast("int").between(1, 77)
    & F.col("latitude_num").isNotNull()
    & F.col("longitude_num").isNotNull()
    & F.col("latitude_num").between(-90, 90)
    & F.col("longitude_num").between(-180, 180)
)

df = record_step(
    "After removing missing neighbourhoods or invalid coordinates",
    df
)


# --------------------------------------------------
# STEP 4: KEEP INCIDENTS INSIDE CHICAGO
# --------------------------------------------------

print("\nStep 4: Checking Chicago geographic boundaries...")

df = df.withColumn(
    "inside_chicago",
    inside_chicago_udf(
        F.col("latitude_num"),
        F.col("longitude_num")
    )
)

df = df.filter(F.col("inside_chicago") == True)

df = record_step(
    "After keeping incidents inside Chicago",
    df
)


# --------------------------------------------------
# STEP 5: CLASSIFY INCIDENTS
# --------------------------------------------------

print("\nStep 5: Classifying incident types...")

df = df.withColumn(
    "crime_category",
    F.when(
        F.col("primary_type").isin(PERSONS),
        "crimes against persons"
    )
    .when(
        F.col("primary_type").isin(PROPERTY),
        "crimes against property"
    )
    .otherwise("other")
)

print("\nCategory totals:")

df.groupBy("crime_category").count().orderBy(
    "crime_category"
).show(truncate=False)


# --------------------------------------------------
# STEP 6: CREATE YEAR AND MONTH
# --------------------------------------------------

df = (
    df.withColumn(
        "year",
        F.year("incident_timestamp")
    )
    .withColumn(
        "month",
        F.month("incident_timestamp")
    )
)


# --------------------------------------------------
# STEP 7: SUMMARISE BY NEIGHBOURHOOD, YEAR, MONTH
# --------------------------------------------------

print("\nBuilding neighbourhood/month summary...")

summary = (
    df.groupBy(
        "community_area",
        "year",
        "month"
    )
    .agg(
        F.count("*").alias("total_incidents"),

        F.sum(
            F.when(
                F.col("crime_category") == "crimes against persons",
                1
            ).otherwise(0)
        ).alias("persons_incidents"),

        F.sum(
            F.when(
                F.col("crime_category") == "crimes against property",
                1
            ).otherwise(0)
        ).alias("property_incidents"),

        F.sum(
            F.when(
                F.col("crime_category") == "other",
                1
            ).otherwise(0)
        ).alias("other_incidents")
    )
)


# Find the three most common offence types in each
# neighbourhood/year/month group.

offence_counts = (
    df.groupBy(
        "community_area",
        "year",
        "month",
        "primary_type"
    )
    .count()
)

window = (
    Window.partitionBy(
        "community_area",
        "year",
        "month"
    )
    .orderBy(
        F.desc("count"),
        F.asc("primary_type")
    )
)

top_offences = (
    offence_counts
    .withColumn("rank", F.row_number().over(window))
    .filter(F.col("rank") <= 3)
    .groupBy(
        "community_area",
        "year",
        "month"
    )
    .agg(
        F.collect_list(
            F.struct(
                "rank",
                "primary_type",
                "count"
            )
        ).alias("top_offences")
    )
    .withColumn(
        "top_three_offence_types",
        F.expr(
            "transform(sort_array(top_offences), "
            "x -> concat(x.primary_type, ' (', "
            "cast(x.count as string), ')'))"
        )
    )
    .drop("top_offences")
)


summary = summary.join(
    top_offences,
    on=["community_area", "year", "month"],
    how="left"
)


# --------------------------------------------------
# STEP 8: SAVE FINAL PARQUET
# --------------------------------------------------

print("\nSaving neighbourhood/month Parquet...")

summary.write.mode("overwrite").parquet(
    str(OUTPUT_PARQUET)
)

summary_count = summary.count()

neighbourhood_count = df.select(
    "community_area"
).distinct().count()

date_range = df.agg(
    F.min("incident_timestamp").alias("earliest_date"),
    F.max("incident_timestamp").alias("latest_date")
).first()

# --------------------------------------------------
# STEP 9: WRITE CLEANING SUMMARY
# --------------------------------------------------

print("\nWriting Task 1 summary...")

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:

    f.write("GROUP 19 - CHICAGO\n")
    f.write("TASK 1: INCIDENT DATA PIPELINE\n")
    f.write("=" * 55 + "\n\n")

    f.write("CLEANING COUNTS\n")
    f.write("-" * 55 + "\n")

    f.write(f"Starting records: {starting_count:,}\n")

    previous_count = starting_count

    for name, current_count in cleaning_counts:
        removed = previous_count - current_count

        f.write(f"\n{name}\n")
        f.write(f"Remaining records: {current_count:,}\n")
        f.write(f"Records removed: {removed:,}\n")

        previous_count = current_count

    f.write("\nFINAL DATASET\n")
    f.write("-" * 55 + "\n")

    f.write(f"Final incident records: {df.count():,}\n")
    f.write(f"Neighbourhoods: {neighbourhood_count}\n")
    f.write(f"Summary rows: {summary_count:,}\n")

    f.write(
        f"Earliest incident: {date_range['earliest_date']}\n"
    )
    f.write(
        f"Latest incident: {date_range['latest_date']}\n"
    )

    f.write("\nCRIME CATEGORY MAPPING\n")
    f.write("-" * 55 + "\n")

    f.write(
        "Crimes against persons: "
        + ", ".join(PERSONS) + "\n\n"
    )

    f.write(
        "Crimes against property: "
        + ", ".join(PROPERTY) + "\n\n"
    )

    f.write(
        "Other: All remaining primary_type values.\n"
    )

print("\nTASK 1 CLEANING COMPLETE")
print(f"Final Parquet: {OUTPUT_PARQUET}")
print(f"Summary: {SUMMARY_FILE}")

spark.stop()
