#!/usr/bin/env python3
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, broadcast, udf, to_timestamp
from pyspark.sql.types import DoubleType
import time

DATA_PATH = "/home/sam/nyc_data/*.parquet"
LOOKUP_PATH = "/home/sam/lookup_data/lookup.parquet"
OUTPUT_PATH = "/home/sam/nyc_output_spark_final"

def compute_speed(distance, pickup_ts, dropoff_ts):
    if distance is None or pickup_ts is None or dropoff_ts is None:
        return None
    try:
        duration_sec = (dropoff_ts - pickup_ts).total_seconds()
        if duration_sec <= 0:
            return None
        return distance / (duration_sec / 3600.0)
    except:
        return None

def main():
    print("="*60)
    print("SPARK: NYC Taxi Data Cleaning Pipeline")
    print("="*60)

    spark = SparkSession.builder \
        .appName("NYC_Taxi_Spark") \
        .master("local[2]") \
        .config("spark.sql.adaptive.enabled", "true") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    total_start = time.time()

    print("[1/5] Loading data (only needed columns)...")
    # Select only the columns we actually need – avoids passenger_count type mismatch
    trip = spark.read.parquet(DATA_PATH).select(
        "PULocationID", "DOLocationID", "trip_distance",
        "tpep_pickup_datetime", "tpep_dropoff_datetime"
    )
    lookup = spark.read.parquet(LOOKUP_PATH)
    print(f"  Trip records: {trip.count():,}, Lookup: {lookup.count():,}")

    print("[2/5] Cleansing...")
    cleaned = trip.filter(
        col("PULocationID").isNotNull() &
        col("DOLocationID").isNotNull() &
        col("trip_distance").isNotNull()
    ).dropDuplicates(["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"])
    cleaned = cleaned.withColumn("pickup_ts", to_timestamp("tpep_pickup_datetime")) \
                     .withColumn("dropoff_ts", to_timestamp("tpep_dropoff_datetime")) \
                     .drop("tpep_pickup_datetime", "tpep_dropoff_datetime")
    cleaned.cache()
    print(f"  After cleansing: {cleaned.count():,}")

    print("[3/5] Joining...")
    joined = cleaned.join(broadcast(lookup), cleaned.PULocationID == lookup.location_id, "left")

    print("[4/5] Computing speed UDF...")
    udf_start = time.time()
    speed_udf = udf(compute_speed, DoubleType())
    final = joined.withColumn("avg_speed_mph",
                              speed_udf(col("trip_distance"), col("pickup_ts"), col("dropoff_ts")))
    final.count()
    print(f"  UDF time: {time.time() - udf_start:.2f}s")

    print("[5/5] Writing...")
    final.write.mode("overwrite").parquet(OUTPUT_PATH)

    total_time = time.time() - total_start
    print(f"\nSPARK: Total execution time: {total_time:.2f} seconds")

    cleaned.unpersist()
    spark.stop()

if __name__ == "__main__":
    main()
