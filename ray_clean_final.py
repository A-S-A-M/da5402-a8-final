#!/usr/bin/env python3
import ray
import time
import pandas as pd
import numpy as np
from ray.data import read_parquet

ray.init(ignore_reinit_error=True)

DATA_PATH = "/home/sam/nyc_data/"
LOOKUP_PATH = "/home/sam/lookup_data/lookup.parquet"
OUTPUT_PATH = "/home/sam/nyc_output_ray_final"

def process_batch(lookup_zone, lookup_borough):
    def fn(batch: pd.DataFrame):
        batch = batch.dropna(subset=["PULocationID", "DOLocationID", "trip_distance"])
        batch = batch.drop_duplicates(subset=["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance"])
        batch['Zone'] = batch['PULocationID'].map(lookup_zone)
        batch['Borough'] = batch['PULocationID'].map(lookup_borough)
        pickup = pd.to_datetime(batch["tpep_pickup_datetime"])
        dropoff = pd.to_datetime(batch["tpep_dropoff_datetime"])
        duration_h = (dropoff - pickup).dt.total_seconds() / 3600
        speed = batch["trip_distance"] / duration_h
        speed[(duration_h <= 0) | speed.isna() | np.isinf(speed)] = None
        batch["avg_speed_mph"] = speed
        return batch.drop(columns=["tpep_pickup_datetime", "tpep_dropoff_datetime"])
    return fn

start = time.time()
trip_ds = read_parquet(DATA_PATH)
print(f"Trip rows: {trip_ds.count():,}")

lookup_df = read_parquet(LOOKUP_PATH).to_pandas()
zone_map = dict(zip(lookup_df['location_id'], lookup_df['Zone']))
borough_map = dict(zip(lookup_df['location_id'], lookup_df['Borough']))

final_ds = trip_ds.map_batches(process_batch(zone_map, borough_map), batch_format="pandas")
final_ds.write_parquet(OUTPUT_PATH)
print(f"Ray time: {time.time() - start:.2f} seconds")
ray.shutdown()
