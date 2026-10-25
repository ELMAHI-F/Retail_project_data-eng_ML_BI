import os
import pathlib
import pandas as pd
from sqlalchemy import create_engine, text

host = os.getenv("WAREHOUSE_HOST", "localhost")
port = os.getenv("WAREHOUSE_PORT", "5433")
engine = create_engine(f"postgresql+psycopg2://retail:retail@{host}:{port}/retail")
RAW = pathlib.Path(os.getenv("RAW_DIR", "data/raw"))
SKIP = {"geolocation"}  # about 1M rows, not needed for the star schema

with engine.begin() as c:
    c.execute(text("create schema if not exists raw"))

for f in sorted(RAW.glob("*.csv")):
    name = f.stem.replace("olist_", "").replace("_dataset", "")
    if name in SKIP:
        continue
    df = pd.read_csv(f)
    for col in df.columns:
        if col.endswith(("_date", "_timestamp")):
            df[col] = pd.to_datetime(df[col], errors="coerce")
    df.to_sql(name, engine, schema="raw", if_exists="replace",
              index=False, chunksize=10000)
    print(f"raw.{name}: {len(df)} rows")