import duckdb, pathlib

con = duckdb.connect("warehouse.duckdb")
con.execute("create schema if not exists raw")

for f in pathlib.Path("data/raw").glob("*.csv"):
    name = f.stem.replace("olist_", "").replace("_dataset", "")
    con.execute(
        f"create or replace table raw.{name} as "
        f"select * from read_csv_auto('{f.as_posix()}')"
    )
    n = con.execute(f"select count(*) from raw.{name}").fetchone()[0]
    print(f"{name}: {n} rows")
    