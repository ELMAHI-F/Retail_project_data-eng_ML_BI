#!/usr/bin/env bash
set -e
python ingest.py
cd dbt_project && dbt run && dbt test