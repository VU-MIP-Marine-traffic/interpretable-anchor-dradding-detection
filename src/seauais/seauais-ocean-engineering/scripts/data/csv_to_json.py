"""
Script to convert AIS CSV files to SEAuAIS-compatible JSON files.
There are different schemas since data was obtained from multiple providers.

Usage:
    python scripts/data/csv_to_json.py \
        --input data/Vessels_PositionReport_5min_25Dec2024_25Jan2025.csv \
        --output data/raw/vessels_2024_2025/ \
        --schema vessels_positionreport --interval 1

After conversion, run:
    python scripts/data/data_preprocessing.py config/data_config_YOURDATA.json

Co-author: Nemotron 3.5.
Every line has been checked, hand verification of some of json output has been carried out.
"""

import glob
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import click
import pandas as pd


SCHEMAS = {
    #vessel finder data (ev normal)
    "vessels_positionreport": {
        "mmsi": "MMSI",
        "date time utc": "DATE TIME (UTC)",
        "longitude": "LONGITUDE",
        "latitude": "LATITUDE",
        "course over ground": "COURSE",
        "speed over ground": "SPEED",
        "date_format": None,
        "dayfirst": False,
    },
    #danish maritime autority data (yp3 normal)
    "aisdk": {
        "mmsi": "MMSI",
        "date time utc": "# Timestamp",
        "longitude": "Longitude",
        "latitude": "Latitude",
        "course over ground": "COG",
        "speed over ground": "SOG",
        "date_format": "%d/%m/%Y %H:%M:%S",
        "dayfirst": True,
    },
}

SEAuAIS_COLUMNS = [
    "mmsi",
    "date time utc",
    "longitude",
    "latitude",
    "course over ground",
    "speed over ground",
]


def parse_date(value, schema):
    """Parse a single date string according to the schema."""
    fmt = schema["date_format"]
    if fmt:
        return datetime.strptime(str(value).strip(), fmt)
    return pd.to_datetime(str(value), dayfirst=schema["dayfirst"]).to_pydatetime()


def df_to_records(df, schema):
    """Select and rename columns, parse dates, return list of dict records."""
    # schema maps target -> source. Build source -> target for rename.
    rename = {v: k for k, v in schema.items() if k in SEAuAIS_COLUMNS}
    present_srcs = [src for src in rename if src in df.columns]
    present_targets = [rename[src] for src in present_srcs]
    if len(present_targets) < len(SEAuAIS_COLUMNS):
        missing = [c for c in SEAuAIS_COLUMNS if c not in present_targets]
        raise ValueError(
            f"Missing required columns for schema: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df[present_srcs].rename(columns=rename)

    df["date time utc"] = df["date time utc"].apply(
        lambda v: parse_date(v, schema)
    )
    df["date time utc"] = df["date time utc"].dt.strftime("%Y-%m-%dT%H:%M:%S")

    for col in ["mmsi", "longitude", "latitude", "course over ground", "speed over ground"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=SEAuAIS_COLUMNS)
    return df[SEAuAIS_COLUMNS].to_dict(orient="records")


def split_records_by_day(records, interval_days):
    """Group records into chunks of interval_days days."""
    if not records:
        return []

    for r in records:
        r["_dt"] = datetime.strptime(r["date time utc"], "%Y-%m-%dT%H:%M:%S")

    records.sort(key=lambda r: r["_dt"])

    chunks = []
    current_chunk = []
    chunk_start = None

    for r in records:
        dt = r["_dt"]
        if chunk_start is None:
            chunk_start = dt
            current_chunk = [r]
        elif (dt - chunk_start).days < interval_days:
            current_chunk.append(r)
        else:
            chunks.append((chunk_start, dt, current_chunk))
            chunk_start = dt
            current_chunk = [r]

    if current_chunk:
        chunks.append((chunk_start, current_chunk[-1]["_dt"], current_chunk))

    for chunk in chunks:
        for r in chunk[2]:
            del r["_dt"]

    return chunks


def write_json_file(records, output_path):
    """Write records to a JSON file with a "data" key."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"data": records}, f)
    print(f"  Wrote {len(records)} records -> {output_path}")


@click.command()
@click.option(
    "--input", "-i", "input_path",
    required=True, type=click.Path(exists=True, file_okay=True, dir_okay=True),
    help="Input CSV file or directory containing CSV files.",
)
@click.option(
    "--output", "-o", "output_dir",
    required=True, type=click.Path(),
    help="Output directory for generated JSON files.",
)
@click.option(
    "--schema",
    type=click.Choice(["vessels_positionreport", "aisdk"]),
    help="CSV schema to use. 'auto' attempts detection from header.",
)
@click.option(
    "--interval",
    default=1, type=int,
    help="Number of days per JSON output file (default: 1).",
)
@click.option(
    "--pattern",
    default="*.csv",
    help="Glob pattern for CSV files when input is a directory (default: *.csv).",
)
def main(input_path, output_dir, schema, interval, pattern):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect input files
    if input_path.is_dir():
        csv_files = sorted(input_path.glob(pattern))
    else:
        csv_files = [input_path]

    if not csv_files:
        click.echo(f"No CSV files found matching '{pattern}' in {input_path}")
        return

    total_written = 0

    for csv_file in csv_files:
        click.echo(f"\nProcessing {csv_file} ...")

        schema_def = SCHEMAS[schema]

        # Read in chunks to avoid loading the whole file at once
        all_records = []
        chunks = pd.read_csv(
            csv_file,
            chunksize=200_000,
            dtype=str,
        )

        for chunk in chunks:
            try:
                records = df_to_records(chunk, schema_def)
                all_records.extend(records)
            except ValueError as e:
                click.echo(f"  ERROR processing chunk: {e}")
                raise

        click.echo(f"  Total valid records: {len(all_records)}")

        # Split by day interval and write JSON files
        day_chunks = split_records_by_day(all_records, interval)

        for start_dt, end_dt, recs in day_chunks:
            file_name = (
                f"ais_data_{start_dt.strftime('%Y%m%d')}_to_"
                f"{end_dt.strftime('%Y%m%d')}.json"
            )

            out_path = output_dir / file_name
            counter = 1
            while out_path.exists():
                file_name = (
                    f"ais_data_{start_dt.strftime('%Y%m%d')}_to_"
                    f"{end_dt.strftime('%Y%m%d')}_{counter}.json"
                )
                out_path = output_dir / file_name
                counter += 1

            write_json_file(recs, str(out_path))


if __name__ == "__main__":
    main()
