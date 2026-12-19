"""
Create df_ships.json for SEAuAIS preprocessing from AIS CSV files.
SEAuAIS preproc_func() requires df_ships.json alongside formatted_trajectories.pkl.
This script supports schema from VesselFinder and from Danish Maritime Authority.

Usage:
    python scripts/data/create_df_ships.py \
        --input data/Vessels_PositionReport_5min_25Dec2024_25Jan2025.csv \
        --output data/processed/VesselReport/df_ships.json \
        --schema vessels_positionreport
"""

import json
import os
from collections import Counter
from pathlib import Path

import click
import pandas as pd

#  Provide commands to: 1) run the preprocessing on EV dataset, 2) train a model on the EV dataset, 3)

AIS_TYPE_MAP = {
    70: "Cargo",
    71: "Cargo, Hazardous category A",
    72: "Cargo, Hazardous category B",
    73: "Cargo, Hazardous category C",
    74: "Cargo, Hazardous category D",
    75: "Cargo",
    76: "Cargo",
    77: "Cargo",
    78: "Cargo",
    79: "Cargo"
}

SEAuAIS_DEFAULT_TYPE = "Other"

SCHEMAS = {
    "vessels_positionreport": {
        "mmsi": "MMSI",
        "ship_type": "AISTYPE",
        "type_is_numeric": True,
    },
    "aisdk": {
        "mmsi": "MMSI",
        "ship_type": "Ship type",
        "type_is_numeric": False,
    },
}

SEAuAIS_COLUMNS = ["mmsi", "General Type"]


def normalize_ship_type(raw_type, schema_def):
    """Convert raw ship type value to a SEAuAIS category string."""

    type_is_numeric = schema_def["type_is_numeric"]
    if type_is_numeric:
        code = int(float(str(raw_type).strip()))
    else:
        return str(raw_type).strip().capitalize() or SEAuAIS_DEFAULT_TYPE

    return AIS_TYPE_MAP.get(code, SEAuAIS_DEFAULT_TYPE)


def extract_ships_from_chunk(df, schema_def):
    """Extract mmsi -> General Type mappings from a dataframe chunk."""
    mmsi_col = schema_def["mmsi"]
    type_col = schema_def["ship_type"]

    if mmsi_col not in df.columns:
        raise ValueError(
            f"Missing required column '{mmsi_col}' for schema. "
            f"Found columns: {list(df.columns)}"
        )

    if type_col not in df.columns:
        raise ValueError(
            f"Missing required column '{type_col}' for schema. "
            f"Found columns: {list(df.columns)}"
        )

    df_sub = df[[mmsi_col, type_col]].copy()
    df_sub["mmsi"] = pd.to_numeric(df_sub[mmsi_col], errors="coerce")
    df_sub["General Type"] = df_sub[type_col].apply(
        lambda v: normalize_ship_type(v, schema_def)
    )
    df_sub = df_sub.dropna(subset=["mmsi", "General Type"])
    df_sub["mmsi"] = df_sub["mmsi"].astype(int)

    grouped = df_sub.groupby(["mmsi", "General Type"]).size().reset_index(name="count")
    best = grouped.loc[grouped.groupby("mmsi")["count"].idxmax()]
    return best[["mmsi", "General Type"]].to_dict(orient="records")


def write_df_ships_json(records, output_path):
    """Write the ship list to df_ships.json."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(records, f, indent=2)
    click.echo(f"  Wrote {len(records)} ships -> {output_path}")


@click.command()
@click.option(
    "--input", "-i", "input_paths",
    required=True, type=click.Path(exists=True, file_okay=True, dir_okay=True),
    multiple=True,
    help="Input CSV file or directory containing CSV files. Can be repeated.",
)
@click.option(
    "--output", "-o", "output_path",
    required=True, type=click.Path(),
    help="Output path for df_ships.json.",
)
@click.option(
    "--schema",
    type=click.Choice(["auto", "vessels_positionreport", "aisdk"]),
    default="auto",
    help="CSV schema to use. 'auto' attempts detection from header.",
)
@click.option(
    "--pattern",
    default="*.csv",
    help="Glob pattern for CSV files when input is a directory (default: *.csv).",
)
def main(input_paths, output_path, schema, pattern):
    output_path = Path(output_path)

    # Collect input files from all provided paths
    csv_files = []
    for p in input_paths:
        p = Path(p)
        if p.is_dir():
            csv_files.extend(sorted(p.glob(pattern)))
        else:
            csv_files.append(p)

    csv_files = sorted(set(csv_files))

    if not csv_files:
        click.echo(f"No CSV files found matching '{pattern}'")
        return

    type_counter_global = Counter()
    all_ships = {}

    for csv_file in csv_files:
        click.echo(f"\nProcessing {csv_file} ...")

        # Read header only to detect schema
        header_df = pd.read_csv(csv_file, nrows=0)
        columns = list(header_df.columns)

        chosen_schema = schema
        if chosen_schema == "auto":
            col_set = set(columns)
            if "MMSI" in col_set and "Ship type" in col_set:
                chosen_schema = "aisdk"
            elif "MMSI" in col_set and "AISTYPE" in col_set:
                chosen_schema = "vessels_positionreport"
            else:
                click.echo(
                    f"  SKIP: Could not auto-detect schema for {csv_file.name}. "
                    f"Columns: {columns}"
                )
                continue
            click.echo(f"  Detected schema: {chosen_schema}")

        schema_def = SCHEMAS[chosen_schema]
        chunks = pd.read_csv(csv_file, chunksize=200_000, dtype=str)

        for chunk in chunks:
            try:
                records = extract_ships_from_chunk(chunk, schema_def)
                for rec in records:
                    mmsi = rec["mmsi"]
                    gtype = rec["General Type"]
                    type_counter_global[(mmsi, gtype)] += 1
                    if mmsi not in all_ships:
                        all_ships[mmsi] = gtype
            except ValueError as e:
                click.echo(f"  ERROR processing chunk: {e}")
                raise

    final_ships = []
    for mmsi in all_ships:
        candidates = [
            (gtype, cnt) for (m, gtype), cnt in type_counter_global.items() if m == mmsi
        ]
        if candidates:
            best_type = max(candidates, key=lambda x: x[1])[0]
        else:
            best_type = all_ships[mmsi]
        final_ships.append({"mmsi": mmsi, "General Type": best_type})

    final_ships.sort(key=lambda x: x["mmsi"])

    click.echo(f"\nTotal unique ships: {len(final_ships)}")
    write_df_ships_json(final_ships, str(output_path))
    click.echo(f"Output: {output_path.resolve()}")


if __name__ == "__main__":
    main()
