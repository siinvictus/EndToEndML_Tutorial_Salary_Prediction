
"""Export fictional demo records for model training.

Never commit exports containing real HR data to GitHub.
"""

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "exports" / "training_data.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export employee records as a CSV or Excel training dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output .csv or .xlsx file (default: {DEFAULT_OUTPUT})",
    )
    return parser


def write_training_data(data: pd.DataFrame, output_path: Path) -> Path:
    extension = output_path.suffix.lower()
    if extension not in {".csv", ".xlsx"}:
        raise ValueError("Output file must have a .csv or .xlsx extension.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if extension == ".csv":
        data.to_csv(output_path, index=False)
    else:
        data.to_excel(output_path, index=False, sheet_name="Data")
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    from app.database.connection import SessionLocal
    from app.services.training_data_service import (
        NoTrainingRecordsError,
        get_training_dataframe,
    )

    try:
        with SessionLocal() as db:
            data = get_training_dataframe(db)
    except NoTrainingRecordsError as error:
        parser.error(str(error))

    try:
        output_path = write_training_data(data, args.output)
    except ValueError as error:
        parser.error(str(error))
    print(f"Exported {len(data)} training records to {output_path}")


if __name__ == "__main__":
    main()
