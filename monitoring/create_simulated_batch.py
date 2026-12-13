
from pathlib import Path
import argparse

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed" / "creditcard_processed.csv"
)

OUTPUT_DIR = ROOT / "monitoring" / "incoming"

REFERENCE_FRACTION = 0.80
BATCH_SIZE = 10_000

SELECTED_FEATURES = [
    f"V{i}" for i in range(1, 21)
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch",
        required=True,
        help="Batch name, e.g. batch_008_simulated"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=43
    )

    parser.add_argument(
        "--shift",
        type=float,
        default=1.5
    )

    args = parser.parse_args()

    if not args.batch.replace("_", "").isalnum():
        raise ValueError("Invalid batch name.")

    df = pd.read_csv(DATA_PATH)

    df = df.sort_values("Time").reset_index(drop=True)

    features = df.drop(columns=["Class"])

    split_index = int(
        len(features) * REFERENCE_FRACTION
    )

    reference = features.iloc[:split_index].copy()

    simulated_batch = reference.sample(
        n=BATCH_SIZE,
        replace=False,
        random_state=args.seed
    ).copy()

    for column in SELECTED_FEATURES:

        std = reference[column].std()

        simulated_batch[column] += args.shift * std

    simulated_batch = simulated_batch.sort_values(
        "Time"
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / f"{args.batch}.csv"
    )

    if output_path.exists():
        raise FileExistsError(
            f"File already exists: {output_path}"
        )

    simulated_batch.to_csv(
        output_path,
        index=False
    )

    print("=" * 50)
    print("SIMULATED BATCH CREATED")
    print("=" * 50)
    print(f"Batch: {args.batch}")
    print(f"Rows: {len(simulated_batch)}")
    print(f"Features: {len(simulated_batch.columns)}")
    print(f"Random seed: {args.seed}")
    print(f"Shift: {args.shift} standard deviations")
    print(f"Output: {output_path}")
    print("\nIMPORTANT: Simulated historical data.")


if __name__ == "__main__":
    main()
