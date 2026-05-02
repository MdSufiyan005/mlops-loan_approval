from pathlib import Path

import kagglehub
import pandas as pd


def main() -> None:
    dataset_path = kagglehub.dataset_download("architsharma01/loan-approval-prediction-dataset")
    source_csv = Path(dataset_path) / "loan_approval_dataset.csv"

    target_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_csv = target_dir / "loan_approval_dataset.csv"

    df = pd.read_csv(source_csv)
    df.to_csv(target_csv, index=False)
    print(f"Saved dataset to {target_csv}")


if __name__ == "__main__":
    main()
