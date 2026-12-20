import csv
from pathlib import Path
import numpy as np


class CSVDataset:
    def __init__(self, file_path, target_column=None):
        self.file_path = Path(file_path)
        self.target_column = target_column
        self.feature_names = []

    def load(self):
        if not self.file_path.exists():
            raise FileNotFoundError(self.file_path)

        with self.file_path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("CSV file must contain column headers.")

            columns = reader.fieldnames

            if self.target_column and self.target_column not in columns:
                raise ValueError("Target column not found.")

            self.feature_names = [
                col for col in columns if col != self.target_column
            ]

            if not self.feature_names:
                raise ValueError("Dataset must contain at least one feature.")

            rows = list(reader)

        if not rows:
            raise ValueError("CSV dataset is empty.")

        X = []
        y = []

        for row in rows:
            feature_row = []

            for column in self.feature_names:
                value = row[column].strip()

                if value == "":
                    feature_row.append(np.nan)
                else:
                    try:
                        feature_row.append(float(value))
                    except ValueError:
                        raise ValueError(
                            f"Non-numeric value found in column '{column}'."
                        )

            X.append(feature_row)

            if self.target_column:
                target_value = row[self.target_column].strip()

                if target_value == "":
                    raise ValueError("Target column contains missing values.")

                try:
                    y.append(float(target_value))
                except ValueError:
                    raise ValueError("Target column must be numeric.")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float) if self.target_column else None

        return X, y