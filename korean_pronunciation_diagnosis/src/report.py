import os
import pandas as pd


def save_analysis_csv(df: pd.DataFrame, path: str):
    """
    Save analysis dataframe to CSV.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path
