import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa;

"""
raw contains: 
    [
    'Event', 'Site', 'White', 'Black', 'Result', 'WhiteTitle', 'BlackTitle',
    'WhiteElo', 'BlackElo', 'WhiteRatingDiff', 'BlackRatingDiff', 'UTCDate',
    'UTCTime', 'ECO', 'Opening', 'Termination', 'TimeControl', 'movetext'
    ]
"""

RAW_DATA_PATH: str = "data/games_raw.parquet"

def clean():
    table: pd.DataFrame = pd.read_parquet(RAW_DATA_PATH)
    table = table.drop(["White", "Black", "UTCDate", "UTCTime"], axis="columns")
    print(f"keys: {table.keys()}")
    print(f"len: {len(table)}")
    print(table.head())

if __name__ == "__main__":
    clean()