import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa;
from datasets import IterableDataset, load_dataset;
from itertools import islice
from collections.abc import Iterator
from hf_token import TOKEN # file with just TOKEN="your hf token" (free to make)

"""
link to data: https://huggingface.co/datasets/Lichess/standard-chess-games

info:
    - each file/shard of the dataset per year and month has roughly 1_300_000 to 1_400_000 rows.
    - for instance year 2025, month 1 has 72 equally sized 'shards' so 1.3m * 72 games of chess for jan 2025.

data seems to be in time order so ive done my best attempt to "uniformly sample" by making use of the shards so 
we dont have a dataset of games played at the same time, but having a streamed iterator, and hundreds of
millions of rows makes that task surprisingly hard
"""

MONTH, YEAR = 1, 2025

WRITE_PATH: str = "data/test_raw.parquet"

def get_data_iterator() -> IterableDataset:
    return load_dataset(
        "Lichess/standard-chess-games",
        split = "train",
        streaming = True,
        data_files= f"data/year={YEAR}/month={MONTH:02d}/*.parquet",
        token = TOKEN,
    )

def _iterate_dataset_to_shard(data_iterator: IterableDataset) -> Iterator[tuple[int, IterableDataset]]:
    """
    iterator that yields which shard youre on, and another iterator to iterate over the rows in that shard
    """
    n_shards: int = data_iterator.n_shards
    for shard_idx in range(0, n_shards):
        shard: IterableDataset = data_iterator.shard(num_shards = n_shards, index = shard_idx)
        # shard = shard.shuffle(seed = seed + shard_idx, buffer_size = shard_buffer)
        yield (shard_idx, shard)
    return None

def _iterate_shard_to_df(shard: IterableDataset, batch_size: int, max_batches: int) -> Iterator[pd.DataFrame]:
    """
    iterates over the shard and collects batch_size items
    """
    it = iter(shard)
    for _ in range(max_batches):
        rows = list(islice(it, batch_size))
        if not rows:
            return
        yield pd.DataFrame(rows)

def iterate_dataset(data_iterator: IterableDataset, batches_per_shard: int, batch_size: int) -> Iterator[pd.DataFrame]:
    """
    iterates over the whole dataset
    """
    assert data_iterator.features is not None, "a parquet file was probably not read"
    schema: pa.Schema = data_iterator.features.arrow_schema

    print(f"==== Collecting '{batches_per_shard * batch_size * data_iterator.n_shards}' games ====")

    for shard_num, shard in _iterate_dataset_to_shard(data_iterator):
        print(f"starting shard: {shard_num}")

        for batch in _iterate_shard_to_df(shard, batch_size, batches_per_shard):
            yield batch

if __name__ == "__main__":
    """
    only used for collecting a small amount of data to test how to preliminarily clean
    """
    data_iterator: IterableDataset = get_data_iterator()
    assert data_iterator.features is not None, "a parquet file was probably not read"
    schema: pa.Schema = data_iterator.features.arrow_schema
    with pq.ParquetWriter(WRITE_PATH, schema=schema, compression="zstd") as writer:
        for df in iterate_dataset(data_iterator, batches_per_shard=1, batch_size=10):
            writer.write(df)