import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa;
from datasets import IterableDataset, load_dataset;
from itertools import islice
from collections.abc import Iterator
from hf_token import TOKEN

"""
link to data: https://huggingface.co/datasets/Lichess/standard-chess-games

info:
    - each file/shard of the dataset per year and month has roughly 1_300_000 to 1_400_000 rows.
    - for instance year 2025, month 1 has 72 equally sized 'shards' so 1.3m * 72 games of chess for jan 2025.

data seems to be in time order so ive done my best attempt to "uniformly sample" by making use of the shards so 
we dont have a dataset of games played at the same time, but having a streamed iterator, and hundreds of
millions of rows makes that task surprisingly hard
"""

# collection method
MONTH, YEAR, SEED = 1, 2025, 67

# collection size (note theres 72 shards in this instance)
BATCHES_PER_SHARD, BATCH_SIZE = 1, 10

# writin
WRITE_PATH: str = "data/games_raw.parquet"

def iterate_shards(data_iterator: IterableDataset) -> Iterator[tuple[int, IterableDataset]]:
    """
    iterator that yields which shard youre on, and another iterator to iterate over the rows in that shard
    """
    n_shards: int = data_iterator.n_shards
    for shard_idx in range(0, n_shards):
        shard: IterableDataset = data_iterator.shard(num_shards = n_shards, index = shard_idx)
        # shard = shard.shuffle(seed = seed + shard_idx, buffer_size = shard_buffer)
        yield (shard_idx, shard)
    return None

def batch_iterate(shard: IterableDataset) -> Iterator[list[dict]]:
    """
    iterates over the shard and collects batch_size items
    """
    for _ in range(0, BATCHES_PER_SHARD):
        yield list(islice(shard, BATCH_SIZE))
    return None

if __name__ == "__main__":

    data_iterator: IterableDataset = load_dataset(
        "Lichess/standard-chess-games",
        split = "train",
        streaming = True,
        data_files= f"data/year={YEAR}/month={MONTH:02d}/*.parquet",
        token = TOKEN,
    )

    assert data_iterator.features is not None, "a parquet file was probably not read"
    schema: pa.Schema = data_iterator.features.arrow_schema
    with pq.ParquetWriter(WRITE_PATH, schema=schema, compression="zstd") as writer:
        print(f"==== Collecting '{BATCHES_PER_SHARD * BATCH_SIZE * data_iterator.n_shards}' rows ====")
        for shard_num, shard in iterate_shards(data_iterator):
            print(f"starting shard: {shard_num}")
            for batch in batch_iterate(shard):
                writer.write(pa.Table.from_pylist(batch, schema = schema))