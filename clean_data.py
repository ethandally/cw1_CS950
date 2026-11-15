from datasets import IterableDataset, load_dataset;
import re
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa;
import collect_data;

"""
- we use the dataset iterator from collect_data to additively write to the write path

- it dosent continue from the spot where you left off at the moment
"""

WRITE_PATH: str = "data/games_clean.parquet"

CLEAN_SCHEMA: pa.schema = pa.schema([
    ("MatchID", pa.string()),
    ("Event", pa.string()),
    ("WhiteTitle", pa.string()),
    ("BlackTitle", pa.string()),
    ("WhiteElo", pa.int16()),
    ("BlackElo", pa.int16()),
    ("ECO", pa.string()),
    ("Opening", pa.string()),
    ("OpeningVariation", pa.string()),
    ("Termination", pa.string()),
    ("WhiteWon", pa.bool_()),
    ("BlackWon", pa.bool_()),
    ("IsDraw", pa.bool_()),
    ("TimeBase", pa.int16()),
    ("TimeInc", pa.int16()),
    ("MoveList", pa.string()),
    ("EvalList", pa.string()),
])

def _parse_moves(raw_text: str) -> str:
    if "%eval" in raw_text:
        to_return = ""
        for mv in raw_text.split(sep=" ")[1::8]:
            for suff in ["?", "??", "?!", "!", "!!", "!?"]:
                mv = mv.removesuffix(suff)
            to_return += f" {mv}"
        return to_return.strip()
    else:
        return " ".join(raw_text.split(sep=" ")[1::6])

def _parse_eval_number(raw_text: str) -> str | None:
    if "%eval" in raw_text:
        evals_raw = raw_text.split(sep=" ")[4::8]
        moves_raw = raw_text.split(sep=" ")[1::8]
        annotations = [
            match.group() if (match := re.search(r"[!?]+$", move)) else ""
            for move in moves_raw
        ]
        evals = [f"{e.removesuffix("]")}{m}" for e, m in zip(evals_raw, annotations)][0:-1]
        return " ".join(evals)
    else:
        return None

def _remove_link(event_str: str) -> str:
    if len(event_str) > 34:
        event_str = event_str.rsplit(' ', 1)[0]
    return event_str

def clean(table: pd.DataFrame) -> pd.DataFrame:
    """ look at cleaning.ipynp to get a further sense of how this was created / how it works """

    #create matchID
    table.insert(0, "MatchID", table["Site"].str.removeprefix("https://lichess.org/"))
    assert table.duplicated(subset=["Site"]).sum() == 0, "We have a duplicate games"

    #drop irrelevant cols
    table = table.drop(["White", "Black", "UTCDate", "UTCTime", "UTCDate", "WhiteRatingDiff", "BlackRatingDiff", "Site"], axis="columns")

    #remove bot games
    table = table[(table["WhiteTitle"] != "BOT") & (table["BlackTitle"] != "BOT")]

    #parse movetext col into a nicer format, and rename the col, same for EvalList
    table["MoveList"] = table["movetext"].map(_parse_moves)
    # EvalList isn't used in the report's analysis (only a minority of games have stockfish evals),
    # so it's left out of the report's cleaning table, but kept here for possible future analysis
    table["EvalList"] = table["movetext"].map(_parse_eval_number)
    table = table.drop(["movetext"], axis="columns")

    #remove links in "Event"
    table["Event"] = table["Event"].map(_remove_link)

    #split the Opening into two cols
    split = table["Opening"].str.split(pat=":")
    table["Opening"] = split.str[0]
    table["OpeningVariation"] = split.str[1]

    #put the Result into a more malleable form
    table["WhiteWon"] = table["Result"] == '1-0'
    table["BlackWon"] = table["Result"] == '0-1'
    table["IsDraw"] = table["Result"] == '1/2-1/2'
    table = table.drop(["Result"], axis="columns")

    #dropping time control that dosent match the 'int+int' pattern, i.e '-' stands for no TC etc, and i want 'regular' games
    table = table[table["TimeControl"].str.fullmatch(r"\d+\+\d+", na=False)].copy()

    #turn the time control into an integer data type
    split = table["TimeControl"].str.split(pat="+")
    table = table.drop(["TimeControl"], axis="columns")
    table["TimeBase"] = split.str[0].astype(int)
    table["TimeInc"] = split.str[1].astype(int)

    #rearrange the cols
    table = table[[
        'MatchID',
        'Event',
        'WhiteTitle',
        'BlackTitle',
        'WhiteElo',
        'BlackElo',
        'ECO',
        'Opening',
        'OpeningVariation',
        'Termination',
        'WhiteWon',
        'BlackWon',
        'IsDraw',
        'TimeBase',
        'TimeInc',
        'MoveList',
        'EvalList'
    ]]

    return table

if __name__ == "__main__":
    with pq.ParquetWriter(WRITE_PATH, schema = CLEAN_SCHEMA, compression="zstd") as writer:
        for df in collect_data.iterate_dataset(collect_data.get_data_iterator(), batches_per_shard=1, batch_size=20_000):
            writer.write_table(pa.Table.from_pandas(clean(df), schema=CLEAN_SCHEMA, preserve_index=False))