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
COUNTS_PATH: str = "data/cleaning_counts.csv"
SMALL_PATH: str = "data/games_clean_small.parquet"   # the full file is too big for github, so this sample is committed instead
SMALL_FRAC: float = 0.1

MIN_PLIES: int = 10        # games shorter than 5 moves each are mostly disconnects / instant resigns
MAX_ELO_GAP: int = 400     # above this the average elo doesn't describe either player well
KEEP_TERMINATIONS = ["Normal", "Time forfeit"]   # drops "Abandoned" and "Rules infraction"

RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}
SAN_RE = r"(?:O-O(?:-O)?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h](?:x[a-h])?[1-8](?:=[QRBN])?)[+#]?"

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
    ("Speed", pa.string()),
    ("PliesCount", pa.int16()),
    ("MoveList", pa.string()),
    ("EvalList", pa.string()),
])

def _parse_moves(raw_text: str) -> str:
    # games with stockfish evals have 8 tokens per move, otherwise 6
    step = 8 if "%eval" in raw_text else 6
    # strip annotations like "??" (removesuffix in a loop left "f5??" as "f5?"),
    # and drop the result token, which games with no moves were picking up as their only "move"
    moves = [re.sub(r"[!?]+$", "", mv) for mv in raw_text.split(sep=" ")[1::step]]
    return " ".join(mv for mv in moves if mv not in RESULT_TOKENS)

def _speed(time_base: pd.Series, time_inc: pd.Series) -> pd.Series:
    # lichess's own categories, based on estimated game duration = base + 40 * increment
    return pd.cut(
        time_base + 40 * time_inc,
        bins=[-1, 29, 179, 479, 1499, float("inf")],
        labels=["UltraBullet", "Bullet", "Blitz", "Rapid", "Classical"],
    ).astype(str)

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

def _count(counts: dict[str, int], step: str, table: pd.DataFrame) -> None:
    """ adds the number of rows left after a step, summed over every batch """
    counts[step] = counts.get(step, 0) + len(table)

def clean(table: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    """ look at cleaning.ipynp to get a further sense of how this was created / how it works """
    _count(counts, "Raw sample", table)

    #create matchID
    table.insert(0, "MatchID", table["Site"].str.removeprefix("https://lichess.org/"))
    table = table.drop_duplicates(subset=["MatchID"])
    _count(counts, "Duplicate games", table)

    #drop irrelevant cols
    table = table.drop(["White", "Black", "UTCDate", "UTCTime", "UTCDate", "WhiteRatingDiff", "BlackRatingDiff", "Site"], axis="columns")

    #remove bot games
    table = table[(table["WhiteTitle"] != "BOT") & (table["BlackTitle"] != "BOT")]
    _count(counts, "Bot games", table)

    #dropping time control that dosent match the 'int+int' pattern, i.e '-' stands for no TC etc, and i want 'regular' games
    table = table[table["TimeControl"].str.fullmatch(r"\d+\+\d+", na=False)].copy()
    _count(counts, "Non-standard time control", table)

    #abandoned games mostly have no moves, and rules infractions aren't normal play
    table = table[table["Termination"].isin(KEEP_TERMINATIONS)]
    _count(counts, "Abandoned / rules infraction", table)

    #parse movetext col into a nicer format, and rename the col, same for EvalList
    table["MoveList"] = table["movetext"].map(_parse_moves)
    # EvalList isn't used in the report's analysis (only a minority of games have stockfish evals),
    # so it's left out of the report's cleaning table, but kept here for possible future analysis
    table["EvalList"] = table["movetext"].map(_parse_eval_number)
    table = table.drop(["movetext"], axis="columns")

    #validation: every move should be valid SAN, anything else means the movetext was parsed wrong
    valid = table["MoveList"].str.split().map(lambda mvs: all(re.fullmatch(SAN_RE, mv) for mv in mvs))
    table = table[valid].copy()
    _count(counts, "Unparseable move text", table)

    table["PliesCount"] = table["MoveList"].str.split().map(len)
    table = table[table["PliesCount"] >= MIN_PLIES]
    _count(counts, f"Shorter than {MIN_PLIES} plies", table)

    table = table[(table["WhiteElo"] - table["BlackElo"]).abs() <= MAX_ELO_GAP].copy()
    _count(counts, f"Elo gap over {MAX_ELO_GAP}", table)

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

    #turn the time control into an integer data type
    split = table["TimeControl"].str.split(pat="+")
    table = table.drop(["TimeControl"], axis="columns")
    table["TimeBase"] = split.str[0].astype(int)
    table["TimeInc"] = split.str[1].astype(int)
    table["Speed"] = _speed(table["TimeBase"], table["TimeInc"])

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
        'Speed',
        'PliesCount',
        'MoveList',
        'EvalList'
    ]]
    return table

def counts_table(counts: dict[str, int]) -> pd.DataFrame:
    """ rows remaining after each step, and how many that step removed """
    remaining = pd.Series(counts, name="Remaining")
    removed = (remaining.shift(1) - remaining).fillna(0).astype(int)
    return pd.DataFrame({
        "Remaining": remaining,
        "Removed": removed,
        "Removed %": (removed / remaining.iloc[0] * 100).round(2),
    })

def write_small_sample() -> None:
    """ random sample of the cleaned games, kept in their original order, so the notebooks can be run without the full file """
    table = pd.read_parquet(WRITE_PATH)
    table = table.sample(frac=SMALL_FRAC, random_state=0).sort_index()
    table.to_parquet(SMALL_PATH, schema=CLEAN_SCHEMA, compression="zstd", index=False)

if __name__ == "__main__":
    counts: dict[str, int] = {}
    with pq.ParquetWriter(WRITE_PATH, schema = CLEAN_SCHEMA, compression="zstd") as writer:
        for df in collect_data.iterate_dataset(collect_data.get_data_iterator(), batches_per_shard=1, batch_size=20_000):
            writer.write_table(pa.Table.from_pandas(clean(df, counts), schema=CLEAN_SCHEMA, preserve_index=False))
            # rewritten every batch so the counts so far survive if the download dies part way
            counts_table(counts).to_csv(COUNTS_PATH, index_label="Step")
    print(counts_table(counts).to_string())
    write_small_sample()