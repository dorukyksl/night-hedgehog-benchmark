"""One-off: add the second draw of empty night pictures to the frozen list."""
import pandas as pd

from nhb import config as C, metadata, sampling
from nhb.download import FROZEN

old = pd.read_csv(FROZEN, dtype={"id": str}, parse_dates=["time"])
df = metadata.load_all()
df["site"] = df.site.str.replace(r"(?<!\d)0+(?=\d)", "", regex=True)
new = sampling.more_night_empties(df, old)
print(new.groupby("split").agg(n=("id", "size"), sites=("site", "nunique")).to_string())
assert not set(new.url) & set(old.url)
pd.concat([old, new[["id", "split", "project", "site", "label", "time", "url"]]]).to_csv(FROZEN, index=False)
