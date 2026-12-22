"""One-off repair of the frozen list, kept for the record.

The list was drawn while site ids still treated 0632 and 632 as two sites. This
gives merged sites one id and puts all their frames in the split that already
held most of them. No frame was added or removed."""
import re

import pandas as pd

from nhb import config as C
from nhb.download import freeze

p = C.DATA / "manifest.parquet"
m = pd.read_parquet(p)
new = m.site.map(lambda s: re.sub(r"(?<!\d)0+(?=\d)", "", s))
home = m.groupby(new).split.agg(lambda s: s.value_counts().index[0])
split = new.map(home)
print("sites", m.site.nunique(), "->", new.nunique(), "| frames that changed split:", int((split != m.split).sum()))
m.assign(site=new, split=split).to_parquet(p)
freeze()
