import random
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from src.utils import paths

input_dir = paths.DATA_DIR / "raw/fineweb-hq-sample"
output_path = paths.DATA_DIR / "raw/fineweb-hq-60BT"
TARGET_TOKENS = 60_000_000_000

edu_files = sorted((paths.DATA_DIR / "raw/fineweb-edu-10BT/sample/10BT").rglob("*.parquet"))
edu_ids = pa.concat_arrays(
    [pq.read_table(f, columns=["id"]).column("id").combine_chunks() for f in tqdm(edu_files, desc="Collecting edu IDs")]
)

output_path.mkdir(parents=True, exist_ok=True)
total = 0
with tqdm(total=TARGET_TOKENS, unit="tokens", dynamic_ncols=True) as pbar:
    files = sorted(input_dir.glob("*.parquet"))
    random.Random(0).shuffle(files)
    for f in files:
        table = pq.read_table(f)
        table = table.filter(pc.invert(pc.is_in(table["id"], value_set=edu_ids)))
        # keep only the rows needed to reach the target
        cum = pc.cumulative_sum(table["token_count"]).to_numpy()
        table = table.slice(0, int((cum < TARGET_TOKENS - total).sum()) + 1)
        pq.write_table(table, output_path / f.name)
        n = pc.sum(table["token_count"]).as_py()
        total += n
        pbar.update(n)
        if total >= TARGET_TOKENS:
            break

print(f"Total tokens: {total}")
