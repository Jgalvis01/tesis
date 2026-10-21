import pandas as pd

from src.data.splits import make_split_grouped, make_split_random


def _metadata():
    rows = []
    for index in range(70):
        label = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")[index % 7]
        rows.append({
            "image_id": f"img_{index}",
            "lesion_id": f"lesion_{index // 1}",
            "dx": label,
        })
    return pd.DataFrame(rows)


def test_grouped_split_keeps_lesions_together():
    split = make_split_grouped(_metadata())
    partitions = [set(split.loc[split.split == name, "lesion_id"])
                  for name in ("train", "val", "test")]
    assert not (partitions[0] & partitions[1] or partitions[0] & partitions[2]
                or partitions[1] & partitions[2])


def test_random_split_is_reproducible():
    first = make_split_random(_metadata())
    second = make_split_random(_metadata())
    assert first["split"].tolist() == second["split"].tolist()
