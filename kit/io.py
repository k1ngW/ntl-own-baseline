"""数据定位与提交写出。

解决什么问题：Kaggle 挂载路径有两种（/kaggle/input/<slug> 与
  /kaggle/input/datasets/<owner>/<slug>），写死路径会静默降级或报错。
什么假设：目标目录里同时存在 train 与 test 文件。
怎么验证：find_dir 返回的目录下两个文件都在；write_submission 的 4 条 assert 全过。
"""
from __future__ import annotations

import glob
import os

import pandas as pd


def find_dir(root: str = "/kaggle/input", names: tuple[str, str] = ("train.csv", "test.csv")) -> str:
    a, b = names
    for depth in range(0, 5):
        pat = "/".join(["*"] * depth + [a]) if depth else a
        for hit in glob.glob(os.path.join(root, pat)):
            d = os.path.dirname(hit)
            if os.path.exists(os.path.join(d, b)):
                return d
    raise FileNotFoundError(f"{a}/{b} not found under {root}")


def load_pair(data_dir: str | None = None, text_col: str = "text"):
    d = data_dir or find_dir()
    train = pd.read_csv(os.path.join(d, "train.csv"))
    test = pd.read_csv(os.path.join(d, "test.csv"))
    for df in (train, test):
        if text_col in df:
            df[text_col] = df[text_col].fillna("").astype(str)
    return train, test


def write_submission(df: pd.DataFrame, out_path: str, id_col: str = "id", label_col: str = "label",
                     legal_labels=None, expected_rows: int | None = None) -> pd.DataFrame:
    """提交前四道闸：行数 / id 唯一 / 标签合法 / 无空值。宁可报错，不要静默交错文件。"""
    if expected_rows is not None:
        assert len(df) == expected_rows, f"row count {len(df)} != {expected_rows}"
    assert df[id_col].is_unique, "duplicate ids"
    assert df[label_col].notna().all(), "null label"
    if legal_labels is not None:
        extra = set(df[label_col]) - set(legal_labels)
        assert not extra, f"illegal labels: {sorted(extra)[:5]}"
    out = df[[id_col, label_col]].copy()
    out[id_col] = out[id_col].astype(str)
    if out_path.endswith(".parquet"):
        out.to_parquet(out_path, index=False)
    else:
        out.to_csv(out_path, index=False)
    return out
