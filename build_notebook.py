"""把我们自己的管线打包成 Kaggle notebook 并 push。"""
import json, os, shutil, subprocess, sys
from pathlib import Path

BASE = Path(r"D:\deepseek-harness\workspaces\kaggle-featured\name-that-llm")
SRC = BASE / "own" / "ntl_pipeline.py"
DST = BASE / "notebooks" / "own-lr102"
DST.mkdir(parents=True, exist_ok=True)

code = SRC.read_text(encoding="utf-8")
# notebook 单元 1：写入模块
cell1 = "%%writefile ntl_pipeline.py\n" + code

# 单元 2：跑（含分组开关的对比）
cell2 = """import json
from ntl_pipeline import run

res_a = run(use_assign=False, out_path="/kaggle/working/sub_a.parquet")
print("=== no-structure ===", json.dumps(res_a, ensure_ascii=False))
res_b = run(use_assign=True, out_path="/kaggle/working/submission.parquet")
print("=== with-structure ===", json.dumps(res_b, ensure_ascii=False))
"""

cells = []
for src in (cell1, cell2):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": src.splitlines(keepends=True)})

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
name = "own-lr102"
(DST / (name + ".ipynb")).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

meta = {
    "id": "weywuy/" + name,
    "title": name,
    "code_file": name + ".ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["name-that-llm"],
    "kernel_sources": [],
}
(DST / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("built", DST)
r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(DST)], capture_output=True, text=True)
print((r.stdout or "") + (r.stderr or ""))
