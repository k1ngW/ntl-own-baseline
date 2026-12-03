"""把 kit 打成 Kaggle kernel 跑自测（不在本地跑计算）。"""
import json, os, subprocess, sys
from pathlib import Path

BASE = Path(r"D:\deepseek-harness\workspaces\kaggle-featured\name-that-llm")
OWN = BASE / "own"
DST = BASE / "notebooks" / "kit-selftest"
DST.mkdir(parents=True, exist_ok=True)
name = "kit-selftest"

cells = ["import os; os.makedirs('kit', exist_ok=True)"]
order = ["kit/__init__.py", "kit/io.py", "kit/cv.py", "kit/structure.py", "kit/twoway.py", "kit/blend.py", "kit/selftest.py"]
for rel in order:
    src = (OWN / rel).read_text(encoding="utf-8")
    target = rel.replace("/", "/")
    cells.append("%%writefile " + target + chr(10) + src)

cells.append("import sys, subprocess" + chr(10) + "r = subprocess.run([sys.executable, '-m', 'kit.selftest'], capture_output=True, text=True)" + chr(10) + "print(r.stdout)" + chr(10) + "print(r.stderr)" + chr(10) + "assert r.returncode == 0, 'SELFTEST FAILED'")

nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": c.splitlines(keepends=True)} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
(DST / (name + ".ipynb")).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

meta = {"id": "weywuy/" + name, "title": name, "code_file": name + ".ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(DST / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(DST)], capture_output=True, text=True)
print((r.stdout or "") + (r.stderr or ""))