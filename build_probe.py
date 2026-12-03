"""打包实验为 Kaggle kernel：likelihood-probe。"""
import json, subprocess, sys
from pathlib import Path

BASE = Path(r"D:\deepseek-harness\workspaces\kaggle-featured\name-that-llm")
OWN = BASE / "own"
DST = BASE / "notebooks" / "likelihood-probe"
DST.mkdir(parents=True, exist_ok=True)
name = "likelihood-probe"

cells = []
cells.append("import os, sys; os.makedirs('kit', exist_ok=True); sys.path.insert(0, '/kaggle/working')")
for rel in ("kit/__init__.py", "kit/io.py"):
    cells.append("%%writefile " + rel + chr(10) + (OWN / rel).read_text(encoding="utf-8"))
cells.append("%%writefile likelihood_probe.py" + chr(10) + (OWN / "experiments" / "likelihood_probe.py").read_text(encoding="utf-8"))
cells.append("import sys; sys.path.insert(0, '/kaggle/working')" + chr(10) + "from kit.io import load_pair" + chr(10) + "import likelihood_probe" + chr(10) + "train, test = load_pair()" + chr(10) + "res = likelihood_probe.run(train, test)")

nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": c.splitlines(keepends=True)} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
(DST / (name + ".ipynb")).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

meta = {"id": "weywuy/" + name, "title": name, "code_file": name + ".ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
        "dataset_sources": [], "competition_sources": ["name-that-llm"], "kernel_sources": []}
(DST / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(DST)], capture_output=True, text=True)
print((r.stdout or "") + (r.stderr or ""))