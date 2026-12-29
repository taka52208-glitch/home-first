"""cells.py -> nb/*.ipynb.  python build.py run  executes the code cells locally (plots skipped)."""
import json, re, sys, os, time
from pathlib import Path
H = Path(__file__).parent; parts = re.split(r"^# %% (md|code|plot)\n", (H / "cells.py").read_text(), flags=re.M)[1:]
cells = list(zip(parts[::2], parts[1::2])); N = "home-first-who-waits-the-longest"
if "run" in sys.argv:
    os.chdir("/tmp"); ns = {"LOCAL": sys.argv[2], "LOCAL_EMB": sys.argv[3] if len(sys.argv) > 3 else ""}
    for k, s in cells:
        if k == "code": t = time.time(); exec(compile(s, "cell", "exec"), ns); print(f"   [{time.time() - t:.1f}s]\n", flush=True)
else:
    out = []
    for n, (k, s) in enumerate(cells):
        s = re.sub(r"^# ?", "", s, flags=re.M) if k == "md" else s
        c = {"id": f"c{n}", "cell_type": "markdown" if k == "md" else "code", "metadata": {}, "source": s.strip().splitlines(True)}
        if k != "md": c.update(execution_count=None, outputs=[])
        out.append(c)
    (H / f"nb/{N}.ipynb").write_text(json.dumps({"cells": out, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}, indent=1))
    (H / "nb/kernel-metadata.json").write_text(json.dumps({"id": f"sakamoto36/{N}", "title": "Home First: who waits the longest", "code_file": f"{N}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": False, "competition_sources": ["petfinder-ai-fur-good"], "dataset_sources": [], "kernel_sources": [], "model_sources": ["metaresearch/dinov2/pyTorch/small/1"]}, indent=1))
    print(len(out), "cells")
