#!/usr/bin/env python3
"""Re-apply OFC Jupyter localhost:8888 filter + pin notebooks/kernelspec."""
from __future__ import annotations
import json
import re
from pathlib import Path

HOME = Path.home()
REAL = "/a/home/cc/students/csguests/neriberman/anaconda3/envs/ofc/bin/python"
KS = {"display_name": "Python (ofc)", "language": "python", "name": "ofc"}

FILTERED_GETSERVERS = (
    "var $w=class{constructor(e){this.encryptedStorage=e;this.updatePromise=Promise.resolve()}"
    "async getServers(e){/* OFC-PIN: drop dead localhost:8888 remotes only */"
    "if(this.servers&&!e)return this.servers;"
    "let t=await this.encryptedStorage.retrieve(li.JupyterServerRemoteLaunchService,F1);"
    'if(!t||t==="[]")return this.servers=[];'
    'try{this.servers=Mhe(JSON.parse(t)).filter(s=>!/127\\.0\\.0\\.1:8888|localhost:8888/i.test(String(s.uri||"")+" "+String((s.serverInfo&&s.serverInfo.baseUrl)||"")));'
    "if(this.servers.length!==Mhe(JSON.parse(t)).length){try{await this.encryptedStorage.store(li.JupyterServerRemoteLaunchService,F1,this.servers.length?JSON.stringify(JY(this.servers)):void 0)}catch{}}"
    "return this.servers}catch{return this.servers=[]}}"
    "async add(e)"
)
GETSERVERS_RE = re.compile(
    r"var \$w=class\{constructor\(e\)\{this\.encryptedStorage=e;this\.updatePromise=Promise\.resolve\(\)\}async getServers\(e\)\{.*?\}async add\(e\)"
)


def patch_jupyter_ext() -> None:
    exts = HOME / ".cursor-server" / "extensions"
    for dist in exts.glob("ms-toolsai.jupyter-*/dist/extension.node.js"):
        text = dist.read_text(encoding="utf-8")
        if "OFC-PIN: drop dead localhost:8888" in text:
            print(f"already patched: {dist}")
            continue
        bak = dist.with_suffix(dist.suffix + ".bak-ofc")
        if not bak.exists():
            bak.write_text(text, encoding="utf-8")
        text2, n = GETSERVERS_RE.subn(FILTERED_GETSERVERS, text, count=1)
        if n != 1:
            print(f"WARNING: could not patch getServers in {dist}")
            continue
        dist.write_text(text2, encoding="utf-8")
        print(f"patched: {dist}")


def clear_caches() -> None:
    g = HOME / ".cursor-server" / "data" / "User" / "globalStorage" / "ms-toolsai.jupyter"
    g.mkdir(parents=True, exist_ok=True)
    (g / "remoteKernelSpecCache.json").write_text(
        '{"extensionVersion":"2025.9.1","data":{}}\n', encoding="utf-8"
    )
    (g / "lastExecutedRemoteCell.json").write_text("{}\n", encoding="utf-8")
    print("cleared jupyter remote caches")


def pin_notebooks(repo: Path) -> None:
    for p in repo.rglob("*.ipynb"):
        if ".ipynb_checkpoints" in p.parts:
            continue
        nb = json.loads(p.read_text(encoding="utf-8"))
        meta = nb.setdefault("metadata", {})
        meta["kernelspec"] = KS
        meta["vscode"] = {"interpreter": {"path": REAL}}
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"pinned {p}")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    patch_jupyter_ext()
    clear_caches()
    pin_notebooks(repo)
    print("done; Developer: Reload Window")
