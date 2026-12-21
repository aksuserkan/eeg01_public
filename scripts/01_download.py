"""Bonn zip'lerini resmi sayfadan indirir, SHA-256 kaydeder, bonn/raw/{set}/ altına açar.

Mevcut ve doğrulanmış dosyaları atlar (resumable). Ham veri sonunda salt okunur yapılır.
"""
from __future__ import annotations

import hashlib
import stat
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eeg01.config import data_root, load_config  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    cfg = load_config()
    root = data_root(cfg) / "bonn"
    zdir, rdir = root / "zips", root / "raw"
    zdir.mkdir(parents=True, exist_ok=True)
    urls = cfg["data"]["bonn_urls"]
    lines = []
    for s in cfg["data"]["sets"]:
        zp = zdir / f"{s}.zip"
        if not zp.exists():
            url = urls["base"] + urls[s]
            print("download", url)
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            zp.write_bytes(r.content)
        digest = sha256(zp)
        lines.append(f"{digest}  {s}.zip  {urls['base'] + urls[s]}")
        out = rdir / s
        if not out.exists() or not any(out.iterdir()):
            out.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp) as z:
                for m in z.infolist():
                    name = Path(m.filename).name
                    if m.is_dir() or "__MACOSX" in m.filename or name.startswith("._"):
                        continue  # macOS meta artıkları
                    # düz çıkar (yol güvenliği: yalnızca dosya adı)
                    (out / name).write_bytes(z.read(m))
        print(s, digest[:12], len(list(out.iterdir())), "files")
    (root / "sha256.txt").write_text("\n".join(lines) + "\n")
    # ham veri salt okunur
    for p in rdir.rglob("*"):
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print("done; sha256 ->", root / "sha256.txt")


if __name__ == "__main__":
    main()
