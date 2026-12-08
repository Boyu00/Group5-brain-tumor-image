"""Download Cheng et al.'s figshare brain tumor dataset into data/figshare/.

Source: https://doi.org/10.6084/m9.figshare.1512427 (CC BY 4.0)
3064 T1-weighted contrast-enhanced MRI slices, 233 patients,
labels 1 = meningioma, 2 = glioma, 3 = pituitary tumor, with tumor masks.

Downloads the 4 zip parts (~840 MB) with curl (bundled with Windows 10+,
macOS and most Linux), checks MD5, extracts the .mat files into
data/figshare/mat/, and also saves cvind.mat and the README.
"""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ARTICLE_API = "https://api.figshare.com/v2/articles/1512427"
OUT = Path(__file__).resolve().parents[1] / "data" / "figshare"


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def curl(url, dest):
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(dest), url], check=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "zips").mkdir(exist_ok=True)

    meta_path = OUT / "article.json"
    curl(ARTICLE_API, meta_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    for f in meta["files"]:
        name = f["name"].replace(" ", "_")
        dest = (OUT / "zips" if name.endswith(".zip") else OUT) / name
        if dest.exists() and md5(dest) == f["computed_md5"]:
            print(f"[skip] {name} already downloaded")
            continue
        print(f"[get ] {name} ({f['size'] / 1e6:.0f} MB)")
        curl(f["download_url"], dest)
        if md5(dest) != f["computed_md5"]:
            raise RuntimeError(f"MD5 mismatch for {name}")

    mat_dir = OUT / "mat"
    mat_dir.mkdir(exist_ok=True)
    for z in sorted((OUT / "zips").glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                if member.endswith(".mat"):
                    target = mat_dir / Path(member).name
                    if not target.exists():
                        target.write_bytes(zf.read(member))
        print(f"[unzip] {z.name}")
    print(f"{len(list(mat_dir.glob('*.mat')))} .mat files in {mat_dir}")


if __name__ == "__main__":
    main()
