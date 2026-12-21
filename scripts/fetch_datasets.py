"""Download small public evaluation datasets and write a checksum manifest.

The full TraceBench collection remains optional. This command downloads only
explicitly requested public artifacts and never mutates the raw datasets.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ARTIFACTS = {
    "bgl-structured": {
        "url": "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log_structured.csv",
        "path": "bgl/BGL_2k.log_structured.csv",
        "sha256": "3fe74103c0b02a28514534e2a47257a3f770135ca61afd425bbd3b9d6a31fe26",
    },
    "bgl-raw": {
        "url": "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log",
        "path": "bgl/BGL_2k.log",
        "sha256": "d1020fd7c08fd50f184f60ae3dfe8e81ee069623",
    },
    "bgl-full": {
        "url": "https://zenodo.org/api/records/8196385/files/BGL.zip/content",
        "path": "bgl/BGL.zip",
        "md5": "4452953c470f2d95fcb32d5f6e733f7a",
        "extract_member": "BGL.log",
        "extract_to": "bgl/BGL.log",
    },
    "tracebench-event-dictionary": {
        "url": "https://raw.githubusercontent.com/logpai/TraceBench/master/preprocessed/eventId.json",
        "path": "preprocessed/eventId.json",
    },
}


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256(path: Path) -> str:
    return file_digest(path, "sha256")


def fetch(name: str, data_dir: Path, timeout: int = 60) -> dict:
    if name not in ARTIFACTS:
        raise ValueError(f"Unknown artifact {name}; choose from {sorted(ARTIFACTS)}")
    artifact = ARTIFACTS[name]
    destination = data_dir / artifact["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        artifact["url"], headers={"User-Agent": "predictive-observability-dataset-fetcher"}
    )
    temporary = destination.with_suffix(destination.suffix + ".download")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"Download failed for {name}: HTTP {response.status}")
            temporary.write_bytes(response.read())
        if not temporary.stat().st_size:
            raise RuntimeError(f"Downloaded artifact is empty: {name}")
        checksums = {}
        for algorithm in ("sha256", "md5"):
            expected = artifact.get(algorithm)
            if expected:
                actual = file_digest(temporary, algorithm)
                if actual != expected:
                    raise RuntimeError(
                        f"Checksum mismatch for {name}: expected {expected}, got {actual}"
                    )
                checksums[algorithm] = actual
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    extracted = None
    if artifact.get("extract_member"):
        import zipfile

        with zipfile.ZipFile(destination) as archive:
            member = artifact["extract_member"]
            if member not in archive.namelist():
                raise RuntimeError(f"{member} is absent from {destination}")
            target = data_dir / artifact["extract_to"]
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
            extracted = str(target)
    checksum = checksums.get("sha256") or file_digest(destination, "sha256")
    return {
        "name": name,
        "path": str(destination),
        "url": artifact["url"],
        "sha256": checksum,
        "md5": checksums.get("md5"),
        "bytes": destination.stat().st_size,
        "verified": bool(checksums),
        "extracted": extracted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", choices=sorted(ARTIFACTS))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    records = [fetch(name, args.data_dir, args.timeout) for name in args.artifacts]
    manifest = args.data_dir / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"artifacts": records}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest), "artifacts": records}, indent=2))


if __name__ == "__main__":
    main()
