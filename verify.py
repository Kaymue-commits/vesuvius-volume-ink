"""Unpack the released samples, verify the CT hashes and test both inference modes."""
import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import zarr

from infer import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    args.data.mkdir(parents=True, exist_ok=True)
    regions = json.loads((root / "regions.json").read_bytes())
    count = 0
    for scroll in regions:
        name = scroll["scroll"]
        with zipfile.ZipFile(root / (name + ".zip")) as archive:
            expected = [name + ".json", *(r["id"] + ".npz" for r in scroll["cubes"])]
            if sorted(archive.namelist()) != sorted(expected):
                raise ValueError(f"Unexpected archive contents for {name}")
            if json.loads(archive.read(name + ".json")) != scroll:
                raise ValueError(f"Unexpected training manifest for {name}")
            for filename in expected:
                (args.data / filename).write_bytes(archive.read(filename))
        for record in scroll["cubes"]:
            with np.load(args.data / (record["id"] + ".npz")) as sample:
                digest = hashlib.sha256(sample["cube"].tobytes()).hexdigest()
                if digest != record["cube_sha256"] or len(sample["ink"]) != record["label_points"]:
                    raise ValueError(f"Data mismatch for {record['id']}")
            count += 1
    weights = json.loads((root / "weights.json").read_bytes())
    example = regions[0]["cubes"][0]
    with np.load(args.data / (example["id"] + ".npz")) as sample:
        cube = sample["cube"]
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source = base / "source.zarr"
        array = zarr.open_array(str(source), mode="w", shape=cube.shape, chunks=(64, 64, 64), dtype="u1")
        array[:] = cube
        pitch = regions[0]["pitch_um"]
        run(source, base / "whole", weights, pitch)
        run(source, base / "range", weights, pitch, (7, 119))
        full = zarr.open_array(str(base / "whole"), mode="r")[7:119]
        part = zarr.open_array(str(base / "range"), mode="r")
        if part.attrs["source_origin_zyx"] != [7, 0, 0] or not np.array_equal(full, part[:]):
            raise ValueError("Whole-volume and z-range scores differ")
        print(f"Verified {count} CT cubes and {full.size} overlapping output voxels.")


if __name__ == "__main__":
    main()
