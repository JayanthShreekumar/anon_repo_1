# Experiment datasets

The recordings are stored individually as `.txt.gz` files to fit Anonymous
GitHub's 8 MB per-file limit. Gzip compression is lossless. Filenames, timestamps,
column values, native sampling, and file bytes are unchanged after extraction.

| Dataset | Recordings | Original size | Gzip size |
| --- | ---: | ---: | ---: |
| WR train/validation/test | 47 | 194.3 MB | 32.7 MB |
| DAMADICS daily recordings | 25 | 399.2 MB | 89.9 MB |

Sizes use decimal MB. The largest compressed recording is 3.76 MB. All 72
recordings were restored and checked byte for byte against the originals.
The separate WR validation copies and original DAMADICS download ZIPs are
omitted, so the data are included once.

Publish the `.gz` files as supplied. Unpacking is required for running the
Python loaders, not for hosting the website. Extracted `.txt` files are ignored
by Git; use Git or GitHub Desktop so this exclusion is respected.

From the repository root, run once:

```bash
python -B datasets/unpack.py
```

The script verifies SHA-256 hashes and restores the `.txt` files expected by the
existing loaders. It fails if an output already exists or a checksum differs.
The `.gitignore` keeps extracted recordings out of Git while retaining the
compressed copies and this documentation. No model or loader change is needed.

## Drone telemetry

The original 47 recordings used by the code are included:

| Directory | Files |
| --- | ---: |
| `wr_data/train` | 34 |
| `wr_data/val` | 6 |
| `wr_data/test` | 7 |

The separate `val_readable` copies and the empty `erroneous` directory are omitted.
Telemetry headers and aircraft identifiers are preserved. Model channels and
sampling/window settings are defined in the experiment TOMLs.

## DAMADICS

All 25 original daily files are included under `damadics/files`, including the
reserved fault days. They retain measurements from all three actuators; the
provided RQ5 configuration selects actuator 1. `RQ5/splits` records the file
partition and `RQ5/faults.csv` contains the actuator-1 episode annotations used
by the code. The original download ZIPs are omitted to avoid duplicate data.

These are the Lublin Sugar Factory recordings from the
[official DAMADICS benchmark](https://iair.mchtr.pw.edu.pl/Damadics).
The original column description is available from its
[data-description archive](https://iair.mchtr.pw.edu.pl/content/download/161/809/file/damadics-lublin-data-description.zip).
Please retain this provenance and cite the original benchmark publication.
This packaging does not assign a new license to either dataset.
An explicit redistribution license was not identified in the downloaded
DAMADICS documentation; source attribution does not establish such a license.

## Checksums

`manifest.json` records each uncompressed file's SHA-256 hash and byte count,
plus the hash and byte count of its compressed counterpart. The release was
checked by extracting all recordings and comparing them with the originals.
