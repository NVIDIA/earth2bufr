# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate the bundled per-centre local Table B file, ``local_tables.json``, from ecCodes.

For each originating centre and local-table version: the centre's local Table B entries
(descriptors in the WMO-reserved local ranges, class 48-63 or element 192-255). Messages from
that centre declaring that local-table version decode with them.

Source: ecCodes ``definitions/bufr/tables/0/local/<local version>/<centre>/0/element.table``
(https://github.com/ecmwf/eccodes, Apache-2.0).

    python tools/generate_local_tables.py ECCODES_DEFINITIONS/bufr/tables/0 [--centres 78]
"""

import argparse
import json
from pathlib import Path

TABLES = Path(__file__).resolve().parents[1] / "src" / "earth2bufr" / "tables"


def read_element_table(path: Path) -> dict[str, dict]:
    """Read an ecCodes element.table (code|key|type|name|unit|scale|reference|width) as Table B entries."""
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        code, _key, _kind, name, units, scale, reference, width = line.split("|")[:8]
        code = code.strip().zfill(6)
        entries[code] = {
            "mnemonic": f"B{code}",
            "name": name.strip(),
            "units": units.strip().upper(),
            "scale": int(scale),
            "reference_value": int(reference),
            "bit_width": int(width),
        }
    return entries


def is_local(code: str) -> bool:
    """Whether a descriptor is in a WMO-reserved local range (class 48-63 or element 192-255)."""
    return int(code[1:3]) >= 48 or int(code[3:6]) >= 192


def main() -> None:
    """Write local_tables.json for the requested centres."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eccodes_tables", type=Path, help="ecCodes definitions/bufr/tables/0")
    parser.add_argument("--centres", nargs="+", type=int, default=[78])
    args = parser.parse_args()

    local = {}
    for centre in args.centres:
        versions = [p for p in (args.eccodes_tables / "local").iterdir() if p.name.isdigit()]
        for version_dir in sorted(versions, key=lambda p: int(p.name)):
            path = version_dir / str(centre) / "0" / "element.table"
            if not path.exists():
                continue
            entries = {code: entry for code, entry in read_element_table(path).items() if is_local(code)}
            if entries:
                local.setdefault(str(centre), {})[version_dir.name] = {"table_b": dict(sorted(entries.items()))}

    (TABLES / "local_tables.json").write_text(json.dumps(local, indent=1, sort_keys=True) + "\n")
    print(
        {centre: {version: len(t["table_b"]) for version, t in versions.items()} for centre, versions in local.items()}
    )


if __name__ == "__main__":
    main()
