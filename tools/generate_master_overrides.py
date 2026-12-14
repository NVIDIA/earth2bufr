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

"""Generate the bundled per-master-version Table B file, ``master_overrides.json``, from ecCodes.

For every WMO master-table version ecCodes defines: the Table B entries whose scale, reference
value or width differ from the bundled ``table_b.json``, or that it lacks. Every version is listed,
an empty one meaning the bundled table already decodes it, so a message declaring version V uses
the entries of the latest listed version <= V.

Source: ecCodes ``definitions/bufr/tables/0/wmo/<version>/element.table``
(https://github.com/ecmwf/eccodes, Apache-2.0).

    python tools/generate_master_overrides.py ECCODES_DEFINITIONS/bufr/tables/0
"""

import argparse
import json
from pathlib import Path

from generate_local_tables import TABLES, read_element_table

LAYOUT = ("scale", "reference_value", "bit_width")


def bundled_layout() -> dict[str, tuple[int, int, int]]:
    """Scale, reference value and width of each bundled Table B entry, keyed by FXXYYY."""
    bundled = json.loads((TABLES / "table_b.json").read_text())
    layout = {}
    for key, entry in bundled.items():
        code = key.replace("-", "")
        layout[code.zfill(6)] = tuple(entry[k] for k in LAYOUT)
    return layout


def main() -> None:
    """Write master_overrides.json for every master version in the ecCodes tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eccodes_tables", type=Path, help="ecCodes definitions/bufr/tables/0")
    args = parser.parse_args()

    bundled = bundled_layout()
    overrides = {}
    versions = [p for p in (args.eccodes_tables / "wmo").iterdir() if p.name.isdigit()]
    for version_dir in sorted(versions, key=lambda p: int(p.name)):
        table = read_element_table(version_dir / "element.table")
        changed = {code: e for code, e in table.items() if bundled.get(code) != tuple(e[k] for k in LAYOUT)}
        overrides[version_dir.name] = {"table_b": dict(sorted(changed.items()))}

    (TABLES / "master_overrides.json").write_text(json.dumps(overrides, indent=1, sort_keys=True) + "\n")
    print({version: len(o["table_b"]) for version, o in overrides.items()})


if __name__ == "__main__":
    main()
