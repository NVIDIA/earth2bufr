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

"""Generate the bundled tables that messages select by their Section 1 header, from ecCodes.

``master_overrides.json``: for every WMO master-table version ecCodes defines, the Table B entries
whose scale, reference value or width differ from the bundled ``table_b.json``, or that it lacks.
Every version is listed (an empty one: the bundled table decodes it), so a message declaring
version V uses the entries of the latest listed version <= V.

``local_tables.json``: for each originating centre and local-table version requested, the centre's
local Table B entries (class 48-63 or element 192-255). The default is DWD (centre 78), local versions
1-8: current WIS2 data declares 1 (GTS bulletins) and 8 (national SYNOP), older archives the others.

Both files hold one entry per line. Source: ecCodes ``definitions/bufr/tables/0/wmo/<version>/`` and
``local/<version>/<centre>/0/element.table`` (https://github.com/ecmwf/eccodes, Apache-2.0).

    python tools/generate_bundled_tables.py ECCODES_DEFINITIONS/bufr/tables/0 [--local 78:1,2,3,4,5,6,7,8]
"""

import argparse
import json
from pathlib import Path

TABLES = Path(__file__).resolve().parents[1] / "src" / "earth2bufr" / "tables"
LAYOUT = ("scale", "reference_value", "bit_width")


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


def versions(directory: Path) -> list[Path]:
    """Numbered version directories, in numeric order."""
    return sorted((p for p in directory.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))


def write(path: Path, tables: dict[str, dict]) -> None:
    """``{key: {"table_b": {descriptor: entry}}}`` (keys may nest), one Table B entry per line."""

    def emit(node: dict, indent: str) -> list[str]:
        """Lines for one level of the nested object; a table_b object gets one entry per line."""
        lines = []
        for i, (key, value) in enumerate(node.items()):
            comma = "," if i < len(node) - 1 else ""
            if key == "table_b":
                body = [f'{indent} "{code}": {json.dumps(entry)}' for code, entry in value.items()]
                inner = (",\n".join(body) + "\n") if body else ""
                lines.append(
                    f'{indent}"table_b": {{\n{inner}{indent}}}{comma}' if body else f'{indent}"table_b": {{}}{comma}'
                )
            else:
                lines.append(f'{indent}"{key}": {{')
                lines += emit(value, indent + " ")
                lines.append(f"{indent}}}{comma}")
        return lines

    path.write_text("{\n" + "\n".join(emit(tables, " ")) + "\n}\n")


def main() -> None:
    """Write master_overrides.json and local_tables.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eccodes_tables", type=Path, help="ecCodes definitions/bufr/tables/0")
    parser.add_argument("--local", nargs="+", default=["78:1,2,3,4,5,6,7,8"], help="CENTRE:VERSION[,VERSION...]")
    args = parser.parse_args()

    bundled = {
        key.replace("-", "").zfill(6): tuple(entry[k] for k in LAYOUT)
        for key, entry in json.loads((TABLES / "table_b.json").read_text()).items()
    }
    master = {}
    for version_dir in versions(args.eccodes_tables / "wmo"):
        table = read_element_table(version_dir / "element.table")
        changed = {code: e for code, e in table.items() if bundled.get(code) != tuple(e[k] for k in LAYOUT)}
        master[version_dir.name] = {"table_b": dict(sorted(changed.items()))}

    local = {}
    for spec in args.local:
        centre, wanted = spec.split(":")
        for version in wanted.split(","):
            path = args.eccodes_tables / "local" / version / centre / "0" / "element.table"
            entries = read_element_table(path)
            local_entries = {code: e for code, e in entries.items() if int(code[1:3]) >= 48 or int(code[3:6]) >= 192}
            local.setdefault(centre, {})[version] = {"table_b": dict(sorted(local_entries.items()))}

    write(TABLES / "master_overrides.json", master)
    write(TABLES / "local_tables.json", local)
    print("master:", {v: len(t["table_b"]) for v, t in master.items() if t["table_b"]})
    print("local:", {c: {v: len(t["table_b"]) for v, t in vs.items()} for c, vs in local.items()})


if __name__ == "__main__":
    main()
