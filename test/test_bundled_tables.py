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

"""Bundled tables chosen per message: master-table version entries and per-centre local tables."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from synthetic.builders import AIR_TEMPERATURE, YEAR, BitWriter, _dx_table_b_entry, bufr_message, desc

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

DWD = 78
# DWD local Table B (ecCodes local/<v>/78/0): 0-20-237 meteorological optical range, 18 bits, in v8;
# 0-53-061 (geopotential quality flags) is 14 bits up to v5 and 32 bits from v6.
OPTICAL_RANGE = desc(0, 20, 237)
GEOPOTENTIAL_FLAGS = desc(0, 53, 61)
UNKNOWN = "Unknown Table B descriptor"


def _subsets(local_descriptor: int, local_width: int, rows: list[tuple[int, int, float]]) -> bytes:
    """Uncompressed Section 4: year, the local element, air temperature, per subset."""
    writer = BitWriter()
    for year, local_value, temperature in rows:
        writer.write_bits(YEAR.encode_raw(year), YEAR.bit_width)
        writer.write_bits(local_value, local_width)
        writer.write_bits(AIR_TEMPERATURE.encode_raw(temperature), AIR_TEMPERATURE.bit_width)
    return writer.to_bytes()


ROWS = [(2024, 12000, 281.5), (2025, 30000, 279.0)]


def _message(*, centre: int, local_version: int, local_descriptor: int = OPTICAL_RANGE, width: int = 18, rows=ROWS):
    descriptors = [YEAR.descriptor, local_descriptor, AIR_TEMPERATURE.descriptor]
    payload = _subsets(local_descriptor, width, rows)
    return bufr_message(descriptors, payload, num_subsets=len(rows), centre=centre, local_version=local_version)


def _write(tmp_path: Path, *messages: bytes) -> Path:
    path = tmp_path / "local.bufr"
    path.write_bytes(b"".join(messages))
    return path


def _values(batches: list[pa.RecordBatch], name: str) -> list:
    return [value for batch in batches for value in batch.column(batch.schema.get_field_index(name)).to_pylist()]


@pytest.mark.rust
@pytest.mark.parametrize("strict", [False, True])
def test_dwd_local_descriptor_decodes_with_the_bundled_table(tmp_path: Path, strict: bool):
    """A DWD local-table v8 element keeps the values after it, and the next subset, aligned."""
    import earth2bufr

    path = _write(tmp_path, _message(centre=DWD, local_version=8))
    with earth2bufr.open_bufr(path, strict=strict) as source:
        batches = list(source.iter_batches())
    assert _values(batches, "B004001") == [2024, 2025]
    assert _values(batches, "B020237") == [12000, 30000]
    assert _values(batches, "B012101") == [281.5, 279.0]
    assert _values(earth2bufr.read_bufr(path, strict=strict), "B020237") == [12000, 30000]


@pytest.mark.rust
@pytest.mark.parametrize(
    ("centre", "local_version"),
    [(98, 8), (DWD, 0), (DWD, 99)],
    ids=["other-centre", "no-local-version", "local-version-not-bundled"],
)
def test_local_descriptor_without_a_matching_table_fails(tmp_path: Path, centre: int, local_version: int):
    """Without a table for the message's centre and local version, the element's width is unknown."""
    import earth2bufr

    path = _write(tmp_path, _message(centre=centre, local_version=local_version))
    with earth2bufr.open_bufr(path) as source, pytest.raises(ValueError, match=f"{UNKNOWN} 0-20-237"):
        list(source.iter_batches())
    with pytest.raises(ValueError, match=f"{UNKNOWN} 0-20-237"):
        earth2bufr.open_bufr(path, strict=True)


@pytest.mark.rust
def test_each_message_decodes_with_its_own_local_table_version(tmp_path: Path):
    """0-53-061 is 14 bits in DWD local v5 and 32 in v6; one file holds both, interleaved."""
    import earth2bufr

    flags = GEOPOTENTIAL_FLAGS
    v5 = _message(centre=DWD, local_version=5, local_descriptor=flags, width=14, rows=[(2024, 100, 281.5)])
    v6 = _message(centre=DWD, local_version=6, local_descriptor=flags, width=32, rows=[(2025, 100000, 279.0)])
    path = _write(tmp_path, v5, v6, v5, v6)
    with earth2bufr.open_bufr(path) as source:
        batches = list(source.iter_batches())
    assert _values(batches, "B053061") == [100, 100000, 100, 100000]
    assert _values(batches, "B012101") == [281.5, 279.0, 281.5, 279.0]
    assert _values(earth2bufr.read_bufr(path), "B053061") == [100, 100000, 100, 100000]


@pytest.mark.rust
def test_caller_tables_take_precedence_over_bundled_tables(tmp_path: Path):
    """local_tables_json still defines the element; custom Table B JSON turns the bundled tables off."""
    import earth2bufr
    from earth2bufr import _load_default_tables, create_local_tables

    entry = {"mnemonic": "MYVIS", "name": "Visibility", "units": "M", "scale": 0, "reference_value": 0}
    local = create_local_tables(table_b_overrides={"0-20-237": {**entry, "bit_width": 16}})
    path = _write(tmp_path, _message(centre=DWD, local_version=8, width=16))
    with earth2bufr.open_bufr(path, local_tables_json=local) as source:
        assert _values(list(source.iter_batches()), "MYVIS") == [12000, 30000]

    table_b, table_d = _load_default_tables()
    path = _write(tmp_path, _message(centre=DWD, local_version=8))
    with (
        earth2bufr.open_bufr(path, table_b_json=table_b, table_d_json=table_d) as source,
        pytest.raises(ValueError, match=f"{UNKNOWN} 0-20-237"),
    ):
        list(source.iter_batches())


# 0-14-002 long-wave radiation: 12 bits, reference -2048 in master version 13; 17 bits, reference -65536 from 14.
RADIATION = desc(0, 14, 2)


def _radiation_message(master_version: int, raw: int, width: int) -> bytes:
    writer = BitWriter()
    for year, temperature in ((2024, 281.5), (2025, 279.0)):
        writer.write_bits(YEAR.encode_raw(year), YEAR.bit_width)
        writer.write_bits(raw, width)
        writer.write_bits(AIR_TEMPERATURE.encode_raw(temperature), AIR_TEMPERATURE.bit_width)
    descriptors = [YEAR.descriptor, RADIATION, AIR_TEMPERATURE.descriptor]
    return bufr_message(descriptors, writer.to_bytes(), num_subsets=2, master_version=master_version)


@pytest.mark.rust
@pytest.mark.parametrize("strict", [False, True])
def test_each_message_decodes_with_its_master_table_version(tmp_path: Path, strict: bool):
    """A version-13 message reads 0-14-002 as 12 bits; a version-41 message in the same file as 17."""
    import earth2bufr

    v13 = _radiation_message(13, 3000, 12)  # (3000 - 2048) * 1000 J m-2
    v41 = _radiation_message(41, 70000, 17)  # (70000 - 65536) * 1000 J m-2
    path = _write(tmp_path, v13, v41, v13)
    with earth2bufr.open_bufr(path, strict=strict) as source:
        batches = list(source.iter_batches())
    assert _values(batches, "B014002") == [952000.0] * 2 + [4464000.0] * 2 + [952000.0] * 2
    assert _values(batches, "B012101") == [281.5, 279.0] * 3
    assert _values(earth2bufr.read_bufr(path, strict=strict), "B014002") == _values(batches, "B014002")


@pytest.mark.rust
def test_caller_tables_take_precedence_over_master_version_entries(tmp_path: Path):
    """A local_tables_json entry replaces the bundled one; custom Table B JSON decodes version 13 as given."""
    import earth2bufr
    from earth2bufr import _load_default_tables, create_local_tables

    entry = {"mnemonic": "MYRAD", "name": "Radiation", "units": "J M-2", "scale": 0, "reference_value": 0}
    local = create_local_tables(table_b_overrides={"0-14-002": {**entry, "bit_width": 10}})
    path = _write(tmp_path, _radiation_message(13, 1000, 10))
    with earth2bufr.open_bufr(path, local_tables_json=local) as source:
        assert _values(list(source.iter_batches()), "MYRAD") == [1000.0, 1000.0]

    table_b, table_d = _load_default_tables()
    path = _write(tmp_path, _radiation_message(13, 70000, 17))
    with earth2bufr.open_bufr(path, table_b_json=table_b, table_d_json=table_d) as source:
        assert _values(list(source.iter_batches()), "B014002") == [4464000.0, 4464000.0]


@pytest.mark.rust
@pytest.mark.parametrize(
    ("master_version", "width", "raw", "value"),
    [(1, 12, 3000, 952000.0), (10, 12, 3000, 952000.0), (50, 17, 70000, 4464000.0)],
    ids=["v1-uses-v0", "v10-uses-v6", "v50-uses-bundled"],
)
def test_master_version_without_a_table_uses_the_latest_earlier_one(
    tmp_path: Path, master_version: int, width: int, raw: int, value: float
):
    """Versions ecCodes does not define take the latest listed version below them; later ones the bundled table."""
    import earth2bufr

    path = _write(tmp_path, _radiation_message(master_version, raw, width))
    assert _values(earth2bufr.read_bufr(path), "B014002") == [value, value]
    assert _values(earth2bufr.read_bufr(path), "B012101") == [281.5, 279.0]


def _dx_message(entries: list[tuple[int, int, int, str, int, int]]) -> bytes:
    """An NCEP DX table message defining the given Table B entries (descriptor, mnemonic, width, reference)."""
    payload = bytearray([0, len(entries)])
    for f, x, y, mnemonic, width, reference in entries:
        payload += _dx_table_b_entry(f, x, y, mnemonic, "DX definition", "NUMERIC", 0, reference, width)
    payload.append(0)
    return bufr_message([], bytes(payload), num_subsets=1, data_category=11)


@pytest.mark.rust
def test_dx_table_definitions_take_precedence_over_bundled_tables(tmp_path: Path):
    """A descriptor a DX block defines keeps that definition, even where the message's master or local version
    selects a bundled entry for it."""
    import earth2bufr

    dx = _dx_message([(0, 14, 2, "DXRAD", 10, 0), (0, 20, 237, "DXVIS", 10, 0)])
    writer = BitWriter()
    for radiation, visibility in ((700, 900), (701, 901)):
        writer.write_bits(radiation, 10)
        writer.write_bits(visibility, 10)
        writer.write_bits(AIR_TEMPERATURE.encode_raw(281.5), AIR_TEMPERATURE.bit_width)
    descriptors = [RADIATION, OPTICAL_RANGE, AIR_TEMPERATURE.descriptor]
    data = bufr_message(
        descriptors, writer.to_bytes(), num_subsets=2, data_category=0, centre=DWD, master_version=13, local_version=8
    )
    path = _write(tmp_path, dx, data)
    with earth2bufr.open_bufr(path) as source:
        batches = list(source.iter_batches())
    assert _values(batches, "DXRAD") == [700, 701]
    assert _values(batches, "DXVIS") == [900, 901]
    assert _values(batches, "B012101") == [281.5, 281.5]
