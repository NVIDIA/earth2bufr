# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.3] - Unreleased

### Added

- Bundle the DWD (centre 78) local Table B, versions 1-8, chosen per message by centre and local-table version
- Decode each message with the Table B of its WMO master-table version (bundled from ecCodes, versions 0-44)
- Support the CCITT IA5 width operator (`2-08-YYY`), used by NCEP `sfcshp` buoy (NC001102) and `saldrn` dumps

### Changed

- Unknown Table B descriptors fail in permissive mode too; they decoded as zero-width and shifted later values

### Deprecated

### Removed

### Fixed

### Security

## [0.1.2] - 2026-12-09

### Added

- Support BUFR reference-value redefinition operators (`2-03-YYY`), enabling decoding of affected DWD SYNOP bulletins

## [0.1.1] - 2026-10-26

### Added

- Raw-code list filters, `projection_missing="skip"`, Arrow message headers, and faster file open
- Decode NNJA GOES radiance dumps and WMO quality operators (MTG FCI)

### Changed

- Free a closed file's index and build its header table without the GIL

## [0.1.0] - 2026-10-16

Initial release.

[0.1.3]: https://github.com/NVIDIA/earth2bufr/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/NVIDIA/earth2bufr/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/NVIDIA/earth2bufr/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/NVIDIA/earth2bufr/releases/tag/v0.1.0
