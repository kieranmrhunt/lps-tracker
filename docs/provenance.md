# Source revisions and archive tests

| Component | Source | Revision |
| --- | --- | --- |
| Shared detector, linker, static fields and parameters | `lps-v5.3-continuity-framework` | `c50863ff7e8af28995a78bb862c59952785236af` |
| Forecast rules, TIGGE reader and spherical vorticity | `monsoon-low-atlas` | `b3aef8caed4ec76f54828400341916c1a8635c3e` |
| Wind preparation and storm selection for the three cases | `trailblazer_tracking` | `d551dfaa18c06f3cf42f9f94760cc5899c729940` |
| ERA5 v5.6 | Archived detector, linker and production scripts | [Source checksums](../src/lps/resources/era5/sources.json) and [reference checksums](../src/lps/resources/era5/references.json) |

[Original file checksums](../src/lps/resources/source-revisions.json)

Shared parameter SHA-256 `361bd54413215a674fbf77c7701f6ddff3dd3ba321d66b0d0de5dbc8a809cb8d`

## Differences between methods

New runs preserve the input winds at the original times.
When the tracker calculates relative vorticity, it includes the spherical metric term.
The [input guide](inputs.md) gives the units and accumulation rules for precipitation.

The TIGGE recipe retains the archived derivative, precipitation rules and missing data masks.
In the historical wind and TIGGE calculations, a missing value in the next field can propagate to the current input time.

The precision of the peak values affects the assignment of grid points with nearly equal vorticity.

The original Kerala calculation used NumPy 1.26.4, SciPy 1.14.0 and pandas 2.2.2.
The Kerala recipe uses double precision for peak values to reproduce the original positions with NumPy 2.
The other wind experiments use single precision.

The historical ERA5 detector and linker use different versions of the same helper files.
Each stage uses its own copy. The package checks the file contents before it runs the stage.

## Archive tests

| Test | Starting point | Check |
| --- | --- | --- |
| ERA5 release | Saved checkpoint and quality records | The compressed CSV and Parquet files match the archived bytes. |
| ERA5 through September 2026 | [Zenodo v5.6](https://doi.org/10.5281/zenodo.22151110) and 18 additional tracks | The CSV and Parquet files match the [provisional checksums](../src/lps/resources/era5/september-2026.json). |
| ERA5 intensity | Earlier track table and 1,032 monthly files of closed isobars | The reconstructed checkpoint and both release files match the references. |
| ERA5 detection | The first 48 hours of January 1940 | All 560 candidate rows match the archived sample. The linker returns 324 positions in 11 groups. |
| Météo-France forecast | All 35 members at 00 UTC on 11 July 2025 | One track, 49 positions and one system. All track and system records match. |
| UK Met Office forecast | All 12 members at 00 UTC on 29 June 2016 | 31 tracks, 3,272 positions and two systems. All track and system records match. |
| Kerala | Saved model winds and four reanalyses | Eight positions in three separate segments. |
| Gulab and Shaheen | Hourly track tables from 73 jobs | 566 selected forecast positions. |
| Asna | Hourly track tables from 46 jobs | 1,005 selected forecast positions. |

The case checks use track IDs, UTC times and coordinates to eight decimal places.
All columns in the three matched tables also agreed within an absolute tolerance of `1e-10` for floating-point values.
The Asna and Gulab–Shaheen tests each included one model run from saved winds.

## Software versions

The [constraints file](../constraints-py311.txt) lists the Python packages for the tests on Linux x86-64 with Python 3.11.15.
The tests used zlib 1.3.2 and ecCodes 2.47.0.
The [ERA5 environment record](../src/lps/resources/era5/environment.json) includes the release writer.
Different binary builds or compression libraries can change the output bytes.

```bash
python -m pip install -c constraints-py311.txt '.[era5,tigge]'
python -m unittest discover -s tests -v
```

The basic installation supports NetCDF tracking, the example, saved case winds and storm selection.
For the original PP and FieldsFile inputs, see the [case input guide](trail-inputs.md).

## Release checks

1. Install the wheel in a clean environment.
2. Run the tests and the example outside the repository.
3. Compare the output with the [reference positions](../examples/expected.tsv).
4. Run the [ERA5](era5.md), [forecast](forecast.md) and [case](trailblazer.md) checks against the available archives.
5. Record the starting stage and comparison method. Keep local paths and data outside Git.
