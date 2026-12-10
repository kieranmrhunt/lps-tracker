# Source code and test limits

The detector identifies candidate centres. The linker assigns those centres to tracks.
The rules for retaining a track depend on the product.
Version 0.1.0 includes the code and parameters for each method.

| Component | Source | Revision |
| --- | --- | --- |
| Shared detector, linker, static fields and parameters | `lps-v5.3-continuity-framework` | `c50863ff7e8af28995a78bb862c59952785236af` |
| Forecast rules, TIGGE reader and spherical vorticity | `monsoon-low-atlas` | `b3aef8caed4ec76f54828400341916c1a8635c3e` |
| Wind preparation and storm selection for the three cases | `trailblazer_tracking` | `d551dfaa18c06f3cf42f9f94760cc5899c729940` |
| ERA5 v5.6 | Archived detector, linker and production scripts | [Source checksums](../src/lps/resources/era5/sources.json) and [reference checksums](../src/lps/resources/era5/references.json) |

The [source inventory](../src/lps/resources/source-revisions.json) gives the file checksums for the first three projects.
The package uses local imports and the paths that you supply. It does not need the original repositories.
The shared parameters have the SHA-256 checksum `361bd54413215a674fbf77c7701f6ddff3dd3ba321d66b0d0de5dbc8a809cb8d`.

## Differences between methods

New runs preserve the input winds at the original times.
When the tracker calculates relative vorticity, it includes the spherical metric term.
The [input guide](inputs.md) gives the units and accumulation rules for precipitation.

The archived TIGGE method uses the original wind derivative, precipitation rules and masks for missing intervals.
The original interpolation can give a missing value at an input time if the next field has a missing value.
Multiplication by zero does not remove a NaN.
The archived wind experiments also use this interpolation.

Two grid points can have almost equal vorticity.
The precision of the comparison can then change which points belong to a centre.
The original Kerala calculation used NumPy 1.26.4, SciPy 1.14.0 and pandas 2.2.2.
The Kerala recipe uses double precision for peak values to reproduce the original positions with NumPy 2.
The other wind experiments use single precision.

The historical ERA5 detector and linker use different versions of the same helper files.
Each stage uses its own copy. The package checks the file contents before it runs the stage.

## What the tests establish

| Test | Starting point | Check |
| --- | --- | --- |
| ERA5 release | Saved checkpoint and quality records | The compressed CSV and Parquet files match the archived bytes. |
| ERA5 intensity | Earlier track table and 1,032 monthly files of closed isobars | The reconstructed checkpoint and both release files match the references. |
| ERA5 detection | The first 48 hours of January 1940 | All 560 candidate rows match the archived sample. The linker returns 324 positions in 11 groups. |
| Météo-France forecast | All 35 members at 00 UTC on 11 July 2025 | One track, 49 positions and one system. All track and system records match. |
| UK Met Office forecast | All 12 members at 00 UTC on 29 June 2016 | 31 tracks, 3,272 positions and two systems. All track and system records match. |
| Kerala | Saved model winds and four reanalyses | Eight positions in three separate segments. |
| Gulab and Shaheen | Hourly track tables from 73 jobs | 566 selected forecast positions. |
| Asna | Hourly track tables from 46 jobs | 1,005 selected forecast positions. |

The case recipes check the identifiers, times and coordinates of each position.
They compare coordinates to eight decimal places.
A separate comparison of all columns in the three selected tables used an absolute tolerance of `1e-10` for floating-point values.
All three tables passed.

A single forecast member cannot test the assignment of tracks to ensemble systems.
The two complete cycles test this assignment. They do not test other forecast providers or the Atlas website.

The archive checks do not establish a complete reconstruction of 1940 to 2025 from weather fields.
The Gulab and Shaheen test and the Asna test each include a separate run from saved winds for one model job.
The tests do not repeat the full set of jobs from the original model files.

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

## Check a release

1. Build a wheel from a clean copy of the repository.
2. Install the wheel in a new environment.
3. Run the example and the tests outside the repository.
4. Compare the example with the [reference positions](../examples/expected.tsv).
5. Where you have access to the archives, run the [ERA5](era5.md), [forecast](forecast.md) and [case](trailblazer.md) tests.
6. Record the starting stage and the comparison method for each result.
7. Keep the run records outside Git. They can contain local file paths.
8. Check the distribution for credentials, private source copies and data files.
9. Check the rights to distribute the code and data.

If you change a numerical method, keep the old references.
Give the new method a separate version. Test both versions.
