# Data dictionary

The analytical unit is a sugarcane internode (`No_Ruas`) nested within a stalk
(`No_Tebu`). Identifiers are research codes, not personal identifiers.

| Column | Meaning |
|---|---|
| `No` | Original row identifier |
| `No_Tebu` | Sugarcane stalk identifier used for group-aware splitting |
| `No_Ruas` | Internode number within a stalk |
| `Kode` | Composite research observation code |
| `Jarak` | Normalized internode position/distance |
| `Panjang` | Internode length |
| `Drata` | Mean diameter |
| `Keliling` | Circumference |
| `Berat` | Weight-derived measurement in the source dataset |
| `Brix` | Measured soluble-solids concentration (degrees Brix) |
| `Kelas_Lama` | Original class, retained for provenance and not used as the target |
| `Label_Brix15` | 1 when Brix >= 15; otherwise 0 |
| `Label_Brix16` | 1 when Brix >= 16; otherwise 0 |
| `QC_Status` | `INCLUDE` for every row in the processed analytical dataset |

The raw file retains the original Indonesian column names. The processed file
contains 1,863 observations from 104 stalk identifiers after 26 rows failed at
least one prespecified operational QC range.

