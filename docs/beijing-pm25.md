# Case study: 24-hour-ahead Beijing PM2.5

## Source and evidence

Source: Song Chen, *Beijing PM2.5*, [UCI Machine Learning Repository, dataset 381](https://doi.org/10.24432/C5JS49). The [original UCI CSV](https://archive.ics.uci.edu/ml/machine-learning-databases/00381/PRSA_data_2010.1.1-2014.12.31.csv) has 2,010,494 bytes; SHA-256: `4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c`. The runner checks the exact bytes before parsing, whether downloaded or supplied locally. Data are not vendored.

- **Observed in the pinned file:** 43,824 hourly records spanning 2010–2014, with 41,757 nonmissing U.S. Embassy PM2.5 readings and 2,067 `NA`s. The source row number and calendar hour are retained or validated, respectively. No targets are imputed. The first 24 possible targets are outside the origin window and are already missing. The case excludes missing targets retrospectively for every split; it does not establish coverage or performance during outages.
- **Defined by the case:** Treat the source hours as Beijing local time (`UTC+08:00`). Forecast the PM2.5 reading at hour `t` from origin `t−24h`. Only deterministic origin-calendar features (hour and day of week) are contemplated: the manifest uses the start of the source period as a conservative declared availability time. No measured weather, lagged PM2.5, feature pipeline, or estimator is used. The split design is constructed here, not taken from the original study.
- **Not measured:** The CSV contains observation hours, not publication, ingestion, or revision times. `label_available_at = t+2h` is an illustrative assumption, not an observed release time or validated upper bound. A separate run keeps the purged memberships exactly the same and leaves every label availability blank, as a strict audit would do without evidence. Rows whose target observation itself is after fit cannot have their realized outcome at fit; the extra two hours around the boundary depend on the assumption.

## Split comparison

One fixed fit at local midnight on January 1 in each of 2012, 2013, and 2014; test origins are in January of that year. This forecasts the same station, so `--group-policy warn` records one shared-station warning per fold without suppressing time checks.

| Membership / metadata | Training rule | Exit | Temporal errors |
| --- | --- | ---: | ---: |
| Purged, assumed availability | Earlier origins; assumed label time at or before fit | 0 | 0 |
| Chronological, assumed availability | All earlier origins, no label-time purge | 1 | 75 |
| Future-train, assumed availability | Chronological plus the first seven days of February origins in training | 1 | 1,083 |
| Purged, unknown availability | Exact purged membership CSV, with blank label availability | 1 | 73,634 |

| Fold | January test rows (all runs) | Purged train | Chronological train | Future-train |
| --- | ---: | ---: | ---: | ---: |
| 2012 | 670 | 16,122 | 16,147 | 16,315 |
| 2013 | 739 | 24,417 | 24,442 | 24,610 |
| 2014 | 737 | 33,095 | 33,120 | 33,288 |

The chronological split has **25 unavailable training labels per fold**: 23 target hours strictly after fit, and two more at or before fit under the two-hour lag. Future-train adds 168 post-fit origins per fold, each counted once by the origin check and once by the label check. The unknown-availability run counts all 73,634 purged training assignments across folds, not 73,634 unique observations or proven late arrivals. The purged result is **conditional**; it does not establish point-in-time data access, validate a real production pipeline, or measure forecasting accuracy.

## Reproduce

From a checkout or unpacked source distribution with FoldLedger installed (Python 3.11+):

```sh
python examples/run_beijing_pm25.py beijing-online
python examples/run_beijing_pm25.py beijing-offline \
  --source beijing-online/PRSA_data_2010.1.1-2014.12.31.csv
```

Use new output directories. The runner uses only the standard library and invokes `python -I -m foldledger` to audit through the installed package. It writes the verified CSV, two row manifests, the fixed fit times, three membership manifests, and four JSON/HTML report pairs. The case succeeds only if each audit returns the expected exit and status and all report counts match a separate check: it reads the raw CSV by column index and counts nonmissing target ordinals in fixed hour bands, without using the timestamp-based membership generator or FoldLedger's audit code. Offline replay does not contact UCI.
