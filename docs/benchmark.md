# Synthetic benchmark

Measured November 30, 2026 on Apple M3 Max, arm64 macOS 26.3.1, CPython 3.14.6, using the installed FoldLedger 1.0.0 wheel. One warm-up and five timed subprocesses for each workload; median and min–max are wall times. The timer covers process startup, CSV reads and validation, the audit, JSON serialization, and capture of stdout. Input generation, report assertions, and HTML rendering are not timed. Files were generated locally and the warm-up likely populated filesystem caches; these are not cold-disk or production-capacity measurements.

| Rows | Folds | Memberships | CSV bytes | Findings | Median | Min–max | Memberships/s at median |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 5 | 50,000 | 2,359,369 | 8,750 | 0.177 s | 0.175–0.178 s | 282,952 |
| 100,000 | 5 | 500,000 | 23,591,429 | 42,440 | 1.448 s | 1.436–1.453 s | 345,195 |

Each fold deliberately repeats the same half-train/half-test assignment over 1,000 shared groups. Every 17th training label is unknown; every 11th test feature vector is late. The script checks the analytic finding total and exit code on every trial. Witnesses were capped at 10 per check per fold, so the larger case emitted 44,772 JSON bytes. This benchmark is not a comparison with scikit-learn: split generation and metadata auditing are different operations. Peak memory and randomized input order were not benchmarked.

```sh
python benchmarks/benchmark.py --rows 10000 --folds 5 --repeats 5
python benchmarks/benchmark.py --rows 100000 --folds 5 --repeats 5
```
