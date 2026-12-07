Live, AMX-on cluster (c7a.2xlarge, c7i.2xlarge with AMX, m8g.xlarge). A point run more than once
shows the mean, then each run in the order it ran. Failed requests count as missing every SLO.

## Met all SLOs (% of requests)

| Trace | `rr` | `least` | `ect` | `adaptive` | `stage` | `stage-split` |
|---|---|---|---|---|---|---|
| Poisson 60%, seed 1 | 58.0 | 73.2 | **85.7** | 84.8 | 85.7 | 84.8 |
| Poisson 100%, seed 1 | 38.8 | 37.6 | 53.9 | 33.7 | 56.7 (52.8, 60.7) | **59.6** (56.2, 62.9) |
| Poisson 100%, seed 2 | 26.3 | 20.1 | 38.5 | 23.5 | **46.9** | 41.9 (37.4, 46.4) |
| Bursty 70%, seed 1 | 28.6 | 31.0 | 34.1 | 23.8 | 39.7 | **46.0** |

## TTFT SLO met (% of requests)

| Trace | `rr` | `least` | `ect` | `adaptive` | `stage` | `stage-split` |
|---|---|---|---|---|---|---|
| Poisson 60%, seed 1 | 67.0 | 84.8 | **98.2** | 94.6 | 98.2 | 94.6 |
| Poisson 100%, seed 1 | 50.0 | 50.6 | 74.7 | 46.6 | **77.2** (73.6, 80.9) | 71.9 (69.7, 74.2) |
| Poisson 100%, seed 2 | 35.8 | 27.9 | 57.5 | 29.6 | **61.5** | 51.4 (45.8, 57.0) |
| Bursty 70%, seed 1 | 36.5 | 36.5 | 46.8 | 31.7 | 47.6 | **49.2** |

## TPOT SLO met (% of requests)

| Trace | `rr` | `least` | `ect` | `adaptive` | `stage` | `stage-split` |
|---|---|---|---|---|---|---|
| Poisson 60%, seed 1 | 78.6 | 84.8 | 86.6 | **89.3** | 87.5 | 89.3 |
| Poisson 100%, seed 1 | 71.3 | 70.8 | 72.5 | 69.7 | 73.9 (73.6, 74.2) | **81.2** (78.7, 83.7) |
| Poisson 100%, seed 2 | 61.5 | 65.9 | 62.0 | 63.7 | 70.4 | **76.8** (77.1, 76.5) |
| Bursty 70%, seed 1 | 71.4 | 73.0 | 70.6 | 74.6 | 73.0 | **85.7** |

## Deadline met (% of requests)

| Trace | `rr` | `least` | `ect` | `adaptive` | `stage` | `stage-split` |
|---|---|---|---|---|---|---|
| Poisson 60%, seed 1 | 69.6 | 84.8 | **98.2** | 95.5 | 98.2 | 95.5 |
| Poisson 100%, seed 1 | 59.0 | 64.6 | 82.0 | 65.2 | 86.0 (83.7, 88.2) | **86.2** (86.0, 86.5) |
| Poisson 100%, seed 2 | 39.7 | 36.9 | 63.1 | 43.6 | 74.9 | **77.4** (71.5, 83.2) |
| Bursty 70%, seed 1 | 42.9 | 38.9 | 57.1 | 42.1 | 61.9 | **63.5** |

Failed requests: `rr` Poisson 100%, seed 1: 9; `rr` Poisson 100%, seed 2: 5; `rr` Bursty 70%, seed 1: 2

## Latency, median / p95 (first run of each point)

| Trace | Policy | E2E (s) | TTFT (s) | TPOT (ms) |
|---|---|---|---|---|
| Poisson 60%, seed 1 | `rr` | 17.5 / 521.0 | 8.6 / 498.3 | 85 / 956 |
| Poisson 60%, seed 1 | `least` | 13.4 / 85.8 | 3.6 / 63.3 | 84 / 316 |
| Poisson 60%, seed 1 | `ect` | 9.7 / 55.9 | 0.4 / 29.0 | 74 / 273 |
| Poisson 60%, seed 1 | `adaptive` | 11.3 / 48.1 | 0.6 / 29.3 | 82 / 241 |
| Poisson 60%, seed 1 | `stage` | 10.2 / 47.7 | 0.5 / 28.3 | 76 / 301 |
| Poisson 60%, seed 1 | `stage-split` | 12.0 / 53.2 | 3.5 / 32.9 | 69 / 252 |
| Poisson 100%, seed 1 | `rr` | 29.8 / 853.2 | 14.3 / 825.0 | 90 / 933 |
| Poisson 100%, seed 1 | `least` | 32.3 / 81.4 | 17.8 / 67.1 | 91 / 317 |
| Poisson 100%, seed 1 | `ect` | 19.4 / 72.3 | 8.0 / 51.6 | 87 / 347 |
| Poisson 100%, seed 1 | `adaptive` | 23.0 / 132.5 | 10.0 / 89.6 | 95 / 418 |
| Poisson 100%, seed 1 | `stage` | 18.6 / 67.7 | 8.5 / 40.0 | 86 / 375 |
| Poisson 100%, seed 1 | `stage-split` | 18.4 / 75.0 | 5.7 / 60.9 | 83 / 374 |
| Poisson 100%, seed 2 | `rr` | 61.9 / 869.7 | 46.1 / 840.3 | 104 / 904 |
| Poisson 100%, seed 2 | `least` | 67.7 / 273.8 | 47.8 / 235.7 | 105 / 615 |
| Poisson 100%, seed 2 | `ect` | 32.9 / 174.5 | 19.3 / 154.5 | 96 / 405 |
| Poisson 100%, seed 2 | `adaptive` | 49.3 / 201.8 | 27.5 / 168.0 | 104 / 577 |
| Poisson 100%, seed 2 | `stage` | 25.4 / 129.8 | 14.1 / 108.7 | 89 / 425 |
| Poisson 100%, seed 2 | `stage-split` | 35.1 / 133.9 | 18.9 / 117.5 | 88 / 440 |
| Bursty 70%, seed 1 | `rr` | 51.2 / 822.7 | 30.8 / 809.5 | 91 / 965 |
| Bursty 70%, seed 1 | `least` | 68.4 / 357.1 | 50.0 / 344.6 | 90 / 455 |
| Bursty 70%, seed 1 | `ect` | 34.2 / 154.3 | 17.3 / 126.6 | 88 / 350 |
| Bursty 70%, seed 1 | `adaptive` | 39.7 / 234.0 | 26.2 / 194.4 | 90 / 480 |
| Bursty 70%, seed 1 | `stage` | 24.9 / 164.1 | 11.4 / 138.5 | 90 / 342 |
| Bursty 70%, seed 1 | `stage-split` | 20.5 / 168.7 | 10.8 / 158.6 | 85 / 316 |

## Met all SLOs (%), by modality

| Trace | Policy | chat | text | image | audio |
|---|---|---|---|---|---|
| Poisson 60%, seed 1 | `ect` | 94.9 | 80.0 | 75.0 | 68.8 |
| Poisson 60%, seed 1 | `adaptive` | 89.8 | 72.0 | 83.3 | 87.5 |
| Poisson 60%, seed 1 | `stage` | 94.9 | 76.0 | 75.0 | 75.0 |
| Poisson 60%, seed 1 | `stage-split` | 83.1 | 88.0 | 91.7 | 81.2 |
| Poisson 100%, seed 1 | `ect` | 60.2 | 48.6 | 54.5 | 39.3 |
| Poisson 100%, seed 1 | `adaptive` | 20.4 | 48.6 | 59.1 | 39.3 |
| Poisson 100%, seed 1 | `stage` | 59.1 (54.8, 63.4) | 57.1 (54.3, 60.0) | 40.9 (45.5, 36.4) | 60.7 (50.0, 71.4) |
| Poisson 100%, seed 1 | `stage-split` | 52.2 (48.4, 55.9) | 61.4 (60.0, 62.9) | 68.2 (63.6, 72.7) | 75.0 (71.4, 78.6) |
| Poisson 100%, seed 2 | `ect` | 43.4 | 48.6 | 27.0 | 25.0 |
| Poisson 100%, seed 2 | `adaptive` | 14.5 | 42.9 | 27.0 | 20.8 |
| Poisson 100%, seed 2 | `stage` | 60.2 | 48.6 | 24.3 | 33.3 |
| Poisson 100%, seed 2 | `stage-split` | 43.4 (34.9, 51.8) | 50.0 (45.7, 54.3) | 35.1 (29.7, 40.5) | 35.4 (45.8, 25.0) |
| Bursty 70%, seed 1 | `ect` | 32.8 | 34.5 | 42.9 | 31.6 |
| Bursty 70%, seed 1 | `adaptive` | 21.9 | 27.6 | 21.4 | 26.3 |
| Bursty 70%, seed 1 | `stage` | 37.5 | 37.9 | 50.0 | 42.1 |
| Bursty 70%, seed 1 | `stage-split` | 42.2 | 41.4 | 57.1 | 57.9 |

## Ablation: `stage-split` with one component off, met all SLOs (%)

| Run | Removes | Poisson 100%, seed 1 | Bursty 70%, seed 1 |
|---|---|---|---|
| `stage-split` | nothing (full policy) | 59.6 (56.2, 62.9) | 46.0 |
| `stage-split --no-hold` | holding at the router | 28.7 | 26.2 |
| `stage-split --reverse-weight 0` | delay added to neighbours, in the score | 65.2 | 39.7 |
| `stage-split --no-learn` | online correction of prompt/decode time | 69.7 | 45.2 |
| `stage-split --no-interference` | interference model (each request predicted alone) | 66.9 | 45.2 |
| `stage` | EP+D split | 56.7 (52.8, 60.7) | 39.7 |
| `ect` | stage model, router queue and split | 53.9 | 34.1 |

## Run-to-run variation (same policy and trace, run twice)

| Policy | Trace | Runs | Difference |
|---|---|---|---|
| `stage` | Poisson 100%, seed 1 | 52.8, 60.7 | 7.9 |
| `stage-split` | Poisson 100%, seed 1 | 56.2, 62.9 | 6.7 |
| `stage-split` | Poisson 100%, seed 2 | 37.4, 46.4 | 8.9 |

## Splits, `stage-split` runs

| Trace | Run | Requests | Split | Decoded on planned dst | Back on src | Other node | Failed | Reused KV (prompt_n=1) | Copy p50 / p95 (s) | KV MB p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Poisson 60%, seed 1 | `stage-split` 20261205T0221 | 112 | 46 (41%) | 22 | 17 | 7 | 0 | 46/46 | 0.80 / 1.19 | 29 |
| Poisson 100%, seed 1 | `stage-split` 20261205T0255 | 178 | 65 (37%) | 32 | 25 | 8 | 0 | 65/65 | 0.79 / 1.16 | 38 |
| Poisson 100%, seed 2 | `stage-split` 20261205T0331 | 179 | 84 (47%) | 44 | 27 | 13 | 0 | 84/84 | 0.78 / 1.23 | 39 |
| Bursty 70%, seed 1 | `stage-split` 20261205T0405 | 126 | 52 (41%) | 31 | 13 | 8 | 0 | 52/52 | 0.80 / 1.18 | 29 |
| Poisson 100%, seed 1 | `stage-split --no-hold` 20261205T0440 | 178 | 33 (19%) | 12 | 17 | 4 | 0 | 33/33 | 0.94 / 1.29 | 38 |
| Poisson 100%, seed 1 | `stage-split --reverse-weight 0` 20261205T0458 | 178 | 58 (33%) | 36 | 10 | 12 | 0 | 58/58 | 0.79 / 1.23 | 38 |
| Poisson 100%, seed 1 | `stage-split --no-learn` 20261205T0515 | 178 | 64 (36%) | 35 | 19 | 10 | 0 | 64/64 | 0.78 / 1.20 | 38 |
| Poisson 100%, seed 1 | `stage-split` 20261205T2243 | 178 | 60 (34%) | 35 | 17 | 8 | 0 | 60/60 | 0.81 / 1.22 | 38 |
| Bursty 70%, seed 1 | `stage-split --no-hold` 20261205T2326 | 126 | 32 (25%) | 10 | 14 | 8 | 0 | 32/32 | 0.87 / 1.27 | 34 |
| Bursty 70%, seed 1 | `stage-split --reverse-weight 0` 20261205T2342 | 126 | 49 (39%) | 27 | 15 | 7 | 0 | 49/49 | 0.84 / 1.17 | 29 |
| Bursty 70%, seed 1 | `stage-split --no-learn` 20261205T2358 | 126 | 46 (37%) | 27 | 12 | 7 | 0 | 46/46 | 0.81 / 1.14 | 29 |
| Bursty 70%, seed 1 | `stage-split --no-interference` 20261206T0228 | 126 | 62 (49%) | 46 | 12 | 4 | 0 | 62/62 | 0.76 / 1.24 | 29 |
| Poisson 100%, seed 1 | `stage-split --no-interference` 20261206T0244 | 178 | 83 (47%) | 61 | 17 | 5 | 0 | 83/83 | 0.75 / 1.18 | 29 |
| Poisson 100%, seed 2 | `stage-split` 20261206T0409 | 179 | 73 (41%) | 40 | 27 | 6 | 0 | 73/73 | 0.82 / 1.27 | 49 |

Pairs (src>actual dst), all runs: c7a>m8g 327, c7a>c7a 129, c7i>m8g 106, c7i>c7i 99, c7a>c7i 86, c7i>c7a 27, m8g>m8g 14, m8g>c7a 11, m8g>c7i 8

Copy time as share of the request's TTFT: median 3%, p95 13%

Copy fit, n=807: copy_s = 0.683 + bytes / 298 MB/s   (router default: 0.53 + bytes / 247 MB/s, from idle-node copies)
