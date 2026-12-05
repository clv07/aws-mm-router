## Table 1. SLO attainment (% of requests), all requests

| Trace | Policy | Met all | TTFT | TPOT | Deadline | ok |
|---|---|---|---|---|---|---|
| Poisson 60%, seed 1 | `rr` | **58.0** | 67.0 | 78.6 | 69.6 | 112/112 |
| Poisson 60%, seed 1 | `least` | **73.2** | 84.8 | 84.8 | 84.8 | 112/112 |
| Poisson 60%, seed 1 | `ect` | **85.7** | 98.2 | 86.6 | 98.2 | 112/112 |
| Poisson 60%, seed 1 | `adaptive` | **84.8** | 94.6 | 89.3 | 95.5 | 112/112 |
| Poisson 60%, seed 1 | `stage` | **85.7** | 98.2 | 87.5 | 98.2 | 112/112 |
| Poisson 60%, seed 1 | `stage-split` | **84.8** | 94.6 | 89.3 | 95.5 | 112/112 |
| Poisson 100%, seed 1 | `rr` | **38.8** | 50.0 | 71.3 | 59.0 | 169/178 |
| Poisson 100%, seed 1 | `least` | **37.6** | 50.6 | 70.8 | 64.6 | 178/178 |
| Poisson 100%, seed 1 | `ect` | **53.9** | 74.7 | 72.5 | 82.0 | 178/178 |
| Poisson 100%, seed 1 | `adaptive` | **33.7** | 46.6 | 69.7 | 65.2 | 178/178 |
| Poisson 100%, seed 1 | `stage` | **52.8** | 73.6 | 73.6 | 83.7 | 178/178 |
| Poisson 100%, seed 1 | `stage-split` | **56.2** | 69.7 | 78.7 | 86.0 | 178/178 |
| Poisson 100%, seed 2 | `ect` | **38.5** | 57.5 | 62.0 | 63.1 | 179/179 |
| Poisson 100%, seed 2 | `stage` | **46.9** | 61.5 | 70.4 | 74.9 | 179/179 |
| Poisson 100%, seed 2 | `stage-split` | **37.4** | 45.8 | 77.1 | 71.5 | 179/179 |
| Bursty 70%, seed 1 | `rr` | **28.6** | 36.5 | 71.4 | 42.9 | 124/126 |
| Bursty 70%, seed 1 | `least` | **31.0** | 36.5 | 73.0 | 38.9 | 126/126 |
| Bursty 70%, seed 1 | `ect` | **34.1** | 46.8 | 70.6 | 57.1 | 126/126 |
| Bursty 70%, seed 1 | `adaptive` | **23.8** | 31.7 | 74.6 | 42.1 | 126/126 |
| Bursty 70%, seed 1 | `stage` | **39.7** | 47.6 | 73.0 | 61.9 | 126/126 |
| Bursty 70%, seed 1 | `stage-split` | **46.0** | 49.2 | 85.7 | 63.5 | 126/126 |

## Table 2. Latency, median / p95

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
| Poisson 100%, seed 2 | `ect` | 32.9 / 174.5 | 19.3 / 154.5 | 96 / 405 |
| Poisson 100%, seed 2 | `stage` | 25.4 / 129.8 | 14.1 / 108.7 | 89 / 425 |
| Poisson 100%, seed 2 | `stage-split` | 35.1 / 133.9 | 18.9 / 117.5 | 88 / 440 |
| Bursty 70%, seed 1 | `rr` | 51.2 / 822.7 | 30.8 / 809.5 | 91 / 965 |
| Bursty 70%, seed 1 | `least` | 68.4 / 357.1 | 50.0 / 344.6 | 90 / 455 |
| Bursty 70%, seed 1 | `ect` | 34.2 / 154.3 | 17.3 / 126.6 | 88 / 350 |
| Bursty 70%, seed 1 | `adaptive` | 39.7 / 234.0 | 26.2 / 194.4 | 90 / 480 |
| Bursty 70%, seed 1 | `stage` | 24.9 / 164.1 | 11.4 / 138.5 | 90 / 342 |
| Bursty 70%, seed 1 | `stage-split` | 20.5 / 168.7 | 10.8 / 158.6 | 85 / 316 |

## Table 3. Met all SLOs (%), by modality

| Trace | Policy | chat | text | image | audio |
|---|---|---|---|---|---|
| Poisson 60%, seed 1 | `ect` | 95 (n=59) | 80 (n=25) | 75 (n=12) | 69 (n=16) |
| Poisson 60%, seed 1 | `adaptive` | 90 (n=59) | 72 (n=25) | 83 (n=12) | 88 (n=16) |
| Poisson 60%, seed 1 | `stage` | 95 (n=59) | 76 (n=25) | 75 (n=12) | 75 (n=16) |
| Poisson 60%, seed 1 | `stage-split` | 83 (n=59) | 88 (n=25) | 92 (n=12) | 81 (n=16) |
| Poisson 100%, seed 1 | `ect` | 60 (n=93) | 49 (n=35) | 55 (n=22) | 39 (n=28) |
| Poisson 100%, seed 1 | `adaptive` | 20 (n=93) | 49 (n=35) | 59 (n=22) | 39 (n=28) |
| Poisson 100%, seed 1 | `stage` | 55 (n=93) | 54 (n=35) | 45 (n=22) | 50 (n=28) |
| Poisson 100%, seed 1 | `stage-split` | 48 (n=93) | 60 (n=35) | 64 (n=22) | 71 (n=28) |
| Poisson 100%, seed 2 | `ect` | 43 (n=83) | 49 (n=35) | 27 (n=37) | 25 (n=24) |
| Poisson 100%, seed 2 | `stage` | 60 (n=83) | 49 (n=35) | 24 (n=37) | 33 (n=24) |
| Poisson 100%, seed 2 | `stage-split` | 35 (n=83) | 46 (n=35) | 30 (n=37) | 46 (n=24) |
| Bursty 70%, seed 1 | `ect` | 33 (n=64) | 34 (n=29) | 43 (n=14) | 32 (n=19) |
| Bursty 70%, seed 1 | `adaptive` | 22 (n=64) | 28 (n=29) | 21 (n=14) | 26 (n=19) |
| Bursty 70%, seed 1 | `stage` | 38 (n=64) | 38 (n=29) | 50 (n=14) | 42 (n=19) |
| Bursty 70%, seed 1 | `stage-split` | 42 (n=64) | 41 (n=29) | 57 (n=14) | 58 (n=19) |

## Table 4. Ablation, live, Poisson 100% seed 1

| Run | Met all | TTFT | TPOT | Deadline | E2E p50 / p95 (s) |
|---|---|---|---|---|---|
| `stage-split` | **56.2** | 69.7 | 78.7 | 86.0 | 18.4 / 75.0 |
| `stage-split --no-hold` | **28.7** | 39.9 | 69.7 | 59.6 | 25.0 / 137.2 |
| `stage-split --reverse-weight 0` | **65.2** | 73.6 | 87.1 | 88.8 | 17.0 / 57.7 |
| `stage-split --no-learn` | **69.7** | 81.5 | 85.4 | 93.8 | 14.3 / 65.8 |
| `stage` | **52.8** | 73.6 | 73.6 | 83.7 | 18.6 / 67.7 |
| `ect` | **53.9** | 74.7 | 72.5 | 82.0 | 19.4 / 72.3 |

## Table 5. Splits, stage-split runs

| Trace / run | Requests | Split | Decoded on planned dst | Back on src | Other node | Failed | Reused KV (prompt_n=1) | Copy p50 / p95 (s) | KV MB p50 |
|---|---|---|---|---|---|---|---|---|---|
| poisson-load0.6-s1 | 112 | 46 (41%) | 22 | 17 | 7 | 0 | 46/46 | 0.80 / 1.19 | 29 |
| poisson-load1.0-s1 | 178 | 65 (37%) | 32 | 25 | 8 | 0 | 65/65 | 0.79 / 1.16 | 38 |
| poisson-load1.0-s2 | 179 | 84 (47%) | 44 | 27 | 13 | 0 | 84/84 | 0.78 / 1.23 | 39 |
| onoff-load0.7-s1 | 126 | 52 (41%) | 31 | 13 | 8 | 0 | 52/52 | 0.80 / 1.18 | 29 |
| poisson-load1.0-s1 (nohold) | 178 | 33 (19%) | 12 | 17 | 4 | 0 | 33/33 | 0.94 / 1.29 | 38 |
| poisson-load1.0-s1 (norev) | 178 | 58 (33%) | 36 | 10 | 12 | 0 | 58/58 | 0.79 / 1.23 | 38 |
| poisson-load1.0-s1 (nolearn) | 178 | 64 (36%) | 35 | 19 | 10 | 0 | 64/64 | 0.78 / 1.20 | 38 |

Pairs (src>actual dst), all stage-split runs: c7a>m8g 151, c7a>c7a 72, c7a>c7i 50, c7i>c7i 49, c7i>m8g 47, c7i>c7a 15, m8g>m8g 7, m8g>c7a 6, m8g>c7i 5
Copy time as share of the request's TTFT: median 3%, p95 12%

Copy fit, n=402: copy_s = 0.694 + bytes / 306 MB/s   (router default: 0.53 + bytes / 247 MB/s, from idle-node copies)
