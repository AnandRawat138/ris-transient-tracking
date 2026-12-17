# E6d error decomposition (16QAM, 30 runs per tau)

Change left to each receiver (A->B, % of |H|): conventional 43.0, pilot_interp 3.1, lut_temporal 4.7, lut_temporal+pilot 0.3

| tau (us) | receiver | static EVM % (before) | D % | predicted % | simulated % | rel. err % |
|---|---|---|---|---|---|---|
| 1 | conventional | 2.92 | 41.18 | 41.77 | 41.25 | +1.3 |
| 1 | pilot_interp | 3.68 | 7.37 | 8.58 | 8.61 | -0.4 |
| 1 | lut_temporal | 2.92 | 2.99 | 4.56 | 5.44 | -16.2 |
| 1 | lut_temporal+pilot | 3.68 | 1.13 | 4.44 | 5.30 | -16.4 |
| 5 | conventional | 2.92 | 38.32 | 38.48 | 38.43 | +0.1 |
| 5 | pilot_interp | 3.68 | 6.99 | 8.16 | 8.12 | +0.5 |
| 5 | lut_temporal | 2.92 | 4.13 | 5.30 | 6.16 | -13.9 |
| 5 | lut_temporal+pilot | 3.68 | 1.28 | 4.40 | 5.22 | -15.8 |
| 20 | conventional | 2.92 | 13.67 | 14.07 | 13.70 | +2.7 |
| 20 | pilot_interp | 3.68 | 2.23 | 4.76 | 4.73 | +0.6 |
| 20 | lut_temporal | 2.92 | 1.64 | 3.71 | 3.89 | -4.8 |
| 20 | lut_temporal+pilot | 3.68 | 0.38 | 4.22 | 4.45 | -5.0 |
| 50 | conventional | 2.92 | 6.74 | 7.52 | 7.33 | +2.6 |
| 50 | pilot_interp | 3.68 | 1.10 | 4.35 | 4.32 | +0.9 |
| 50 | lut_temporal | 2.92 | 0.74 | 3.41 | 3.46 | -1.6 |
| 50 | lut_temporal+pilot | 3.68 | 0.17 | 4.22 | 4.27 | -1.3 |
