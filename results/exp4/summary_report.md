# Experiment 4: Effect of Target Function Characteristics

## Test Metrics Summary (Mean ± Std across seeds)

| Function | Test MAE | Test RMSE | Test Max Error | Gen. Gap (RMSE) | Focus Region MAE | Outside Focus MAE | Focus/Outside Ratio | Best Epoch | Train Time (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| f1_sin | 0.002180 ± 0.001493 | 0.002647 ± 0.001698 | 0.009992 ± 0.007177 | 0.000237 ± 0.000144 | 0.001704 ± 0.001405 | 0.002656 ± 0.001612 | 0.62 ± 0.17 | 1377.6 ± 225.0 | 7.88 ± 0.75 |
| f2_sinc | 0.118842 ± 0.011304 | 0.156850 ± 0.013022 | 0.439103 ± 0.053525 | -0.000541 ± 0.002841 | 0.021040 ± 0.005483 | 0.137194 ± 0.013579 | 0.16 ± 0.05 | 1661.2 ± 252.3 | 9.46 ± 0.96 |
| f3_abs | 0.005128 ± 0.000795 | 0.007201 ± 0.000828 | 0.037178 ± 0.004920 | -0.000056 ± 0.000284 | 0.015403 ± 0.001604 | 0.003986 ± 0.000788 | 3.97 ± 0.74 | 1542.2 ± 375.7 | 8.30 ± 1.98 |

## Error Region Highlights

- **f1_sin**: mean `x_at_max_error` = `3.1013`, mean `focus_to_outside_ratio` = `0.62`, mean `boundary_region_mae` = `0.003067`.
- **f2_sinc**: mean `x_at_max_error` = `1.6768`, mean `focus_to_outside_ratio` = `0.16`, mean `boundary_region_mae` = `0.120403`.
- **f3_abs**: mean `x_at_max_error` = `0.0012`, mean `focus_to_outside_ratio` = `3.97`, mean `boundary_region_mae` = `0.004735`.
