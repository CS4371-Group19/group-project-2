# Task 6: Best Month to Visit Chicago

We averaged Chicago's daily temperatures by calendar month using the 2020–2024
course temperature file. For reported incidents, we summed Task 1's community
area counts to obtain each Chicago year-month total. We then averaged each
calendar month's three totals from 2022–2024.

For each month, we calculated the absolute difference between its mean
temperature and 70°F. We scaled that difference and the average reported
incident count separately to the 0–1 range across the twelve months:
`scaled(x) = (x - min(x)) / (max(x) - min(x))`. Months were sorted by
`100 × (1 - 0.70 × scaled_temperature_gap - 0.30 × scaled_incident_count)`,
with higher scores preferred. We prioritized comfortable temperatures and used
reported incident volume as a secondary factor. Those counts give historical
context and do not estimate a visitor's personal safety.

| Rank | Month | Mean temperature (°F), 2020–2024 | Distance from 70°F | Mean reported incidents, 2022–2024 | Score |
|---:|---|---:|---:|---:|---:|
| 1 | September | 68.56 | 1.44 | 22,397.67 | 74.43 |
| 2 | June | 73.15 | 3.15 | 21,995.33 | 73.67 |
| 3 | May | 62.18 | 7.82 | 21,342.00 | 69.16 |

September ranked first because its mean temperature was closest to 70°F.
June was slightly warmer and had fewer average reported incidents. May's lower
reported incident count partly offset its cooler temperature. The full results
are in `task6/output/t6_best_months.csv`.
