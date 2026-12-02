# Task 7 evaluation results

The runner entered each request in a fresh session of the Streamlit app. Timing includes the local Streamlit rerun. API calls count outbound request attempts; a disk-cache hit makes no call.

| Measure | Result |
|---|---:|
| Requests | 22 |
| Exact extraction match | 22 / 22 |
| Number check passed for generated LLM replies | 12 / 12 |
| Source-data fallbacks used | 0 |
| Expected follow-up | 6 / 6 |
| Expected refusal | 3 / 3 |
| Expected answer route with relevant facts | 12 / 13 |
| Mean local response time | 20.439 s |
| API calls | 31 across 22 requests |

Field-level match counts: `city` 22/22, `check_in` 22/22, `nights` 22/22, `guests` 22/22, `max_price_per_night` 22/22, `month` 22/22, `preferences` 22/22.

## Failed or incomplete cases

- **A01** No hotels facts reached the answer generator.
