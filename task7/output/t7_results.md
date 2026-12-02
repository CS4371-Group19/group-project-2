# Task 7 evaluation results

The runner entered each request in a fresh session of the Streamlit app. Timing includes the local Streamlit rerun. API calls count outbound request attempts; a disk-cache hit makes no call.

| Measure | Result |
|---|---:|
| Requests | 22 |
| Exact extraction match | 20 / 22 |
| Number check passed for generated LLM replies | 9 / 11 |
| Source-data fallbacks used | 2 |
| Expected follow-up | 6 / 6 |
| Expected refusal | 3 / 3 |
| Expected answer route with relevant facts | 11 / 13 |
| Mean local response time | 1.397 s |
| API calls | 3 across 22 requests |

Field-level match counts: `city` 21/22, `check_in` 22/22, `nights` 22/22, `guests` 22/22, `max_price_per_night` 22/22, `month` 22/22, `preferences` 21/22.

## Failed or incomplete cases

- **A01** No hotels facts reached the answer generator.
- **A04** Reply contained unsupported numbers.
- **B04** Reply contained unsupported numbers.
- **B05** Expected answer, observed error.
- **B10** Extracted fields differ from the reference.
- **B12** Extracted fields differ from the reference.
