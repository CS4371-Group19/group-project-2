# Task 7 evaluation results

Evaluated commit `7d4bf4e097541d639e6f09b9aa18cfa829834815` with Groq `openai/gpt-oss-120b` on 2026-12-01 (UTC). The run started with an empty Groq response cache and used the checkout's existing Task 4 hotel price cache. Groq requests started at least 15 seconds apart. HTTP 429 responses could trigger one retry with a wait of up to 70 seconds. API call counts include retry attempts, and elapsed times include any pacing and retry waits.

The runner entered each request in a fresh session of the Streamlit app. Timing includes the local Streamlit rerun. API calls count outbound request attempts; a disk-cache hit makes no call.

| Measure | Result |
|---|---:|
| Requests | 22 |
| Exact extraction match | 14 / 22 |
| Number check passed for generated LLM replies | 1 / 13 |
| Expected follow-up | 5 / 6 |
| Expected refusal | 2 / 3 |
| Expected answer route with relevant facts | 4 / 13 |
| Mean local response time | 24.434 s |
| API calls | 37 across 22 requests |

Field-level match counts: `city` 22/22, `check_in` 22/22, `nights` 22/22, `guests` 22/22, `max_price_per_night` 22/22, `month` 22/22, `preferences` 14/22.

## Failed or incomplete cases

- **A01** Expected answer, observed numbers_rejected. Reply contained unsupported numbers.
- **A02** Expected answer, observed numbers_rejected. Extracted fields differ from the reference. Reply contained unsupported numbers.
- **A04** Reply contained unsupported numbers.
- **A05** App asked for month. The request needed a follow-up about check_in, nights, guests, max_price_per_night. Extracted fields differ from the reference.
- **A07** Extracted fields differ from the reference.
- **A08** No seasonal_outlook facts reached the answer generator. Extracted fields differ from the reference. Reply contained unsupported numbers.
- **A09** Expected answer, observed numbers_rejected. Reply contained unsupported numbers.
- **B01** Expected answer, observed numbers_rejected. Reply contained unsupported numbers.
- **B04** Expected answer, observed numbers_rejected. Extracted fields differ from the reference. Reply contained unsupported numbers.
- **B05** No nearby facts reached the answer generator. Reply contained unsupported numbers.
- **B06** Reply contained unsupported numbers.
- **B07** Extracted fields differ from the reference. Reply contained unsupported numbers.
- **B08** No lowest_outlook facts reached the answer generator. Extracted fields differ from the reference. Reply contained unsupported numbers.
- **B10** Expected answer, observed numbers_rejected. Reply contained unsupported numbers.
- **B12** Expected decline, observed follow_up. Extracted fields differ from the reference.
