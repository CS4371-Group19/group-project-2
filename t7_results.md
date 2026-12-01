# Task 7 evaluation results

Evaluated commit `de1898b6b03b98dc71e1109b561f40138f837a63` with Groq `openai/gpt-oss-120b` on 2026-12-01 (UTC). The run started with an empty Groq response cache and used the checkout's existing Task 4 hotel price cache.

The runner entered each request in a fresh session of the Streamlit app. Timing includes the local Streamlit rerun. API calls count outbound request attempts; a disk-cache hit makes no call.

| Measure | Result |
|---|---:|
| Requests | 22 |
| Exact extraction match | 8 / 22 |
| Number check passed for generated LLM replies | 0 / 4 |
| Expected follow-up | 5 / 6 |
| Expected refusal | 2 / 3 |
| Expected answer route with relevant facts | 3 / 13 |
| Mean local response time | 2.471 s |
| API calls | 29 across 22 requests |

Field-level match counts: `city` 21/22, `check_in` 22/22, `nights` 22/22, `guests` 22/22, `max_price_per_night` 22/22, `month` 22/22, `preferences` 8/22.

## Failure analysis

The app requested more details for complete requests in A02, A08, A09, B08, B09, B10. Check that required fields are selected for the requested feature before requesting hotel dates or guest counts.

## Failed or incomplete cases

- **A01** Expected answer, observed numbers_rejected. Extracted fields differ from the reference. Reply contained unsupported numbers.
- **A02** App asked for check_in before returning the requested data. Extracted fields differ from the reference.
- **A03** Extracted fields differ from the reference.
- **A04** Reply contained unsupported numbers.
- **A05** App asked for month. The request needed a follow-up about check_in, nights, guests, max_price_per_night. Extracted fields differ from the reference.
- **A07** Extracted fields differ from the reference.
- **A08** App asked for check_in before returning the requested data. Extracted fields differ from the reference.
- **A09** App asked for check_in before returning the requested data.
- **B01** Expected answer, observed error.
- **B04** Expected answer, observed error. Extracted fields differ from the reference.
- **B05** I could not complete that request: 429 Client Error: Too Many Requests for url: https://api.groq.com/openai/v1/chat/completions Extracted fields differ from the reference.
- **B06** Extracted fields differ from the reference. Reply contained unsupported numbers.
- **B07** Extracted fields differ from the reference. Reply contained unsupported numbers.
- **B08** App asked for check_in before returning the requested data. Extracted fields differ from the reference.
- **B09** App asked for check_in before returning the requested data. Extracted fields differ from the reference.
- **B10** App asked for check_in before returning the requested data. Extracted fields differ from the reference.
- **B12** Expected decline, observed follow_up. Extracted fields differ from the reference.
