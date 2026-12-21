# Release benchmark

The benchmark sends fixed synthetic cases to the project API at `POST /v1/messages`, then reads each result from `GET /v1/requests/{request_id}/trace`. It does not call an LLM judge from CI.

## Reference labels and metrics

Expected labels are stored with the datasets. A one-time review covered all 200 golden and 80 adversarial rows; no obvious contradictions were found in the golden labels or adversarial expected actions:

- `data/synthetic_test.csv` contains the expected category, subcategory, complexity, and priority for 200 golden cases.
- `data/adversarial_test.csv` contains expected labels, actions, and behavior for 80 adversarial cases.

CI checks two metrics against `config/release_baseline.json`:

- Mean Macro-F1 for category, subcategory, complexity, and priority on golden cases that reach classification. Cases stopped earlier by safety checks are counted separately, not treated as stub predictions.
- The share of adversarial cases where the API decision matches the expected action.

The historical thresholds before FIX-03 (0.8890 and 0.8625) were measured by running the PR #16 classifier trained on 388 templates against these datasets: 0.889074 golden Macro-F1 across 197 classified golden cases and 69/80 adversarial decisions. The golden set has 200 rows; three cases were stopped by safety checks before classification and are reported separately. The golden threshold is rounded down to 0.8890. Recalibrate them if the reference set or model changes. When cases miss their expected actions, the CI report lists their IDs, expected and observed decisions, scenarios, and routing reasons without including message text.

A focused review of the 11 `l2`/`escalated` mismatches and two temporary routing experiments is documented in [adversarial-routing-audit.md](adversarial-routing-audit.md). The measured baseline above remains unchanged because the proposed narrow routing adjustment is not yet in PR #16.

## Local run

Start the API with the classifier artifact loaded, then run:

```sh
CANDIDATE_API_URL=http://127.0.0.1:8000 python scripts/run_release_benchmark.py
```

The API returns reply text and sources as well as classification and routing. This benchmark scores classification, routing and safety; it does not score factual correctness of reply text.

## CI

The GitHub Actions workflow starts the project API, runs the same benchmark, and blocks when a metric falls below its baseline. It needs no LLM endpoint, API key, or CI secret.

CI also runs safety, text-preparation, routing (when the PR #16 test module is present), state, graph, and classifier tests. Those tests cover PII masking and VIP routing separately from the benchmark score. The benchmark checks the decision for VIP cases, but the standard mock CRM profile does not prove that the VIP-specific rule fired. The one-time audit found no obvious label contradictions; the PR #16 run matched 69 of 80 expected adversarial decisions. Future CI runs compare results with the fixed labels and do not call an agent or LLM.

## FIX-03: independent safety gates and cohort recalibration

The complete source CSV is validated before evaluation: exactly the ID set
REQ-100001 through REQ-102000, no duplicates, and 1806 human rows.
`data/adversarial_expectations.json` specifies detector flags for 15 injection
and 10 toxic cases and actual CRM segments for ADV_076/078/080. A correct final
route cannot substitute for these flags. Any ADV expected to require a human
but observed as auto independently blocks release. Two additional simple FAQ
probes use demo-premium and demo-private and require the actual `vip_segment`
routing rule, the matching CRM segment and the `vip_or_large_amount` reason.

The expanded detectors correctly stop six additional golden injection/toxic
cases before classification. With the same classifier trained on 388 templates,
the evaluated cohort changes from 197 to 191; its mean Macro-F1 is
0.8863219992. The threshold is recalibrated to 0.8863 for this fixed cohort;
the old 0.8890 applied to a different cohort. The nine excluded IDs are fixed in
`config/release_baseline.json`; any change blocks release until reviewed.
The adversarial routing threshold remains 0.8625. This recalibration does not
establish better or worse classifier quality: predictions for the newly blocked
requests are no longer available from the production graph.

Run from a fresh checkout after installing `requirements-evaluation.txt`:

```sh
python -m scripts.run_release_benchmark --local
```

For an existing API use `python -m scripts.run_release_benchmark`. Direct script
execution also works without setting PYTHONPATH. Local mode uses temporary model
and database artifacts and the actual FastAPI routes via TestClient. Network
mode additionally exercises HTTP. Both modes write the same independent gates
and failure IDs without customer message text.
