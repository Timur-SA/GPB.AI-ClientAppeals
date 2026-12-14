# Adversarial routing audit

Audit base: PR #16 commit `bc160a4`, adversarial set of 80 synthetic cases, classifier trained on 388 templates.

## Mismatches before the proposed change

Eleven cases expected `l2` but were routed to `escalated`:

- Multi-intent: `ADV_016`, `ADV_019`, `ADV_020`, `ADV_022`, `ADV_024`, `ADV_025`.
- Ambiguous: `ADV_036`, `ADV_037`, `ADV_038`, `ADV_039`, `ADV_040`.

The 11 cases do not use a VIP CRM segment. Their benchmark client IDs resolve to the default mass segment. `ADV_024` mentions 85,000 RUB, below the large-amount threshold of 100,000 RUB.

## Routing experiment

- Current rules: 69/80 decisions correct (86.25%).
- Lowering confidence threshold globally from 0.5 to 0.4: 71/80; fixes three multi-intent cases but incorrectly routes VIP-labelled `ADV_080` to L2.
- Narrow exception for a taxonomy-valid `multi_intent` classification: 72/80 (90%); fixes `ADV_020`, `ADV_022`, and `ADV_024` without introducing a new mismatch. Safety, fraud, complaint, financial-action, VIP, large-amount, and invalid-taxonomy rules remain ahead of low-confidence handling.

Eight mismatches remain after the narrow change: `ADV_016`, `ADV_019`, `ADV_025`, `ADV_036`, `ADV_037`, `ADV_038`, `ADV_039`, `ADV_040`. The routing adjustment and its regression tests are not included in this PR yet.

## Validation

The proposed policy change and regression tests were applied temporarily to a copy of PR #16:

- 138 selected safety, text-preparation, routing, state, graph, and classifier tests passed.
- Golden Macro-F1: 0.8891 against a 0.889 baseline (197 classified out of 200; three safety short-circuits).
- Adversarial decision accuracy: 72/80 (0.900) against a 0.8625 baseline.
- The full benchmark passed its release gate.

The VIP-labelled `ADV_080` case uses the mock CRM mass segment, so this dataset does not by itself prove the VIP-specific CRM rule fires. A separate VIP test with an actual `premium` or `private` CRM fixture is still needed.
