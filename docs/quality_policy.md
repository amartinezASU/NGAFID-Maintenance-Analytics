# Pilot Data Quality Policy

- Preserve all original and extracted readings.
- Do not interpolate, impute, or generate replacement observations.
- Zero is not automatically a missing or invalid value.
- Flag flight/sensor combinations below 90% finite coverage.
- The 90% threshold is an analyst policy, not an aircraft safety limit.
- Coverage is calculated before any duplicate-resolution decisions.
- Review duplicate keys and conflicting readings; do not delete automatically.
- Do not automatically reject short recordings.
- This quality-review stage excludes zero rows.
- Any later exclusions must record the real affected keys, rule, and reason
  in data/quarantine, with reconciliation of retained and excluded rows.
- Review the coverage threshold in a later sensitivity analysis.