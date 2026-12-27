# Databricks' official OfficeQA scorer

`reward.py` is Databricks' official OfficeQA scorer, unchanged below its six-line provenance header
(five comment lines and a blank line). `NOTICE` is copied verbatim from the same revision per
Apache 2.0 §4(d); the full Apache License 2.0 text is in the repository root
[`LICENSE`](../../../../LICENSE). Every generated Harbor task copies this directory into its
verifier.

The OfficeQA Pro v2 dataset itself (`databricks/officeqa-pro-v2`) is not included in this
repository; users download it separately from Hugging Face (see [`../../README.md`](../../README.md)).

- Source: <https://github.com/databricks/officeqa/blob/main/reward.py>
- Revision: `7b9a3c154ef9fb40215bb67934afc43e6799de16`

To check that the code below the header is the upstream file:

```bash
diff <(tail -n +7 nooa_officeqa/official/reward.py) \
  <(curl -fsSL https://raw.githubusercontent.com/databricks/officeqa/7b9a3c154ef9fb40215bb67934afc43e6799de16/reward.py)
```

`tests/test_harbor.py` checks the same with a hash of that code.
