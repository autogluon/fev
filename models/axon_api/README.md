# axon-retail-pro

axon-retail-pro is a zero-shot forecasting system from zerOm, served through an API. No weights are distributed.

- **Scope:** daily, weekly and monthly series with one target, with past and known future covariates. Outside that
  scope the system's forecast is seasonal naive, which the wrapper computes locally when the API answers `out_of_scope`.
- **Access:** evaluation keys are issued on request (see the model page linked from `benchmarks/fev_bench/models.yaml`).
  Set `AXON_API_KEY`.
- **First call:** the API runs on a machine that sleeps when idle and may take a few minutes to wake.

Reproduce the fev-bench results:

```bash
export AXON_API_KEY=...
python models/evaluate.py -m axon_api -n axon-retail-pro -b benchmarks/fev_bench/tasks.yaml -k '{"tier": "retail-pro"}'
```
