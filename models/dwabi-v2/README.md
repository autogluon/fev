# D-wabi 2 on FEV-Bench

Submitted configuration: Chronos-3 Large in the eight-member pool **plus** the `dwabi==0.2.0` peer-calibrated quantile overlay (reverse-anchor half blend). That is more than replacing Chronos-2 with Chronos-3: the package fits each task from an immutable earlier calibration reference, then applies a frozen per-task overlay that can peer-select a member anchor or blend it 50/50 with the base law when same-task validation support exists. Points, routes and TimeH2O eligibility stay on the native D-wabi axes.

Use `dwabi==0.2.0` with the main and Chronos-3 provider environments. Set `DWABI_CHRONOS3_PYTHON` to the Chronos-3 interpreter and stage the pinned checkpoints under `checkpoints/`. [Environment and checkpoint guide](https://github.com/AbishekSriramulu/dwabi/blob/v0.2.0/docs/FEV.md)

The frozen calibration reference contains aggregate scaled quantile losses and issue and availability times from earlier FEV windows. The forecaster excludes the receiving task’s source family and considers only windows completed before fitting. This asset is for the noncommercial FEV-Bench configuration. [Provider attribution and terms](https://github.com/AbishekSriramulu/dwabi/blob/v0.2.0/docs/FEV.md#checkpoint-attribution)

From the FEV checkout root, download and verify the reference before starting the stock evaluator.

```sh
curl --fail --location --output dwabi-v2-fev-calibration.json \
  https://github.com/AbishekSriramulu/dwabi/releases/download/v0.2.0/dwabi-v2-fev-calibration.json &&
printf '%s  %s\n' 'bf2acc06b84154465f3435223140c5ded64a02cca651b14c7634229568048631' \
  dwabi-v2-fev-calibration.json | sha256sum --check &&
env -u DWABI_FEV_POLICY python -B -u models/evaluate.py -m dwabi-v2 -d \
  -b benchmarks/fev_bench/tasks.yaml -n dwabi-v2 \
  -k '{"method":"native_cutoff","checkpoint_root":"checkpoints","peer_reference":"dwabi-v2-fev-calibration.json"}'
```

The evaluator writes `dwabi-v2.csv` in the working directory and records the training and inference phases for each task.
