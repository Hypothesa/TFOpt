from tfopt import api
from tfopt.bundle import check_bundle
from tfopt.examples import write_example

# 1. Inputs: the synthetic example (or your own config.toml / input1.csv / input3.csv / network folder)
config_file = write_example("my-project")

# 2. Configure: config.toml plus overrides (or build api.RunConfig(input1=..., input3=..., network=..., results_dir=...,
#    time_unit=..., value_type=...); the last two have no default)
config = api.load_config(config_file, n_starts=4, prediction_transform="clip", plots=False)

# 3. Check the inputs
report = api.validate(config)
print(report.checks[["check", "status", "count"]])
if not report.ok:
    raise SystemExit("fix the inputs first")

# 4. Run (writes config.results_dir and the run bundle)
result = api.run(config, progress=lambda done, total, outcome: print(f"start {done}/{total}: {outcome.fun:.6g}"))
print("best objective", result.best_objective, "selected start", result.selected_start, "accepted", result.accepted)
print(result.kkt.conditions)

# 5. Read the results
results = api.read_results(config.results_dir)
alpha = results.sheets["Alpha Values"]  # mRNA, TF, Value
beta = results.sheets["Beta Values"]  # TF, PSite, Value, Source
print(alpha.head())
print("bundle ok:", check_bundle(result.bundle).ok)
