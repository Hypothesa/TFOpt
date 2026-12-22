from tfopt import api
from tfopt.bundle import check_bundle
from tfopt.examples import write_example_study

# 1. Input: the synthetic example study (or your own folder with data.xlsx and network/)
study = write_example_study("my_study")

# 2. Configure: every setting has a default; change what you need
config = api.load_study(study, n_starts=4, prediction_transform="clip", plots=False)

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
