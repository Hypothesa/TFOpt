# Write the synthetic example project (config.toml, data/input1.csv, data/input3.csv, data/network)
tfopt example my-project
cd my-project

# Check the inputs against the configured time grids, then fit (64 starts by default; the example's config.toml uses 4)
tfopt validate --config config.toml
tfopt run --config config.toml --prediction-transform clip

# The same fit with tfopt-local (its options use underscores, as in earlier versions)
tfopt-local --config config.toml --prediction_transform clip

# Every run writes a run bundle; check it against the contract and its hashes
tfopt bundle --check results/results.tfopt.zip

# Regulatory readout tables and curve similarity as CSV
tfopt readout results --out results/readout
tfopt similarity results --out results/curve_similarity.csv
