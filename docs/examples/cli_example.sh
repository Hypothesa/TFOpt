# Write the synthetic example study: one folder with data.xlsx, network/ and a tfopt.toml for the settings
tfopt example my_study

# Check the folder, then fit (64 starts by default; the example's tfopt.toml uses 4)
tfopt validate my_study
tfopt run my_study --prediction-transform clip

# Separate files as in earlier versions, with tfopt-local (its options use underscores)
tfopt example my-project --separate-files
tfopt-local --config my-project/config.toml --prediction_transform clip

# The results are in my_study/results_tfopt, with a run bundle; check it against the contract and its hashes
tfopt bundle --check my_study/results_tfopt/results_tfopt.tfopt.zip

# Regulatory readout tables and curve similarity as CSV
tfopt readout my_study/results_tfopt
tfopt similarity my_study/results_tfopt
