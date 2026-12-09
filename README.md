# D-DNet — A Dual Deep Neural Network Framework for High-Efficiency Operational PM2.5 and AOD550 Forecasting with Data Assimilation

D-DNet combines PredNet and DANet to forecast PM2.5 and AOD550 and assimilate satellite AOD. This repository accompanies the [paper](https://doi.org/10.1029/2025JH000949). The original [GitHub release](https://github.com/shengjuancai/D-DNet/releases/tag/v1.0) and [Zenodo archive](https://doi.org/10.5281/zenodo.14987021) are available for citation.

## Install

```bash
git clone https://github.com/shengjuancai/D-DNet.git
cd D-DNet
conda env create -f environment.yml
conda activate ddnet
```

The example below runs on CPU. For GPU acceleration, use a CUDA and cuDNN runtime compatible with the installed TensorFlow version. [TensorFlow GPU configurations](https://www.tensorflow.org/install/source#gpu)

## Run all six scripts on a small example

The example generates synthetic fields on a 6 × 12 grid and trains each model for one epoch. The generated files and checkpoints go in `demo/`.

```bash
python examples/create_demo_data.py
python PredNet/PredNet_training.py --config demo/config.yaml
python PredNet/PredNet_forecasting_5days.py --config demo/config.yaml --for-danet-training
python DANet/DANet_training.py --config demo/config.yaml
python PredNet/PredNet_forecasting_5days.py --config demo/config.yaml
python DANet/DANet_testing.py --config demo/config.yaml
python PredNet/PredNet_forecasting_long.py --config demo/config.yaml
python D-DNet/DDNet_operal_forecasting.py --config demo/config.yaml
```

## Use the published models

The `model/` directory contains the two HDF5 models. The matching normalization files are [dic_norm_prednet.json](norm/dic_norm_prednet.json) and [dic_norm_danet.json](norm/dic_norm_danet.json). Each entry gives the lower and upper bounds used to scale that channel. To use your own data, set the paths in `config.yaml`, or copy it and pass its path with `--config`. Relative paths inside the YAML are resolved against the directory containing that YAML file.

| Configuration key | Expected files on the model grid |
| --- | --- |
| `path_eac4_loc` | An NPZ containing two 2-D arrays, `lon` and `lat`. The repository includes the 241 × 480 grid in `results/eac4_lon_lat.npz`. |
| `path_eac4` | A timestamped NPY with channels `t2m, u10, v10, pm2p5, z, aod550, tcwv`. |
| `path_emis` | An NPZ per pollutant and timestamp, with the 2-D emission field as the last stored array. The two placeholders are pollutant (`bc` or `oc`) and timestamp. |
| `path_cams` | A timestamped NPY with channels `pm2p5, aod550` for each forecast initialization. |
| `path_modis` | A timestamped 2-D NPY in the MODIS longitude order used by the original preprocessing. The loader shifts longitudes by half the grid width and uses the predicted AOD where the observation is NaN. |
| `path_refer`, `path_cams_oper`, `path_cams_5days` | Optional notebook inputs with channels `pm2p5, aod550`. The independent five-day CAMS path takes initialization and valid-time timestamps. |
| `path_correlation_nc` | NetCDF input for the correlation notebook, containing `pm2p5, t2m, u10, v10, z, tcwv, bcaod550, omaod550, aod550` on a common grid. |

Use UTC timestamps in `YYYYMMDDHH` format. The published grid is 0.75° × 0.75° and the model time step is three hours. PM2.5 is stored in kg/m³ and AOD550 is dimensionless. Multiply PM2.5 by 10⁹ to report µg/m³.

The source datasets are [EAC4](https://doi.org/10.24381/d58bbf47), [CAMS-GLOB-ANT](https://doi.org/10.24381/1d158bec), [CAMS-TEMPO](https://doi.org/10.24380/ks45-9147), [CAMS forecasts](https://doi.org/10.24381/04a0b097), and the MODIS [MOD08](https://doi.org/10.5067/MODIS/MOD08_D3.061) and [MYD08](https://doi.org/10.5067/MODIS/MYD08_D3.061) products. Prepare these inputs as regridded arrays using the filenames and channel order above.

### Forecast and evaluate

| Script | Purpose |
| --- | --- |
| `PredNet/PredNet_forecasting_5days.py` | Generate an independent forecast from each CAMS initialization between `start_test` and `end_test`. Each start has its own output directory. |
| `DANet/DANet_testing.py` | Apply DANet to the saved PredNet forecasts at selected start times whose verification windows fit in the test period. |
| `PredNet/PredNet_forecasting_long.py` | Run a continuous PredNet forecast from one initial condition through `end_test`. |
| `D-DNet/DDNet_operal_forecasting.py` | Run the continuous forecast and assimilate AOD every `da_freq` steps, which defaults to 12 hours. |

Run the desired script from the repository root, using the same command as in the example and the configuration for your data. The default independent forecast uses a 120-hour horizon. With the default 2019 start interval, the final initialization is 31 December 2019 at 12:00 UTC and its inputs must extend through 5 January 2020 at 12:00 UTC. The two continuous scripts stop at the last three-hour step within the configured test period. Outputs use the valid time in each filename and are saved to the `path_out_*` directories.

### Retrain

1. Run `PredNet/PredNet_training.py`. PredNet training needs EAC4 inputs starting three hours before the first target time with the default one-frame configuration.
2. Set `trained_prednet` to the desired PredNet checkpoint, then run `PredNet/PredNet_forecasting_5days.py --for-danet-training` with that configuration. This generates the forecast inputs for the DANet training period.
3. Run `DANet/DANet_training.py`, then point `trained_danet` at the new checkpoint if you want to use it for evaluation.

Training writes a checkpoint and validation history to the configured paths. The training scripts reserve 10% of selected samples for validation. The default date ranges are June 2011 through December 2017 for PredNet training, 2018 for DANet training, and 2019 for evaluation. `random_seed` controls the sample splits and DANet case selection in this code.

## Visualize

The following commands run the notebooks after the small example above. Each notebook writes its figures or CSV to the configured figure directory. Cartopy may download Natural Earth coastlines the first time the archived figure notebook runs.

```bash
export DDNET_CONFIG="$PWD/demo/config.yaml"
mkdir -p demo/executed
jupyter nbconvert --to notebook --execute --output-dir="$PWD/demo/executed" corr_analysis/*.ipynb figures/*.ipynb visual/*.ipynb
```

| Notebook | Output |
| --- | --- |
| `figures/Figures.ipynb` | Paper figures from the bundled 2019 metrics and the archived fields for three dates. |
| `visual/visual_operational_forecasting.ipynb` | Continuous D-DNet, PredNet and CAMS scores, threshold curves, metrics JSONs and field maps. |
| `visual/visual_pred_compare.ipynb` | Independent PredNet and CAMS forecasts for one initialization, including maps and skill by lead. |
| `visual/visual_pred_compare-iniCAMS-iniEAC4-ave_11-17.ipynb` | Mean independent PredNet and CAMS skill across sampled initializations. |
| `visual/visual_dann-ave.ipynb` and `visual/visual_da.ipynb` | DANet analysis skill by lead and maps of an individual assimilation case. |
| `visual/regional analysis.ipynb` | Regional boundaries, score time series and threshold curves for D-DNet and CAMS. |
| `corr_analysis/Correlation Analysis.ipynb` | Pairwise correlations of nine EAC4 fields. |
| `visual/test.ipynb` | The archived 2019 metric series as a tidy CSV. |

The published metric JSONs store Pearson correlation as `R`. Plots that square the correlation label it as Pearson r².

## License

D-DNet is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation.
