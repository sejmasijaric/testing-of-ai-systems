# 1. Setup

## 1.1 Install Docker

Install [Docker](https://docs.docker.com/engine/install/) for your system.

## 1.2 Get the image

The image `dockercontainervm/model-based-tig:2026` is on Docker Hub.
It is available for `linux/amd64` (Intel/AMD) and for `linux/arm64` (e.g., Apple Silicon).
The image contains all the dependencies of the project; do not install any new dependency on it.
The Devcontainer extension pulls the image automatically (see section 1.3).
To pull the image manually, use this command:

```bash
docker pull dockercontainervm/model-based-tig:2026
```

## 1.3 Use VSCode Devcontainer

1. Download [VSCode](https://code.visualstudio.com/Download) for your platform.
2. Install the Dev Containers extension.
3. Open the Command Palette in VSCode (`Ctrl+Shift+P`, or `Cmd+Shift+P` on macOS).
4. Run the command "Dev Containers: Open Folder in Container...".
5. Select the project folder.

The extension uses the `dockercontainervm/model-based-tig:2026` image to make a container, and you will develop inside it.
The container runs as the non-root user `tai_user`.
The Python interpreter is `/opt/venv/bin/python`, which VSCode selects by default.

Run all the commands of this README in a terminal of the container, from the project folder.

# 2. Trained models

The project contains two trained models:

- `models/mnist.pt`: the MNIST classifier (the model under test). Its accuracy on the test set is 99%.
- `models/vae_mnist.pt`: a Variational Autoencoder (VAE) trained on MNIST. Use it for the validity evaluation.

The code that defines the models is in the directory `networks`:

- `networks/classifier.py` defines the classifier (`Net`).
- `networks/vae.py` defines the VAE (`ConvVAE`) and the function `load_vae`.

The classifier uses normalized images (mean `0.1307`, standard deviation `0.3081`).
The VAE uses images with pixel values in `[0, 1]` (not normalized).
The functions in `tig/utils/torch_utils.py` convert the images between the two formats.

# 3. Run the project

The sections follow the macro-requirements of the project.

## 3.1 Seed pool

The command `python main.py` (see section 3.6) builds the seed pool first and shows these counts.

Selected class: `9`.

| Step | Images |
|---|---|
| Test images with label `9` | 1009 |
| Natural failures | 31 |
| Conversion failures | 9 (0.92% of the 978 correctly classified images) |
| Seeds | 969 |
| Valid seeds (see section 3.8) | 914 |

The generators start only from the valid seeds, i.e., the seeds that the validity oracle (section 3.8) considers valid.
A misclassification from an invalid seed is almost always invalid.
This filter does not count towards the budget, as the other filters.

## 3.2 Mutation

`Individual.mutate` (`tig/representation/individual.py`) changes the svg representation, not the pixels.
It copies the svg, so the parent individual does not change.
It selects one random point of the path (a control point or the end point of a Bézier curve, or the end point of a line) and moves it along x or y.
The offset is uniform in `[-MUTATION_EXTENT, +MUTATION_EXTENT]` (default `2.0` pixels), and the point stays inside the 28x28 image.
Thus, one mutation gives a small and smooth change of the stroke.
The global random generator selects the point, the axis, and the offset, so the same random seed gives the same mutation.

The figure shows the first test image with label `9` (random seed `0`): the original image, the converted image (png-svg-png), and the image after 1, 5, 10, 25, and 50 successive mutations.
"px changed" counts the pixels that differ from the converted image by more than `0.05`.
The classifier still predicts `9` after 50 mutations (85 pixels changed).

![Mutation steps](results/mutation/digit_9_index_0_mutation_steps.png)

## 3.3 Fitness

`ModelConfidenceFitness.get_fitness` (`tig/generation/model_confidence_fitness.py`) runs the classifier once on the image and computes:

```
fitness = p[reference_class] - max_{i != reference_class} p[i]
```

where `p` are the softmax probabilities of the classifier.
A positive fitness means the model predicts the reference class.
A negative fitness means a misclassification.
The value is continuous, so it decreases as the confidence in the reference class drops and another class gains confidence.
The generators minimize it, which moves the image towards the decision boundary and over it.
This is the fitness of Maryam et al. (ICST 2025).
We also considered the SINVAD fitness (Kang et al., 2024), i.e., the distance from the seed in the latent space of a VAE.
We did not choose it because our individuals are svg representations and not latent vectors, and because its value is constant until the prediction changes, so it does not guide hill climbing.

## 3.4 Random generator

`ImageGenerator.select_seeds` selects `num_seeds_to_select` different seeds (from the valid seeds) at random with the global random generator, so all generators start from the same seeds.

`RandomImageGenerator.generate` (`tig/generation/random_image_generator.py`) keeps a current image for each selected seed (at the start, the seed itself).
Until the budget (number of fitness evaluations) ends, it does these steps:

1. It selects one of the selected seeds at random.
2. It mutates the current image of that seed once and evaluates it (one fitness evaluation).
3. If the prediction is not the reference class, it keeps the image as a misclassification and restarts from the seed.
   Otherwise, the mutated image becomes the current image, also if its fitness is worse.

After `max_num_of_mutations_per_seed` mutations without a misclassification, it restarts from the seed, so the image does not drift too far.
The fitness never decides the next step (unguided search).
The seeds are not evaluated, because the seed pool guarantees that the model classifies them correctly.
A seed can give more than one misclassification, because the generator selects a seed at random at each step.

Each mutation costs one fitness evaluation, as in hill climbing.
Thus, the only difference between the two generators is that hill climbing uses the fitness to keep or discard each mutation.
A first version applied up to 50 mutations before each evaluation: it got 50 mutations for one evaluation, and it found more misclassifications than hill climbing only because of this.

Misclassifications with the default configuration (random seed `0`), top row: seed, bottom row: misclassification (validity in section 3.8):

![Random generator, random seed 0](results/random_generator/random_seed_0.png)

## 3.5 Hill climbing

`OnePlusOneImageGenerator.generate` (`tig/generation/one_plus_one_image_generator.py`) takes the selected seeds one after the other, and starts again from the first one if there is budget left.
For each seed, it does these steps:

1. It evaluates the seed. The evaluation counts towards the budget.
2. It mutates the current image `num_neighbors` times and evaluates each neighbor.
3. If the best neighbor has a lower fitness than the current image, the best neighbor becomes the current image.
   Otherwise, the search is in a local optimum and goes to the next seed.
4. If the current image is misclassified, it keeps it and goes to the next seed.
   Otherwise, it repeats from step 2, at most `max_num_of_mutations_per_seed` times.

The generator keeps only the mutations that lower the fitness, so the image moves step by step towards the decision boundary (see section 3.3).
It stops at the first misclassification, so the image stays close to the decision boundary and is more likely to be valid.
Going to the next seed after a misclassification or a local optimum explores more seeds, so the misclassifications are more diverse.

Misclassifications with the default configuration (random seed `0`), top row: seed, bottom row: misclassification (validity in section 3.8):

![Hill climbing, random seed 0](results/hill_climbing/random_seed_0.png)

The generator finds 21 misclassifications from 14 seeds.
After the 20 seeds, there is budget left, so it starts again from the first seed: thus, some seeds give two misclassifications.

## 3.6 Run the generators

```bash
python main.py --generator random
python main.py --generator hill
```

The command builds the seed pool of class `9` and the validity oracle, runs the generator, and shows the number of misclassifications, the coverage, and the number of valid misclassifications.
It saves these files in the directory `results/main/<generator>/random_seed_0`:

- `misclassification_<n>_seed_<seed>_predicted_<class>.png`: the seed and the misclassification side by side, with the expected and the predicted class, and the validity.
- `misclassification_<n>_seed_<seed>_predicted_<class>.svg`: the svg representation of the misclassification.
- `feature_map.png`: the feature map of the misclassifications (see section 3.7).
- `results.json`: the configuration, the seed pool counts, the validity threshold, the selected seeds, the coverage, the number of valid misclassifications, and the seed, predicted class, fitness, features, cell, reconstruction error, and validity of each misclassification.

The default configuration is: budget `2000`, `20` seeds, at most `20` mutations from a seed, `5` neighbors (hill climbing), mutation extent `2.0` pixels, random seed `0`.
To change it, use `--budget`, `--num-seeds`, `--max-mutations`, `--num-neighbors`, `--random-seed`, and `--digit`.
To see all the options, use `python main.py --help`.
Two runs with the same configuration and random seed give the same misclassifications.

Results with the default configuration, for random seeds `0` to `4`:

| Generator | Misclassifications | Average | Coverage (%) | Average (%) | Valid |
|---|---|---|---|---|---|
| Random | 8, 6, 6, 1, 4 | 5.0 | 4.13, 1.65, 4.96, 0.83, 3.31 | 2.98 | 8/8, 6/6, 5/6, 1/1, 3/4 |
| Hill climbing | 21, 22, 19, 15, 20 | 19.4 | 15.70, 14.05, 10.74, 9.92, 13.22 | 12.73 | 17/21, 16/22, 12/19, 11/15, 15/20 |

We chose the defaults with these runs:

- With a mutation extent of `1.0` pixel, the random generator often finds no misclassification (e.g., 0, 0, 0, 0, 1 with budget `500`).
- With `2.0` pixels, at most `50` mutations, and budget `1000`, hill climbing finds more misclassifications than random, but some runs have only 50% or less valid misclassifications (e.g., 3/7).
  At most `20` mutations keep the images closer to the seeds, and starting only from valid seeds removes the misclassifications of invalid seeds.
- With budget `1000`, the random generator finds only 0 to 4 misclassifications per run, so one invalid misclassification can make half of a run invalid.
  Budget `2000` gives more misclassifications per run.

## 3.7 Diversity: feature map

The feature map has two features, computed on the converted image (svg representation) with a pixel threshold of `0.5`:

- Boldness (`Individual.get_boldness_feature_value`): the number of pixels greater than or equal to the threshold.
- Orientation (`Individual.get_orientation_feature_value`): the angle of the digit from the vertical, in degrees.
  It is the angle of the regression line `x = slope * y + intercept` of the digit pixels, i.e., `arctan(slope)`.
  It is negative if the top of the digit leans to the left and positive if it leans to the right.
  We first used the main axis of the pixels (principal component), but it gives an almost horizontal axis for 9s with a wide loop, i.e., angles near ±80 degrees for digits that do not lean.

`FeatureMap` (`tig/evaluation/feature_map.py`) computes the ranges and the number of cells from the 914 valid seeds (calibration inputs), converted as the generated images:

- The range of each feature goes from its minimum to its maximum value on the seeds: boldness from 30 to 186 pixels, orientation from -34 to 31 degrees.
  A misclassification outside the range goes in the first or in the last cell.
- The number of cells of each feature follows the Sturges rule, `ceil(log2(N)) + 1`, i.e., 11 cells for 914 seeds, thus 11x11 = 121 cells.
  The Freedman-Diaconis rule gives about 29x22 = 638 cells: with 5 to 20 misclassifications per run, almost all the cells would stay empty.

Only the misclassifications go in the map.
The coverage is the number of cells with at least one misclassification, divided by the number of cells.
`python main.py` shows the coverage and saves the feature map (section 3.6).

The coverage of the default configuration is in section 3.6.
Hill climbing has a higher coverage in every run, because it finds more misclassifications and from more seeds.

<p>
  <img src="results/feature_map/random_random_seed_0.png" alt="Feature map, random, random seed 0" width="49%">
  <img src="results/feature_map/hill_random_seed_0.png" alt="Feature map, hill climbing, random seed 0" width="49%">
</p>

## 3.8 Validity

`tig/evaluation/validity.py` uses the VAE `models/vae_mnist.pt`: the VAE reconstructs a realistic digit well, so a high reconstruction error means an invalid input.

- `compute_reconstruction_errors`: the reconstruction error is the mean squared error between the image (pixel values in `[0, 1]`) and its reconstruction.
  The reconstruction decodes the mean of the latent distribution, without sampling, so the same image always has the same error.
- `get_validator`: it fits a gamma distribution (location fixed to `0`, because the errors are positive) to the reconstruction errors of the calibration images.
  The threshold is the 95% quantile of the fitted distribution: 95% of the probability mass is below it.
- `Validator.is_valid`: a misclassification is valid if its reconstruction error is less than the threshold.

The calibration images are the 5949 training images with label `9`, converted (png-svg-png) as the generated images.
They do not overlap with the seeds (test images), and the conversion makes them comparable with the generated images, which are converted svg representations.
The threshold is `0.01224`, and 93.6% of the calibration images are below it.
`main.py` computes the threshold before running the generator, and the threshold is the same in every run.
Only the misclassifications are evaluated.

With the default configuration, all the runs for random seeds `0` to `4` have more than 50% valid misclassifications (see section 3.6): from 75% to 100% for random, and from 63% to 81% for hill climbing.
Hill climbing has a lower valid rate, because it moves each image until the model changes its prediction.
The figures in sections 3.4 and 3.5 show the invalid misclassifications in red.

## 3.9 Comparison: random vs hill climbing

```bash
python compare.py
```

The command runs both generators `--num-runs` times (default `10`).
For each run, it chooses a random seed at random and records it; both generators use the random seed of the run, so they select the same seeds.
Both generators use the same classifier, class, valid seeds, budget (`2000`), number of selected seeds (`20`), and mutation settings (mutation extent `2.0` pixels, at most `20` mutations from a seed).
The validity threshold and the cells of the feature map are computed once, before the runs, and are the same for every run.
The command shows each run, the averages, a Mann-Whitney U test (hill climbing greater than random), and whether each requirement holds.
It saves `compare_results.json` (configuration, random seeds, results of each run) and `comparison.png` in the directory `results/compare`.
To repeat an experiment, use `--random-seeds` with the recorded random seeds.

Results of 10 runs with the random seeds 870490424, 1698706028, 417100861, 879272143, 2093782955, 561651197, 1025873263, 672903839, 2066089343, 1539679090
(`python compare.py --random-seeds 870490424 1698706028 417100861 879272143 2093782955 561651197 1025873263 672903839 2066089343 1539679090`):

| Generator | Misclassifications (mean ± std) | Coverage (mean ± std) | Valid rate (mean, min over the runs) |
|---|---|---|---|
| Random | 6.2 ± 4.7 | 3.88% ± 2.22% | 95%, 80% |
| Hill climbing | 17.9 ± 2.6 | 12.23% ± 1.60% | 75%, 67% |

![Comparison of the generators](results/compare/comparison.png)

All the requirements hold:

- Hill climbing has a higher average number of misclassifications (17.9 vs 6.2, Mann-Whitney U p = 0.0002) and a higher average coverage (12.23% vs 3.88%, p = 0.0001).
- Each run of each generator has more than 50% valid misclassifications (minimum 80% for random and 67% for hill climbing).
- Each generator finds on average more than 1 misclassification.

Hill climbing finds more misclassifications because it keeps only the mutations that lower the fitness, so each image moves towards the decision boundary.
Its misclassifications are more diverse because they come from more seeds.
Random has a higher valid rate: it finds misclassifications mostly from seeds close to the decision boundary, which need few changes, while hill climbing changes each image until the prediction changes.

## 3.10 Demo of the conversion png-svg-png

The script `main_demo.py` shows some examples on how to use the code.
It does these steps for one image of the MNIST test set:

1. It converts the image to an svg representation (png-svg), and then converts the svg representation to an image again (svg-png).
2. It gets the prediction of the classifier `models/mnist.pt` for the original image and for the converted image.
3. It uses the VAE `models/vae_mnist.pt` to reconstruct the original image and the converted image.

Run this command:

```bash
python main_demo.py
```

The command uses the second test image with label `5` (index `1`).
If the MNIST dataset is not in the directory `data`, the command downloads it.
The command shows the label and the two predictions.
It saves these files in the directory `results/demo`:

- `digit_5_index_1_original.png`: the original image.
- `digit_5_index_1.svg`: the svg representation of the image (png-svg).
- `digit_5_index_1_rasterized.png`: the rasterized svg representation, i.e., the converted image (svg-png).
- `digit_5_index_1_vae.png`: four images. 
  The top row shows the original image and its VAE reconstruction. 
  The bottom row shows the converted image and its VAE reconstruction.

To select a different image, use `--digit` and `--index`.
For example, this command uses the fourth test image with label `7`:

```bash
python main_demo.py --digit 7 --index 3
```

The VAE samples the latent vector. 
Thus, the reconstruction is random. 
The command sets the random seed to `0`. 
Thus, two executions with the same arguments give the same reconstruction. 
To change the random seed, use `--random-seed`.
To change the directory of the files, use `--output-dir`.
To see all the options, use `python main_demo.py --help`.

# 4. Project structure

The code of the project is in the directory `tig`.
Each subdirectory agrees with a part of the requirements:

| Directory | Contents |
|---|---|
| `tig/representation` | Model-based representation of an input: conversion png-svg-png and mutation (`Individual`). |
| `tig/seeds` | Seed pool: inputs of the selected class that the model classifies correctly, also after the conversion. |
| `tig/generation` | Fitness functions and image generators (random and hill climbing). |
| `tig/evaluation` | Diversity (feature map) and validity (VAE) of the misclassifications. |
| `tig/utils` | Conversion of tensors and arrays, datasets, and random generators. |
| `tig/experiment.py` | Steps shared by `main.py` and `compare.py`: seed pool, validity oracle, valid seeds, generators, evaluation of a run. |

The scripts in the project folder:

| Script | Contents |
|---|---|
| `main.py` | One run of a generator: seed pool, generation, diversity, validity, plots (section 3.6). |
| `compare.py` | Comparison of the generators over several runs (section 3.9). |
| `make_figures.py` | Figures of the README (sections 3.2 to 3.7). |
| `main_demo.py` | Demo of the conversion png-svg-png (section 3.10). |

The functions and the methods that you must implement raise `NotImplementedError`.
Their docstrings tell what they should do.
Do not change the names, the parameters, nor the content of the functions, methods, and classes that exist.
You can add new functions, methods, classes, and files.

A "seed" is an input image that a generator starts from.
A "random seed" is the value that initializes the random generators.
