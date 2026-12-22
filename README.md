# Predictive Uncertainty Using Deep Ensembles
A reduced experimental reproduction of *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles* (Lakshminarayanan, Pritzel & Blundell, 2017; arXiv:1612.01474).

## Run
Python 3.12 was used. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python experiment.py
```

The script automatically downloads the four MNIST IDX gzip files from the CVDF mirror into `data/`. It uses CPU computation only. The output directory contains three PNG figures and a JSON file with the actual metrics and seeds. Existing results are included for inspection. For another location, use `--data-dir` and `--output-dir`. On Windows activate the virtual environment with `.venv\\Scripts\\activate` instead.

## Experiments
- Toy regression: 20 noisy cubic observations on [-4,4], comparison of five MSE-trained networks, one Gaussian NLL network and five Gaussian NLL networks. Evaluation uses 1,000 noisy observations inside and 1,000 outside the training interval. The Gaussian ensemble combines the predictive means and variances, not just point predictions.
- MNIST: five independently initialized MLP classifiers (784-128-64-10; ReLU, softmax), trained on the same fixed stratified 20,000-image training subset, 12 epochs each. All 10,000 official test examples are evaluated. Metrics: accuracy, NLL, class-averaged Brier score, 15-bin expected calibration error. Pixel-shuffled test images are used as a synthetic shift test, not a separate real-world OOD dataset.
- Seeds 42–46 are fixed; the single baseline is seed 42. Ensembles of three and five use nested members. The mean of the five individual metrics provides a second baseline.
- This is a reduced reproduction, not an exact replication; no adversarial training, batch normalization, MC-dropout, ImageNet or SVHN experiments.

## Files
- `experiment.py` — complete implementation, training and evaluation.
- `requirements.txt` — required Python packages.
- `results/metrics.json` — measured results and software versions.
- `results/*.png` — generated plots.
- `results/run.log` — execution log.

The dataset is not redistributed; it is downloaded on demand. AI assistance was used to develop, execute, and document this implementation. Review the code and report before academic submission.

## Reference
Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474). NeurIPS 30.
