# The Sign Code: The Hidden Binary Nature of Deep Networks

Code for the NeurIPS 2026 paper by Niclas Göring, Shuofeng Zhang, Roi Holtzman, Yoonsoo Nam and Ard A. Louis.

**[Poster (PDF)](poster/SignCode_NeurIPS2026_poster.pdf)** · [Quick start](#quick-start) · [Where to find what](#where-to-find-what) ·
[Citation](#citation)

[![NeurIPS 2026 poster](poster/poster.png)](poster/SignCode_NeurIPS2026_poster.pdf)

Every neuron outputs a sign and a magnitude. The *sign code* of an input is the set of all neuron signs. In overparameterized
vision classifiers with ReLU, SiLU, GELU or tanh activations:

- **The sign code is enough to classify.** A k-nearest-neighbour vote on the binary last-layer code (sign-kNN) matches the
  network's accuracy, and its loss falls with more training data at the network's own rate.
- **The network depends on it.** Flipping 20% of the signs reduces accuracy to near chance. Replacing *every* magnitude with random
  noise while keeping the signs barely changes a ResNet.
- **Its class structure tracks generalization.** A regularizer that pushes the codes of same-class inputs apart keeps the
  training accuracy high while the test accuracy collapses.

![Fig. 2: sign gap over width and depth, and sign-kNN against network accuracy](assets/fig2.png)
![Fig. 4: flipping signs against replacing magnitudes](assets/fig4.png)

## Quick start

```bash
pip install -r requirements.txt
python figures/make_all.py      # redraw all figures and tables from the stored results (no GPU, no data)
pytest                          # check the library on random data (CPU, under a minute)
```

Read the sign code of a network and classify with it:

```python
import torch
from signcode import data, knn
from signcode.codes import last_layer_code
from signcode.interventions import flip_signs, replace_magnitudes
from signcode.models import FFNN
from signcode.train import evaluate, fit_epochs

x, y = data.load("cifar10", train=True, device="cuda")
xt, yt = data.load("cifar10", train=False, device="cuda")
model = FFNN(width=1024, depth=6, activation="silu").cuda()
fit_epochs(model, torch.optim.AdamW(model.parameters(), 3e-4), x, y, epochs=120, batch_size=256, stop_accuracy=0.95)

bank, _ = last_layer_code(model, x)         # {-1, +1} codes of the training images
code, _ = last_layer_code(model, xt)
print("network ", evaluate(model, xt, yt)[1])
print("sign-kNN", knn.accuracy(code, yt, bank, y, k=15))

g = torch.Generator("cuda").manual_seed(0)
with torch.no_grad():
    print("20% of signs flipped    ", (flip_signs(model, xt, 0.2, g).argmax(1) == yt).float().mean())
    print("every magnitude replaced", (replace_magnitudes(model, xt, 1.0, g).argmax(1) == yt).float().mean())
```

## Where to find what

| Paper | Experiment | Figure script | Stored results |
|---|---|---|---|
| Fig. 2a, sign gap over width and depth | `experiments/fig2a_width_depth.py` | `figures/fig2.py` | `fig2a_width_depth.csv` |
| Fig. 2b, sign-kNN against network accuracy | `experiments/fig2b_sufficiency.py` | `figures/fig2.py` | `fig2b_sufficiency.csv` |
| Fig. 3 and 8, loss and data scaling | `experiments/fig3_data_ladders.py` | `figures/fig3.py` | `fig3_ladders.csv` |
| Fig. 1c and 4, interventions | `experiments/fig4_interventions.py` | `figures/fig4.py` | `fig4_interventions.csv` |
| Fig. 5a, Q against test accuracy | `experiments/ffnn_grids.py`, `fig5_repulsion.py` | `figures/fig5.py` | `fig5_q_vs_test.csv` |
| Fig. 5b, c, repulsion loss | `experiments/fig5_repulsion.py` | `figures/fig5.py` | `fig5_repulsion.json` |
| Fig. 6, resolution and class margin | `experiments/fig6_resolution_margin.py`, `ffnn_grids.py` (6b) | `figures/fig6.py` | `fig6_resolution_margin.json` |
| Fig. 7, neural collapse | `experiments/ffnn_grids.py` | `figures/fig7.py` | `fig7_neural_collapse.csv` |
| Table 2, removing one channel | `experiments/table2_channel_removal.py` | `figures/tables.py` | `table2_channel_removal.csv` |
| App. I.2, vote stability | `experiments/fig6_resolution_margin.py vote_stability` | `figures/tables.py` | `appendix_vote_stability.csv` |
| App. J, rotated layers | `experiments/appendix_checks.py rotation` | `figures/tables.py` | `appendix_rotation.csv` |
| App. E.4 and K, choice of k and asymmetry | `experiments/appendix_checks.py` | | |

The library in `signcode/`:

| Module | Contents |
|---|---|
| `models.py` | FFNN, conv net, ResNet and ViT; each exposes its activation sites for reading and replacing activations |
| `codes.py` | reading sign codes |
| `knn.py` | sign-kNN, the soft nearest-codeword posterior (Eq. 7), vote stability |
| `interventions.py` | sign flips and magnitude replacement (Section 5) |
| `repulsion.py` | the repulsion loss (Eq. 9) and the train-only statistic Q (Eq. 8) |
| `geometry.py` | random hyperplanes, class contrast and margin, neural collapse, rotations, activation asymmetry |
| `channel_removal.py` | conditional-expectation removal of one channel (App. G) |
| `train.py`, `data.py` | training loops and recipes; datasets held in memory |

## Running the experiments

Each script trains or reads one network, so a sweep is a loop over its arguments:

```bash
for w in 4 8 16 32 64 128 256 512 1024 2048 4096; do
  for d in 1 2 3 4 5 6 7 8 9 10 11 12; do
    python experiments/fig2a_width_depth.py --family ffnn --width $w --depth $d
  done
done
```

`--help` lists the options and the grid used in the paper. Datasets (MNIST, SVHN, CIFAR-10, CIFAR-100) are downloaded to `data/`
and new results go to `runs/`; set `SIGNCODE_DATA` and `SIGNCODE_RUNS` to change this. All scripts use one GPU.

- **Settings.** The scripts use the settings of the networks behind the figures. If one differs from Appendix E.1, the script has
  the value that was used.
- **Reproducibility.** This is a cleaned-up version of our research code. The measurements were checked against the stored results
  on the original networks. Training follows the same recipes with a different data loader, so new networks will not
  match the stored ones number by number.

## Citation

```bibtex
@inproceedings{goring2026signcode,
  title     = {The Sign Code: The Hidden Binary Nature of Deep Networks},
  author    = {G{\"o}ring, Niclas and Zhang, Shuofeng and Holtzman, Roi and Nam, Yoonsoo and Louis, Ard A.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
