# Zonkey

[![arXiv](https://img.shields.io/badge/arXiv-2601.21768-b31b1b.svg)](https://arxiv.org/abs/2601.21768)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A hierarchical diffusion language model that learns its own units from UTF-8 bytes.**

Zonkey starts from an unusual idea. **A unit of text has a beginning but no hard end.**
Each byte that follows comes with a probability that it still belongs to the unit.
We call that probability its *existence*.

A single vector can then describe both what a unit says and how far it reaches.
Zonkey can sample one such vector from noise and unfold it into a variable amount
of text, without choosing a byte count in advance.

[How it works](#how-it-works) · [The current model](#the-current-model) ·
[Training](#training) · [Evaluation](#evaluation) ·
[Paper](https://arxiv.org/abs/2601.21768)

![A code at the center unfolds into phrase codes, word-like codes and finally the bytes of a sentence. Overlapping windows fade at their right edges.](figures/zonkey_decoding.png)

*Read from the center out. The sentence illustrates how a hierarchy unfolds. During
reconstruction, a learned Stitcher joins the overlapping windows. During generation,
the current model aligns them using their overlap and predicted existence.*

## How it works

### A word can carry a little of the next word

Consider `a zebra runs`. Suppose a unit starts at `z` and the model puts a 99% chance
of a new start at the space after `zebra`. If the intervening starts have negligible
probability, the space still belongs to the `zebra` window with about 1% probability.
The next window can give that same space nearly its full weight.

More generally, if the Splitter assigns start probability $p_j$ at position $j$,
the existence of position $i$ in a unit starting at $s$ is

$$
e_{s,i} = \prod_{j=s+1}^{i}(1-p_j), \qquad e_{s,s}=1.
$$

In practice, Zonkey evaluates a finite window and clips probabilities away from zero
and one for numerical stability. During training it samples
discrete starts to choose the windows. Inside each window, **Probabilistic Attention**
uses existence to bias how much the tokens can attend to each other. Overlapping
windows share the reconstruction loss for each position. These continuous paths let
the quality of the reconstruction teach the Splitter where to start a unit, even
though gradients do not pass through the sampled starts.

![Decoded windows from four Wikipedia articles, aligned to the source text. Bars show the predicted existence of each position.](figures/zonkey_real_units.png)

*An earlier character-level model decoding its own units. The dotted line marks the
next start. Look at the first example, where the window for “Melaleuca” also tries
to spell the beginning of “pearsonii”. Red letters are reconstruction errors.*

### The same idea works one level up

The Compressor maps a window to a point on a sphere. That point is one input to
the next level, which learns its own starts and compresses groups of those inputs.
The decoder predicts the contents and existence of the positions in a window in
parallel. Repeating the process gives three scales of text in the current model.

| Level | Input to a window | Window capacity | Dimensions of one code |
|---|---|---:|---:|
| L0 | UTF-8 bytes | 27 bytes | 512 |
| L1 | L0 codes | 16 children | 1,024 |
| L2 | L1 codes | 16 children | 2,048 |

The capacities bound computation. A window can represent a much shorter unit.
The model learns where to split without a supplied word vocabulary or boundary labels.

At L1 and L2 the decoder has to recover continuous child vectors. Random alternatives
can be easy to distinguish. To make a harder comparison, Zonkey hides a child
and asks the same network to guess it from its neighbors, without seeing the
parent code. The reconstruction has to beat that guess. Other alternatives include
nearby real codes, edited units and mixtures assembled from several examples.

<details>
<summary>Why use a guess from context?</summary>

![A geometry sketch comparing random negatives and masked context guesses under hard and soft boundaries.](figures/zonkey_hard_negatives.png)

Two occurrences of the same word can encode different continuations. The context
guess can therefore get the spelling right and still miss the target vector.
The diagram illustrates the motivation. It does not guarantee that every guess
is a useful negative.

</details>

### Generation through the codec

Start with a random point on the top-level sphere. At each denoising step, the
decoder proposes a sequence of child codes and their existence probabilities.
The Compressor maps that proposal back to the sphere. This estimate guides the
next step and also serves as input to the next prediction. Flow matching trains
the direction of movement on the sphere.

As the noise falls, L1 helps refine the proposed children **inside** the L2 loop.
The parent then recompresses the refined children together. At the end, the lower
levels unfold the resulting codes into bytes. The positions within a window are
decoded in parallel, while sampling the code itself takes multiple steps.

One unconditional draw generates one unit. The model can still produce misspelled
words and lose coherence across neighboring phrases. The current task is local
generation and reconstruction. Long-form continuation remains an open problem.

## The current model

The reference configuration on `main` is
[Arm C, three levels on eight GPUs](configs/l3_stacked_noar_gen_8gpu_arm_c.json).
It has **249.2 million parameters**. It uses a parallel draft and spherical flow
matching. Both autoregressive loss weights are zero at every level.

| Setting | Arm C |
|---|---|
| Data | English Wikipedia, `20231101.en`, first 95% of articles for training |
| Batch | 8 GPUs × 16 documents × up to 2,048 bytes per document |
| Schedule | 300,000 optimizer updates, with a 1,500-update warmup |
| Learning rates | Muon starts from a base of 0.0015 and Adam from 0.0001. Exponential decay reaches 10% of base at 200k and 1% at 220k, then stays flat. |
| At 220k | Freeze byte embeddings, L0 Splitter and L0 Compressor. Keep the L0 decoder trainable. |
| Gradient paths | Until 220k, losses reach one level down and the first denoising estimate is detached. At 220k, gradients can reach all trainable levels and both denoising passes. |
| Evaluation weights | Exponential moving averages with decay 0.995 and 0.999 |
| Sampling | 30 steps for an L0 draw, 150 for L1, 50 for L2. At L2 noise levels up to 0.7, refine L1 children with four inner steps. |

Freezing the L0 Splitter fixes its weights. It still samples starts during training.
The [schedule tests](tests/test_arm_c.py) cover both an uninterrupted run and
resuming across this transition.

**Which version does the paper describe?** The [arXiv paper](https://arxiv.org/abs/2601.21768)
describes an earlier model. Its [one-level diagram](figures/zonkey_level.png)
shows the earlier causal draft. The implementation still supports
[autoregression over codes](tests/test_ar.py) as a separate experiment.
The eight-GPU checkpoint was continued through several revisions of the losses
and learning rates. Starting from scratch with the configuration above runs the
current recipe and does not replay those earlier revisions.

## Training

Use a Linux environment with a CUDA-enabled PyTorch build compatible with your GPUs.
The [dependency pins](requirements.txt) describe a reference environment. The
eight-GPU continuation at step 275,000 used PyTorch 2.14.1 with CUDA 13.2 and
PyTorch Lightning 2.6.6.

```bash
git clone https://github.com/ARozental/Zonkey.git
cd Zonkey
python -m pip install -r requirements.txt
python -c "from datasets import load_dataset; load_dataset('wikimedia/wikipedia', '20231101.en')"
```

The dataset takes about 19 GB in the Hugging Face cache. Each input begins at the
start of an article. The data loader reserves byte IDs 0 and 1 for padding and
the document end marker. The model learns the extent of each unit separately.

### Start an eight-GPU run

```bash
CONFIG=configs/l3_stacked_noar_gen_8gpu_arm_c.json
python scripts/train.py --param_file "$CONFIG"
```

The trainer starts one process per GPU. The batch and window limits apply **per GPU**.
Changing `--num_gpus` changes the global batch. To check memory on different hardware,
see [the calibration script](scripts/calibrate_gpu.py). Set `ZONKEY_DATA_SEED` before
a fresh run to specify the article order.

| Output | Default location | Frequency |
|---|---|---|
| Numbered checkpoints | `checkpoints/<run>/epoch=…-step=….ckpt` | Every 5,000 updates |
| Recovery checkpoint | `checkpoints/<run>/latest.ckpt` | Every 1,000 updates |
| Samples and reconstructions | Training log and TensorBoard | Every 2,500 updates |
| Training metrics | `tensorboard_logs/<run>/` | Throughout training |

Set `ZONKEY_NO_TB_SERVER=1` to keep event logging without starting the TensorBoard
server. Use separate `ZONKEY_CKPT_DIR` and `ZONKEY_TB_DIR` roots for concurrent runs.

### Resume an interrupted run

Use the same model configuration and a full checkpoint. Set `CKPT` to the actual
checkpoint path and retain the recorded data order.

```bash
CONFIG=configs/l3_stacked_noar_gen_8gpu_arm_c.json
CKPT="checkpoints/<run>/latest.ckpt"
python scripts/train.py --param_file "$CONFIG" --resume "$CKPT"
```

A compatible native resume restores the optimizer and moving averages and applies
a 500-update warmup. Check the startup log for the restored step and data cursor.
The [cloud restart helper](scripts/cloud/run_forever.sh) searches the entire
checkpoint root for the newest file. Give it a dedicated root for each experiment.

## Evaluation

Use a CUDA device. Set `CKPT` and `CONFIG` as above, using the checkpoint you want
to evaluate and the configuration that produced it. The default
evaluation uses the primary moving average. Add `--ema_decay 0.999` to evaluate the
second average if present, or `--no_ema` to evaluate the online weights.

```bash
python scripts/evaluate.py "$CKPT" --param_file "$CONFIG" --n 128 --out evaluation.json
```

The [evaluation script](utils/evaluation.py) reports generated examples, vocabulary
hits, UTF-8 validity and length. Its L1 and L2 sweeps use 100 and 400 sampling
steps, which differ from the training log's settings. The reconstruction check
scores the first unit of held-out documents. Vocabulary hits measure familiar
spellings and say little about whether a sentence makes sense.

### Tests

```bash
python -m pip install pytest
python -m pytest -q tests
```

The multi-process training tests use the Wikipedia cache. The tests can run on CPU.

## Code map

| File | What to look for |
|---|---|
| [`models/zonkey.py`](models/zonkey.py) | Stacked levels, optimization, freezing and moving averages |
| [`models/zonkey_layer.py`](models/zonkey_layer.py) | Codec, losses, flow matching and child refinement |
| [`models/transformer.py`](models/transformer.py) | Attention and Transformer blocks |
| [`splitter/segment_splitter.py`](splitter/segment_splitter.py) | Start probabilities, window placement and shares |
| [`splitter/stitcher.py`](splitter/stitcher.py) | Learned reconstruction of overlapping windows |
| [`losses/reconstruction.py`](losses/reconstruction.py) | Reconstruction objectives for bytes and child codes |
| [`models/edit_negatives.py`](models/edit_negatives.py) | Local edits used during training |
| [`data/wiki_chars.py`](data/wiki_chars.py) | Byte encoding, shuffling and checkpoint data positions |
| [`configs/default_config.py`](configs/default_config.py) | Configuration options and their defaults |

## Citation

```bibtex
@article{rozental2026zonkey,
  title   = {Zonkey: A Hierarchical Diffusion Language Model with Differentiable
             Tokenization and Probabilistic Attention},
  author  = {Rozental, Alon},
  journal = {arXiv preprint arXiv:2601.21768},
  year    = {2026}
}
```

## License and contact

MIT, see [LICENSE](LICENSE). For questions, open a GitHub issue or write to alonzorz1@gmail.com.
