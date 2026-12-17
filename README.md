# Zonkey

[![arXiv](https://img.shields.io/badge/arXiv-2601.21768-b31b1b.svg)](https://arxiv.org/abs/2601.21768)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**A hierarchical language model with the tokenizer inside the network.**

Zonkey is trained from raw characters. Each level cuts its input into units, compresses every unit
into one vector, its *code*, and unfolds a code back into the whole unit in a single parallel step.
The codes of one level are the tokens of the next, so characters become word-like units and those
become longer ones. Text is generated in the space of codes: by flow matching on a sphere and, in
the version that is training now, by [autoregression over the codes](#autoregression-over-codes).

Paper: [Zonkey: A Hierarchical Diffusion Language Model with Differentiable Tokenization and
Probabilistic Attention](https://arxiv.org/abs/2601.21768). The arXiv text describes an earlier
version of the model. A revision is in preparation, and this page follows the current code.

[The model](#a-unit-has-no-hard-end) ·
[Three ideas](#three-ideas) ·
[Results so far](#what-a-small-model-learns) ·
[Autoregression over codes](#autoregression-over-codes) ·
[Running it](#running-it)

![One level of Zonkey in four steps: the Splitter gives every token a boundary probability, the Compressor writes one code per window, the decoding module turns a code back into its window, and the Stitcher merges the overlapping windows. Codes live on a unit sphere and become the tokens of the next level.](figures/zonkey_level.png)

*One level, drawn at the character level. (1) The Splitter gives every token a boundary
probability. Windows start at boundaries sampled from it, and the same probabilities give every
position of a window its existence. (2) The Compressor writes the code of a window, a single point
on a unit sphere and a token of the next level. (3) The decoding module turns a code, possibly
noised, back into its window. (4) The Stitcher merges the overlapping windows. Blue: training
signals. Green: the context guess, used as a hard negative. The boundary probabilities are
illustrative; a trained Splitter is far more confident.*

## A unit has no hard end

Most language models read text through a tokenizer that is fixed before training. Recent models
learn the segmentation, but they are autoregressive and can write only one character or token at a
time. Their segmentation groups text that is already there, and none of their vectors can produce
a stretch of text by itself. Zonkey asks exactly that of its codes. A code is the only path from a
unit to its reconstruction, so a code can be produced first and unfolded afterwards: into a word
in one parallel step, and a higher code into a phrase of such words. Such a vector must hold
everything needed to write its unit, and it must say how far the unit reaches.

The answer is a different model of what a unit of text is. A unit begins at some position and
contains *every* token from there on, each paired with the probability that no newer unit has
begun in between, its **existence**. Existence is one at the start of the unit and can only fall.
A boundary discounts what comes after it and cuts nothing off, so units overlap: a word is
followed, at a discount, by the words after it. There is no length head and no end token. How far
a unit reaches is carried by the same per-position probabilities that start the next one.

## Three ideas

**1. Probabilistic Attention, and no gradient through the cut.** Where a unit starts is a discrete
choice, and no gradient passes through a discrete choice. Zonkey does not try to pass one. Unit
starts are sampled from the boundary probabilities, and the sample only decides which units are
computed. The probabilities receive their gradient by another route: as existence they enter
attention as a bias and weight the losses, both continuously, so the model's ordinary losses train
the tokenizer. The choice is neither relaxed nor differentiated through, and no policy gradient is
estimated.

**2. The code must beat the context.** Above the characters a token is a vector, not an entry in a
vocabulary, so a reconstructed token can only be scored against wrong candidates, and random ones
are far too easy: in hundreds of dimensions they are nearly orthogonal to everything. Zonkey adds
the hardest negative it has, the model's own guess of the token from its context, made by the same
network as a masked language model, without the code. Because units overlap, the codes around a
masked unit hold most of it, and the guess is a near miss: hard, because it is close, and not
false, because it is not the target. Every batch contains negatives that are hard but learnable,
at every level, without any curation.

![Three kinds of negative for reconstructing one child from its parent's code: random negatives are too easy, a context guess over hard units is either false or easy, and a context guess over soft units is hard but learnable.](figures/zonkey_hard_negatives.png)

*Three kinds of negative for reconstructing one child from its parent's code. (a) Random children
of the batch are far from any prediction. (b) If units were hard and disjoint, a guess from the
context would either sit on the target, where no code can win, or name another word, far away.
(c) With soft boundaries a code also depends on what follows its unit, so the guess comes close to
the target but not onto it, and the code, which has seen the text itself, can do better. (c) is
measured in a trained model; (b) is an argument and has not been tested.*

**3. Generation through the codec.** Codes are generated in their own space. A level learns to
produce its codes from noise by flow matching on the sphere, and its denoiser is the codec itself:
a noisy code is unfolded into a unit and compressed again. Generation needs no network of its own,
and every estimate of a code is the code of a decoded unit. The top level samples one code, and
every level below unfolds its codes in parallel.

![Zonkey decoding: one code sampled on a sphere unfolds outward into phrase codes, overlapping phrase windows, stitched word codes, overlapping word windows and the stitched text, with learned soft boundaries and no end token](figures/zonkey_decoding.png)

*Decoding unfolds outward from a single code sampled on a sphere. At every level the windows
overlap and fade instead of ending, and the Stitcher merges them into the level below. Schematic:
the boundary probabilities and the level-1 split are illustrative.*

## What a small model learns

First observations, from small models that were each trained once on a single RTX 5090 with an
earlier configuration of this code: unless noted, a three-level model of 120M parameters, measured
on held-out Wikipedia text. Nothing has been ablated yet, so they show each mechanism at work, not
that the model needs it. Measurements of the run that is training now will replace them.

**Word-like units, without supervision.** Nothing tells the model what a word is. The first level
learns to cut at spaces within the first 25,000 steps, and at the end of training four boundaries
of five stand at word edges.

![The first three character-level windows of four Wikipedia articles, each decoded from its code and drawn at its true offset in the text, with the existence of every decoded position as a bar.](figures/zonkey_real_units.png)

*Real units: the first three character-level windows of four training articles (those of the run's
last sample prints; none was chosen), decoded and drawn at their true offsets. The bars are the
existence the decoding module gives each position, and the dotted line is where the next window
starts. Red characters are wrong; pale ones are positions the module says do not exist. Windows
start at word edges or inside long words, and they go on to spell what follows, beyond the unit
they own.*

**The context guess is hard and almost never false.** In the trained model the guess is the
nearest negative in 86% of the slots, and it is almost never as close to the target as the
prediction.

**Phrases from noise.** In a two-level model, one code sampled from noise unfolds into a short
phrase. One code gives one unit, so longer text needs a model of the *sequence* of codes, which is
what the next section adds.

## Autoregression over codes

*In the version that is training now.*

A code sampled from noise gives one unit. The current code also models the sequence of codes, at
every level above the characters. The level's Denoiser, with the same weights under a causal mask,
reads the codes of a document from left to right and predicts each one from those before it. A
prediction is a single vector, and the levels below unfold it in parallel into text of whatever
length its unit has: a word-like unit at the first level, a group of them at the next. Generation
advances by one unit per step, and within a unit all characters are written at once.

A prediction is scored twice: in code space, against the true next code among other real codes,
and through the decoding module, where the level below unfolds a sample of the predictions and
what comes out is scored. During generation each predicted code is unfolded, compressed again and
fed back, so the model continues from the code of what it actually wrote.

**Where this sits.**

| | units | predicts | one step writes | trained |
|:--|:--|:--|:--|:--|
| [Large Concept Models](https://arxiv.org/abs/2412.08821) | sentences, from a splitter | the next sentence vector | a sentence | encoder pretrained and frozen |
| [CALM](https://arxiv.org/abs/2510.27688) | K tokens, K constant | the next vector | K tokens | autoencoder first, then the predictor |
| [H-Net](https://arxiv.org/abs/2507.07955), [Dynamic Large Concept Models](https://arxiv.org/abs/2512.24617) | learned, variable length | the next byte or token | one byte or token | end to end |
| **Zonkey** | learned, variable length | the next code | a whole unit, in parallel | end to end |

Models that predict the next vector of a span of text take it from an autoencoder trained in a
separate stage, over spans fixed in advance. Models that learn the segmentation end to end run an
autoregressive network over the resulting chunks, but they can write only one byte or token at a
time: a chunk vector there is a hidden state, not a code that stands for its text, and no text can
be produced from it alone. In Zonkey the predicted vector is a code in the strict sense, the only
path to its unit's text, and nothing around it is fixed. The boundaries that decide what a code
covers, the Compressor that writes the codes, the module that unfolds them and the predictor are
trained jointly from characters, and the gradient of the next-code losses reaches each of them. We
are not aware of an earlier model that predicts continuous codes of learned, variable-length units
with all of this trained end to end.

**Status.** Implemented and tested (`ZonkeyLayer.ar_generate` in
[models/zonkey_layer.py](models/zonkey_layer.py), [tests/test_ar.py](tests/test_ar.py)), and the
first long run with it is in progress. Generation from the predictor is deterministic so far.
Measurements will be added here as the run trains.

## Running it

```bash
git clone https://github.com/ARozental/Zonkey.git
cd Zonkey
pip install -r requirements.txt        # Python 3.11 or newer
```

**Data.** English Wikipedia (`wikimedia/wikipedia`, `20231101.en`), downloaded once into the
Hugging Face cache: about 11 GB of download and 19 GB prepared. Training then reads it offline.
It uses the first 2,048 characters of each article of the first 95% (6.1M articles) and holds out
the last 5%. Text is read as characters, with an alphabet of 256 symbols.

```bash
python -c "from datasets import load_dataset; load_dataset('wikimedia/wikipedia', '20231101.en')"
```

**Training.** The configuration that is training now:

```bash
python scripts/train.py --param_file configs/overhaul_l3_stacked_ar.json
```

- Three levels with token widths 128, 512 and 1024 (185M parameters), with next-code prediction at
  the two upper levels. All levels train jointly from scratch.
- Sized for one 32 GB GPU: 30 documents per step, about 30 GB at the peak and about 1,050 steps
  per hour on an RTX 5090. Add `--calibrate` to run the worst-case batch first and stop if it does
  not fit.
- A checkpoint is written to `checkpoints/<run>/` every 10,000 steps; continue from one with
  `--resume <file>`. Curves go to `tensorboard_logs/<run>/`, and a TensorBoard server is started
  on port 6006 (`ZONKEY_NO_TB_SERVER=1` turns that off).
- Every 5,000 steps the trainer prints samples: text decoded from the codes of each level, text
  generated from noise at each level, and continuations written by the next-code predictor.

[configs/default_config.py](configs/default_config.py) documents every switch, and the JSON file
overrides it.

**Arm C (three levels, eight GPUs).** Start from scratch with

```bash
python scripts/train.py --param_file configs/l3_stacked_noar_gen_8gpu_arm_c.json
```

For the comparison from step 220,000, add `--resume` with the original checkpoint path.
Use a separate run directory. The cloud restart script selects the newest checkpoint
across its checkpoint root, which may belong to another arm.

- The initial exponential decay reaches 10% of peak at 200k. A second exponential
  segment reaches 0.25% at 225k (Muon 3.75e-6, Adam 2.5e-7) and then stays flat. A resume
  warms up for 500 updates. An uninterrupted run crosses 220k and 225k without restarting.
- Until 220k, losses reach one level down and the first denoising estimate is detached.
  From 220k, gradients reach all trainable levels and both denoising passes.
- `FREEZE_ENCODER_FROM` uses absolute optimizer steps. The Arm C value
  `[220000, null, null]` fixes the byte embeddings, L0 Splitter and L0 compressor.
  L0 still learns to decode, and the Splitter still samples boundaries. The frozen
  weights stay at their online values in both evaluation averages.
- For example, `[220000, 250000, null]` would also freeze all of L0 and the L1
  encoder at 250k, leaving the L1 decoder and all of L2 trainable. Fully frozen
  levels stop contributing their own losses, so compare the remaining per-level
  losses across those transitions.

**Several GPUs.** `--num_gpus N` starts one process per GPU; the batch size and the window caps
are then per GPU. Gradients are averaged with one all-reduce per step instead of torch's
`DistributedDataParallel`, which cannot run the per-layer gradient checkpointing this model uses.
Tested with two CPU processes ([tests/test_multi_gpu.py](tests/test_multi_gpu.py)), not yet on a
multi-GPU machine. `scripts/calibrate_gpu.py` measures memory and step time per batch size on a new
kind of GPU, and `scripts/cloud/run_forever.sh` restarts an interrupted run from its newest
checkpoint.

**Tests.** CPU only, a few minutes:

```bash
for t in tests/test_*.py; do python "$t" || break; done
```

`tests/test_multi_gpu.py` needs the dataset cache; the others need no data.

## Repository layout

```
models/zonkey_layer.py        one level: codec, losses, sampler, next-code predictor
models/zonkey.py              the stack of levels, the training loop, sample prints
models/transformer.py         Transformer blocks and Probabilistic Attention
splitter/segment_splitter.py  the Splitter: boundary probabilities, windows, existence
splitter/stitcher.py          the Stitcher: merges overlapping decoded windows
losses/reconstruction.py      reconstruction losses, for characters and for codes
data/wiki_chars.py            Wikipedia as characters
muon.py                       Muon and NorMuon for the weight matrices, Adam for the rest
configs/                      default_config.py and the run configuration
scripts/                      train.py, evaluate.py, calibrate_gpu.py, baselines, cloud/
tests/                        CPU checks of each mechanism
```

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
