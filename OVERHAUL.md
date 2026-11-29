# Overhaul (branch `overhaul`)

## What changed

Same method, faster:
- Batched Muon/Adam step (`FAST_OPTIMIZER`, default on): bit-identical updates, same optimizer state.
- `GRADIENT_CHECKPOINT_SCOPE: "stack_layers"`: per-layer checkpointing inside the compiled stacks.
  Pass-level checkpointing with compiled stacks crashed at batch >= 6 (CheckpointError).
- MLM and level >= 1 reconstruction losses no longer build all-pairs similarity matrices (O(batch^2),
  8 GB at batch 24): masked positions only, and `gathered_dot` (losses/reconstruction.py) computes
  only the scored entries. torch.gather saves its whole input for backward, so the row-chunked
  version still kept every chunk until backward (3-level batch 36 worst case 27.0 -> 17.6 GB).
- The stitcher's generation-only buffer (MAX_SEQUENCES_PER_BATCH x MAX_DOC_LENGTHS x d: 3.5 GB of
  zeros at level 0 with 1024-char documents) is allocated per call instead.
- bf16 (`STACK_BF16`) exists but stays off: from scratch it brings back the "eeee" tails.
- `scripts/train.py` allocates in expandable segments; the memory figures below assume it (with the
  default allocator a 24 GB peak reserved ~30 GB and WDDM started paging).

Minimal method (switches; defaults keep the old full method):
- `STITCHER_REFINE/STITCHER_SEQUENCE_LOSS/STITCHER_NULL_LOSSES: false`: only the stitcher's cut and its
  position loss remain (the refinement changed no decode of the 2.09M model).
- The hard negatives stay, as in the 2.09M run: `MLM_ALT_PASSES: 2` (context guesses for half the
  children), `MINED_NEGATIVES_K: 16`, `NUM_FAKE_NEGATIVES: [8, 0, ...]`. Without them the
  reconstruction losses go to ~0 while the model does not learn to generate.
- `FM_PASS: false`, `DIRTY_TRUE_CODE_PROB: 0.5`, `DIRTY_FLOW_LOSS: true`: one generative pass (the
  DDMM pass, half of its samples centered on the true code with the null self-condition, flow loss).
- `MLM_LOSSES: true` stays: without it level 1 learns far worse.

Three levels:
- A level that keeps its child's width reads each child code as its CV vectors (CV tokens per child);
  boundaries only between children; all losses compare whole children, and the hard negatives
  (context guesses, mined neighbours) are whole children too.
- `FREEZE_LEVELS_UNTIL`: a level only encodes (no losses, no updates) until a step. A new level must
  learn on frozen trained levels first: trained jointly from the start it wrecks them.
- `LEVEL_LR_SCALE`: per-level learning-rate multipliers.
- `ONE_LEVEL_GRADIENTS` (default on): a level's losses update that level and the one below, never
  lower ones (level 2's losses do not reach level 0). A middle level compresses its windows a second
  time from a detached copy of its input for the level above (one more compressor pass and one
  more splitter-classifier pass there; nothing extra at level 0 or the top level). The values and
  the gradients into levels 1 and 2 are unchanged (tests/test_overhaul.py). It was added because
  in the first 3-level run from scratch (all losses reaching every level, Muon 0.005 / Adam 2e-4)
  level 1's child word accuracy stayed near 0 through 45k steps. That evidence does not hold up,
  and the switch is NOT what the run that trained used:
  - the run that trained (`overhaul_l3_scratch.json`, run 20261020-220300) has it **off**; what it
    changed against the first run is the LR (Muon 0.002 / Adam 1e-4, exponential decay);
  - that run was also near 0 at that point (0.02 at 12.5k, 0.05 at 50k) and only then took off
    (0.25 at 100k, 0.56 at 200k, 0.79 at 475k), so 45k steps do not show a failure;
  - the 2-level reference of 0.71 at 3k steps is an artifact of the first steps (1.0 at 2k, when
    the units are still trivial); the same run read 0.22 at 25k, 0.20 at 50k and 0.30 at 100k.
  One-level gradients at the working LR have not been run.
- Fixes after the audit of the 475k checkpoint (2026-11-26; tests/test_fixes_l3.py):
  - `DIRTY_SELF_COND_PROB` (default 0.5): in the merged generative pass the self-condition is
    drawn independently of whether a state is centered on the true code or on the estimate. With
    the old coupling (None) the token told the model that its state held no evidence, and the
    re-noising sampler's noise was ignored whenever it was self-conditioned.
  - `IDENTIFIABILITY_POOL` (default [384, 64, 64]): the gate is scored against a fixed number of
    codes instead of the whole batch (at 38 x 2048 characters the mean gate was 0.04-0.08).
  - `SHARE_TOTAL_FLOOR` (one number or one per level, default [0, 0.01, 0.01]): a token no
    window believes in is owned by no window. Without it the last windows of a document cut at
    the buffer end get full share of the text behind their boundary (no window may start in the
    last window length of the buffer). **At level 0 this floor was a mistake** (found
    2026-11-27): that text carried about 1% of level 0's loss weight and was what taught the
    decoding module to spell the text behind its unit. With the floor at 0.01 the weight fell to
    0.02%, and 5k steps later the spelling was gone (characters 1/3/6 behind the unit right in
    95/94/90% of windows at 475k, 57/13/7% at 490k; existence estimate right behind the unit
    0.043 -> 0.007). `overhaul_l3_fixes.json` is the config as run, with the floor;
    `overhaul_l3_fixes_tail.json` has it off at level 0 and is the one to use. At levels 1-2 the
    buffer never fills in training (see the note on document length below), so the floor does
    nothing there today.
  - `SOFT_BOUNDARY_SHARE` (per level, default off): the part of a window's existence that
    survives one boundary when the ownership shares are computed, i.e. a designed version of the
    accident above (every window trained on the next unit with weight s, shares still sum to
    one). Tried at s = 0.035 from 475k for 320 steps: the decoding module's existence estimate
    behind the unit rose from 0.044 to 0.35 and level 1's child word accuracy fell from 0.86 to
    0.45, so it is off. The old rule puts about 1% there and the estimate sits at 0.035-0.045.
    Smaller values, 1,000 steps each from the 485k checkpoint of the run without the level-0
    floor, same batches as the control (the run itself resumed from that checkpoint); median
    estimate behind the unit per 200-step bin from +100, then level 1's child word accuracy:
      s = 0      (weight behind the unit 0.98%): 0.033 0.037 0.035 0.032 0.039 | 0.84 0.83 0.82 0.83 0.82
      s = 0.001  (1.37%):                        0.039 0.042 0.045 0.054 0.032 | 0.83 0.84 0.82 0.80 0.82
      s = 0.003  (1.65%):                        0.049 0.122 0.044 0.186 0.125 | 0.84 0.77 0.82 0.66 0.76
    The spelling behind the unit is the same in all three. So the estimate is steered by the
    weight behind the unit, but the range is narrow: 1.4% gives about 0.043 on average, 1.65%
    already swings up to 0.19 and takes level 1's child words with it. 1,000 steps do not show
    whether s = 0.001 stays quiet over a long run. The weight is not linear in s (0.37, 0.67,
    1.2 and 3.0 points for s = 0.001, 0.003, 0.008, 0.035).
  - Logged at level 0 (clean pass): `metric_tail_share` (loss weight behind the unit),
    `metric_tail_existence` / `_median` (the decoding module's estimate at the first position
    behind the unit), `metric_tail_label` (the Splitter's value there),
    `metric_tail_char_acc_1/3/6` (characters behind the unit spelled right).
  - **Document length on the PC was 1,024, not the configured 2,048** (found 2026-11-27, fixed
    the same day): with Python 3.14 the DataLoader workers start by forkserver and import the
    default config, because `scripts/train.py` applies the parameter file only in the main
    process. Every three-level run up to step 485k (and the arms of 2026-11-27 up to 487.5k)
    trained on 1,024-character documents. Fix: the dataset reads the length where the loader is
    built and carries it to the workers (`data/wiki_chars.py`); the model prints a warning when
    a batch is not as wide as `MAX_DOC_LENGTHS[0]`; `tests/test_doc_length_workers.py` reproduces
    the bug with spawned workers. CPU checks with `num_workers=0` always saw 2,048 characters,
    which is why they did not reproduce the training numbers.
    Consequences of the fix, measured on the 485k weights with the same config: (1) level-0
    windows per batch rise from about 5,900 to the cap of 8,160 (38 documents, caps for 30 full
    ones); GPU memory 19 -> 27-29 GB of 32.6 (worst case 28 GB allocated before optimizer
    state), 1.84 -> 2.67 s/step, the same characters per second. (2) The loss weight behind the
    unit falls from 0.96% to 0.011%: at 2,048 characters the per-document cap of 272 windows
    cuts before the buffer end, so the accident that taught the spelling behind the unit is
    gone. A designed share s would put exactly s there (0.001 -> 0.10%, 0.003 -> 0.30%,
    0.008 -> 0.80%). Decision (2026-11-27): the bug fix comes first, no designed
    share for now, watch what happens to the spelling and the existence estimate.
  - `EXISTENCE_MIN` (default None = `EPS` = 1e-7, the value of every run including
    `20261020-220300` and of the run in progress): the smallest existence a position can have
    (label, estimate, attention weight; `bos_probs_to_inferred_real_position`). Its own setting
    because `EPS` is also the optimizers' epsilon. It does not enter the ownership shares, which
    have their own clamp of 1e-4 per boundary (`SOFT_BOUNDARY_SHARE`). Set to 1e-6 in one run
    only (2026-11-27 08:33 to 10:00, below); it changed nothing measurable and is off again.
  - `configs/overhaul_l3_len2048_path.json`: `overhaul_l3_fixes_tail.json` + the DDMM path term
    (0.15 at every level) + `EXISTENCE_MIN` 1e-6; with the loader fix this was the first run on
    2,048-character documents (from the 485k checkpoint, 2026-11-27 08:33 to 10:00, 1,900
    steps). With 0.02% of the loss weight behind the unit, the decoding module's existence
    estimate there fell from 0.027 to 0.007 within 500 steps and the characters 1/3/6 behind the
    unit from 0.94/0.95/0.89 to 0.89/0.90/0.79 by +1,900: the estimate and the spelling behind
    the unit follow that weight and nothing else.
  - `MISSED_BOUNDARY` (per level, default off): the decoding module is trained as if every
    boundary were missed with probability s. A window survives a position of boundary
    probability p with probability 1 - (1 - s) p instead of 1 - p, so its existence is 1 on its
    unit, at least s behind one boundary, at least s^2 behind two. This existence builds the
    ownership shares (every character's shares still sum to one, so the text behind the unit
    carries s of the loss weight) and the existence label of the decoding module (s instead of
    about 1e-5 behind the unit). The Splitter's own probabilities, the sampling of window
    starts and the existence the Compressor reads with are unchanged. Measured on the 485k
    weights at 2,048 characters with s = 0.01: weight behind the unit 1.000%, label there
    0.01005. `configs/overhaul_l3_missed_boundary.json` = fixes_tail + path term + s = 0.01 at
    level 0 (`EXISTENCE_MIN` off again); run from the 485k checkpoint since 2026-11-27 10:00
    (TensorBoard `20261127-100049`). s is how robust a unit must be to a missed cut.
    Result of that run (s = 0.01 at level 0 only, level-0 existence weight 0.05, 1,585 steps):
    the spelling behind the unit held (0.955/0.954/0.896) and the weight there was 1.01%, but
    the decoding module's existence estimate behind the unit swung between 0.07 and 0.23 with
    a period of about 400 steps, and level 1's child word accuracy between 0.64 and 0.80 with
    it. Generation keeps a position when that estimate is above 0.1 (`existance_cutoff`), so
    at 0.2 decoded units run on. The designed 1% sits entirely on the unit right behind the
    boundary; the old accidental 1% was spread over about 20 characters, so the two are not
    the same dose for the estimate. An existence weight of 0.05 cannot hold the estimate at
    its label against that.
  - **One rule per level** (`configs/overhaul_l3_uniform.json`, run from the ORIGINAL 475k
    checkpoint since 2026-11-27 11:14, TensorBoard `20261127-111436`). The settings that
    differed between levels only because each had been patched where something looked broken
    are now the same everywhere:
      - `EXISTS_WEIGHT` [0.5, 0.5, 0.5] (was [0.05, 0.5, 0.05]): the weight has one job, to
        keep the estimate equal to its label. At level 1 the existence error fell from 0.31
        to 0.005 at 0.5 (with the head reading the draft); levels 0 and 2 stood at 0.16 and
        0.057 with 0.05.
      - `BOUNDARY_HEAD_READS_DRAFT` all true (was level 1 only).
      - `MISSED_BOUNDARY` 0.01 at all levels. It stays out of the Splitter's own probability
        on purpose: that probability also drives the sampling of window starts, the too-long
        and too-short penalties, the rate target and the Compressor's reading.
      - `SHARE_TOTAL_FLOOR` 0.5 at all levels (was [0, 0.01, 0.01]). A floor of 0.01 equals
        what s = 0.01 lets through, so the tokens behind the last window start of a full
        buffer would get full weight again, and with 2,048 characters the buffers of levels
        1-2 do fill. Any floor well above s works; 0.5 reads "a token counts in full when the
        windows covering it believe in it by at least one half in total".
      - `COMPRESSION_PENALTY` [0.01, 0.01, 0.01] (was 0.1 at level 2): the larger penalty did
        not move level 2's boundary rate in 17k steps (0.320 -> 0.317).
      - `TARGET_BOS_PROB` [0.148, 0.148, 0.2] and `MIN_SEGMENT_LENGTH` [4, 4, 8] written out
        (same behaviour as the nulls: 4/27 and 4 tokens by default). Level 2 keeps its own
        numbers because a level-1 code is read there as 4 tokens, so its window of 32 tokens
        holds 8 children: the default rate would ask for a boundary every 2 children, and 8
        tokens are 2 children. The rate target hardly acts anyway: the rates have been
        0.146 / 0.125 / 0.32 since step 300k.
    Left per level because the levels really differ: widths, heads, window and buffer sizes,
    `BETA`, `NUM_FAKE_NEGATIVES`, `INTERFACE_CONSISTENCY_WEIGHT`, `IDENTIFIABILITY_POOL`
    ([384, 64, 64], the batch sizes of `single_gpu_config.json`, where the gate was tuned).
    Smoke test on the 475k checkpoint, one batch: total loss per level 1.82/1.82, 2.06/2.01,
    3.42/3.50 (s at level 0 only / this config). New and untested when started: the 0.5
    weight and the draft-reading head at levels 0 and 2, and s at levels 1 and 2. With the
    estimate tied to its label, the level-0 estimate behind the unit should sit near s.
  - `BOUNDARY_HEAD_READS_DRAFT` (per level, default off): the boundary head reads output + draft.
    At level 1 the output cannot say where the unit ends and the draft can; the head stayed at a
    constant hazard for the whole run. On for level 1 in `overhaul_l3_fixes.json`.
  - `SAMPLE_SELF_COND` (per level) and `generate(use_self_cond=...)`: sampling without the
    self-condition; the sample prints now show both.

## Runs

The run configs train for up to 4 epochs (`MAX_EPOCHS`, as in `single_gpu_config.json`; the default
of 1 would stop a batch-48 run after ~127k steps) and save every 10k steps (the first one every
25k). The memory figures of
the configs below the first were measured with the hard negatives off and before `gathered_dot`;
both together lower them.

Three levels from scratch, all levels training from step 0, half width (128 / 512 / 512), hard
negatives on, documents of 2048 characters (63% of articles fit whole, 42% at 1024; per-document
caps 272 / 44 / 12), batch 38. `MAX_SEQUENCES_PER_BATCH` [8160, 1320, 360] is the memory budget:
worst case 24.9 GB from `--calibrate`, ~28.5 GB on nvidia-smi with optimizer and EMA (measured
before `ONE_LEVEL_GRADIENTS`, whose second level-1 compressor pass adds an estimated 0.6-0.8 GB). An average
batch fills ~78% of it; only a batch ~3 sigma above average overflows, and then its last documents
skip that step. The LR starts at 0.4 of the other configs' (Muon 0.002, Adam 1e-4) and decays
exponentially to 0.1x over the whole 4 epochs (640k steps):

    python scripts/train.py --param_file configs/overhaul_l3_scratch.json

That file pins the behavior the run had up to step 475k. To continue it with the fixes above
(same weights, optimizer and schedule; no new parameters), `overhaul_l3_fixes.json` differs in:
`DIRTY_SELF_COND_PROB` 0.5, `IDENTIFIABILITY_POOL` [384, 64, 64], `SHARE_TOTAL_FLOOR` 0.01
(a mistake at level 0, see above; `overhaul_l3_fixes_tail.json` has [0, 0.01, 0.01]),
`BOUNDARY_HEAD_READS_DRAFT` [false, true, false], `EXISTS_WEIGHT` [0.05, 0.5, 0.05] and
`COMPRESSION_PENALTY` [0.01, 0.01, 0.1] (level 2's rate was 0.32 against its target of 0.2):

    python scripts/train.py --param_file configs/overhaul_l3_fixes.json --resume <step-475000 checkpoint>

Three levels from scratch, **stacked** (`configs/overhaul_l3_stacked.json`, 184.0M parameters:
4.2 / 57.5 / 122.3 per level; prepared 2026-11-28, not yet run). Every level reads one token per
child, so a level is as wide as the code below it: codes of 4 / 2 / 2 vectors at widths
128 / 512 / 1024 (code sizes 512 / 1024 / 2048). In `overhaul_l3_uniform.json` the top level keeps
width 512 and reads a level-1 code as four tokens, which leaves its window of 32 tokens only 8
children and makes one child, not C children, the point of no compression (measurement H5 of the
paper branch). Relative to that config: windows [27, 16, 16], layers [8, 7, 4] (up and down),
heads [4, 8, 16], `FF_DIM_RATIO` [4, 4, 3], `MIN_SEGMENT_LENGTH` [4, 2, 2] (= C: fewer than C
children is the penalized case at every level), `TARGET_BOS_PROB` [0.148, 0.25, 0.25] (the default,
C / L, would ask a level with a smaller code for longer units), per-document caps 304 / 128 / 48,
and two switches that are off by default: `FF_ACTIVATION` "swiglu" (same weight count as the GELU
block) and `MUON_NEURON_NORM` (NorMuon, the authors' update in `muon.normuon_update`).
`BATCH_SIZE` 30, `MAX_SEQUENCES_PER_BATCH` [6440, 2100, 630] and `LR_DECAY_STEPS` 812000 (four
passes at that batch) are estimates: run `--calibrate` and set them before training.

    python scripts/train.py --param_file configs/overhaul_l3_stacked.json --calibrate

Checks: `python tests/test_swiglu_normuon.py`.

Start a new architecture from the 2.09M checkpoint (its EMA weights, matched by name):

    python scripts/ema_to_weights.py checkpoints/20261018-074944/epoch=1-step=2090000.ckpt init_2090k_ema.ckpt

Three levels, stage 1 (level 2 on frozen levels 0-1, batch 48, ~17 GB):

    python scripts/train.py --param_file configs/overhaul_l3_stage1.json --resume init_2090k_ema.ckpt --load_weights_only

Stage 2 (optional, all levels, levels 0-1 at 0.1x LR, batch 12, ~25 GB), from a stage-1 checkpoint:

    python scripts/train.py --param_file configs/overhaul_l3_stage2.json --resume <stage-1 ckpt> --load_weights_only

Two levels from scratch, minimal method, windows of 16 positions, batch 24 (~19.3 GB peak):

    python scripts/train.py --param_file configs/overhaul_l2.json

(Windows of 16 instead of 27: at 3k steps, batch 24, child char/word accuracy 0.52/0.41 vs
0.29/0.00, 18% less memory, 13% faster. The 2.09M decoders are sized for 27, so this is for runs
from scratch.)

Two levels from scratch at half width (128 / 512, 61M parameters), batch 36 (~25 GB peak): the best
level-1 numbers of the configs tried at 3k steps, at twice the throughput of full width:

    python scripts/train.py --param_file configs/overhaul_l2_half.json

Level 0 codes need far fewer than their 1024 dimensions (99.4% of words survive projection onto
256 principal directions with the unchanged decoder, 95% onto 128); level 1 codes need ~1024-2048
of 4096. So 4 x 128 per word and 4 x 512 per phrase is enough capacity.

## Evaluation and baselines

    python scripts/evaluate.py <ckpt> --param_file <its config>   # generation word rates, held-out reconstruction
    python scripts/ar_baseline.py --out ar_baseline.json           # autoregressive baseline: same data, batch, optimizer
    python scripts/capacity_test.py <2-level ckpt>                 # how many dimensions the codes need (PCA projection)

Word rate = share of generated words that occur in a vocabulary of real words (`utils/evaluation.py`);
real text scores ~0.93 (all words) / 0.90 (words of 4+ letters).

Tests (CPU): `tests/test_overhaul.py`, `tests/test_fast_optimizer.py` and the existing ones.

## Autoregressive next-child prediction (2026-11-28, `AR_WEIGHT`, off by default)

Run config: `configs/overhaul_l3_stacked_ar.json` (the stacked config plus the five `AR_*` keys).

- The AR pass (levels >= 1, one token per child): the denoiser, behind the prefix of the masked
  prediction and without the decompressor, reads each document's whole sequence of child codes
  strictly left to right (`causal=True` in `ProbabilisticAttention`: same weights, a causal mask)
  and predicts every child from the ones before it; child 0 comes from the prefix alone. One
  prediction per child. Its position table is as long as a document of children.
- `ar_loss`: cross-entropy with the reconstruction's logit against the true code (detached) and
  detached negatives: `AR_RANDOM_NEGATIVES` codes drawn from the child-code bank, the
  `MINED_NEGATIVES_K` bank codes nearest to the prediction, up to `AR_GUESS_NEGATIVES` context
  guesses of that child. Codes with the target's content id are never negatives.
- `ar_reconstruction_loss`, `ar_existence_loss` (`AR_RECONSTRUCTION_WEIGHT`): the level below
  decodes `INTERFACE_CONSISTENCY_SAMPLES` of the predictions with its learned `ar_time_token` added
  to the t=0 time embedding (it starts at zero, so the decode starts as the ordinary clean one;
  it gets gradient only from predictions whose nearest real code is the true child), scored by the interface loss's rule (weighted by the probability the prediction
  gives the true child; the level below learns only where the nearest real code is the true one).
- The three terms are added on top of the level's mean and are not in `loss/progress`
  (`EXTRA_LOSS_PREFIXES` in `models/zonkey.py`), so that curve is the same sum as without them.
- Logged per level: `metric_ar_p`, `metric_ar_top1`, `metric_ar_angle` (degrees to the true code),
  `metric_ar_fixed_ce` (true code against the random codes only), `metric_ar_guess_ce` (against
  its guesses only; log 2 = cannot tell them apart), `metric_ar_beats_guess`, `metric_ar_copy`,
  and from the decoded sample `metric_ar_right_pick`, `metric_ar_child_word_acc` (level 1).
- `AR_RAMP_START` / `AR_RAMP_STEPS`: the AR terms are off until the first and come in linearly
  over the second (the run of 2026-11-28 23:00 uses 2000 / 2000, AR weight 0.5, guess weight 0.25:
  with AR at weight 1 from step 0 the upper levels were 250-300 steps behind at step 1,200 and the
  guess negatives were already harder than the true code at level 1). `metric_ar_loss_unweighted`
  is the AR loss before weight and ramp.
- Generation: `ZonkeyLayer.ar_generate(num_children, prompt)` continues a sequence of child codes
  with the AR pass. Each prediction is decoded by the level below (with its `ar_time_token`) and
  compressed again, and that code is fed back; `Zonkey.ar_generate_sequence_from_level_N` then
  decodes the new children to text. There is no sampling noise yet, so it is deterministic. The
  trainer's sample print shows, per level with the pass: the prompt, the real text after it, the
  AR continuation, and a document started from nothing.
- Tests: `tests/test_ar.py`.

## Several GPUs in one machine (2026-11-29, `NUM_GPUS`, 1 by default)

`NUM_GPUS` > 1 (or `scripts/train.py --num_gpus N`) starts one process per GPU with Lightning's DDP
launcher. `BATCH_SIZE` and `MAX_SEQUENCES_PER_BATCH` are then per GPU: a step sees
`NUM_GPUS * BATCH_SIZE` documents. With `NUM_GPUS` 1 nothing changes.

- **Gradients are averaged by hand** (`PlZonkey._average_gradients`: one buffer, one all_reduce per
  step), not by torch's `DistributedDataParallel`. Its reducer fails when one parameter receives
  gradient from several checkpointed segments, and `GRADIENT_CHECKPOINT_SCOPE: "stack_layers"`
  checkpoints every layer of stacks that run in dozens of passes. `ManualSyncDDPStrategy`
  (utils/helper_functions.py) keeps Lightning's processes and rank-zero checkpointing and leaves the
  wrapper out; every rank starts from rank 0's parameters and buffers.
- **Every rank takes the same optimizer step** on the averaged gradient with the single-device
  optimizer (NorMuon included). `muon.MuonWithAuxAdam`, which splits the orthogonalization between
  ranks, is not used.
- **`DDP_RESYNC_EVERY_N_STEPS`** (500): the largest absolute difference between any rank's
  parameters and rank 0's is printed and logged (`ddp/param_spread`), then rank 0's parameters are
  copied to all. In the CPU test the difference is exactly 0.
- **Per GPU:** negatives, code banks and queues. **Rank 0 only:** the EMA, TensorBoard, the sample
  prints and the checkpoints. `loss/total`, `loss/progress` and `loss/progress_k` are means over
  the GPUs; the `level_k/` tags are rank 0's documents only.
- **Documents:** `ShardedShuffleSampler` (data/wiki_chars.py) gives every rank a disjoint share of
  one shuffled order; the order is new at every start of a run, so a resumed run does not replay
  the part it was interrupted in.
- **`SAVE_LATEST_EVERY_N_STEPS`**: one rolling `latest.ckpt` next to the numbered checkpoints, for
  machines that can be taken away. `scripts/cloud/run_forever.sh` restarts a failed run from the
  newest checkpoint; `scripts/cloud/setup.sh` prepares a machine (untested on one).
- A checkpoint of a one-GPU run continues on several GPUs and the other way round (same
  parameters, same optimizer state).
- `tests/test_multi_gpu.py`: two CPU processes train the small stacked AR model with per-layer
  checkpointing, save, resume, and continue a one-process checkpoint. Not yet run on real GPUs.

What several GPUs do NOT change: the time of one step. They put more documents into each step
(`NUM_GPUS` x), or, with a smaller `BATCH_SIZE` per GPU, make steps shorter. Everything scheduled in
steps (warmup, the price ramp, the decay horizon, the EMA) keeps its meaning per step.

`scripts/calibrate_gpu.py` measures on one GPU the worst-case memory and the seconds per step for a
list of per-GPU batch sizes, with gradient checkpointing on and off, and projects steps and
documents per hour on N GPUs. Run it before choosing a config for a new kind of GPU.

`configs/overhaul_l3_stacked_ar_g7e.json` (8 x RTX PRO 6000 Blackwell, 96 GB): the AR config with
15 documents and half the window caps per GPU (120 documents per step), `LR_DECAY_STEPS` and
`MAX_STEPS` 500000, a rolling checkpoint every 500 steps. The per-GPU batch is a guess until the
calibration has run on that GPU: with an optimizer whose step length does not grow with the batch,
more steps per hour are worth more than more documents per step, and half the PC's batch per GPU
should give about 1.6 times the PC's steps per hour at 4 times its documents per step.
