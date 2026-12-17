import torch
class Config:
    #dimensions 
    TOKENIZER_VOCAB_SIZE_CHARS = 256
    TOKEN_EMBEDDING_SIZE = 256
    COMPRESSION_VECTORS = [4,4]
    AGENT_LEVELS = 2 
    D_MODEL = [TOKEN_EMBEDDING_SIZE,TOKEN_EMBEDDING_SIZE*COMPRESSION_VECTORS[0]]
    NUM_HEADS = [4,4]
    NUM_SPLITTER_LAYERS = [2,2]
    SPLITTER_WINDOW_SIZE = [16,16]
    NUM_UPWARD_LAYERS = [10,10] #compressor
    NUM_DECOMPRESSOR_LAYERS = [2,2]
    NUM_DENOISER_LAYERS = [10,10]
    FF_DIM_RATIO = 4      # hidden size of a feed-forward block over its width; one number or one per level
    # Feed-forward block of every Transformer layer. "gelu": Linear, GELU, Linear (hidden = ratio * d).
    # "swiglu": W_out(silu(W_a x) * W_b x) with hidden = 2/3 * ratio * d (rounded to a multiple of
    # 8), which has the same number of weights as the GELU block of that ratio.
    FF_ACTIVATION = "gelu"
    GATED_ATTENTION = True
    POS = "sinusoidal" #"rope" or "sinusoidal" (sinusoidal is applied only to Q and K, not embeddings)

    
    MAX_DOC_LENGTHS = [1024,128,32]
    MAX_SEQUENCES_PER_BATCH = [512,64,4] #this is just to avoid oom issues [word-like, sentence-like, paragraph-like] max in batch

    # ---- Data ----
    WIKI_LANG = "20231101.en"      # wikimedia/wikipedia config (e.g. "20231101.en", "20231101.ja")
    # "latin1" (default for backward compatibility with existing checkpoints/configs): legacy character
    # mapping with accent stripping. "utf8": raw UTF-8 bytes in [2, 244] (lossless for English, Japanese,
    # and any script; 0=PAD, 1=END, ASCII 32..126 keeps the exact same IDs).
    TEXT_ENCODING = "latin1"
    # True: slice every article into contiguous non-overlapping MAX_DOC_LENGTHS[0]-byte blocks instead of
    # keeping only the first block per article; False keeps clean article starts only.
    CHUNK_LONG_DOCS = False
    CHUNK_MIN_BYTES = 128
    
    
    #learning
    BATCH_SIZE = 3
    LEARNING_RATE = 3e-4
    # LR schedule (manual optimization → applied per optimizer step by PlZonkey._lr_factor).
    # LEARNING_RATE and MUON_LR are PEAK values: do not lower them by hand, the schedule
    # decays both groups. factor = warmup(steps since this run started) * decay(schedule step),
    # where schedule step = global_step + offset. A full resume restores global_step, so the
    # schedule continues where it stopped; a weights-only resume (Lightning restarts
    # global_step at 0) takes the offset from the checkpoint's saved schedule step
    # automatically (run_trainer.py), so it continues too.
    LR_SCHEDULE = "cosine"       # "cosine", "exponential" (geometric, 1 -> MIN_LR_RATIO) or "constant"
    WARMUP_STEPS = 1000          # linear warmup at the start of a fresh run
    RESUME_WARMUP_STEPS = 500    # short re-warmup after any resume (restored optimizer state can be stale)
    LR_DECAY_STEPS = 300000      # decay horizon in schedule steps; flat at MIN_LR_RATIO afterwards
    MIN_LR_RATIO = 0.1           # final LR = peak * MIN_LR_RATIO
    # Optional second exponential segment after LR_DECAY_STEPS. Its end_ratio is relative
    # to the original peak, and remains in effect after end_step, including on resume.
    LR_EXPONENTIAL_TAIL = None   # e.g. {"end_step": 220000, "end_ratio": 0.01}
    LR_SCHEDULE_OFFSET = 0       # set only to override the automatic weights-only resume offset
    DROPOUT = 0.0
    MAX_SEQ_LENGTHS = [16,32]
    COMPRESSION_PENALTY = [3,3] #trades off compression and quality
    COVERAGE_WEIGHT = [0.1,0.2]
    # True: in the coverage (KoLeo) loss a window owning the same text (same content id) is never the
    # nearest neighbour, so the loss spreads distinct texts instead of pushing the codes of one word
    # apart. False: neighbours from other documents whatever their text, as before.
    COVERAGE_SKIP_SAME_TEXT = False
    # Per level, None / 0 = off. Weight of the isotropy term (utils/helper_functions.compute_isotropy_loss):
    # log(D * E), E the mean squared cosine between the codes of two different texts, so 1 / E is the
    # number of directions of the sphere the codes use and the term is zero when they use all D.
    # Logged as reg_isotropy_loss (added on top of the level's mean like the other "reg_" terms: the
    # other terms keep their weight and loss/progress is the same sum with or without it) and
    # metric_code_directions (1 / E; with the weight off, on diagnostics steps only).
    ISOTROPY_WEIGHT = None
    # Per level, None / 0 = no floor (the term above then acts at every spread). A number of directions:
    # the isotropy term acts only while metric_code_directions is below it (loss = weight x log(floor x E),
    # cut at zero) and is exactly zero above, so it holds the codes at the floor and leaves them free
    # above it; reg_isotropy_loss reads zero whenever the floor holds.
    # Why a floor and why 8 at level 0 (run 20261212-103200_vast8gpu_iso03): without the term level 0's
    # codes drift into a common mean (it held 0.48 -> 0.59 of their squared norm over 125k -> 135k, 3.4 ->
    # 2.4 directions, and loss/progress rose with it); weight 0.3 without a floor took them to 23
    # directions, where the mean holds 0.12 and the term has also doubled the participation ratio of
    # what is left (10 -> 22) at a cost to the levels above (masked prediction +6% at level 1). 8 can be
    # met by shedding the common mean alone: at the spectrum the codes had (participation ratio 8-10)
    # that allows 9-11 directions at most, and at 8 the mean keeps about a quarter of the squared norm.
    ISOTROPY_FLOOR = None
    LEVEL_LOSS_WEIGHT = [1,1]
    WORKING_LEVEL_LOSS_WEIGHT = 1.0
    EPS = 1e-7
    EOS_TARGET_BIAS = [-2.0,-2.0,-2.0] #this is a hyperparameter, for slightly better initialization
    USE_MUON = False  # Use Muon optimizer for hidden layers, otherwise use AdamW for all parameters
    # Muon lr is in SPECTRAL-NORM units (muon.py default 0.02, reference setups 0.02-0.05).
    # Passing the Adam-scale LEARNING_RATE here froze every hidden matrix ~100x too slow.
    # Conservative value given tiny batches; only the Adam group uses LEARNING_RATE.
    MUON_LR = 0.005
    MUON_MOMENTUM = 0.95  # Momentum for Muon optimizer
    # Decoupled weight decay on the Muon (hidden-matrix) group only; scaled by the scheduled LR.
    # Without it Muon's fixed-size updates grew hidden matrices to 10-40x their init RMS by 885k.
    MUON_WEIGHT_DECAY = 0.01
    # NorMuon (Li et al. 2025, arXiv:2510.05491), as in the authors' code (muon.normuon_update):
    # after the orthogonalization every row of the update (one output neuron) is divided by the
    # root of a running mean of its squares (MUON_NEURON_BETA2), and the update is rescaled to the
    # norm it had, so MUON_LR, the momentum and the weight decay keep their meaning.
    MUON_NEURON_NORM = False
    MUON_NEURON_BETA2 = 0.95
    USE_OPTIMIZER_CHECKPOINT = True #use checkpoint when available to restore optimizer state

    # EMA of weights — generation samples from the EMA copy (much more coherent).
    USE_EMA = True
    EMA_DECAY = 0.999
    EXTRA_EMA_DECAYS = None  # optional extra EMA decay(s), e.g. [0.999], kept on rank 0 in extra_ema_states
    EMA_UPDATE_EVERY = 1   # update EMA every N optimizer steps (raise to cut CPU<->GPU copies)



    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    TB_WRITER = None
    NUM_WORKERS = 12
    USE_GRADIENT_CHECKPOINTING = False
    # What USE_GRADIENT_CHECKPOINTING recomputes: "all" (each level's whole forward AND each
    # denoise pass inside it, i.e. denoise passes run three times), "levels" (whole levels
    # only) or "passes" (each denoise pass only).
    GRADIENT_CHECKPOINT_SCOPE = "all"
    # With stack_layers, the two compressor calls immediately followed by an
    # input-only backward can keep their activations just until that backward.
    # Leave checkpointing on for machines with little spare memory.
    CHECKPOINT_TRANSIENT_COMPRESSOR = True
    EMPTY_CACHE_EVERY_N_STEPS = 4  # torch.cuda.empty_cache() cadence in training_step
    MAX_STEPS = None
    MAX_EPOCHS = 1
    SAVE_EVERY_N_STEPS = 10000
    SAVE_TOP_K = -1  # -1 keeps every checkpoint; set to e.g. 3 to keep only the latest few
    PRINT_EVERY_N_STEPS = 10000
    GRAD_CLIP_VAL = 0
    GRAD_ACCUMULATION_STEPS = 1  # Number of steps to accumulate gradients (1 = no accumulation)
    PRECISION = "32-true"  # Lightning precision: "32-true", "16-mixed", "bf16-mixed"

    # ---- Several GPUs in one machine ----
    # NUM_GPUS > 1 starts one process per GPU (Lightning's DDP launcher). BATCH_SIZE and
    # MAX_SEQUENCES_PER_BATCH are then PER GPU: one step sees NUM_GPUS * BATCH_SIZE documents.
    # The gradients are averaged over the GPUs in training_step (PlZonkey._average_gradients)
    # and every GPU then takes the same optimizer step. torch's DistributedDataParallel is not
    # used: its reducer fails when one parameter receives gradient from several checkpointed
    # segments ("mark a variable ready only once"), which is what per-layer gradient
    # checkpointing of stacks that run in many passes does. Negatives, code banks and queues
    # stay per GPU; the EMA, TensorBoard, the sample prints and the checkpoints are rank 0's
    # (loss/total and loss/progress are means over the GPUs, the level_k/ tags are rank 0's).
    NUM_GPUS = 1
    # Every this many steps the ranks' parameters are compared with rank 0's (logged as
    # ddp/param_spread, the largest absolute difference) and rank 0's are copied to all, so that
    # rounding differences between GPUs cannot accumulate. 0: never.
    DDP_RESYNC_EVERY_N_STEPS = 500
    # Collective timeout (seconds) for multi-GPU runs. Rank 0 runs sample generation alone at
    # PRINT_EVERY_N_STEPS while other ranks wait in the next step's all_reduce, so keep >= 1800s.
    DDP_TIMEOUT_SECONDS = 1800
    # > 0: also keep one rolling checkpoint "latest.ckpt", rewritten this often, next to the
    # numbered ones of SAVE_EVERY_N_STEPS (for machines that can be taken away: spot instances).
    SAVE_LATEST_EVERY_N_STEPS = 0
    

    #losses
    COMPRESSED_SIM_WEIGHT = [1,1] #anti mode collapse loss weight
    DRIFTING_WEIGHT = [1.0,1.0]
    DRIFTING_TEMPERATURE = [0.05, 0.1, 0.5] #remove later
    BETA = [2.5, 3.2] #for noise schedule
    DRIFTING_NUM_RANDOM = [128,32]
    DRIFTING_QUEUE_SIZE = [8192, 2048]
    NUM_FAKE_NEGATIVES = [0, 0]  # chimeric compressed vectors created for the level above
    NOISE_STEP_SIZE = [0.05,0.05]
    NOISE_LAST_STEP_SIZE = [0.05,0.05]
    DIRTY_RECONSTRUCTION_WEIGHT = [2.5,2.5]
    CLEAN_RECONSTRUCTION_WEIGHT = [0.4,0.4]
    # High-noise regression blend: loss = (1-t^p)*contrastive + (t^p)*(1-cos_to_target).
    # p≈4 makes it negligible at low noise and dominant near t=1; set p>=10 to disable.
    REGRESSION_T_POWER = 4.0
    # FM/dirty noise sampling: schedule position u = U(0,1)^T_FM_EXPONENT, mapped to each
    # level's t by ZonkeyLayer.u_to_t. Exponent<1 shifts mass toward high noise.
    T_FM_EXPONENT = 0.5
    # Noise schedule in effective SNR rho = sqrt(D) * cot(t * pi / 2): schedule position u
    # maps to rho = NOISE_SNR_MID * cot(u * pi / 2) at every level, so wider levels (larger
    # D) get proportionally more noise for the same u. 32 = identity at D = 1024 (level 0).
    NOISE_SNR_MID = 32.0
    # The one step count shared by training and sampling: the self-conditioning training
    # step is 1/DIFFUSION_STEPS in u, exactly one sampler step of generate().
    DIFFUSION_STEPS = 30
    # Self-conditioning: feed the model's previous x1 estimate as an extra prompt token
    # (dirty pass during training, previous ODE step at sampling). Arch token always
    # exists; this flag only controls whether real estimates are fed (vs the null token).
    USE_SELF_COND = True
    MLM_WEIGHT = [0.0,2.0]
    # True: the MLM losses are the share-weighted mean over the masked positions (as the reconstruction
    # losses). False: the weighted sum over the number of masked positions, about the mean times
    # 1 / (boundary rate * window length), which moves with the rate (calculate_mlm_loss).
    MLM_SHARE_MEAN = False
    DIRTY_MLM_WEIGHT = [1.0, 1.0]
    DECODER_MLM_WEIGHT = [0.6, 0.4]
    EXISTS_WEIGHT = [0.05,0.05]
    # Per-sample gate on sequence reconstruction for FM/dirty (not BOS, not clean).
    # Multiplies recon by (1-t)^p so high-t is not exact-sequence CE (barycenter).
    SEQUENCE_RECON_T_GATE_POWER = 2.0
    # Spherical CFM on log-displacements (t²-weighted velocity MSE). The sampler
    # still integrates log(x_t, x0)/t; we do not divide by t in the loss.
    FLOW_VELOCITY_WEIGHT = [1.0, 1.0]
    # Always-on (1-cos) added to L>0 contrastive recon. InfoNCE+atanh can still
    # saturate vs easy negatives before the positive is on-manifold.
    DIRECT_COSINE_WEIGHT = 0.5
    # One-hop interface loss: the parent's predicted child codes are decoded by the child
    # level exactly as generation does, and scored with the child level's own
    # reconstruction loss against the decode of the true child codes. Never unrolls more
    # than one level, so it is the same code at every depth. Parent term: child frozen,
    # weighted by the parent's probability of the true child. Child term: parent detached,
    # only where the parent's nearest real child code has the true content id.
    INTERFACE_CONSISTENCY_WEIGHT = [0.0, 1.0]
    INTERFACE_CONSISTENCY_SAMPLES = 64

    # Harder negatives for the clean-pass reconstruction at levels >= 1 (level 0 already
    # scores its whole char vocabulary). MLM alternatives: MLM_ALT_PASSES complementary
    # masked passes, each masking MLM_ALT_FRACTION of the slots, give one context guess per
    # masked slot. Mined negatives: the MINED_NEGATIVES_K real child codes nearest to the
    # prediction whose content id differs from the target's.
    MLM_ALT_PASSES = 2
    MLM_ALT_FRACTION = 0.25
    MINED_NEGATIVES_K = 16

    # Code margin. The clean pass decodes from the code moved toward random noise by
    # t_aug along the geodesic (angle = t_aug * 90 degrees) while the time label stays 0,
    # so "t=0" means "a code that is near a real code" and every decoder learns to read
    # its code from directions that survive small errors (a parent's prediction error, or
    # the sampler's end point). t_aug is log-uniform in the range (scale-free), and
    # CLEAN_NOISE_EXACT_FRACTION of the samples stay exact. Isotropic noise of angle a has
    # only a/sqrt(D) along any single direction, so the same range is never harder at
    # higher levels (larger D); the invariance it teaches depends on the angle only.
    CLEAN_NOISE_T_RANGE = [1e-4, 3e-2]
    CLEAN_NOISE_EXACT_FRACTION = 0.25
    # On-manifold margin (ZonkeyLayer._neighbor_margin): this fraction of the noised clean
    # samples moves toward the nearest real code with a different text instead, by a random
    # fraction (at most CLEAN_NEIGHBOR_MAX_STEP < 0.5) of the angle between them, so the own
    # code stays the nearest one. Isotropic noise alone never trains these directions.
    CLEAN_NEIGHBOR_FRACTION = 0.5
    CLEAN_NEIGHBOR_MAX_STEP = 0.4

    # Generative passes treat codes as data: the FM input/target and the FM/dirty
    # reconstruction targets (child codes, or the char table at level 0) are detached, so
    # the flow loss cannot pull codes toward the denoiser's average prediction.
    DETACH_GENERATIVE_TARGETS = True

    # FM/dirty reconstruction is weighted per sample by the probability that the
    # denoiser's own estimate (compress(denoised)) picks its source among the batch's
    # codes (identical owned content counts as the same source). Unidentifiable inputs
    # can only teach the average output ("eeee"), so they get no reconstruction weight.
    IDENTIFIABILITY_GATE = True
    # The gate is scored against the estimate's own code and POOL - 1 codes drawn from the
    # batch, per level (None or 0: the whole batch, which makes the gate shrink with the batch
    # size: 0.04-0.08 at 38 x 2048 characters). 384 / 64 are the numbers of level-0 / top-level
    # windows per batch of the run the gate was tuned on.
    IDENTIFIABILITY_POOL = [384, 64, 64]
    # Ownership shares: a token whose total existence over the windows of its document is
    # below this is owned by no window (segment_splitter). One number or one per level. 0 is the
    # old normalization, which gives the last windows of a document cut at the buffer end the
    # tokens behind their boundary. At level 0 that is what teaches the decoding module to spell
    # the text behind its unit (about 1% of the loss weight; with a floor there it stopped within
    # 5k steps), so the floor is off at level 0.
    SHARE_TOTAL_FLOOR = [0, 0.01, 0.01]
    # One number or one per level (None = 1e-4, the old clamp): the part of a window's existence
    # that survives one certain boundary when the ownership shares are computed, i.e. the loss
    # weight with which every window is trained on the unit behind its own (segment_splitter).
    SOFT_BOUNDARY_SHARE = None
    # One number or one per level (None/0 = off): train the decoding module as if every boundary
    # were missed with probability s. Its existence label and the ownership shares are built from
    # e_j = prod_{i<=j} (1 - (1 - s) p_i): 1 on the unit, s behind one certain boundary, s^2 behind
    # two. So the text behind the unit carries s of the loss weight (every character's shares still
    # sum to one) and the label there is s instead of about 1e-5. The Compressor reads the
    # Splitter's own existence. Replaces SOFT_BOUNDARY_SHARE (share only) where set.
    MISSED_BOUNDARY = None
    # The largest boundary probability, of the Splitter's classifier and of the decoding module's
    # boundary head alike (None = as every run so far: 1 - EPS and 1 - 1e-6). At 0.99 at least 1%
    # of a window's existence passes every boundary wherever boundary probabilities are read
    # (sampling, the Compressor, the shares, the existence label and estimate, generation).
    MAX_BOS_PROB = None
    # How a soft existence (the probability that a position belongs to the unit) enters the
    # attention of the Compressor, the Decompressor and the Denoiser.
    # "bias" (every run so far): log(existence[key] / existence[query]) is added to the score of
    # every key behind the query, inside the softmax. A head undoes it with a higher score.
    # Measured on those runs: a level-0 code moved 55 degrees when the text behind its unit was
    # replaced, the code of its own decode lay 38-50 degrees from it, and the level above
    # learned to read the next unit out of the code before it instead of predicting it.
    # "expectation": the weights are the average, over where the unit ends, of a softmax over
    # the keys up to that end (transformer.expectation_attention_weights). A key behind the
    # query gets at most existence[key] / existence[query] whatever its score (MAX_BOS_PROB
    # 0.99 -> 1% behind a certain boundary), every row still sums to one, and with existences
    # of 0 and 1 the two rules give the same weights. MAX_BOS_PROB is then the one setting for
    # how much of the next unit a code holds, and the masked prediction sees past a unit's end
    # only by that much too.
    # level_k/metric_code_tail_dependence_deg logs what a code still takes from behind its unit
    # (the angle it moves when those positions hold another window's content),
    # level_k/metric_code_unit_dependence_deg what it takes from the unit itself (the same with
    # the unit's own positions swapped), and level_k/metric_bos_undecided_share the boundaries
    # that still let text through (probability between 0.1 and 0.9).
    PROBABILISTIC_ATTENTION = "bias"
    # The Compressor's convolution (kernel 3) reads positions i-2, i-1, i, not i-1, i, i+1: the
    # centred kernel mixes the first position behind a unit into its last one at full weight
    # (at levels >= 1 that is the whole next child). Same weights and shapes.
    COMPRESSOR_CONV_LEFT_ONLY = False
    # The Compressor's convolution (kernel 3, residual) in front of its stack. False: the stack
    # reads [CLS; inputs] directly, as it already does in its masked-prediction role
    # (calculate_mlm_loss with use_compressor), and positions mix only in the attention, which
    # weighs a position by its existence; the convolution does not. Its parameters are not built
    # then, so a checkpoint trained with the convolution does not load without it.
    COMPRESSOR_CONV = True
    # A soft band [p_lo, p_hi] for the Splitter's boundary logits z (sigmoid(z) before MAX_BOS_PROB's
    # scale); None = off. Outside the band the sigmoid saturates and the boundary cannot move any more.
    # Penalty per decided position for an excess e beyond the band's edge: w * e^2 within
    # BOS_LOGIT_REG_DELTA logits of the edge, w * d * (2e - d) beyond (the pull is capped at 2 w d),
    # zero inside, with BOS_LOGIT_REG_WEIGHT = (w_lo, w_hi); an extra loss term
    # (level_k/reg_bos_logit_loss, outside loss/progress); level_k/metric_bos_logit_above_band and
    # _below_band are the shares of positions outside, *_depth their mean excess in logits
    # (segment_splitter.bos_logit_band_penalty).
    BOS_LOGIT_BAND = None
    BOS_LOGIT_REG_WEIGHT = (0.002, 0.02)
    BOS_LOGIT_REG_DELTA = 1.0
    # Training draws each step's windows from sigmoid(s * z), the Splitter's logit sharpened by s and
    # without MAX_BOS_PROB's scale; None = from the boundary probabilities themselves, as before.
    # Existence, shares and every loss still read the probabilities (SegmentSplitter.forward).
    BOS_SAMPLE_LOGIT_SCALE = None
    # The smallest existence a position can have: label, estimate and attention weight
    # (bos_probs_to_inferred_real_position). None = EPS (1e-7), as every run so far.
    EXISTENCE_MIN = None
    # Per level: the boundary head reads the Denoiser's output plus the draft
    # (compressed_to_denoised). None/False: the output alone, as old checkpoints were trained.
    BOUNDARY_HEAD_READS_DRAFT = None

    # Draft = one causal pass of the decompressor over [prompt; learned queries],
    # normalized to dim_norm. The old 27-step self-feeding unroll produced a
    # content-free draft whose norm grew with position (9.5k -> 22k at L0).
    PARALLEL_DRAFT = True
    # True: the Decompressor is an encoder stack like the Compressor and the Denoiser (same
    # layer and attention, NUM_DECOMPRESSOR_LAYERS of them) over [prompt; learned queries]. The
    # prompt (time, self-condition, code) is read by every position and reads only itself, so
    # the queries cannot change it; the queries read the prompt and each other in both
    # directions. False: one causal decoder layer (a query reads the prompt and earlier queries),
    # as every run so far. A checkpoint trained with the other setting loads (the tensors have
    # the same names; the encoder layer adds the attention gate) but has to re-learn the draft.
    DECOMPRESSOR_ENCODER = False
    # With DECOMPRESSOR_ENCODER: a learned query reads the prompt and itself, not the other
    # queries. At the Decompressor's first layer the queries are the same for every unit, so
    # reading each other tells them nothing about the code; its own position gives a query
    # somewhere to put attention it does not spend on the code. No new weights.
    DECOMPRESSOR_QUERIES_APART = False
    # True: in the decode pass the existence the Denoiser's Probabilistic Attention works with is
    # read again after every layer, from that layer's output, the way the final estimate is read
    # from the last one (same head, the stack's final norm, plus the draft where
    # BOUNDARY_HEAD_READS_DRAFT). False: the draft's estimate serves all layers. The masked
    # prediction and the AR pass are unchanged: their existence is data, not an estimate.
    EXISTENCE_PER_LAYER = False
    # With EXISTENCE_PER_LAYER, per level: the existence loss on the estimates the layers
    # attended with (the draft's and the one after every layer but the last, averaged), as a
    # multiple of EXISTS_WEIGHT. Logged as level_k/layer_<pass>_bos_loss; trained, but left out
    # of loss/progress and of the level's mean like the AR terms. 0: those estimates get no loss
    # of their own (the draft's had none in the runs so far). None: 1.0.
    EXISTS_LAYER_WEIGHT = None

    # Autoregressive next-child prediction (levels >= 1 with one token per child; 0 = off, and
    # then nothing below is built or computed). The denoiser, behind the prefix of the masked
    # prediction, reads a document's whole sequence of child codes strictly left to right and
    # predicts every child from the ones before it: one prediction per child, scored against
    # the true code (detached) by a contrastive loss with the reconstruction's logit. Negatives,
    # all detached: AR_RANDOM_NEGATIVES real codes drawn from the child-code bank, the
    # MINED_NEGATIVES_K real codes nearest to the prediction, and up to AR_GUESS_NEGATIVES
    # context guesses of that child (one per window that guessed it). AR_GUESS_WEIGHT w in
    # (0, 1] adds log(w) to the guesses' logits (0 removes them). The terms are added on top
    # of the level's mean and are not part of loss/progress (models/zonkey.py).
    AR_WEIGHT = [0.0, 0.0, 0.0]
    AR_RANDOM_NEGATIVES = 64
    AR_GUESS_NEGATIVES = 3
    AR_GUESS_WEIGHT = 1.0
    # The level below decodes INTERFACE_CONSISTENCY_SAMPLES of the predicted codes with a
    # learned token in the time slot ("this code comes from the AR pass") and is scored like
    # the interface loss: the term that reaches the AR pass is weighted by the probability the
    # prediction gives the true child, the term that teaches the level below is taken only
    # where the prediction's nearest real code is the true child.
    AR_RECONSTRUCTION_WEIGHT = [0.0, 0.0, 0.0]
    # How many passes the level below takes to decode a code predicted by this level's AR pass
    # (per level; None/1 = one, as every run so far; needs AR_RECONSTRUCTION_WEIGHT). Pass 1 as
    # before: the predicted code in the code slot, the empty self-condition, a trainable vector
    # on the time token. Every further pass reads the code of the pass before it (the compress
    # of its decode) in the code slot and as its self-condition, with its own trainable vector on
    # the time token. No noise and no schedule: the result is a function of the predicted code,
    # the same in training and in ar_generate. Every pass is scored like the single one; the
    # gradient into this level runs through all passes and the compress between them, with the
    # level below frozen (ZonkeyLayer.ar_decode_passes, calculate_interface_consistency_loss).
    # Logged after the last pass: metric_ar_child_char_acc_final / _word_acc_final (level 1),
    # metric_ar_child_cos_final (above).
    AR_DECODE_PASSES = None
    # What the level below is trained to read a predicted code as. False (every run so far): the
    # true child, and only on slots where the predicted code is closest to a bank code of the
    # true content ("right pick"); a code that lies between units is never trained on. True: the
    # child the predicted code is CLOSEST to in the bank, on every slot (on a right pick that is
    # the true child's own code, as before). The level below learns to take an in-between code
    # to the nearest real unit, in every pass; choosing the unit stays the AR pass's job (the AR
    # loss, and the parent term through the frozen level below). The bank is the AR loss's own,
    # used in training only. metric_ar_snap_word_acc[_wrong_pick] (level 1) and
    # metric_ar_snap_cos[_wrong_pick] (above): did the last pass land on the unit the code
    # pointed at, on all slots and on those where that unit is not the true one.
    AR_SNAP_TARGET = False
    # The AR terms stay off for the first AR_RAMP_START steps of the schedule and then come in
    # linearly over AR_RAMP_STEPS (0 and 0: full from the first step). Before the level below can
    # encode, the AR pass predicts codes that are about to change, and that only slows the upper
    # levels down (run 20261128-215216). AR_SCALE is the current factor, set by the trainer; it
    # is applied inside calculate_ar_losses, which runs outside the compiled graph.
    AR_RAMP_START = 0
    AR_RAMP_STEPS = 0
    AR_SCALE = 1.0

    # Segment-length targets per level. None keeps the old coupling to
    # COMPRESSION_VECTORS (target BOS prob = CV/MAX_SEQ_LENGTH, min length = CV); set
    # them explicitly for upper levels that use COMPRESSION_VECTORS = 1.
    TARGET_BOS_PROB = [None, None, None, None, None, None]
    # The pressure on the boundary rate (average_bos_loss), weighted by COMPRESSION_PENALTY per level.
    # "target": pulls the rate to TARGET_BOS_PROB (the H-Net ratio term; zero at the target).
    # "price": COMPRESSION_PENALTY * rate, in loss units, no target.
    # "relative_price": COMPRESSION_PENALTY * (the level's fixed-task reconstruction loss, detached)
    # * rate, no target: a boundary costs a fixed multiple of what a unit's reconstruction costs
    # now, so the pressure follows the loss down during training.
    RATE_TERM = "target"
    # The price of the two target-free modes comes in linearly over the first RATE_PRICE_RAMP_STEPS
    # schedule steps (0: full from the start). At step 0 the reconstruction loss is tens of times
    # what it is once units are reconstructed, so an unramped relative price presses hardest before
    # a boundary can pay for itself. RATE_PRICE_SCALE is the current factor, set by the trainer.
    RATE_PRICE_RAMP_STEPS = 0
    # The shape of the price (RATE_TERM "price" / "relative_price"): None or 1 = every boundary costs
    # COMPRESSION_PENALTY whatever the rate. p > 1 (one number or one per level): a boundary costs
    # COMPRESSION_PENALTY * (RATE_PRICE_REFERENCE / compression) ** (p - 1), compression counted in
    # vectors (children per unit / COMPRESSION_VECTORS). At the reference compression the price is
    # COMPRESSION_PENALTY; below it boundaries cost more, beyond it less. No target: the term rises
    # with the rate everywhere.
    RATE_PRICE_POWER = None
    RATE_PRICE_REFERENCE = 2.0
    RATE_PRICE_SCALE = 1.0
    MIN_SEGMENT_LENGTH = [None, None, None, None, None, None]

    # Cheap no-grad diagnostics logged as level_n/metric_* every N optimizer steps.
    DIAGNOSTICS_EVERY_N_STEPS = 250

    # Generation only (ZonkeyLayer.generate from noise; training never uses it). SAMPLER per
    # level: "ode" follows the probability-flow ODE from the current state; "renoise" predicts
    # the clean code at every step and re-noises it to the next noise level with fresh noise,
    # the input the dirty pass trains on. SAMPLE_STEPS: steps for a start from pure noise.
    # At 1.06M (EMA, 96 samples, share of words in a word list): L1 ode 0.44, renoise 0.75 at 30
    # steps, 0.88 at 100 (real text 0.90); L0 ode 0.61, renoise 0.50, so L0 stays on the ODE.
    SAMPLER = ["ode", "renoise"]
    SAMPLE_STEPS = [30, 100]
    # renoise only: re-noise to SAMPLE_RENOISE_SCALE * t_next (label t_next); < 1 is a lower
    # sampling temperature. 2.09M L1: 0.84/0.73 at 1.0, 0.91/0.85 at 0.8 (100 steps).
    # WARNING: moving this below 1 risks collapsed samples, already at 0.8. Three-level run
    # without the AR pass, step 60,000, level 1, trained weights, 400 steps (2026-12-09): at 0.8,
    # 37 of 96 samples were one string and the mean length was 15 characters (real units: about
    # 31); at 1.0, 64 of 64 were distinct with mean length 26. A good share of real words does
    # not rule collapse out (collapsed samples are common real phrases): before lowering this,
    # check the samples' lengths and how many are distinct.
    SAMPLE_RENOISE_SCALE = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    # renoise only, per level (None / 0 = off): once t_cur <= SAMPLE_ODE_BELOW_T, take ODE steps
    # (which keep the state's own noise) instead of re-noising with fresh O(t) noise. Picks a mode
    # stochastically at high/mid noise and refines it deterministically at low noise.
    SAMPLE_ODE_BELOW_T = None
    # Sampler, levels >= 1 (ZonkeyLayer.generate). Per level, None / 0 = off: at steps with t at or below
    # SAMPLE_CHILD_REFINE_BELOW_T every child the denoiser predicts is first refined by the level below's
    # own denoiser (SAMPLE_CHILD_REFINE_STEPS state-keeping steps from noise label SAMPLE_CHILD_REFINE_T,
    # ZonkeyLayer.refine_codes), and only then are the children compressed into the step's estimate.
    # Why: a one-step answer under uncertainty is a blend of the children it could be, and more training
    # does not sharpen it (the one-step error of levels 1-2 has not moved since 85k; at level 2 the
    # generative reconstruction term has no gradient that repeats from batch to batch, at any weighting
    # of the noise levels). Level 1's sampler still settles on real codes (they use about 16 directions);
    # level 2's (about 380) re-noises blends. Measured without training (averaged weights, 48 samples
    # of level 2 from the same noise, real words all / of 4+ letters): 135k 0.39 / 0.09 -> 0.69 / 0.53,
    # a second seed 0.38 / 0.09 -> 0.66 / 0.49, 125k 0.44 / 0.14 -> 0.73 / 0.56, with [0, 0, 0.7], label
    # 0.35 and SAMPLE_STEPS 50 at level 2 (as fast as 150 steps without). Do not turn it on for level 1:
    # level 0's denoiser makes level-1 samples worse (0.81 -> 0.58-0.64).
    SAMPLE_CHILD_REFINE_BELOW_T = None
    SAMPLE_CHILD_REFINE_T = 0.35
    SAMPLE_CHILD_REFINE_STEPS = 4
    # Generation and sample prints: a decoded window keeps the positions whose inferred existence
    # is above this (ZonkeyLayer.generate, for every caller that passes no cut of its own). 0.1
    # (every run so far) also keeps what lies behind a boundary to which the decoding head gives
    # less than 0.9; 0.5 keeps a position only when it more likely than not belongs to the unit.
    # No loss reads it.
    GENERATION_EXISTENCE_CUTOFF = 0.1
    # Logged at every sample print (PRINT_EVERY_N_STEPS, rank 0, EMA weights); 0 = off.
    # SAMPLE_METRIC_DOCS: this many of the batch's documents are rebuilt from the codes of each
    # level, every level decoding at t=0, and compared with the text those codes own:
    # samples/recon_L{l}_char_acc = 1 - edit distance / length. Unlike the per-unit losses it does
    # not get easier when units get shorter, so it compares runs at different compression.
    # SAMPLE_METRIC_SAMPLES: this many samples from noise per level (its SAMPLER and SAMPLE_STEPS),
    # decoded down to text: samples/gen_L{l}_word_rate and _word_rate_long (utils/evaluation.py:
    # the share of the words that are real words; real text scores about 0.93 / 0.90) and
    # samples/gen_L{l}_chars, their mean length. The "random seq" print then shows the first of them.
    SAMPLE_METRIC_DOCS = 0
    SAMPLE_METRIC_SAMPLES = 0
    # Divide generation across ranks. Each draws SAMPLE_METRIC_SAMPLES per level
    # from a fixed, distinct stream. Rank 0 scores the pooled text with its vocabulary.
    SAMPLE_METRIC_ALL_RANKS = False
    SAMPLE_METRIC_SEED = 0

    # Compile each level's compressor, decompressor and denoiser in place (PlZonkey), so
    # they also run compiled inside the checkpointed denoise passes, which execute outside
    # torch.compile. Same math; set False to fall back if a torch version misbehaves.
    COMPILE_TRANSFORMER_STACKS = True

    # Per-level LR multipliers (both optimizer groups), e.g. [0.3, 0.3, 1.0] when a new level is
    # trained on top of trained ones. None: one LR for all levels (and the old optimizer layout).
    LEVEL_LR_SCALE = None
    # LR multiplier (one number or one per level; None / 1 = off) on the encoding side of each
    # level (token_embedding_layer at level 0, compressor, compressor_cls_emd,
    # local_feature_extractor, segment_splitter), while the decoding / generative side (denoiser,
    # decompressor, draft_queries, time/self-cond embeddings, bos_layer, stitcher) keeps scale 1.
    # Used in a second phase (e.g. 0.1) so codes and splits hold nearly still under the denoiser.
    ENCODE_LR_SCALE = None
    # Per-level step until which that level is frozen (only encodes: no losses, no updates), e.g.
    # [20000, 20000, 0]: a new level 2 learns on finished levels 0 and 1 first (they stay intact
    # and steps are cheap), then all levels train together. None: never frozen.
    FREEZE_LEVELS_UNTIL = None
    # Absolute schedule step per level, null to skip, 0 to freeze from initialization.
    # At level L, permanently fix the encoder (including the Splitter) and ALL levels
    # below L. The decoder at L keeps learning. [220000, 250000, None] first fixes the
    # byte embedding and L0 encoder, then also the L0 decoder and L1 encoder.
    FREEZE_ENCODER_FROM = None
    # Before this step use one-level gradients and detach the first denoising estimate.
    # Starting at this step use ONE_LEVEL_GRADIENTS and DIRTY_BACKPROP_THROUGH_ESTIMATE.
    EXTENDED_GRADIENTS_FROM_STEP = 0
    # A level's losses update that level and the one below it, never lower ones: level 2's losses
    # reach level 1's weights but not level 0's (level 0's input, the character embedding, is part
    # of level 0). A level that has a level below and one above computes the codes it passes up a
    # second time, from a detached copy of its input (one more compressor pass and one more
    # splitter-classifier pass); its own losses reach the level below through the first. Same
    # values, same gradients into the level itself. The second pass is a workaround, not part of
    # the method: PyTorch cannot stop a gradient for some losses only on one graph
    # (https://github.com/pytorch/pytorch/issues/175165). False: every loss reaches every level below.
    ONE_LEVEL_GRADIENTS = True

    # ---- Speed (same method) ----
    # Batched Muon/Adam step (muon.FastSingleDeviceMuonWithAuxAdam): same update, same state.
    FAST_OPTIMIZER = True
    # bf16 autocast inside the transformer stacks only; their outputs and every loss stay fp32.
    STACK_BF16 = False
    STACK_DTYPE = None  # optional override: "bf16" or "fp16"

    # ---- Component switches (defaults = the full method; the ablations turn them off) ----
    # Stitcher: training losses (clean-pass position/sequence, null_*) and generation assembly.
    # Off: windows are assembled by ASSEMBLY ("align": cut where the next window's first positions
    # match, "concat": existence > ASSEMBLY_CUTOFF). On the 2.09M model (exact L1 reconstruction):
    # stitcher 0.896, stitcher without its refinement 0.896, align 0.833, concat 0.333.
    STITCHER = True
    STITCHER_REFINE = True          # cross-attention refinement of the overlap (no measured effect)
    STITCHER_SEQUENCE_LOSS = True   # reconstruction of the refined overlap (clean pass)
    STITCHER_NULL_LOSSES = True     # position/sequence losses on the input windows themselves
    ASSEMBLY = "align"
    ASSEMBLY_MATCH_WEIGHT = 4.0
    ASSEMBLY_MATCH_LEN = 4
    ASSEMBLY_CUTOFF = 0.5
    # The three MLM losses per level (clean via denoiser and compressor, MLM on the clean decode).
    MLM_LOSSES = True
    # Generative passes. FM_PASS: the flow-matching pass (true-code-centered input, flow loss).
    # DIRTY_TRUE_CODE_PROB: share of the dirty pass's samples centered on the true code with a
    # null self-condition instead of on the model's estimate (1 pass covering both cases).
    # DIRTY_FLOW_LOSS: the flow-velocity loss on the dirty pass's estimate as well.
    FM_PASS = True
    DIRTY_TRUE_CODE_PROB = 0.0
    # Backpropagate the dirty pass through its preliminary estimate, both as
    # the next noise center and as self-conditioning. The clean starting code,
    # recompression weights and the path-loss reference stay fixed on this path.
    DIRTY_BACKPROP_THROUGH_ESTIMATE = False
    DIRTY_FLOW_LOSS = False
    # True: weight dirty_flow_velocity_loss per sample by 1 on true-code-centered rows (so high-t
    # flow matching keeps full supervision across t in [0, 1]) and by (1 - t_mid) * identifiable on
    # estimate-centered rows (so unidentifiable off-path states do not pull low-t estimates toward
    # the barycenter); loss/progress still reads the ungated flow loss.
    DIRTY_FLOW_GATE = False
    # True (with DETACH_GENERATIVE_TARGETS): freeze self.compressor's weights during the
    # recompression x1_hat = self.compress(denoised) inside flow_velocity_loss; the gradient still
    # flows through compress into denoised (Denoiser and Decompressor), without moving the codes.
    FLOW_FREEZE_COMPRESSOR = False
    # True: pass the clean pass's extra negatives (mined near-miss real child codes and MLM
    # context guesses) into the dirty pass's reconstruction loss at levels >= 1 as well.
    DIRTY_EXTRA_NEGATIVES = False
    # Per level (None / 0 = off): run calculate_interface_consistency_loss on denoised_dirty at
    # levels >= 1, sampling child slots weighted by (1 - t_dirty)^p * mid_weight * identifiable.
    # Added via EXTRA_LOSS_PREFIXES ("dirty_interface_") so other terms keep their weight and
    # loss/progress keeps its fixed-task definition.
    DIRTY_INTERFACE_WEIGHT = None
    # Per level or bool (default False = parent-only): whether dirty_interface also runs the child
    # half that trains the lower level's t=0 decoder on detached t_dirty predictions. Generation
    # finishes denoising to t=0 before handing codes down, so parent-only is the uniform default.
    DIRTY_INTERFACE_TRAIN_CHILD = False
    # True: allocate one zero-initialized d_model vector per non-top level (Zonkey.parent_time_tokens),
    # added to time_embedding(0).detach() ONLY when a lower level decodes codes handed down by its
    # parent during generation and terminal-emission reader training. Rebuild stays on plain t=0.
    PARENT_TIME_TOKEN = False
    # Per level (None / 0 = off, levels >= 1): train the child level's t=0 reader (with its
    # parent_time_token when PARENT_TIME_TOKEN is on) on detached terminal parent emissions
    # ((at L2: _refine_children) -> compress -> compressed_to_denoised(t=0, self_cond=None))
    # from up to TERMINAL_INTERFACE_WINDOWS low-noise dirty windows (t_dirty <= TERMINAL_INTERFACE_MAX_T),
    # strictly on slots where the emitted code still picks the true child in the bank (right_pick == 1).
    # Routed under "dirty_interface_terminal_*" (EXTRA_LOSS_PREFIXES) so loss/progress is unchanged.
    TERMINAL_INTERFACE_WEIGHT = None
    TERMINAL_INTERFACE_WINDOWS = 32
    TERMINAL_INTERFACE_MAX_T = 0.20
    # True: on calculate_terminal_interface_loss only, weight the child reader's sequence CE inside
    # each source child's owned span by the lower Splitter's detached all_p_exist_share (on all
    # right_pick == 1 slots), and beyond the owned span (~1% continuation tail) by that lower share
    # strictly when the nearest bank row to the emitted code is that exact source occurrence
    # (exact_occ == 1; 0 otherwise). Clean/dirty parent terms and loss/progress stay unchanged.
    TERMINAL_LOWER_SHARE_WEIGHT = False
    # Build one detached set of edits per source level below the top. Draw up to
    # EDIT_NEGATIVES_LIMIT windows by eligible item count, then choose uniformly
    # among eligible owned positions (share > 0.5). K=2 edits two distinct byte
    # positions at L0. Higher levels change one byte recursively or swap a whole child.
    # Both reconstruction passes can reuse these columns. They stay out of
    # the real-code bank, the queue and loss/progress.
    DIRTY_EDIT_NEGATIVES = False
    CLEAN_EDIT_NEGATIVES = False
    EDIT_NEGATIVES_K = 2
    EDIT_NEGATIVES_LIMIT = 256
    # Auxiliary decoder rows (ZonkeyLayer.calculate_aux_decode_losses). One number or one per
    # level; None / 0 = off. This share of a level's windows is decoded once more, half at label 0
    # (as the clean pass) and half at the window's dirty label (as the dirty pass), from a base
    # moved toward the code of the same window with one item changed, by an angle drawn uniformly
    # up to the first tie with other content, and must return the window's true children and
    # extent. The share is a compute budget, the same at every level; the rule itself holds no
    # chosen number and is the same at every label. Decoder only; its terms are extras, outside
    # loss/progress; its draws come from their own random stream (AUX_DECODE_SEED), so every other
    # draw of a run is the same with the rows on or off.
    AUX_DECODE_SHARE = None
    AUX_DECODE_SEED = 0
    # Off by default: above level 0 the rows also get the interface's parent term, what the level
    # below reads from the predicted children, the level below frozen (a predicted child can be
    # nearest its true code and still be read as other text: 99% against 87% at 205k). Every
    # slot's loss is weighted once (existence, the row's gate, p), and the term is divided by the
    # content of all the eligible children, whichever of them the slot budget draws
    # (ZonkeyLayer._aux_interface_parent). Off, the rows have the reconstruction and the extent only.
    AUX_DECODE_INTERFACE = False
    # Generation-only assembly override (None = use Config.STITCHER / Config.ASSEMBLY as rebuild does;
    # "align" = use existence-weighted 1..L overlap alignment during generation while keeping rebuild
    # on its configured assembly).
    GEN_ASSEMBLY = None
    # With DIRTY_TRUE_CODE_PROB > 0: probability that a sample of the merged pass carries the
    # self-condition, drawn independently of whether it is centered on the true code or on the
    # model's estimate. None: the old coupling (self-condition exactly on the estimate-centered
    # samples), under which the token reveals that the state holds no evidence and the model
    # learns to ignore the state, and the sampler's noise, whenever it is self-conditioned.
    DIRTY_SELF_COND_PROB = 0.5
    # DDMM path term (the March-June 2026 objective, back as a switch): this share of the DDMM pass's
    # reconstruction loss scores the answer against the path from the estimate the state was built
    # from to the truth: about zero anywhere on the way from the estimate to the truth, maximal for
    # the estimate again, so it scores the direction of the move. The rest scores the answer against
    # the truth alone. A number or one per level; 0 = the truth alone. The flow loss, the FM pass and
    # the sampler are not touched.
    DDMM_PATH_WEIGHT = 0.0
    # Levels >= 1: the path term's fraction t is found on the great-circle arc, where the term scores it
    # (utils/helper_functions.arc_cosine_similarity_seq, exact_arc). False: on the chord, as before (up to
    # 10 degrees off for a 110-degree move). Level 0 scores on the chord, where the chord's t is exact.
    ARC_PATH_EXACT = False
    # Sampling: feed each step's estimate to the next step as the self-condition (per level).
    SAMPLE_SELF_COND = None

