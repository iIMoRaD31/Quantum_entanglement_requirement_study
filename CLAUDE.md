# CLAUDE.md: Contribution 1 handoff

Predicting how much entangling capacity a text-classification task needs, from the nonlinearity of its decision boundary.

Read this whole file before writing code. When this file and a chat message disagree, the chat message wins. Say so and update this file.

---

## 1. Context

University capstone (hybrid quantum NLP). Only **contribution 1** is in scope here.

- **Pipeline:** frozen `all-mpnet-base-v2` sentence embeddings (768-d) -> StandardScaler + PCA -> angle encoding -> small variational quantum classifier (VQC), built in Qiskit and simulated classically.
- **Idea:** circuit design is usually a hyperparameter sweep. Here we make a falsifiable prediction first: tasks whose decision boundary is more nonlinear should benefit more from entanglement, up to the point where trainability degrades. Then we test it.
- The design has not been fully confirmed with the supervisor. **Keep every decision config-driven** so changes are cheap.
- Initial results are due very soon. ~~Build a quick pass first~~ **Changed 2026-10-29 (user): the learning-rate pilot (Step 6) and the quick pass (Step 8) are skipped; a smoke test is run, then the full run directly (Step 9).**
- Assume a laptop, CPU only. A GPU is optional (sentence embedding only).

### Working style

The user is a student who is new to quantum ML. When you make a design choice, say in one or two sentences why. Prefer small, readable code over clever code. Explain any quantum-specific step the first time it appears.

### Execution policy (read first)

**Write code only. Never run it.** The user runs everything. Do not execute scripts, tests (`pytest`), installs (`pip`, `conda`), git commands, downloads, benchmarks or notebooks. You may read and write files in the project, and you may read official documentation. Do not download data or packages.

- You cannot see results, so you cannot know that code works. Write defensively: clear error messages, assertions on shapes, sizes and label values, small functions that make errors easy to locate.
- For every script, tell the user the exact command to run, what it prints or saves, and what to paste back (for example the last 30 lines of output, or a specific CSV).
- End every step with a **RUN THIS** block: numbered commands, a rough runtime, and a **PASTE BACK** line. Then stop and wait.
- If the user pastes an error, fix the code from the traceback. Do not guess at causes you cannot verify; ask for the full traceback if needed.
- Never state or invent numbers (accuracies, timings, library behavior) that you have not been shown. Anything about dataset schemas, package versions or library APIs that you cannot confirm from the user's pasted output is an assumption: flag it in a code comment.
- Long jobs (embedding, training sweeps) must be **resumable**: skip work that is already saved, so the user can stop and restart them.

### Terminology (use it exactly, in code and prose)

- **Entanglement topology:** the categorical circuit setting: `none`, `linear`, `circular`, `full`. This is what we *vary*.
- **Entangling capability:** a number in [0, 1] computed for a circuit (Meyer-Wallach, averaged over random parameters, after Sim, Johnson & Aspuru-Guzik 2019). This is what we *measure*. Never call the topology "capacity".
- **Required capability of a task:** the entangling capability of the lowest-capability circuit whose mean test accuracy is within one standard deviation of the best circuit's mean accuracy for that task. The standard deviation is **the best circuit's** SD of test accuracy across seeds (decided 2026-10-28).

---

## 2. Hypothesis and success criteria

**H1.** Across tasks, the ordering by nonlinearity score (computed *before* any VQC training) matches the ordering by required capability (measured after training the circuit ladder).

- Report the predicted ordering, the measured ordering, rank correlation, and stability across seeds.
- With only 3-4 tasks, rank statistics have very low power. Report them as **indicative**, never as proof.
- A **null result is a valid result.** Bowles, Ahmed & Schuld (2024) found that removing entanglement often gives equal or better performance on small tasks. If no task benefits from entanglement, report it plainly.
- If the predictor fails, the planned follow-up (NOT in this phase) is a minimal contrast-pair subset analysis: recompute the same nonlinearity measure on minimal-pair edits to test whether nonlinearity reflects compositionality.

---

## 3. Fixed decisions

### 3.1 Tasks and datasets

All binary, balanced, equal size across tasks. Fixed `data_seed = 0`.

**Sizes are config-driven** (`split.train_per_class`, `split.val_per_class`, `split.test_per_class`). **Chosen at Checkpoint 1 (2026-10-29): 3000 / 500 / 1000 per class** (total 4500 <= N_min = 4644, set by SST-2). The rules the choice followed (decided 2026-10-28):
- the same sizes for every task;
- ceiling: train + val + test per class <= **N_min**, where a task's *maximum balanced size* is its smaller class count after cleaning and dedupe, and N_min is the smallest maximum balanced size across the tasks in `tasks`;
- the user wants a test set larger than 500 per class if N_min allows;
- sizes, like `k`, are fixed before the prediction lock, because the prediction is computed on the training split.

| Task | Dataset | Notes |
|---|---|---|
| Topic (`ag_business_scitech`) | AG News, **Business vs Sci/Tech** (decided 2026-10-28; replaces World vs Sports) | HF `fancyzhx/ag_news` (fallback id `ag_news`). AG News labels are 0 World, 1 Sports, 2 Business, 3 Sci/Tech: keep only 2 and 3 and remap them to 0 and 1. Step 1a prints the label names and counts so the user can confirm the mapping; do not assume it. Use the provided `text` field (title + description). Mapping confirmed in Step 1a. Cleaning, this task only, in this order, each rule a switch in `datasets.ag_business_scitech.cleaning` (approved 2026-10-28 after Step 1a): **R1** decode broken HTML entities (`#39;` -> `'`, `#36;` -> `$`, `quot;` -> `"`); **R2** remove the HTML tags revealed by R1 (including advertising `<img>` blocks), URLs and the word "ADVERTISEMENT"; **R3** replace backslashes (former line breaks) with a space; **R4** remove the first source prefix that starts in the first 150 characters: "(Source) Source - ", an all-caps dateline city with optional state followed by "(Source) - ", or a configured class-skewed publisher name (Reuters, AP, CBS.MW, Dow Jones, Forbes.com, Ziff Davis, PC World, NewsFactor, SPACE.com, ...) as "(NAME)" or "NAME - "; mentions inside the body stay; **R5** remove stock-ticker tags "(X: Quote, Profile, Research)", "(Quote, Chart)" and "(UpdateN)". Expected to be a mid-difficulty task with overlapping classes; its nonlinearity score may be low even if the task is hard, which is why the overlap controls (L2, N3, F1) are reported separately. |
| Sentiment | SST-2, **sentence level** | Prefer HF `SetFit/sst2`. **Verify** it has labeled sentence-level train/val/test (about 6920 / 872 / 1821). Do NOT randomly re-split GLUE `sst2` train: it holds phrases from the same sentences, so they leak across splits, and its test labels are hidden. If no sentence-level source verifies, STOP and ask (candidate substitute: Rotten Tomatoes). |
| Spam (`enron_spam`) | Enron-Spam, HF `SetFit/enron_spam` (decided 2026-10-28; replaces the Kaggle phishing dataset, which is dropped entirely) | Loaded through `datasets`; nothing is downloaded by hand. Columns `subject`, `message`, `label` (0 = ham, 1 = spam, confirmed by `label_text`) verified in Step 1a; the loader fails with a clear message if they change. Text = subject + message joined by a newline. The source is lowercased and tokenized (punctuation surrounded by spaces, e.g. "www . norman . com"). Cleaning, this task only, in this order, each rule a switch in `datasets.enron_spam.cleaning` (approved 2026-10-28): **E0** lowercase (default off); **E1** remove forwarded-message header blocks ("forwarded by ... am", "original message", header-field lines such as to/cc/bcc/from/sent/date, return-path, message-id, x-*, content-*, mime-version, "subject :"/"cc :" labels, date+time stamps with or without am/pm, Lotus Notes routing such as "/ hou / ect @ ect", dash runs); **E2** remove encoding fragments (charset, MIME encoded words, content-type); **E3** remove a mailing-list tag such as "[ ilug ]" at the start of the subject only (other brackets stay); **E4** remove runs of "??"; **E5** replace URLs and email addresses, spaced or usual form, with `URL` and `EMAIL` (`URL` is kept as a genuine spam signal); **E6** mask "enron*" everywhere and "ect" only next to "/" or "@" with `COMPANY` (a standalone "ect" is often a typo for "etc"); **E7** mask four-digit years 1950-2029 with `YEAR`. Then collapse whitespace and drop emails under 15 words. No other columns (dates, ids) are ever model input. **Limitation (decided 2026-10-28):** the task is partly "Enron office email vs spam". After masking, the `COMPANY` placeholder is the strongest ham word, and personal names, places and Enron-internal terms (e.g. vince, louise, houston, 713, hpl, eol) remain; the subject prefix "fw :" (forwarded mail, far more common in ham) also remains (accepted 2026-10-29); no further masking or deletion. In every report and table this task is named **"Enron-Spam (Enron office email vs spam)"**, never "spam detection" (config `display_name`). |
| Fake news | LIAR, statement text only | HF `ucsbnlp/liar` may fail on recent `datasets` versions (script-based). Fallback: the original zip `https://www.cs.ucsb.edu/~william/data/liar_dataset.zip` (TSVs; inspect columns). **Do not use the speaker/metadata fields.** Binarize: fake = {pants-fire, false, barely-true}, real = {half-true, mostly-true, true}. Document this in config. |

Sampling procedure: pool all labeled splits per task; normalize whitespace (collapse every whitespace run to one space, strip the ends); drop exact duplicates of the normalized text; drop every normalized text that appears with conflicting labels (all copies); report both counts per task (duplicates removed, conflicting texts removed). Reports and tables name every task by its config `display_name`. Task-specific cleaning (AG R1-R5, Enron-Spam E0-E7 and its min-word filter; `src/qnlp_c1/cleaning.py`) runs before the whitespace normalization and dedupe; texts empty after cleaning are dropped and counted. Then, per class, shuffle once with `data_seed` and store that order as a rank (`data/processed/{task}_pool.parquet`, columns `text`, `label`, `class_rank`). Splits are consecutive slices of each class's order: train = ranks [0, n_train), val = the next n_val, test = the next n_test. Splits are therefore disjoint and exactly balanced by construction, and changing the sizes never reshuffles the data.

Balance checks (decided 2026-10-28):
- After cleaning and dedupe: if any class of any task has fewer examples than the requested train + val + test per class, STOP with a clear message (task, class, available, requested) and tell the user. Never reduce sizes silently.
- After sampling: assert that every split of every task has exactly equal class counts, equal to the configured sizes. Fail with a clear message otherwise.

### 3.2 Embedder

- **Primary:** `sentence-transformers/all-mpnet-base-v2` via `sentence-transformers`, frozen, 768-d, used exactly as the model outputs it (it already does mean pooling and L2 normalization; do not re-pool). Set `max_seq_length` = 128 (AG News, SST-2, LIAR) and 256 (`enron_spam`; truncation of long emails is a documented limitation).
- **Why not raw BERT:** raw `bert-base-uncased` embeddings are weak sentence representations unless the model is fine-tuned, and they are dominated by a few directions. mpnet is trained to produce good sentence vectors and is also 768-d, so it keeps the 768-d setup the user wanted.
- **Reference only:** `all-MiniLM-L6-v2` (384-d), the model in Hassan et al. (arXiv:2609.10089). It is smaller, not better, for this study. Do not use it unless the user asks.
- The embedder must be the same for all tasks.
- Embed only the first N_min examples per class of each pool (`class_rank < N_min`): that is the ceiling for any size choice, so choosing sizes later never needs new embeddings. Cache to `data/embeddings/{embedder}/{task}_pool.npy`, stored with the matching `label`, `class_rank` and a text hash (`{task}_pool_rows.parquet`) so rows can be checked against the pool file; `load_embeddings` refuses embeddings of an older pool. The resumable cache is a set of part files (`{task}_parts/`, `embedder.chunk_size` rows each), deleted and re-made when the pool or the embedder settings change. Splits are index slices. Never re-embed unless the embedder or data changes (embedding is resumable; if N_min grows because a task is dropped, only the missing rows are embedded).

### 3.3 Compression (leak-free)

- `StandardScaler` -> `PCA(k)`, fit on the **training split only** (always inside CV folds when estimating accuracy; use sklearn `Pipeline`).
- Same method and `k` for every task. `k` = number of qubits.
- Candidate `k` in **{6, 8, 10}** (pre-registered 2026-10-29; the first headroom sweep also covered 4 and 12). `k` is set by the pre-registered rule in Step 3, the same for all tasks, and fixed before the prediction lock. The choice is made on classical accuracy (headroom), never on variance retained. Report the variance retained anyway.
- LDA is not usable (binary tasks give 1 component). NCA is a robustness option only. It uses labels, so it can shrink the differences between tasks that we want to measure.
- After PCA, min-max scale each feature to **[0, pi]** using train min/max, and clip val/test to that range. (Hassan scales to [-pi, pi], but the two endpoints give the same state up to a global phase.)

### 3.4 Circuit template (n = k qubits)

- **Encoding:** one `RY(x_i)` per qubit, a single upload, **no** entangling feature map, **no** data re-uploading. All entanglement lives in the ansatz.
- **Ansatz:** `L = 2` layers. Each layer applies `RY(theta)` then `RZ(phi)` on every qubit, then the entangler for the chosen topology.
- **Topologies** (CNOT lists; apply in the order listed, since order changes the unitary):
  - `none`: no CNOTs.
  - `linear`: (i, i+1) for i = 0..n-2.
  - `circular`: linear plus (n-1, 0).
  - `full`: (i, j) for all i < j in lexicographic order.
  - For n = 8 the CNOT counts per layer are 0 / 7 / 8 / 28.
  - Build the circuit explicitly with Qiskit gates (`ry`, `rz`, `cx`) so the CNOT order is exactly as listed. Do NOT use Qiskit's built-in `efficient_su2`/`real_amplitudes` for the training circuit: their `circular` mode places the wrap-around CNOT first in the layer (a different unitary), their default adds a final rotation layer, and `reverse_linear` (the default) is not the same as `linear`.
- **Readout:** `<Z_i>` for EVERY qubit, then a classical `Linear(n, 1)` with bias, trained jointly with the quantum parameters. Loss is BCE-with-logits.
  - **Why:** with topology `none` the state is a product state, so `<Z_i>` depends only on feature i and the model is purely additive. Any gain from entanglement is then a gain from feature interactions. Do NOT read out a single qubit (the `none` variant would see one feature), and do NOT add `<Z_i Z_j>` terms as Hassan et al. did (they give pairwise products even without entanglement).
- All four topologies have identical trainable parameter counts (CNOTs have none): 2nL quantum + (n+1) classical.
- Initialization: quantum parameters ~ N(0, 0.1^2); classical layer uses PyTorch default init; seeded.

### 3.5 Training (identical for every task and topology)

- Adam, batch size 32, max 100 epochs, early stopping on validation BCE (patience 10, restore best weights).
- Learning rate: ~~pilot-tune ONCE over {0.01, 0.05, 0.1}~~ **the pilot is skipped (user, 2026-10-29): lr = 0.05 (the default) is fixed, untuned, for every run.** Limitation for the report: the learning rate was not tuned; the per-epoch logs (loss, validation accuracy, gradient norm) are checked for convergence problems instead.
- Seeds: 0-4 for the full run, 0-2 for the quick pass. Seeds change parameter init and batch order, not the data split.
- Never tune per task or per topology. If a circuit does not converge in 100 epochs, raise the limit for all.
- Log per epoch: train/val loss, val accuracy, mean gradient norm of the quantum parameters (trainability check).

### 3.6 Simulation (Qiskit)

- Define every circuit in **Qiskit** (`QuantumCircuit` with `ParameterVector`s for the input features and the weights). Qiskit is the source of truth for circuit structure, topology tests, and the capability and expressibility computations (`qiskit.quantum_info.Statevector`: exact and noiseless, no shots).
- Qiskit is little-endian (qubit 0 is the rightmost bit). Be explicit when mapping `<Z_i>` to feature i, and test it.
- Training needs gradients over batches of 32. In Step 1c, benchmark these routes and use the fastest one that is correct:
  - **(a) Qiskit-native:** `qiskit-machine-learning` `EstimatorQNN` + `TorchConnector`, with an exact-gradient method (check the current docs for the reverse-mode statevector gradient in `qiskit-algorithms`). The default parameter-shift gradient costs about 2 circuit evaluations per parameter per sample and is very likely too slow.
  - **(b) Torch simulator:** a small batched PyTorch statevector simulator (tensors of shape `[batch, 2, ..., 2]`; apply RY, RZ and CNOT as tensor operations) that mirrors the Qiskit circuit exactly. It is autodiff-friendly and much faster at 8 qubits. Use it only after validating it against Qiskit `Statevector` on random circuits and parameters: expectation values must agree to 1e-6 for all four topologies. Tell the user clearly that the torch simulator is in use.
- You cannot check package versions or APIs by running code. Write the Qiskit code against the documented APIs, flag every version assumption in comments, and ask the user to paste `pip list | grep -i qiskit` output if anything is unclear. Make the simulation route a config setting (`simulator: torch` or `qiskit_ml`) so the choice can be made after the Step 1c benchmark.
- The Step 1c benchmark script must be run by the user before the sizes are chosen and before any sweep.

### 3.7 Nonlinearity measures

Computed on the **compressed training split** (StandardScaler + PCA fit on train; the same features the VQC sees), before any VQC run.

- **Our gap measure (not from Lorena):** cross-validated (5-fold) accuracy of a tuned RBF-SVM minus that of a tuned logistic regression, on the compressed features (scaler and PCA inside the CV pipeline).
  - Same grids for every task and for both uses (Step 3 headroom and this gap measure): LR `C` in {0.001, 0.01, 0.1, 1, 10}; SVM `C` in {0.01, 0.1, 1, 10, 100} and `gamma` in {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}, by inner CV (low end extended 2026-10-29, because the first sweep often chose the grid minimum).
  - **Feature variants (decided 2026-10-29):** every classical measure (Step 3 headroom, Step 4 gap and pymfe) is computed on two variants: `pca` = StandardScaler -> PCA(k), and `pca_angle` = the same plus min-max scaling to [0, pi] (fitted inside each fold, held-out rows clipped), which is exactly the VQC input. **`pca_angle` is primary (pre-registered):** the Step 3 rules and the locked predicted ordering use it; `pca` is reported alongside as a robustness check (config `compression.classical_variants`, `compression.primary_variant`).
  - Report: linear accuracy, nonlinear accuracy, absolute gap, and relative error reduction `(err_lin - err_nonlin) / err_lin`.
  - A near-zero gap can mean "easy and linear" or "hopeless" (both models near chance). Always report the linear accuracy next to the gap.
- **Lorena et al. measures via `pymfe`:** `MFE(groups=["complexity"], summary=["mean", "sd"])`. Compute and save ALL of them (L1-L3, N1-N4, F1-F4, T1, LSC, etc.).
- **Pre-specified predictors** (higher = more nonlinear): `gap_abs`, `L3`, `N4`. **Controls** (difficulty/overlap, reported but not in the predicted ordering): `L2`, `N3`, `F1`.
- Variability: 30 random **80% subsamples without replacement** (not bootstrap: duplicates distort neighbor distances), stratified, the same rows for every measure. Report mean and a percentile interval. The ranked value of every measure is its value on the full training split; the subsamples give intervals and the subsample stability of the ordering.
  - **Gap interval (option C, decided 2026-10-29 after the `--estimate` timing; it replaces option B, chosen earlier the same day):** the full-split gap is the nested Step 3 value, reused from the Step 3 CSV (not recomputed). Its interval is the range of the 5 paired Step 3 outer-fold differences (SVM - LR), reported with their SD. The gap is not recomputed on the subsamples; in the subsample stability of the ordering, L3 and N4 vary per subsample and the gap is held at its full-split value. Config `nonlinearity.gap_subsamples: false`; `true` restores option B (fixed modal hyperparameters per subsample; the projected cost was about 35 min).
  - **pymfe and the two variants:** pymfe rescales internally (L measures standardize; distance measures min-max scale and use the Gower distance; F1 is a per-feature ratio), so `pca` and `pca_angle` should give the same values, except T3/T4 (unscaled PCA; not used). Both variants are computed on the full split as a check; the subsamples use the primary variant only.
- **Combination:** rank the tasks per predictor measure (1 = least nonlinear; ties get average rank), then average the ranks with equal weights. No fitted weights: 3-4 tasks cannot support them. The result is the **predicted ordering**. L3 and N4 are similar in spirit (both use interpolated points), so this double-counts interpolation nonlinearity. Note it in the report.
- Stability check: repeat at `k` and at one other `k` (for example 6 and 8). Report Kendall tau between orderings. If the ordering flips, say the predictor is unstable.

### 3.8 Circuit characterization

For each topology at the chosen (n, L), using the ansatz only (no encoding), computed with Qiskit `Statevector`, parameters uniform in [0, 2pi):

- **Entangling capability:** the Meyer-Wallach measure `Q(psi) = 2 * (1 - (1/n) * sum_k Tr(rho_k^2))`, averaged over at least 2000 random parameter draws. `none` must give exactly 0. A Bell or GHZ state must give 1.
- **Expressibility (optional, OFF by default; config `capability.expressibility.enabled: false`, decided 2026-10-28):** KL divergence between the circuit's fidelity distribution and the Haar one, `P_Haar(F) = (N-1)(1-F)^(N-2)` with `N = 2^n`, using 75 histogram bins and at least 2000 random parameter pairs (Sim et al.). Lower KL = more expressive. Not required for the hypothesis test. Reason: at n = 8 (N = 256) about 97% of the Haar distribution's mass falls in the first of 75 bins, so the estimate resolves topologies poorly.
- Report entangling capability for every topology (and expressibility only when enabled). **Limitation (keep in the report whether or not expressibility is computed):** capability and expressibility rise together, so the study cannot fully separate "more entanglement" from "more expressive".

---

## 4. Repository layout

```
.
├── CLAUDE.md
├── requirements.txt
├── configs/default.yaml          # every decision above lives here
├── data/{raw,processed,embeddings}/   # gitignored except .gitkeep
├── src/qnlp_c1/
│   ├── config.py   data.py   embed.py   compress.py   headroom.py
│   ├── sources.py       # raw loaders (one per task)
│   ├── cleaning.py      # task-specific text cleaning rules (AG R1-R5, Enron-Spam E0-E7)│   ├── complexity.py    # gap + pymfe + rank combination
│   ├── predict.py       # writes and verifies the locked prediction file
│   ├── circuits.py      # topologies, template, readout (Qiskit, source of truth)
│   ├── simulator.py     # batched torch statevector simulator (validated against Qiskit)
│   ├── qiskit_ml_route.py  # optional route (a): EstimatorQNN + TorchConnector
│   ├── capability.py    # Meyer-Wallach (+ optional expressibility)
│   ├── train.py   analyze.py   utils.py
├── scripts/              # one per step: 01a_inspect_sources.py, 01b_prepare_data.py, 01c_benchmark_simulators.py, 01d_artifact_check.py, ... 09_analyze.py
├── tests/
├── results/              # runs.csv, tables, predictions/ (gitignored except predictions)
└── reports/              # figures and summary tables
```

## 5. Tech stack

Python 3.10+, PyTorch (CPU is fine), `transformers`, `datasets`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`, `qiskit`, `qiskit-aer` (optional), `qiskit-algorithms`, `qiskit-machine-learning`, `pymfe`, `pyyaml`, `pytest`, `tqdm`, `sentence-transformers`, `pyarrow`. Use a fresh virtualenv. Write `requirements.txt` with version ranges; the user will freeze exact versions after the first successful install. `qiskit-machine-learning`, `qiskit-algorithms` and `qiskit-aer` live in a separate `requirements-qiskit-ml.txt`, installed only at Step 1c (simulation route (a)), so their Qiskit pins cannot break the core environment.

- If the user reports a `pymfe` conflict with numpy or sklearn, suggest a dedicated venv or pinned versions. Do not reimplement the measures by hand without asking first (if you must, the user will check your versions against `pymfe` on iris).
- Config skeleton (the full, current version is `configs/default.yaml`; it wins over this sketch):

```yaml
tasks: [ag_business_scitech, sst2, enron_spam, liar]
quick_tasks: [ag_business_scitech, sst2, enron_spam]
split: {train_per_class: 3000, val_per_class: 500, test_per_class: 1000, data_seed: 0}
embedder: {name: sentence-transformers/all-mpnet-base-v2, max_length: {default: 128, enron_spam: 256}}
compression: {k: 6, candidate_ks: [6, 8, 10], method: pca, scale_to: [0, 3.141592653589793]}
circuit: {layers: 2, topologies: [none, linear, circular, full]}
train: {optimizer: adam, lr: 0.05, batch_size: 32, max_epochs: 100, patience: 10, seeds: [0,1,2,3,4]}
quick: {seeds: [0,1,2], max_epochs: 50}
nonlinearity: {predictors: [gap_abs, L3, N4], controls: [L2, N3, F1], n_subsamples: 30, subsample_frac: 0.8, stability_ks: [6, 8]}
headroom: {min_rbf_svm_acc: 0.60}
```

---

## 6. Rules (non-negotiable)

1. **No leakage.** Anything fitted on data (scaler, PCA, min/max, early-stopping choice) is fitted on training data only. SST-2 sentences must not be split at phrase level. Deduplicate before splitting.
2. **Prediction lock.** The predicted ordering is written to `results/predictions/predictions_<timestamp>.json` (per-measure values, ranks, combined score, config snapshot, git commit) and committed with the tag `predictions-locked` BEFORE any VQC run. `k` and the per-class split sizes must be final before the lock; changing either afterwards invalidates the prediction. `train.py` must refuse to start if no locked file exists. Never edit or regenerate it after VQC results exist. If a bug forces a regeneration, keep the old file and tell the user. The script writes the file and PRINTS the git commands (`git add`, `git commit`, `git tag predictions-locked`) for the user to run; do not run them yourself.
3. **Equal treatment.** Same embedder, `k`, circuit template, optimizer, and budget for all tasks and topologies. No per-task tuning.
4. **No silent substitution.** If a dataset fails (headroom, availability, artifacts), STOP at the checkpoint and ask. Do not swap datasets or change class sizes on your own.
5. **No fabricated numbers.** Every number in a report comes from output the user pasted or a results file the user provides. Never write expected results into code, comments or reports.
6. **Report nulls and failures** with the same care as successes.
7. **Out of scope:** contributions 2 and 3 (quantum similarity, cross-task transfer), contrast-pair fallback, noise models, real hardware, fine-tuning the embedder, uncompressed-model ceilings.

---

## 7. Step-by-step plan

Work one step at a time. At the end of each step, give the user the RUN THIS block (see the Execution policy) and stop. At each **CHECKPOINT**, wait for the user to paste results; then summarize the pasted numbers, say what you propose, and say what you need decided.

**Step 0. Scaffold.** Write the repo layout, `requirements.txt` (version ranges), config loader, global seeding utility, logging, `.gitignore`, and a placeholder test. RUN THIS: commands to create the venv, install the requirements, `git init`, and run `pytest`.

**Step 1. Data.** You cannot inspect the datasets, so work in two parts. (a) Write `scripts/01a_inspect_sources.py`: for each source it prints the columns, label values and counts, split sizes, text length statistics and 3 example texts (for SST-2 it must show whether `SetFit/sst2` has labeled sentence-level train/validation/test splits; for AG News the label names and counts; for Enron-Spam the evidence for the label encoding). For every task it also prints a formatting check (entities, HTML tags, URLs, email addresses) and a source-marker check (parenthesized tags and "X -" prefixes, with examples), the dedupe counts and the maximum balanced size, plus task-specific previews (AG entity fix, Enron-Spam cleaning). Give the RUN THIS block and wait for the pasted output. (b) Using that output, write the four loaders, the task-specific text fixes, the dedupe and the pool files (Section 3.1). The script (`scripts/01b_prepare_data.py`) prints, per task: per cleaning rule, the texts changed per class with before/after examples; drops (empty after cleaning, under min words); a residual check of formatting and provenance patterns and the most common remaining "(...)" strings and prefixes; both dedupe counts (duplicates removed, conflicting-label texts removed), available examples per class, and the **maximum balanced size per class**; then **N_min** across tasks; then the per-class counts per split at the sizes currently in config, with the balance assertions of Section 3.1.
- Done when the user's pasted output shows the per-task maximum balanced sizes and N_min, and every task fills the current config sizes; or a class is short and you have stopped to ask.

**Step 1d. Artifact check (every task, after Step 1b; decided 2026-10-28).** `scripts/01d_artifact_check.py`, fitted on the train split only, scored on the validation split:
- a logistic regression on bag-of-words; print the 30 most predictive words for each class;
- the trivial baseline: a logistic regression on text length alone (whitespace word count); warn if its accuracy exceeds 75% (probable artifact);
- warn if top words look like provenance: news agency names or tags, publisher names, company or person names, formatting tags. Detection is heuristic (a watchlist in config, a "mostly capitalized mid-sentence" proper-noun test, pure numbers), so a human reviews the list. A warning never changes the data by itself: propose a fix and ask.
- tracked words (`artifact_check.tracked_words`): for each, its rank among the words predicting each class. It must show whether "reuters" (AG News) and "enron"/"ect" and the placeholders (Enron-Spam) are still predictive after cleaning. If strong provenance words remain, tell the user; do not clean further without asking (decided 2026-10-28).

**Step 1c. Simulator benchmark (moved from Step 5, decided 2026-10-28).** Written right after Step 1a, before 1b: it needs no real data and can run while 1b is written. Implement `circuits.py` (Section 3.4) and `simulator.py` (Section 3.6 (b)) with their tests (edge lists, parameter parity, additivity, simulator agreement, little-endian mapping), and `scripts/01c_benchmark_simulators.py`. On random synthetic inputs, it times one training epoch for each available route, every topology and every candidate `k`. It then prints the estimated runtime of the quick pass and the full run for a few candidate per-class train sizes, at the maximum epoch budget (worst case; early stopping only shortens it). Route (a) needs `pip install -r requirements-qiskit-ml.txt` at this point. If that install fails, benchmark route (b) only and say so. The user runs it before choosing the sizes; the `simulator` setting is chosen from these numbers.

**Step 2. Embeddings.** `scripts/02_embed.py`: embed the first N_min examples per class of each pool (Section 3.2) with the primary embedder, with caching and a progress bar. Print the share of texts truncated at `max_seq_length`, the embedding shape, a norm sanity check (unit norm expected) and a re-encode reproducibility check.

**Step 3. Headroom sweep (classical, fast).** For k in {4, 6, 8, 10, 12}: fit the leak-free pipeline (StandardScaler -> PCA(k) -> LR / RBF-SVM) with 5-fold CV on each task's training split (at the sizes currently in config). Output a table (task x k x model) and a plot, plus the variance retained at each k.
- Gate: a task passes at k if tuned RBF-SVM CV accuracy >= `headroom.min_rbf_svm_acc` (0.60 = 60%; on balanced binary tasks chance is 50%, so this requires the best classical model on the compressed features to beat guessing by 10 points). Purpose: if even a strong classical model cannot learn a task from these features, the VQC has nothing to learn and any entanglement comparison on that task is just noise. The 0.60 value is a proposal, not an established standard.
- First sweep (1000 train per class, k in {4, ..., 12}, original grids): AG News, SST-2 and Enron-Spam passed at every k; LIAR failed at every k (best RBF-SVM 0.590 at k = 10).
- **Pre-registered rules (user, 2026-10-29), applied by the user to the rerun at 3000 / 500 / 1000 with the extended grids, k in {6, 8, 10}, using the PRIMARY feature variant `pca_angle` (Section 3.7):**
  1. LIAR stays iff its RBF-SVM CV accuracy >= 0.60 at **any** k in {6, 8, 10} (reading A, chosen 2026-10-29). Even if the rule says LIAR goes, it is removed only after the user has seen the results and approved the removal.
  2. `k` is the smallest of {6, 8, 10} at which all retained tasks pass the 0.60 gate.
  3. gap, L3 and N4 are not used to choose `k`.
  The `pca` variant's results are reported next to them as a robustness check; they do not enter the rules.
  The code reports pass/fail only; it never applies these rules. Train-only CV; the test split is never touched. If a task other than LIAR fails at every k, stop and ask.
- **Rerun result and decision (2026-10-29; 3000 per class, extended grids, `pca_angle`):** AG News, SST-2 and Enron-Spam pass at k = 6, 8 and 10. LIAR fails at every k (RBF-SVM 0.5997 / 0.5953 / 0.5998 at k = 6 / 8 / 10, fold SD about 0.012; the `pca` variant also fails, best 0.5992). Decisions by the user:
  - **LIAR is kept** "for the experiment's sake". This is a **documented deviation from pre-registered rule 1**, made after seeing the results. Every report and table flags LIAR as "below the headroom gate (best RBF-SVM CV accuracy 0.5998 < 0.60)".
  - **`k = 6`**, frozen in config. It is what rule 2 gives for the three tasks that pass; with LIAR kept no k passes for all four tasks, so the choice is the user's. Reason given: concern that the other tasks are easy and show small linear-vs-RBF gaps.
  - **Grids are not extended** further. Limitation for the report: on `pca_angle` the chosen SVM gamma sits at the grid maximum (1) in 12/15 folds for AG News and 8/15 for Enron-Spam (summed over k), so their RBF-SVM accuracy and gap may be underestimated; LIAR's SVM C sits at the maximum (100) in 7/15 folds.
- Implementation (`headroom.py`, `scripts/03_headroom.py`): nested CV (5 outer folds give the reported accuracy, 5 inner folds tune C and gamma), with the Step 4 grids (`nonlinearity.lr_C`, `svm_C`, `svm_gamma`), so Step 3 and Step 4 tune the same models. Resumable per (task, k); results in `results/tables/03_headroom_train{N}.csv` and `reports/figures/03_headroom_train{N}_{variant}.png` (one per feature variant). `--train-per-class N` reruns the sweep at another train size without changing the config (for the Checkpoint 1 rerun). A note is printed when a chosen C or gamma sits at the edge of its grid in most folds; the grids are not changed without asking.

> **CHECKPOINT 1.** Show the data table (dedupe counts, maximum balanced size per task, N_min), the Step 1d artifact-check results (top words, trivial baseline, warnings), the headroom table and the Step 1c runtime estimates. Propose `k` (headroom rule, default 8) and the per-class sizes (the same for all tasks, train + val + test <= N_min, test > 500 per class if N_min allows, within the compute budget). The user decides both. Headroom depends on the training size: if the chosen train size differs from the one Step 3 used, rerun Step 3 at the chosen sizes and confirm `k` before Step 4. Then freeze `k` and the sizes in config; both are final before the prediction lock. LIAR is the likely failure (fine-tuned BERT-base models reach only about 62% binary accuracy on LIAR in the literature). Wait for the decision.

**Step 4. Nonlinearity measures and locked prediction.** Implement `complexity.py` (Section 3.7) at the agreed `k`. Output: full per-task table of all measures (mean and interval), the control measures, the combined rank score, the stability result, and the locked prediction file. Include synthetic sanity tests (XOR-like data gives a large gap; linearly separable data gives about 0).
- Implementation: `scripts/04_complexity.py` (resumable; measures, report and the DRAFT ordering) and, after Checkpoint 2, `scripts/04b_lock_prediction.py` (writes the locked file via `predict.py`, prints the git commands).
- **Two orderings are locked (decided 2026-10-29, option 2i):** all four tasks (the main ordering) and the tasks that pass the headroom gate (currently without LIAR). Removing a task can reorder the others because ranks are averaged, so both are fixed before any VQC result.

> **CHECKPOINT 2.** Show the predicted ordering and the stability result. Wait for the user's approval before the VQC steps (Steps 5 onward).

**Step 5. Circuit characterization.** `circuits.py` and the simulator already exist (Step 1c). Implement `capability.py` (Section 3.8), its tests, and a characterization script that prints the entangling capability per topology at the chosen (n, L), and expressibility only if `capability.expressibility.enabled`. The user runs the tests and the script and pastes the output.
- Note: if the pasted capabilities of two topologies are nearly identical, say so. It limits what the ladder can resolve.

**Step 6. Pilot.** Write the learning-rate pilot script (Section 3.5): `ag_business_scitech`, `circular` topology, 2 seeds. The user runs it.

> **CHECKPOINT 3.** From the pasted pilot output and the Step 1c benchmark, propose the learning rate and confirm the runtime estimates for the quick pass and the full run at the chosen sizes and `k`.

**Step 7. Optional sanity replication.** Hassan et al.'s 5-qubit, 2-layer circular circuit on TREC with LDA (5 dimensions) and a softmax readout. Expect within a few points of 85.3%, not an exact match, since the paper does not give full training details. Skip if short on time.

**Step 8. Quick pass.** Purpose: get first end-to-end results fast, catch bugs in the training and analysis code, and see early whether the locked prediction looks plausible, before spending the full compute. It is a preview, not the final result. `quick_tasks` x 4 topologies x seeds 0-2, 50 epochs max. Log everything to `results/runs.csv` (columns: task, topology, n_qubits, layers, seed, best_epoch, train/val/test accuracy, test macro-F1, n_params, train_time, mean_grad_norm). The user runs the quick pass (provide a resumable command) and then `analyze.py`.

> **CHECKPOINT 4.** Summarize the pasted quick-pass results and compare them with the locked prediction.

**Step 9. Full run and analysis.** The user runs it; the command must be resumable. All four tasks (subject to Checkpoint 1) x 4 topologies x 5 seeds, 100 epochs max. Analysis outputs:
- accuracy per task and topology (mean, SD, paired differences against `none` with bootstrap intervals over seeds);
- accuracy vs entangling capability, per task;
- required capability per task (Section 1 definition);
- predicted vs measured ordering, Spearman and Kendall, plus the fraction of seed-bootstrap resamples in which the measured ordering matches the predicted one;
- tasks where every circuit stays below 55% test accuracy are flagged "no signal" and excluded from the ordering test (reported anyway);
- gradient-norm summary per topology.

> **CHECKPOINT 5.** Final results and an honest summary: what the data supports, what it does not, and the limitations (3-4 tasks, one embedder, one template, one `k`, simulation only, results conditional on these settings).

**Implementation of Steps 5 and 9 (2026-10-29, after the plan change):**
- `scripts/05_circuit_checks.py`: torch-vs-Qiskit equivalence of all topologies at k, and Meyer-Wallach capability per topology (`results/tables/05_capability_k{k}.csv`, used for required capability). Expressibility stays off.
- `scripts/06_run_vqc.py --smoke`: 1 task x 1 topology x 1 seed, 3 epochs, patience 1 (config `smoke`), end-to-end check (training, early stopping, best-weight restore, result writing; writes to `results/smoke/` only), one timed epoch per topology and a projected full-run time.
- `scripts/06_run_vqc.py`: the full run. Every launch first verifies the locked prediction and repeats the equivalence check (refuses on failure). Seeds are the OUTER loop (seed 0 for every task and topology, then seed 1, ...). Each finished job is written at once to `results/runs.csv` (+ per-epoch log `results/epochs/`, weights `results/models/`); resumable; rows made with other settings stop the run.
- `scripts/07_analyze.py`: works on partial results; complete seeds only (a seed counts for a task when every topology has finished it); test accuracy mean +/- SD per task and topology, paired differences vs `none` with seed-bootstrap intervals, required capability (Section 1), "no signal" flag (every topology's mean test accuracy < 0.55; excluded from the ordering test), comparison with each of the four locked orderings: Spearman, Kendall tau-b, **exact match** (same ordering, ties included) and **consistent** (no pair of tasks ordered the opposite way; ties allowed), and the fraction of seed-bootstrap resamples with each. These two match definitions are Claude's proposal; the user may change them before the results are final.
- `scripts/08_verify_trained_qiskit.py` (optional, later): re-evaluates saved trained circuits with Qiskit Statevector.

**Step 10. Reproducibility pass.** README with exact commands in order, config snapshot saved with results, versions recorded, and instructions for the user to do a clean-clone check that Steps 1-4 reproduce.

---

## 8. Required tests (`tests/`)

Write these tests; the user runs them.

- **Edge lists:** n = 8 gives 0 / 7 / 8 / 28 CNOTs per layer for none / linear / circular / full; the order is as specified.
- **Parameter parity:** all topologies have identical parameter counts.
- **Additivity:** for `none`, perturbing feature x_j leaves `<Z_i>` unchanged (tolerance 1e-8) for all i != j.
- **Simulator agreement:** any non-Qiskit simulator matches Qiskit `Statevector` expectation values to 1e-6 on random circuits for all four topologies, and the `<Z_i>` to feature mapping respects Qiskit's little-endian order.
- **Capability:** Meyer-Wallach of `none` is 0; of a Bell state it is 1; the computed value for `full` is greater than 0.
- **Balance:** after sampling, every split of every task has exactly equal class counts equal to the configured sizes; the sampler raises a clear error (task, class, available, requested) when a class is too small.
- **Splits:** the same `data_seed` gives the same `class_rank` order; train/val/test are disjoint; a larger train size contains the smaller one.
- **Text fixes:** URL/EMAIL placeholders (spaced and usual forms), whitespace collapsing and the lowercase switch behave as configured; AG entity decoding turns `#39;` into an apostrophe; AG source prefixes are removed only in prefix position (first match, body mentions stay); Enron header blocks, encoding fragments, list tags, "??" runs, company and year masks behave as configured; missing subjects never become the string "nan".
- **Leakage:** the scaler and PCA are fitted exactly once, on the training split, and never see val/test (e.g. via a spy or by checking the stored statistics).
- **Embedding cache:** rows align with the pool (label, class_rank, text hash); a rerun skips cached parts; a larger N_min embeds only missing rows; a changed pool invalidates the cache.
- **Prediction lock:** `train.py` raises if no locked prediction file exists.
- **Determinism:** the same seed gives the same results on the same machine.
- **Gap on synthetic data:** XOR-like gives a large gap; linearly separable gives about 0.

---

## 9. Known risks and traps

- **Headroom (LIAR especially):** if a task sits near chance, the VQC has nothing to explain. Gate it, report it, and ask before swapping anything. LIAR fails the gate at every k and is kept by the user's decision (2026-10-29): expect it to be a near-chance point, possibly flagged "no signal" in Step 9.
- **Embedding geometry:** mpnet outputs are unit-norm vectors. StandardScaler before PCA still applies. (Norm information matters for contribution 2, not here.)
- **Provenance artifacts:** Enron-Spam ham comes from Enron mailboxes; company tokens and years are masked, but the `COMPANY` placeholder is the strongest ham word and personal names, places, internal terms and the "fw :" subject prefix remain, so the task is partly "Enron office email vs spam" (accepted limitation; reported under that name). AG News agency and publisher prefixes are removed; mentions inside the body are kept. The Step 1d artifact check runs on every task and reports the tracked words. Emails are also truncated to 256 tokens.
- **Nonlinearity is not compositionality:** high nonlinearity can come from label noise or class heterogeneity. Controls (L2, N3, F1) are reported to help separate difficulty from curvature.
- **Few tasks:** at most 4 points for an ordering test. Present orderings and effect sizes, not p-values.
- **Capability and expressibility are entangled:** see Section 3.8.
- **Trainability:** at 8 qubits and 2 layers barren plateaus are unlikely, but log gradient norms anyway.
- **Compute:** `full` topology at k = 12 means 66 CNOTs per layer. The Step 1c benchmark runs before the sizes and `k` are chosen.
- **Real hardware:** none of this models noise, connectivity or SWAP overhead. Results describe ideal circuits only.

---

## 10. Open decisions (pending the user)

1. ~~`k` and whether LIAR stays~~ resolved 2026-10-29 (k = 6; LIAR kept as a documented deviation; Step 3).
2. ~~LIAR's removal~~ resolved 2026-10-29: not removed.
3. Confirmation of the additive readout (`<Z_i>` only) with the supervisor.
4. Whether to add depth rungs to the ladder (L = 1 and L = 3) after the first pass.

### Resolved (2026-10-28)

- Dedupe: normalize whitespace, drop exact duplicates, drop texts with conflicting labels, report both counts (Section 3.1).
- Required capability uses the best circuit's SD across seeds (Section 1).
- Expressibility is optional and off by default; Meyer-Wallach capability is the required measure. The confound stays as a stated limitation (Section 3.8).
- Trivial baseline uses whitespace word count.
- Extra packages (`sentence-transformers`, `pyarrow`) and the separate `requirements-qiskit-ml.txt` are accepted.
- ~~Phishing task is spam/phishing vs legitimate~~ superseded: the Kaggle phishing dataset is dropped entirely and replaced by `enron_spam` (HF `SetFit/enron_spam`).
- AG News World vs Sports is replaced by Business vs Sci/Tech (`ag_business_scitech`); it is also the learning-rate pilot task. Broken entities (`#39;`) are decoded if present.
- Tasks: `ag_business_scitech`, `sst2`, `enron_spam`, `liar`; quick pass: the first three.
- Step 1d artifact check (bag-of-words top words, length baseline, provenance warnings) runs on every task.
- SST-2: `SetFit/sst2` verified as sentence level in Step 1a (6920 / 872 / 1821, labeled).
- AG News cleaning R1-R5 approved after Step 1a, each a config switch; R4 also removes class-skewed publisher names in prefix position (body mentions stay).
- Enron-Spam: columns and label encoding confirmed (0 = ham, 1 = spam). Cleaning approved: spaced URL/email patterns with unit tests; remove forwarded-message header blocks, encoding fragments, mailing-list tags and "??" runs; mask "enron"/"ect" (`COMPANY`) and four-digit years (`YEAR`); personal names stay, as a documented limitation.
- Enron-Spam after Step 1d: keep the current masking (no deletion or further masking); the task is reported as "Enron-Spam (Enron office email vs spam)" with the remaining names, places and internal terms as a limitation; `URL` stays as a genuine spam signal. E1 extended (24-hour timestamps, return-path / message-id / x-* / content-* header lines), E3 narrowed to a tag at the start of the subject, E6 masks "ect" only next to "/" or "@".
- After cleaning, Step 1d reports whether "reuters" (AG News) and "enron"/"ect" (Enron-Spam) are still predictive. Strong provenance words that remain are reported to the user, not cleaned further without asking.
- Split sizes are config-driven, the same for all tasks, chosen by the user at Checkpoint 1 with ceiling N_min; a test set larger than 500 per class is preferred if N_min allows (Section 3.1).
- Simulator benchmark moved to Step 1c, right after Step 1a, run before the sizes are chosen.
- Exact class balance is asserted after cleaning and dedupe and after sampling; a short class stops the run and is reported to the user (Section 3.1).
- `k` stays open until Checkpoint 1 (default 8, headroom rule, same for all tasks, fixed before the lock).

### Resolved (2026-10-29)

- Split sizes: 3000 / 500 / 1000 per class for every task.
- Enron-Spam: the "fw :" subject prefix stays as an accepted remaining term (documented limitation).
- Search grids extended at the low end for every task and both uses (Section 3.7).
- Candidate `k` = {6, 8, 10}; rules for `k` and LIAR pre-registered (Step 3), LIAR rule read as "passes at any k".
- Classical measures are computed on two feature variants, `pca` and `pca_angle`; `pca_angle` (the VQC input) is primary for the Step 3 rules and the locked ordering (Section 3.7).
- After the Step 3 rerun: `k = 6` (frozen); LIAR kept although it fails rule 1 (documented deviation, flagged in every report); grids not extended, the grid-edge counts are a stated limitation (Step 3).
- Step 4: gap interval from the Step 3 outer folds, no gap subsamples (option C, replacing option B after the runtime estimate); two locked orderings, all tasks (main) and gate-passing tasks (option 2i); separate lock script after Checkpoint 2.
- Checkpoint 2: option 1. The lock file holds four orderings: combined (pre-specified predictors) on all tasks (MAIN) and on the gate-passing tasks, and gap-only on both sets (secondary), because L3 and N4 order the tasks like their difficulty controls L2 and N3.
- Plan change: no learning-rate pilot (lr 0.05 fixed, untuned) and no quick pass; smoke test, then the full run (4 tasks x 4 topologies x seeds 0-4, max 100 epochs, k = 6, 3000/500/1000), seeds in the outer loop; capability measured before the full run.

## 11. Key references (for the report; read before citing)

- Sim, Johnson & Aspuru-Guzik (2019), Advanced Quantum Technologies: expressibility and entangling capability.
- Hubregtsen, Pichlmeier, Stecher & Bertels (2021), Quantum Machine Intelligence 3, 9: accuracy vs expressibility and entangling capability.
- Hassan, Zhao & Metawei (2026), arXiv:2609.10089: base pipeline, compression study.
- Lorena et al. (2019), ACM Computing Surveys: classification complexity measures.
- Bowles, Ahmed & Schuld (2024), arXiv:2403.07059: entanglement often does not help; benchmarking practice.
- Pere, arXiv:2509.16410: a pre-specified test of whether data complexity predicts quantum advantage (it fails there; mind the chance-level regime).
