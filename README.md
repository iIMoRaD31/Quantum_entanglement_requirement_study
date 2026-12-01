# Contribution 1: does a task's decision-boundary nonlinearity predict how much entanglement it needs?

Frozen `all-mpnet-base-v2` sentence embeddings -> StandardScaler + PCA(k) -> angle encoding ->
small variational quantum classifier (Qiskit-defined, simulated classically). The full design,
decisions and step plan are in [CLAUDE.md](CLAUDE.md); every setting lives in
[configs/default.yaml](configs/default.yaml). A complete reproduction guide comes at Step 10.

## Tasks

All binary, balanced, equal size per task. Reports and tables use these names (config `display_name`):

| Task id | Name in reports | Source |
|---|---|---|
| `ag_business_scitech` | AG News (Business vs Sci/Tech) | HF `fancyzhx/ag_news`, labels 2 and 3 |
| `sst2` | SST-2 (sentence sentiment) | HF `SetFit/sst2` (sentence level) |
| `enron_spam` | Enron-Spam (Enron office email vs spam) | HF `SetFit/enron_spam` |
| `liar` | LIAR (statement truthfulness) | LIAR zip (statement text only) |

**Enron-Spam limitation.** The ham emails come from Enron employees' mailboxes, so the task is
partly "Enron office email vs spam", not general spam detection. Cleaning removes forwarded-message
headers, encoding fragments and list tags, and masks "enron*"/"ect" (`COMPANY`), years (`YEAR`),
URLs (`URL`) and addresses (`EMAIL`). After that, the `COMPANY` placeholder is still the strongest
ham word, and personal names, places and Enron-internal terms (e.g. vince, louise, houston, 713,
hpl, eol) remain, as does the "fw :" subject prefix of forwarded mail (far more common in ham).
This is accepted and reported; it is not cleaned further.

## Steps run so far (from the project root)

```bash
pytest -q
python -u scripts/01a_inspect_sources.py      # inspect raw sources
python -u scripts/01c_benchmark_simulators.py # simulator correctness + timing
python -u scripts/01b_prepare_data.py         # cleaning, dedupe, pool files, N_min, split checks
python -u scripts/01d_artifact_check.py       # provenance / artifact check per task
python -u scripts/02_embed.py                 # embeddings (resumable)
python -u scripts/03_headroom.py              # classical headroom over k (resumable)
python -u scripts/04_complexity.py            # nonlinearity measures + draft ordering (resumable)
python -u scripts/04b_lock_prediction.py      # after Checkpoint 2: write the locked prediction
python -u scripts/05_circuit_checks.py        # torch vs Qiskit equivalence + entangling capability
python -u scripts/06_run_vqc.py --smoke       # smoke test + runtime projection
python -u scripts/06_run_vqc.py               # full run (resumable; seeds in the outer loop)
python -u scripts/07_analyze.py               # analysis (works on partial results)
python -u scripts/08_verify_trained_qiskit.py # optional: trained circuits re-checked in Qiskit
```
