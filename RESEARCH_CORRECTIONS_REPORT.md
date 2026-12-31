# Response to the reviewer's research-oriented correction plan

Gap analysis against the reviewer's 5-section plan — what the existing
audits (`AUDIT_REPORT.md`, `ARCHITECTURE_AUDIT_REPORT.md`) already cover
vs. what's genuinely new, built this round in `code/research_corrections.py`
(plus one small, backward-compatible extension to
`code/experimental_audit.py`). Nothing existing was changed in behavior;
8 new synthetic tests (A–H), all passing — see
`research_corrections_sanity_output.txt`.

## 1. Priority changes

| Item | Status before this round | What's new this round |
|---|---|---|
| **1. Phenotype leakage** | `analysis/check_phenotype_leakage.py` already tests `adhd_index`/`med_status` association; `baseline_mri_only` spec already excludes all phenotype features (proven behaviorally, not just structurally, in `experimental_audit.py`'s Test M) | Nothing new needed — already done. **Still pending**: running the leakage check against the *real* `processed_index.csv` (needs your Kaggle environment). |
| **2. MRI preprocessing** | `preprocessing_audit.py` already confirms, from the real pipeline's own code, that orientation canonicalization ≠ registration, and that resizing scales by voxel count not physical spacing; classifies which fallback filename tier each subject matched | Still a real-data-only gap: **actual registration/resampling** is a preprocessing-pipeline change (outside this audit's "don't touch the architecture" scope) — this needs the developer to add a registration step upstream (e.g. ANTs/FSL to a template), which no module here can do without real NIfTI files and a registration tool. Flagged, not built. |
| **3. Anatomical Attention** | Scale issue already **measured**: existing module collapses output norm to 0.0625× under forced near-uniform attention; `ScalePreservingAnatomicalAttention` already built and proven to preserve 1.0× | **New**: `A5-new_scale_preserving` is now a registered, trainable spec (`research_corrections.py`) — trains through the exact same resumable harness as every other variant, not just a standalone magnitude test. Confirmed in Test B: identical parameter count to A5-new (114,482) — only the attention's output *scaling* differs, so any AUROC difference in a real run is attributable to that change alone. |
| **4. Consistency learning** | M0/M1 at λ=0.05 only; collapse diagnostics (`representation_collapse_diagnostics`) already built and run-ready | **New**: `M1_lam005`/`M1_lam01`/`M1_lam025`/`M1_lam05` registered as specs (the exact 4 values requested) + **`M1_class_aware`** — a genuinely new loss term, `class_aware_contrastive_loss()` (supervised-contrastive style: pulls same-class representations together, pushes different-class ones apart, using the batch's own labels), added to M1's existing per-subject consistency loss. This is the first loss term in the codebase that uses *between-subject* class structure, directly targeting what the collapse diagnostics found (between-class similarity rising alongside within-class). Verified against known ground truth (Test A): scores lower for genuinely well-separated clusters than for random embeddings, returns exactly 0.0 (not NaN) for a batch with no same-class pairs, and gradients flow. |
| **5. Cross-validation / LOSO** | Repeated-CV + LOSO harness, balanced accuracy, CIs, per-fold distributions, site-stratification all already built (`experimental_audit.py` Phase 6) | Nothing new needed — already done. "Independent test evaluation" is explicitly **not possible** in this pipeline (no held-out test set exists anywhere — documented repeatedly in the code's own docstrings); CV/LOSO is the available substitute. |

## 2. Architecture improvements table

| Component | Status |
|---|---|
| 3D CNN | Unchanged (reviewer's own recommendation was to retain it) |
| Spatial Tokenizer | Atlas alignment — see §4 below (post-hoc only, per the reviewer's own framing) |
| FastKAN vs MLP | **New**: `A2_mlp` spec (`refine='mlp'`) — this was already a supported `ADHDProposedModelV2` constructor option (`proposed_model.py`'s `ConventionalMLPRefinement`), just never registered as a runnable, comparable spec before. Confirmed distinct parameter count from A3 (91,056 vs 105,424) in Test B — genuinely different architecture, not a relabeling. |
| Pairwise TRM | No change — "adaptive token relationships" beyond the existing pairwise mechanism would be a genuine architecture redesign; not attempted without your explicit sign-off, consistent with every prior round's "do not redesign the architecture" constraint |
| Anatomical Attention | `ScalePreservingAnatomicalAttention`, as above |
| Consistency Learning | `class_aware_contrastive_loss` + `M1_class_aware`, as above |
| Feature aggregation | No change attempted — "weighted pooling vs residual aggregation" would touch `token_agg`'s architecture directly; flagging for your review rather than guessing which to try |

## 3. The E1–E8 experiment table

**`run_experiment(experiment_id, index_file, out_dir, ...)`** (new,
`research_corrections.py`) implements all 8:

| ID | Comparison | Status |
|---|---|---|
| E1 | MRI-only baseline vs proposed model | Runnable now (`baseline_mri_only` vs `A5-new`) |
| E2 | CNN vs CNN+FastKAN | Runnable now (`A2_mlp` vs `A3`) |
| E3 | MHA TRM vs Pairwise TRM | Runnable now (`A4` vs `A4-new`) |
| E4 | Original vs scale-preserving attention | Runnable now (`A5-new` vs `A5-new_scale_preserving`) |
| E5 | M0 vs M1 | Runnable now — verified end-to-end in Test F |
| E6 | Different consistency-loss weights | Runnable now (λ ∈ {0.005, 0.01, 0.025, 0.05} + the class-aware variant) |
| E7 | With vs without ADHD index | **Not a model-spec comparison this module can run** — needs a real multimodal-minus-ADHD-index baseline variant and real phenotype data; `run_experiment('E7', ...)` returns a clear `needs_real_phenotype_data` status rather than guessing. Use `check_phenotype_leakage.py` for the univariate-association half of this question. |
| E8 | Random split vs cross-site | **Already the `fold_type` column** in every `run_controlled_comparison()`/`run_experiment()` result — no new spec needed; `run_experiment('E8', ...)` returns a pointer to `aggregate_fold_metrics()` rather than re-running anything. |

Each runnable experiment reports, per the reviewer's exact request:
accuracy, precision, recall/sensitivity, specificity, F1, AUROC, AUPRC,
confusion matrix (via `full_metrics_from_oof()`, verified against
hand-computed ground truth in Test C), parameter count, GFLOPs, and
inference time (via `model_cost_report()`, reusing the EXISTING
`measure_flops_and_latency()` from `phase2_trm_ablation.py` — not
reimplemented), plus mean/std/95% CI per fold_type (reusing
`aggregate_fold_metrics()`), plus a **paired statistical comparison**
(`compare_models_statistically()` — Wilcoxon signed-rank across matching
folds, the right test here since every model is evaluated on the
*identical* folds; verified against `scipy.stats.wilcoxon` directly in
Test E, and refuses to compare mismatched fold sets rather than silently
misaligning them).

**None of E1–E6 have been run on real data or real compute** — all are
implemented and synthetic-tested only (Test F runs E5 end-to-end on tiny
synthetic data), per the same "audit and reliability first" discipline
as every previous round.

## 4. Atlas-tokenization — kept as the separate, assumption-free experiment it was asked to be

`atlas_overlap_analysis()` (new) is strictly **post-hoc**: it takes a
trained model's own, unmodified `tokenizer.last_attn` spatial attention
maps and an atlas volume (downsampled by the caller to the tokenizer's
8×8×8 feature-map resolution) and reports how concentrated each token's
attention is within each atlas region — nothing about `SpatialTokenizer`
itself changes, and no training ever targets atlas regions. Verified
against a constructed, known attention map (Test H): a token built to
sit entirely in one region scores 1.0 overlap; a token built to be
uniform scores exactly 0.5 against a 2-region atlas, matching the exact
hand-computed answer. **Needs a real atlas file** (e.g. AAL) downsampled
to 8×8×8 to produce a real finding — not run here, and deliberately not
treated as evidence either way until it is.

## 5. The message to the developer

Everything in that message maps onto the table above — nothing in it was
missed. The two lines worth calling out specifically:

- *"Investigate improvements to Pairwise TRM without unnecessarily
  increasing model complexity"* — no new TRM design was attempted this
  round; this is squarely "architecture redesign" territory and sits
  outside what's been authorized so far.
- *"Explore anatomically aligned tokenization using a brain atlas, if
  feasible"* — the post-hoc overlap tool exists now; actual
  atlas-*guided* tokenization (changing what the tokenizer optimizes
  for) would be the genuine architecture change the reviewer themselves
  flagged as a separate, not-yet-justified experiment.

## Recommended development sequence — where this leaves you

- **Phase 1 (scientific reliability)**: preprocessing audit tooling done;
  real registration/resampling is a pipeline change outside this audit's
  reach without real data and a registration tool.
- **Phase 2 (architecture validation)**: E1–E4 all runnable now.
- **Phase 3 (representation learning)**: E5/E6 + the new class-aware
  variant all runnable now.
- **Phase 4 (generalisation)**: already fully built (repeated CV + LOSO,
  Phase 6 of the earlier audit).
- **Phase 5 (interpretability)**: atlas-overlap tool built; needs a real
  atlas file and real checkpoints to produce an actual finding.

**Nothing in Phases 2–3 has been run for real** — only synthetic-tested.
The experiment table (`run_experiment()`) is the vehicle to actually run
E1–E6 once you're ready to spend the compute; see
`ARCHITECTURE_AUDIT_REPORT.md`'s compute estimate for the rough budget a
comparable run takes.
