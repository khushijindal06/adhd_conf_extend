"""
research_corrections.py -- research-oriented corrections module
=========================================================================

Implements the research-oriented corrections (not just accuracy-chasing
ones) requested on top of the existing audit, as a SEPARATE module.
Nothing here modifies model.py / proposed_model.py / phase2_model.py /
phase2_consistency.py / experimental_audit.py's existing behavior for
any existing caller -- `train_one_fold()`'s new `build_model_fn`/
`step_loss_fn` parameters default to its own existing functions, so
every pre-existing call site is unaffected.

  Section 1 -- class-aware consistency learning (E5/E6 extension):
               a NEW, explicitly separate loss term, approved before
               being written (see the conversation) -- never replaces
               M0/M1, which remain exactly as they were.
  Section 2 -- new, additive model specs for E2 (FastKAN vs MLP -- an
               ALREADY-EXISTING architecture option, just not previously
               registered as a comparable spec) and E4 (scale-preserving
               attention, swapped into a full ADHDProposedModelV2 after
               construction, post-hoc -- no change to phase2_model.py)
  Section 3 -- the E1-E8 controlled-experiment table: full requested
               metric set (accuracy/precision/recall/specificity/F1/
               AUROC/AUPRC/confusion matrix/params/FLOPs/inference time)
               per experiment, with confidence intervals and a paired
               statistical comparison across matching folds
  Section 4 -- atlas-tokenization post-hoc analysis (explicitly kept as
               the SEPARATE experiment the reviewer asked for, not an
               assumption that it helps): overlaps the tokenizer's own,
               unmodified, data-driven spatial attention maps against a
               given atlas mask, after training -- never changes the
               tokenizer to target atlas regions.
  Section 5 -- run_sanity_check(): synthetic-only tests

PRESERVES all existing code: imports MODEL_SPECS/_build_model/_step_loss/
train_one_fold/build_repeated_cv_folds/build_loso_folds/fold_distribution_
report from experimental_audit.py, ADHDProposedModelV2 from phase2_model.py,
ScalePreservingAnatomicalAttention from architecture_audit.py, and
measure_flops_and_latency from phase2_trm_ablation.py -- all unmodified.
MODEL_SPECS is only ever ADDED to (new keys), never mutated in place for
an existing key.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                              precision_score, recall_score, f1_score, accuracy_score,
                              balanced_accuracy_score)
from scipy.stats import wilcoxon

from phase2_model import ADHDProposedModelV2
from phase2_trm_ablation import measure_flops_and_latency
from dataset import ADHDDataset
import experimental_audit as ea
from architecture_audit import ScalePreservingAnatomicalAttention

DEVICE = ea.DEVICE
SEED = ea.SEED


# ============================================================================
# SECTION 1 -- class-aware consistency learning (new loss term, approved)
# ============================================================================

def class_aware_contrastive_loss(z, labels, temperature=0.5):
    """
    Supervised-contrastive-style term (Khosla et al. 2020, simplified):
    for every anchor in the batch, pulls its representation toward
    OTHER same-class representations and pushes it away from
    different-class ones. This is the first loss term in this codebase
    that uses BETWEEN-subject class structure during training -- M0/M1's
    existing consistency loss only ever compares a subject's
    representation to its OWN augmented view, which is exactly why the
    collapse diagnostics (representation_collapse_diagnostics() in
    experimental_audit.py) found M1's between-class similarity rising
    alongside its within-class similarity: nothing in the original loss
    ever pushed different classes apart. This term adds that, as an
    independent, separately-weighted addition -- never a replacement for
    the per-subject consistency term.

    Returns 0.0 (not NaN) for a batch with no same-class pairs at all
    (e.g. a batch of size 1, or one where every subject is a singleton
    class) -- a legitimate degenerate case, not an error.
    """
    z = F.normalize(z, dim=-1)
    sim = z @ z.T / temperature
    labels = labels.view(-1, 1)
    same_class = (labels == labels.T).float()
    self_mask = torch.eye(len(z), device=z.device)
    same_class_no_self = same_class - self_mask
    exp_sim = torch.exp(sim) * (1 - self_mask)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
    pos_counts = same_class_no_self.sum(dim=1)
    valid = pos_counts > 0
    if not valid.any():
        return torch.tensor(0.0, device=z.device)
    loss_per_anchor = -(same_class_no_self * log_prob).sum(dim=1) / pos_counts.clamp(min=1)
    return loss_per_anchor[valid].mean()


def class_aware_step_loss(model, spec, vol, pheno, label, criterion):
    """
    `step_loss_fn` for train_one_fold(): classification + (if
    spec['use_consistency']) the existing per-subject two-view
    consistency term, EXACTLY as experimental_audit._step_loss computes
    it, PLUS spec['contrast_lambda'] * class_aware_contrastive_loss()
    using the batch's own true labels. contrast_lambda=0.0 (the default
    for every EXISTING spec) makes this identical to _step_loss.
    """
    z1 = ea.encode_representation(model, vol)
    logits = ea.classify_from_repr(model, z1)
    loss = criterion(logits, label)
    if spec.get('use_consistency'):
        vol2 = ea.consistency_augment(vol.clone())
        z2 = ea.encode_representation(model, vol2)
        loss_con, _ = ea.cosine_consistency_loss(z1, z2)
        loss = loss + spec['lam'] * loss_con
    contrast_lambda = spec.get('contrast_lambda', 0.0)
    if contrast_lambda > 0:
        loss = loss + contrast_lambda * class_aware_contrastive_loss(z1, label)
    return loss


# ============================================================================
# SECTION 2 -- new, additive model specs (E2, E4)
# ============================================================================

def _build_model_scale_preserving(spec):
    """
    `build_model_fn` for the E4 scale-preserving-attention spec: builds
    the EXACT same ADHDProposedModelV2(trm_type='pairwise',
    use_attention=True) as A5-new, then swaps its `.anat_attn` submodule
    for a freshly-constructed ScalePreservingAnatomicalAttention (same
    token_dim) -- a post-construction substitution, not a change to
    phase2_model.py. Every other submodule (encoder, tokenizer, FastKAN
    refinement, TRM, token_agg, head) is identical to A5-new's.
    """
    model = spec['model_cls'](**spec['kwargs']).to(DEVICE)
    token_dim = spec['kwargs'].get('token_dim', 32)
    model.anat_attn = ScalePreservingAnatomicalAttention(token_dim).to(DEVICE)
    return model


# Registered into experimental_audit.MODEL_SPECS (additively -- every
# existing key is untouched) so train_one_fold('A2_mlp', ...) etc. work
# through the exact same resumable, fingerprint-guarded, full-metric loop
# as A3/A4/A4-new/A5-new/M0/M1, no separate training code duplicated.
NEW_MODEL_SPECS = {
    # E2: CNN+FastKAN (A3, already exists) vs CNN+MLP -- `refine='mlp'` is
    # an EXISTING ADHDProposedModelV2 constructor option (see
    # proposed_model.py's ConventionalMLPRefinement), simply never
    # registered as a comparable spec before now. Zero new model code.
    'A2_mlp': dict(model_cls=ADHDProposedModelV2,
                    kwargs=dict(trm_type='none', use_attention=False, refine='mlp'),
                    use_consistency=False, lam=0.0, augment=True),
    # E4: A5-new's architecture with ScalePreservingAnatomicalAttention
    # instead of the existing AnatomicalAttention -- needs the custom
    # build_model_fn above, not a plain MODEL_SPECS kwargs difference.
    'A5-new_scale_preserving': dict(model_cls=ADHDProposedModelV2,
                                      kwargs=dict(trm_type='pairwise', use_attention=True),
                                      use_consistency=False, lam=0.0, augment=True,
                                      build_model_fn=_build_model_scale_preserving),
    # Approved extension to E5/E6: M1's exact architecture and consistency
    # weight, PLUS the new class-aware contrastive term -- needs the
    # custom step_loss_fn above.
    'M1_class_aware': dict(model_cls=ADHDProposedModelV2,
                            kwargs=dict(trm_type='pairwise', use_attention=True),
                            use_consistency=True, lam=0.05, contrast_lambda=0.1, augment=False,
                            step_loss_fn=class_aware_step_loss),
}

# Snapshotted at import time, BEFORE any registration -- the correct
# baseline to check new keys against is experimental_audit.py's own
# original 7 specs, not whatever MODEL_SPECS happens to contain by the
# time register_new_specs() is called (which, after the first call,
# already includes NEW_MODEL_SPECS itself -- checking against the live
# dict would make a second, idempotent registration look like a
# collision with itself).
_ORIGINAL_MODEL_SPEC_KEYS = frozenset(ea.MODEL_SPECS.keys())


def register_new_specs():
    """Adds NEW_MODEL_SPECS into experimental_audit.MODEL_SPECS -- additive
    only; raises if any key would collide with one of the ORIGINAL 7
    specs (it must not, by construction, but this is cheap insurance
    against a future naming clash silently shadowing an existing spec).
    Idempotent: calling this more than once just re-assigns the same
    NEW_MODEL_SPECS entries to themselves, which is not a collision."""
    collisions = set(NEW_MODEL_SPECS) & _ORIGINAL_MODEL_SPEC_KEYS
    if collisions:
        raise RuntimeError(f"NEW_MODEL_SPECS would overwrite ORIGINAL MODEL_SPECS entries: "
                            f"{collisions} -- refusing to register.")
    ea.MODEL_SPECS.update(NEW_MODEL_SPECS)


def train_one_fold_for_spec(model_name, fold_tag, train_ds, val_ds, out_dir, index_hash,
                             split_hash, epochs=ea.EPOCHS, patience=ea.PATIENCE, resume=True,
                             _stop_after_epoch=None):
    """
    Thin wrapper around experimental_audit.train_one_fold() that looks up
    this spec's own build_model_fn/step_loss_fn (if any) from
    NEW_MODEL_SPECS/MODEL_SPECS and passes them through -- so a caller
    never has to know which specs need a custom hook.
    """
    spec = ea.MODEL_SPECS[model_name]
    return ea.train_one_fold(model_name, fold_tag, train_ds, val_ds, out_dir, index_hash,
                              split_hash, epochs=epochs, patience=patience, resume=resume,
                              _stop_after_epoch=_stop_after_epoch,
                              build_model_fn=spec.get('build_model_fn'),
                              step_loss_fn=spec.get('step_loss_fn'))


# ============================================================================
# SECTION 3 -- E1-E8 experiment table: full metrics, CIs, statistical comparison
# ============================================================================

EXPERIMENT_DEFINITIONS = {
    'E1': dict(compare=['baseline_mri_only', 'A5-new'],
               desc='MRI-only baseline vs proposed model'),
    'E2': dict(compare=['A2_mlp', 'A3'],
               desc='CNN+MLP vs CNN+FastKAN (refine=\'mlp\' vs \'fastkan\' -- both already-existing options)'),
    'E3': dict(compare=['A4', 'A4-new'],
               desc='MHA TRM vs Pairwise TRM'),
    'E4': dict(compare=['A5-new', 'A5-new_scale_preserving'],
               desc='Original vs scale-preserving Anatomical Attention'),
    'E5': dict(compare=['M0', 'M1'],
               desc='M0 vs M1 consistency learning'),
    'E6': dict(compare=['M1_lam005', 'M1_lam01', 'M1_lam025', 'M1_lam05', 'M1_class_aware'],
               desc='Different consistency-loss weights, plus the class-aware variant'),
    'E7': dict(compare=None,
               desc='With vs without ADHD index -- NEEDS a real multimodal-minus-ADHD-index '
                    'baseline variant and real phenotype data; not a model-spec difference this '
                    'module can run on synthetic data (see check_phenotype_leakage.py instead for '
                    'the univariate-association half of this question).'),
    'E8': dict(compare='fold_type',
               desc='Random split (repeated CV) vs cross-site (LOSO) evaluation -- already the '
                    'fold_type column in every run_controlled_comparison() result; no new spec '
                    'needed, see aggregate_fold_metrics().'),
}

# E6's intermediate lambda values aren't in MODEL_SPECS by default (only
# M0/λ=0 and M1/λ=0.05 are) -- register them the same additive way.
for _lam, _tag in [(0.005, 'M1_lam005'), (0.01, 'M1_lam01'), (0.025, 'M1_lam025'), (0.05, 'M1_lam05')]:
    NEW_MODEL_SPECS[_tag] = dict(model_cls=ADHDProposedModelV2,
                                   kwargs=dict(trm_type='pairwise', use_attention=True),
                                   use_consistency=True, lam=_lam, augment=False)


def full_metrics_from_oof(oof_df):
    """The complete requested per-model metric set, from one fold's
    out-of-fold predictions (fixed 0.5 threshold, never tuned)."""
    y_true, y_prob = oof_df['y_true'].values, oof_df['y_prob'].values
    y_pred = oof_df['y_pred'].values
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
        auprc = float(average_precision_score(y_true, y_prob))
    except Exception:
        auroc, auprc = 0.5, float(np.mean(y_true))
    return dict(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall_sensitivity=float(recall_score(y_true, y_pred, zero_division=0)),
        specificity=float(cm[0, 0] / (cm[0, 0] + cm[0, 1])) if (cm[0, 0] + cm[0, 1]) else 0.0,
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        auroc=auroc, auprc=auprc, confusion_matrix=cm.tolist(),
    )


def model_cost_report(model_name):
    """params/FLOPs/inference-time for one spec, via the EXISTING
    measure_flops_and_latency() (phase2_trm_ablation.py) -- not
    reimplemented. Builds a fresh (untrained) instance -- cost is an
    architecture property, independent of trained weights."""
    spec = ea.MODEL_SPECS[model_name]
    build_fn = spec.get('build_model_fn') or ea._build_model
    model = build_fn(spec)
    n_params = sum(p.numel() for p in model.parameters())
    flops, latency_mean, latency_std = measure_flops_and_latency(model)
    return dict(model_name=model_name, params=n_params, gflops=flops / 1e9,
                inference_ms_mean=latency_mean, inference_ms_std=latency_std)


def compare_models_statistically(results_df, model_a, model_b, metric='auroc', fold_type='cv'):
    """
    Paired statistical comparison across matching folds (Wilcoxon
    signed-rank -- appropriate here since both models are evaluated on
    the IDENTICAL folds, so each fold gives one paired observation, and
    the metric is bounded/non-normal rather than assumed Gaussian).
    Requires both models' results for the SAME fold_tags; raises if the
    fold sets don't match rather than silently comparing mismatched folds.
    """
    a = results_df[(results_df['model_name'] == model_a) & (results_df['fold_type'] == fold_type)]
    b = results_df[(results_df['model_name'] == model_b) & (results_df['fold_type'] == fold_type)]
    a = a.set_index('fold_tag')[metric]
    b = b.set_index('fold_tag')[metric]
    common = a.index.intersection(b.index)
    if len(common) < len(a) or len(common) < len(b):
        raise ValueError(f"model {model_a} and {model_b} do not share the same fold_tags for "
                          f"fold_type='{fold_type}' -- cannot run a paired comparison.")
    a, b = a.loc[common], b.loc[common]
    diff = a - b
    if (diff == 0).all():
        return dict(model_a=model_a, model_b=model_b, metric=metric, fold_type=fold_type,
                    n_folds=len(common), mean_diff=0.0, statistic=None, p_value=1.0)
    stat, p = wilcoxon(a.values, b.values)
    return dict(model_a=model_a, model_b=model_b, metric=metric, fold_type=fold_type,
                n_folds=len(common), mean_diff=float((a - b).mean()),
                statistic=float(stat), p_value=float(p))


def run_experiment(experiment_id, index_file, out_dir, n_splits=5, n_repeats=2,
                    min_loso_per_class=5, epochs=ea.EPOCHS, patience=ea.PATIENCE,
                    site_filter=None, resume=True, _stop_after_epoch=None):
    """
    Runs one E1-E8 experiment: trains every model in that experiment's
    `compare` list on the SAME repeated-CV + LOSO folds (via
    train_one_fold_for_spec(), so new specs' custom build/step hooks are
    honored), then reports the full metric table + model cost + the
    pairwise statistical comparison for every pair in the experiment.
    E7/E8 are handled specially (see EXPERIMENT_DEFINITIONS) since
    neither is a plain model_name comparison.

    REAL TRAINING when given real data and a real epoch budget -- not
    invoked with real data by this module on its own; see main().
    """
    defn = EXPERIMENT_DEFINITIONS[experiment_id]
    if experiment_id == 'E7':
        return dict(experiment_id='E7', status='needs_real_phenotype_data', note=defn['desc'])
    if experiment_id == 'E8':
        return dict(experiment_id='E8', status='use_aggregate_fold_metrics_fold_type_column',
                     note=defn['desc'])

    register_new_specs()
    model_names = defn['compare']
    os.makedirs(out_dir, exist_ok=True)

    raw_df = pd.read_csv(index_file)
    if site_filter is not None:
        raw_df = raw_df[raw_df['site'] != site_filter].reset_index(drop=True)
    index_hash = ea.hash_file(index_file)
    cv_folds = ea.build_repeated_cv_folds(raw_df, n_splits=n_splits, n_repeats=n_repeats)
    loso_folds, skipped_sites = ea.build_loso_folds(raw_df, min_per_class=min_loso_per_class)
    all_folds = cv_folds + loso_folds

    all_results, cost_rows = [], []
    for model_name in model_names:
        model_dir = f'{out_dir}/{model_name}'
        os.makedirs(model_dir, exist_ok=True)
        spec = ea.MODEL_SPECS[model_name]
        cost_rows.append(model_cost_report(model_name))
        for fold in all_folds:
            split_hash = ea.hash_split(fold['train_ids'], fold['val_ids'])
            fit_stats = ADHDDataset(index_file, subject_ids=fold['train_ids'], augment=False).get_fit_stats()
            train_ds = ADHDDataset(index_file, subject_ids=fold['train_ids'],
                                    augment=spec['augment'], fit_stats=fit_stats)
            val_ds = ADHDDataset(index_file, subject_ids=fold['val_ids'], augment=False, fit_stats=fit_stats)
            result, status = train_one_fold_for_spec(model_name, fold['fold_id'], train_ds, val_ds,
                                                       model_dir, index_hash, split_hash,
                                                       epochs=epochs, patience=patience,
                                                       resume=resume, _stop_after_epoch=_stop_after_epoch)
            oof_path = f"{model_dir}/{fold['fold_id']}_oof_predictions.csv"
            full_metrics = full_metrics_from_oof(pd.read_csv(oof_path)) if os.path.isfile(oof_path) else {}
            all_results.append(dict(result, **full_metrics, model_name=model_name, status=status,
                                      fold_type=fold['fold_type'], fold_tag=fold['fold_id']))

    results_df = pd.DataFrame(all_results)
    ea.atomic_to_csv(results_df, f'{out_dir}/{experiment_id}_all_folds.csv')
    summary_df = ea.aggregate_fold_metrics(
        results_df, metrics=('auroc', 'auprc', 'accuracy', 'balanced_accuracy', 'recall_sensitivity',
                              'specificity', 'f1', 'precision'))
    ea.atomic_to_csv(summary_df, f'{out_dir}/{experiment_id}_summary.csv')
    cost_df = pd.DataFrame(cost_rows)
    ea.atomic_to_csv(cost_df, f'{out_dir}/{experiment_id}_cost.csv')

    comparisons = []
    for i in range(len(model_names)):
        for j in range(i + 1, len(model_names)):
            for ft in ('cv', 'loso'):
                try:
                    comparisons.append(compare_models_statistically(results_df, model_names[i],
                                                                      model_names[j], fold_type=ft))
                except ValueError:
                    continue
    comparisons_df = pd.DataFrame(comparisons)
    ea.atomic_to_csv(comparisons_df, f'{out_dir}/{experiment_id}_statistical_comparisons.csv')

    return dict(experiment_id=experiment_id, results_df=results_df, summary_df=summary_df,
                cost_df=cost_df, comparisons_df=comparisons_df, skipped_sites=skipped_sites)


# ============================================================================
# SECTION 4 -- atlas-tokenization POST-HOC analysis (separate experiment)
# ============================================================================

def atlas_overlap_analysis(attn_maps, atlas_volume):
    """
    Post-hoc, read-only measurement of how much each learned token's
    spatial attention overlaps each atlas region -- explicitly the
    "separate experiment, not an assumption it helps" the reviewer asked
    for. Does NOT change SpatialTokenizer, does NOT constrain tokens to
    atlas regions during training; this only measures, after training,
    whether the data-driven tokens happen to specialize anatomically.

    `attn_maps`: (n_tokens, D, H, W) -- a model's own
    `tokenizer.last_attn` for one subject (already summed/averaged over
    the batch dim by the caller if needed), each token's attention
    already sums to 1 over the D*H*W feature-map voxels (softmax
    output, unmodified).
    `atlas_volume`: (D, H, W) integer-labeled array, SAME spatial shape
    as `attn_maps`' last three dims -- the caller downsamples a real
    atlas (e.g. AAL) to the tokenizer's feature-map resolution (typically
    8x8x8 for a 64^3 input); this function assumes nothing about which
    atlas was used and does not fetch one.

    Returns, per token, the overlap (sum of attention mass) with every
    atlas region present, and which region each token's attention is
    MOST concentrated in -- a direct, inspectable answer to "do these
    tokens happen to specialize anatomically", with no claim either way
    assumed going in.
    """
    attn_maps = np.asarray(attn_maps)
    atlas_volume = np.asarray(atlas_volume)
    if attn_maps.shape[1:] != atlas_volume.shape:
        raise ValueError(f"attn_maps spatial shape {attn_maps.shape[1:]} != atlas_volume shape "
                          f"{atlas_volume.shape} -- downsample the atlas to the tokenizer's "
                          f"feature-map resolution first.")
    n_tokens = attn_maps.shape[0]
    region_ids = sorted(int(r) for r in np.unique(atlas_volume))
    overlap = np.zeros((n_tokens, len(region_ids)))
    for i, region_id in enumerate(region_ids):
        region_mask = (atlas_volume == region_id)
        overlap[:, i] = attn_maps[:, region_mask].sum(axis=1)
    best_region_idx = overlap.argmax(axis=1)
    return dict(
        region_ids=region_ids,
        overlap_matrix=overlap,   # (n_tokens, n_regions), rows sum to ~1 (attention is a softmax)
        best_matching_region=[region_ids[i] for i in best_region_idx],
        best_matching_overlap_fraction=overlap[np.arange(n_tokens), best_region_idx].tolist(),
        interpretation=(
            "best_matching_overlap_fraction close to 1.0 for a token means that token's "
            "attention is almost entirely inside ONE atlas region (anatomically specialized, "
            "even though it was never told to be); values spread closer to 1/n_regions mean "
            "that token's attention is diffuse across many regions (not anatomically "
            "specialized). This is a descriptive, post-hoc finding about the ALREADY-TRAINED "
            "model -- it is not evidence for or against atlas-GUIDED tokenization until that "
            "is actually tried and compared as its own experiment."
        ),
    )


# ============================================================================
# SECTION 5 -- synthetic-only sanity checks (no real dataset touched)
# ============================================================================

def run_sanity_check():
    print(f"{'=' * 70}\n  RESEARCH CORRECTIONS MODULE -- SYNTHETIC SANITY CHECKS\n{'=' * 70}")
    import tempfile

    # ---- Test A: class-aware contrastive loss, known ground truth ----
    print("\n  Test A -- class-aware contrastive loss against known ground truth:")
    torch.manual_seed(0)
    dim = 16
    z_perfect = torch.cat([
        torch.ones(4, dim), torch.ones(4, dim) * -1,
    ]) + torch.randn(8, dim) * 0.01   # two tight, well-separated clusters
    labels_perfect = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    loss_perfect = class_aware_contrastive_loss(z_perfect, labels_perfect)
    z_random = torch.randn(8, dim)
    loss_random = class_aware_contrastive_loss(z_random, labels_perfect)
    assert loss_perfect < loss_random, \
        "well-separated same-class clusters should score a LOWER contrastive loss than random embeddings"
    singleton_labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])   # every "class" has exactly 1 member
    loss_no_positives = class_aware_contrastive_loss(z_random, singleton_labels)
    assert loss_no_positives.item() == 0.0, "a batch with no same-class pairs must return 0.0, not NaN/error"
    z_grad_test = z_random.clone().requires_grad_(True)
    class_aware_contrastive_loss(z_grad_test, labels_perfect).backward()
    assert z_grad_test.grad is not None and torch.isfinite(z_grad_test.grad).all()
    print(f"    well-separated clusters: loss={loss_perfect.item():.4f}  <  random: loss={loss_random.item():.4f}  "
          f"(correct)  |  no-positive-pairs batch: loss={loss_no_positives.item():.4f} (correct, not NaN)  |  "
          f"gradient flows: {z_grad_test.grad is not None}")
    print("  TEST A PASSED")

    # ---- Test B: new specs register additively, no collision, train end-to-end ----
    print("\n  Test B -- new model specs register additively and train end-to-end:")
    pre_existing_keys = set(ea.MODEL_SPECS.keys())
    register_new_specs()
    assert pre_existing_keys <= set(ea.MODEL_SPECS.keys()), "registering new specs must never remove an existing one"
    for k in ['A2_mlp', 'A5-new_scale_preserving', 'M1_class_aware', 'M1_lam005', 'M1_lam01', 'M1_lam025', 'M1_lam05']:
        assert k in ea.MODEL_SPECS
    # registering twice must still refuse to collide with ORIGINAL keys (not with itself)
    try:
        register_new_specs()
        registered_twice_ok = True   # re-registering identical NEW_MODEL_SPECS keys onto
                                      # themselves is fine; only collision with ORIGINAL keys raises
    except RuntimeError:
        registered_twice_ok = False
    assert registered_twice_ok, "re-registering the same new specs over themselves must not raise"

    with tempfile.TemporaryDirectory(prefix='rc_specs_') as tmp_data, \
         tempfile.TemporaryDirectory(prefix='rc_specs_out_') as tmp_out:
        index_path, df = ea._make_synthetic_dataset(tmp_data, n_subjects=16, sites=('SiteA', 'SiteB'))
        train_ids, val_ids = df['subject_id'].tolist()[:12], df['subject_id'].tolist()[12:]
        index_hash, split_hash = ea.hash_file(index_path), ea.hash_split(train_ids, val_ids)
        for model_name in ['A2_mlp', 'A5-new_scale_preserving', 'M1_class_aware']:
            spec = ea.MODEL_SPECS[model_name]
            fit_stats = ADHDDataset(index_path, subject_ids=train_ids, augment=False).get_fit_stats()
            train_ds = ADHDDataset(index_path, subject_ids=train_ids, augment=spec['augment'], fit_stats=fit_stats)
            val_ds = ADHDDataset(index_path, subject_ids=val_ids, augment=False, fit_stats=fit_stats)
            result, status = train_one_fold_for_spec(model_name, f'{model_name}_fold', train_ds, val_ds,
                                                       tmp_out, index_hash, split_hash, epochs=1, patience=100)
            assert status == 'fresh'
            print(f"    {model_name:<24} params={result['params']:>7,}  auroc={result['auroc']:.4f}  status={status}")
        a5_new_params = ea.MODEL_SPECS['A5-new']
        fresh_a5 = ea._build_model(a5_new_params)
        fresh_scale_preserving = _build_model_scale_preserving(ea.MODEL_SPECS['A5-new_scale_preserving'])
        n_a5 = sum(p.numel() for p in fresh_a5.parameters())
        n_sp = sum(p.numel() for p in fresh_scale_preserving.parameters())
        assert n_a5 == n_sp, \
            f"A5-new ({n_a5:,}) and its scale-preserving variant ({n_sp:,}) should have identical " \
            f"parameter counts -- ScalePreservingAnatomicalAttention's score network is architecturally " \
            f"identical to AnatomicalAttention's, only the post-softmax scaling differs"
        print(f"    A5-new params={n_a5:,} == A5-new_scale_preserving params={n_sp:,} (correct -- only "
              f"the attention output's SCALING differs, not the parameter count)")
    print("  TEST B PASSED")

    # ---- Test C: full_metrics_from_oof against manual ground truth ----
    print("\n  Test C -- full_metrics_from_oof() against hand-computed ground truth:")
    oof = pd.DataFrame(dict(
        subject_id=[f'S{i}' for i in range(8)],
        y_true=[0, 0, 0, 0, 1, 1, 1, 1],
        y_prob=[0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9],
        y_pred=[0, 0, 0, 1, 0, 1, 1, 1],
    ))
    # by hand: TP=3 (idx5,6,7), FN=1 (idx4), TN=3 (idx0,1,2), FP=1 (idx3)
    metrics = full_metrics_from_oof(oof)
    assert abs(metrics['recall_sensitivity'] - 0.75) < 1e-9, metrics['recall_sensitivity']
    assert abs(metrics['specificity'] - 0.75) < 1e-9, metrics['specificity']
    assert abs(metrics['precision'] - 0.75) < 1e-9, metrics['precision']
    assert abs(metrics['accuracy'] - 0.75) < 1e-9, metrics['accuracy']
    assert metrics['confusion_matrix'] == [[3, 1], [1, 3]]
    print(f"    sensitivity={metrics['recall_sensitivity']:.4f}  specificity={metrics['specificity']:.4f}  "
          f"precision={metrics['precision']:.4f}  accuracy={metrics['accuracy']:.4f}  "
          f"confusion_matrix={metrics['confusion_matrix']}  (all match hand-computed ground truth)")
    print("  TEST C PASSED")

    # ---- Test D: model_cost_report runs and returns sane values ----
    print("\n  Test D -- model_cost_report() -- params/FLOPs/inference time:")
    cost = model_cost_report('A3')
    assert cost['params'] == 105424
    assert cost['gflops'] > 0
    assert cost['inference_ms_mean'] > 0
    print(f"    A3: params={cost['params']:,}  GFLOPs={cost['gflops']:.4f}  "
          f"inference={cost['inference_ms_mean']:.2f}+/-{cost['inference_ms_std']:.2f}ms")
    print("  TEST D PASSED")

    # ---- Test E: compare_models_statistically against scipy directly ----
    print("\n  Test E -- compare_models_statistically() against scipy.stats.wilcoxon directly:")
    results_df = pd.DataFrame([
        dict(model_name='X', fold_type='cv', fold_tag='cv00', auroc=0.70),
        dict(model_name='X', fold_type='cv', fold_tag='cv01', auroc=0.72),
        dict(model_name='X', fold_type='cv', fold_tag='cv02', auroc=0.68),
        dict(model_name='Y', fold_type='cv', fold_tag='cv00', auroc=0.60),
        dict(model_name='Y', fold_type='cv', fold_tag='cv01', auroc=0.63),
        dict(model_name='Y', fold_type='cv', fold_tag='cv02', auroc=0.59),
    ])
    report = compare_models_statistically(results_df, 'X', 'Y', metric='auroc', fold_type='cv')
    expected_stat, expected_p = wilcoxon([0.70, 0.72, 0.68], [0.60, 0.63, 0.59])
    assert abs(report['statistic'] - expected_stat) < 1e-9
    assert abs(report['p_value'] - expected_p) < 1e-9
    assert report['n_folds'] == 3
    mismatched = pd.DataFrame([
        dict(model_name='X', fold_type='cv', fold_tag='cv00', auroc=0.70),
        dict(model_name='Y', fold_type='cv', fold_tag='cv99', auroc=0.60),
    ])
    raised = False
    try:
        compare_models_statistically(mismatched, 'X', 'Y', fold_type='cv')
    except ValueError:
        raised = True
    assert raised, "mismatched fold_tags between the two models must raise, not silently compare them"
    print(f"    statistic={report['statistic']:.4f}  p_value={report['p_value']:.4f}  "
          f"(matches scipy.stats.wilcoxon exactly)  |  mismatched-fold-tags case correctly refused")
    print("  TEST E PASSED")

    # ---- Test F: run_experiment() end-to-end (E5: M0 vs M1) ----
    print("\n  Test F -- run_experiment('E5') end-to-end (tiny synthetic data, 1 epoch):")
    with tempfile.TemporaryDirectory(prefix='rc_exp_data_') as tmp_data, \
         tempfile.TemporaryDirectory(prefix='rc_exp_out_') as tmp_out:
        index_path, df = ea._make_synthetic_dataset(tmp_data, n_subjects=20, sites=('SiteA', 'SiteB', 'SiteOneClass'))
        out = run_experiment('E5', index_path, tmp_out, n_splits=2, n_repeats=1,
                              min_loso_per_class=2, epochs=1, patience=100)
        assert set(out['results_df']['model_name']) == {'M0', 'M1'}
        assert os.path.isfile(f'{tmp_out}/E5_all_folds.csv')
        assert os.path.isfile(f'{tmp_out}/E5_summary.csv')
        assert os.path.isfile(f'{tmp_out}/E5_cost.csv')
        assert os.path.isfile(f'{tmp_out}/E5_statistical_comparisons.csv')
        assert len(out['cost_df']) == 2
        assert not out['comparisons_df'].empty
        print(f"    {len(out['results_df'])} total fold results across M0/M1, cost report for "
              f"{len(out['cost_df'])} models, {len(out['comparisons_df'])} statistical comparisons -- "
              f"all 4 output files written")
    print("  TEST F PASSED")

    # ---- Test G: E7/E8 special cases handled, not crashed ----
    print("\n  Test G -- E7/E8 handled as documented special cases, not model-spec runs:")
    e7 = run_experiment('E7', 'unused.csv', '/tmp/unused_rc')
    e8 = run_experiment('E8', 'unused.csv', '/tmp/unused_rc')
    assert e7['status'] == 'needs_real_phenotype_data'
    assert e8['status'] == 'use_aggregate_fold_metrics_fold_type_column'
    print(f"    E7 status={e7['status']!r}  E8 status={e8['status']!r} (correctly did not attempt to train)")
    print("  TEST G PASSED")

    # ---- Test H: atlas overlap analysis against a known, constructed attention map ----
    print("\n  Test H -- atlas_overlap_analysis() against a known, constructed attention map:")
    # 2x2x2 toy feature map, 2-region atlas: region 1 = the 4 voxels with x<1, region 2 = x>=1
    atlas = np.array([[[1, 2], [1, 2]], [[1, 2], [1, 2]]])
    # token 0's attention is ENTIRELY inside region 1; token 1 is split 50/50
    attn = np.zeros((2, 2, 2, 2))
    attn[0, 0, 0, 0] = attn[0, 0, 1, 0] = attn[0, 1, 0, 0] = attn[0, 1, 1, 0] = 0.25   # all region 1 (x=0 side)
    attn[1] = 1.0 / 8   # uniform over all 8 voxels -> 50% region 1, 50% region 2
    report = atlas_overlap_analysis(attn, atlas)
    assert report['best_matching_region'][0] == 1
    assert abs(report['best_matching_overlap_fraction'][0] - 1.0) < 1e-9
    assert abs(report['best_matching_overlap_fraction'][1] - 0.5) < 1e-9
    print(f"    token 0 (constructed to sit entirely in region 1): best_region="
          f"{report['best_matching_region'][0]}, overlap={report['best_matching_overlap_fraction'][0]:.4f} "
          f"(correct, fully specialized)  |  token 1 (constructed uniform): overlap="
          f"{report['best_matching_overlap_fraction'][1]:.4f} (correct, diffuse/not specialized)")
    print("  TEST H PASSED")

    print(f"\n{'=' * 70}\n  ALL SYNTHETIC SANITY CHECKS (A-H) PASSED \u2713\n{'=' * 70}")
    print("  (No real dataset was loaded, no real atlas was used, nothing under baseline/, "
          "phase2/, or phase2/consistency/ was read or written. M0/M1/A3/A4/A4-new/A5-new's "
          "own behavior is unchanged -- every new spec here is additive.)")


if __name__ == '__main__':
    run_sanity_check()
