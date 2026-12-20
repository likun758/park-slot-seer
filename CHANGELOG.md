# Changelog

## 0.1.0 — unreleased

First public version of the pipeline, organised by stage (`data/` → `sft/` → `dpo/` → `eval/`, shared code in `src/park_slot_seer`).

- All metrics, error reports and bad-case lists can be recomputed offline from the published predictions; `tests/` checks every number.
- The corrected labels are rebuilt from the raw labels plus 44 recorded corrections (`data/corrections/`).
- The released `train_dpo.json` (567 pairs) is rebuilt byte for byte from the published mining predictions.
- Augmentation scripts take a fixed seed.
- `eval/compare_stages.py` adds a per-image paired comparison (McNemar test) between stages.
- `dpo/build_dpo_data.py --augment-filter intended` implements the corrected filter for augmented images (see below).

### Known issues

- The filter for augmented images in the released `train_dpo.json` is reversed: all 140 augmented pairs prefer an answer that omits a slot cut by the image border. The released DPO and KTO models were trained on it.
- The augmented images were regenerated after the experiments (2026-10-31), so the same 140 pairs no longer match their images.
- The merged models on the Hub were re-exported from the original adapters (2026-10-30 – 11-01) and have not been re-evaluated on a GPU.
