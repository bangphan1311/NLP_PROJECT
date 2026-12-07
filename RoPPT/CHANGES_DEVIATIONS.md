# Deviations from the official RoPPT code/config (Bạn 4)

Team rule: stick to the paper + official code for data, preprocessing and config.
Every difference below is listed explicitly. None affect the model's math or data.

## Environment
1. Python 3.7.9 instead of 3.7.7 (3.7.7 unavailable in conda-forge; same 3.7 series).
2. `allennlp==2.10.1` omitted: its dependency spec conflicts with `torch==1.6.0`
   required by the same requirements.txt (allennlp 2.10.1 demands torch>=1.10).
   allennlp is only used for ELMo embeddings (`datasets.py`,
   `embedding_type == 'elmo'`); RoPPT runs with `embedding_type = melbert`,
   so this code path is never executed. Import made optional in `datasets.py`.
3. torch kept at the pinned `1.6.0+cpu` (CPU-only machine: Intel Iris Xe, no NVIDIA GPU).
4. `sacremoses==0.0.45` installed instead of letting pip pick: 0.0.53 has no wheel
   and its build requires Cython>=3.1 (Python>=3.8). Pure runtime no-op for this repo.
5. spaCy model `en_core_web_trf-3.5.0` (matches spaCy 3.5.2; latest model releases
   require spaCy>=3.7). Used only if re-parsing data; the authors' preprocessed
   `*_rospacy.json` files were downloaded and used as-is.

## Code (main.py / datasets.py)
6. `main.py`: device was hardcoded `cuda:1` -> changed to `cuda:0` (crashes on
   single-GPU machines). Irrelevant on this CPU-only box.
7. `main.py`: checkpoint selection now uses the **dev/val** set during training and
   saves `pytorch_model.bin` when dev F1 improves (original only saved when
   `task_name == 'vua'`, a name that doesn't exist in this repo's loaders, so
   vua18/vua20 checkpoints were never saved). Final test inference reloads the
   best-dev checkpoint first. This implements the team agreement: "chọn checkpoint
   bằng dev, đánh giá toàn bộ test".
8. `main.py`: final test predictions are dumped to
   `saves/roberta-base/<run>/predictions_test.tsv`
   (columns: idx, pred, gold, target, sentence; row order = unrolled dataset order)
   for the shared team evaluation script (P/R/F1 by Bạn 3).

## Run config for VUA-18 (paper config otherwise)
- `--task_name vua18 --data_dir data/VUA18 --model_type MELBERT_GAT
  --bert_model roberta-base --class_weight 3 --num_train_epoch 3
  --learning_rate 3e-5 --warmup_epoch 2`
- `train_batch_size 16` = `main_config.cfg` default. `scripts/run.sh`'s commented
  VUA-20 line uses 32; 32 OOMs this 16GB-RAM CPU machine.
- `eval_batch_size 4` (cfg default). Seed 42 (cfg default).

## Final VUA-18 run (split CPU/GPU)
- Epochs 1-2 on local CPU (torch 1.6.0+cpu, batch 16, warmup 2 as configured)
- Epoch 3 resumed from the epoch-2 checkpoint on Google Colab T4 GPU:
  torch 2.x (Colab preinstalled) + transformers latest (AdamW import patched to torch.optim
  in main.py and trainer.py), `--num_train_epoch 1 --warmup_epoch 0` (linear decay only,
  approximating the tail of the original 3-epoch schedule)
- Channel stays in [0,1] EMA teacher updates (unchanged); no changes to data, model or loss
- Final: dev F1 0.7437, test P 0.7820 / R 0.7269 / F1 0.7534 (paper: P 80.0 / R 78.2 / F1 79.1)

## Team protocol switch: VUA_All (2026-12-06)
9. Data source: AdMul official `VUA_All` (Findings of ACL 2023, SilasTHU/AdMul,
   Drive id `12grrfN1BJOcU6ClH4yJxJSymvaF9DY4j`), SHA-256 of the three TSVs:
   train `ef830629...`, val `3274e54a...`, test `9e8bcb0d...`.
   Rows: 116,622 / 38,628 / 50,175 targets, labels 1/0, columns
   `target_loc, lemma, pos, sentence, label`.
10. `scripts/make_vua_all_tsv.py`: converts AdMul TSVs to RoPPT's
    `index, label, sentence, POS, w_index` layout. Synthetic per-row `index`
    (RoPPT drops it after writing `.raw`; `w_index` is the real target index).
11. `data_spacy_vua.py`: memoizes spaCy calls by text (`lru_cache`). The authors
    re-parse one sentence per target row (~205k parses of ~10.5k distinct
    sentences); token counts now use `nlp.tokenizer` (identical count, no model
    forward). Outputs are byte-identical in structure; full parse took ~17 min CPU.
    Verified 0 dropped rows and 0 mismatches in sentence/index/POS/label/aspect
    between the generated JSONs and the TSVs.
12. `datasets.py`: added `vua_all` dataset key -> `data/VUA_All/*_rospacy.json`;
    `main.py`: added `vua_all` to the train/eval/save task-name lists.
13. `main.py` prediction dump now writes `idx, pred, gold, ori_index, ori_pos,
    ori_aspect, ori_sentence` (unrolled order == test.tsv order for data we parse
    ourselves). `scripts/make_team_predictions.py` builds the shared format
    `admul_row_id, sentence, target_loc, pos, gold, pred` and asserts alignment.

## VUA_All run config (team protocol)
- `--task_name vua_all --dataset_name vua_all --data_dir data/VUA_All
  --model_type MELBERT_GAT --bert_model roberta-base --class_weight 3
  --num_train_epoch 3 --warmup_epoch 2 --train_batch_size 16 --eval_batch_size 4
  --learning_rate 3e-5 --seed 4` (fresh run, paper hyperparameters otherwise)
- Checkpoint = best dev F1; final test = reload best-dev checkpoint, evaluate all
  50,175 targets, dump predictions in test.tsv order.
14. **Batch-order bug found while building the team prediction file**: the authors'
    `my_collate_melbert` sorts every batch by sentence length and never unsorts.
    Metrics were always correct (logits and labels were sorted together), but any
    per-example dump mapped predictions to the wrong sentences inside each batch
    (batch size 4 for eval). Fixed by carrying the dataset index through
    `__getitem__`/collate and scattering predictions/labels back to original order
    before `compute_metrics` and the dump. Verified on a 300-row subset: 100% of
    dumped `gold`/`ori_*` fields match the source TSV.
    NOTE: the earlier VUA-18 `predictions_test.tsv` (commit 0433bba) predates this
    fix, so its rows are permuted within groups of 4; its logged metrics (F1 75.34)
    are unaffected. The VUA_All run replaces it under the team protocol.
15. `run_classifier_dataset_utils.all_metrics` also returns `tn/fp/fn/tp` so the dev
    log carries the confusion counts required by the team's `dev_history.json`.
16. Shared-protocol bundle: `scripts/build_shared_vua_all_results.py` turns the run
    log + prediction dump into `results/shared_vua_all/` with the same files as
    `MelBERT/results/shared_vua_all/` (results.csv, metrics_by_pos_test.csv with all
    POS, roppt_dev_history.json, selection.json, train_dev_seconds.json,
    trainable_parameters.json, config.json, hardware.json, inputs.json,
    RoPPT_test_predictions.tsv.gz). The Colab notebook
    `notebooks/roppt_vua_all_shared_protocol.ipynb` reproduces the run and writes
    `env.json` for `hardware.json`.
