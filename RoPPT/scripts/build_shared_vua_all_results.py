"""Build the team's shared VUA_All result bundle for RoPPT.

Produces (in --out_dir):
  RoPPT_test_predictions.tsv.gz   six columns, 1-based admul_row_id, test.tsv order
  results.csv                     one row, same columns as MelBERT/results.csv
  metrics_by_pos_test.csv         every POS, frequency order
  roppt_dev_history.json          per-epoch train loss / lr / seconds / dev metrics
  selection.json                  chosen epoch by dev F1 (first wins ties)
  train_dev_seconds.json
  trainable_parameters.json
  config.json, hardware.json, inputs.json
"""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

LINE_RE = re.compile(r'^\[\d+\](\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+: (.*)$')
EPOCH_RE = re.compile(r'^\[epoch (\d+)\] ,lr: ([-\d.eE+]+) ,tr_loss: ([-\d.eE+]+)')
NUM_STEPS_RE = re.compile(r'^  Num steps = (\d+)')
METRIC_RE = re.compile(r'^  (acc|f1|precision|recall|tn|fp|fn|tp) = (.*)$')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def metrics(gold, pred):
    c = Counter(zip(gold, pred))
    tn, fp, fn, tp = [c[k] for k in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    n = len(gold)
    return dict(n=n, gold_metaphors=sum(gold), TP=tp, FP=fp, FN=fn, TN=tn,
                precision=100 * tp / (tp + fp) if tp + fp else 0.0,
                recall=100 * tp / (tp + fn) if tp + fn else 0.0,
                f1=100 * 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                accuracy=100 * (tp + tn) / n if n else 0.0)


def parse_log(path):
    entries = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = LINE_RE.match(line.rstrip('\n'))
            if m:
                entries.append((datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S'), m.group(2)))

    start = None
    num_steps = None
    epochs = []
    current = None
    for ts, msg in entries:
        if start is None and 'Running training' in msg:
            start = ts
            continue
        m = NUM_STEPS_RE.match(msg)
        if m:
            num_steps = int(m.group(1))
            continue
        m = EPOCH_RE.match(msg)
        if m:
            if current is not None:
                epochs.append(current)
            current = dict(epoch=int(m.group(1)), lr_end=float(m.group(2)),
                           train_loss=float(m.group(3)), dev={}, dev_end=None)
            continue
        if current is None:
            continue
        if msg.startswith('-----Best Result-----'):
            epochs.append(current)
            current = None
            continue
        m = METRIC_RE.match(msg)
        if m:
            key, val = m.group(1), m.group(2)
            try:
                val = float(val)
            except ValueError:
                continue
            current['dev'][key] = val
            current['dev_end'] = ts
    if current is not None:
        epochs.append(current)
    if not epochs or start is None:
        raise SystemExit(f'could not parse epochs from {path}')

    prev_end = start
    history = []
    for e in epochs:
        dev = e['dev']
        row = dict(epoch=e['epoch'], train_loss=e['train_loss'],
                   avg_batch_loss=e['train_loss'] / num_steps if num_steps else None,
                   lr_end=e['lr_end'],
                   epoch_seconds=(e['dev_end'] - prev_end).total_seconds() if e['dev_end'] else None,
                   dev=dict(precision=dev.get('precision'), recall=dev.get('recall'),
                            f1=dev.get('f1'), accuracy=dev.get('acc'),
                            tn=int(dev['tn']) if dev.get('tn') is not None else None,
                            fp=int(dev['fp']) if dev.get('fp') is not None else None,
                            fn=int(dev['fn']) if dev.get('fn') is not None else None,
                            tp=int(dev['tp']) if dev.get('tp') is not None else None))
        history.append(row)
        if e['dev_end']:
            prev_end = e['dev_end']

    best = None
    for row in history:
        if best is None or (row['dev']['f1'] or 0) > (best['dev']['f1'] or 0):
            best = row
    return history, best, (prev_end - start).total_seconds()


def build_predictions(test_tsv, dump, out_path):
    rows = list(csv.DictReader(open(test_tsv, encoding='utf-8'), delimiter='\t'))
    dump_rows = list(csv.DictReader(open(dump, encoding='utf-8'), delimiter='\t'))
    if len(rows) != len(dump_rows):
        raise SystemExit(f'row count mismatch: tsv={len(rows)} dump={len(dump_rows)}')
    problems = Counter()
    gold, pred, pos = [], [], []
    with gzip.open(out_path, 'wt', encoding='utf-8', newline='', compresslevel=9) as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['admul_row_id', 'sentence', 'target_loc', 'pos', 'gold', 'pred'])
        for i, (r, d) in enumerate(zip(rows, dump_rows), 1):
            if int(d['idx']) != i - 1:
                problems['idx'] += 1
            if int(d['gold']) != int(r['label']):
                problems['gold'] += 1
            if str(d['ori_index']) != str(r['w_index']):
                problems['target_loc'] += 1
            if str(d['ori_pos']) != str(r['POS']):
                problems['pos'] += 1
            if ' '.join(d['ori_sentence'].split()) != ' '.join(r['sentence'].split()):
                problems['sentence'] += 1
            w.writerow([i, r['sentence'], r['w_index'], r['POS'], r['label'], d['pred']])
            gold.append(int(r['label']))
            pred.append(int(d['pred']))
            pos.append(r['POS'])
    if problems:
        raise SystemExit(f'alignment problems: {dict(problems)}')
    return gold, pred, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_tsv', required=True)
    ap.add_argument('--dump', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--hardware_json')
    ap.add_argument('--model_name', default='RoPPT')
    ap.add_argument('--hardware_label', default='Tesla T4')
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    history, best, train_dev_seconds = parse_log(args.log)
    gold, pred, pos = build_predictions(
        args.test_tsv, args.dump, out / f'{args.model_name}_test_predictions.tsv.gz')

    overall = metrics(gold, pred)
    results = {
        'model': args.model_name,
        'precision': overall['precision'] / 100,
        'recall': overall['recall'] / 100,
        'f1': overall['f1'] / 100,
        'accuracy': overall['accuracy'] / 100,
        'tn': overall['TN'], 'fp': overall['FP'],
        'fn': overall['FN'], 'tp': overall['TP'],
        'targets': overall['n'],
        'dev_f1': best['dev']['f1'],
        'train_dev_seconds': train_dev_seconds,
        'trainable_parameters': sum(v.numel() for v in
                                    torch.load(args.checkpoint, map_location='cpu').values()),
        'hardware': args.hardware_label,
    }
    with open(out / 'results.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results))
        w.writeheader()
        w.writerow(results)

    groups = {}
    for p, g, y in zip(pos, gold, pred):
        groups.setdefault(p, ([], []))
        groups[p][0].append(g)
        groups[p][1].append(y)
    table = []
    for p in sorted(groups, key=lambda k: (-len(groups[k][0]), k)):
        table.append(dict(POS=p, **metrics(*groups[p])))
    with open(out / 'metrics_by_pos_test.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['POS', 'n', 'gold_metaphors', 'TP', 'FP', 'FN', 'TN',
                    'precision', 'recall', 'f1', 'accuracy'])
        for row in table:
            w.writerow([row['POS'], row['n'], row['gold_metaphors'], row['TP'], row['FP'],
                        row['FN'], row['TN'], round(row['precision'], 2),
                        round(row['recall'], 2), round(row['f1'], 2),
                        round(row['accuracy'], 2)])

    json.dump(history, open(out / 'roppt_dev_history.json', 'w'), indent=2)
    json.dump({args.model_name: {'epoch': best['epoch'], 'dev_f1': best['dev']['f1']}},
              open(out / 'selection.json', 'w'), indent=2)
    json.dump({args.model_name: train_dev_seconds}, open(out / 'train_dev_seconds.json', 'w'), indent=2)
    json.dump({args.model_name: results['trainable_parameters']},
              open(out / 'trainable_parameters.json', 'w'), indent=2)

    if args.hardware_json:
        hardware = json.load(open(args.hardware_json))
    else:
        hardware = {'cpu': None, 'gpu': args.hardware_label, 'cuda': None,
                    'python': None, 'packages': {}}
    json.dump(hardware, open(out / 'hardware.json', 'w'), indent=2)

    config = {
        'model': args.model_name, 'bert_model': 'roberta-base',
        'model_type': 'MELBERT_GAT', 'seed': 4, 'epochs': 3,
        'train_batch_size': 16, 'eval_batch_size': 4, 'learning_rate': 3e-05,
        'warmup_epoch': 2, 'max_seq_length': 500, 'class_weight': 3.0,
        'drop_ratio': 0.2, 'classifier_hidden': 768, 'use_pos': True,
        'use_local_context': True, 'weight_decay': 0.01, 'adam_eps': 1e-08,
        'max_grad_norm': 1.0, 'multi_hop': True, 'max_hop': 4,
        'add_non_connect': True,
        'select': 'highest dev binary F1 on VUA_All/val.tsv; first epoch wins ties',
    }
    json.dump(config, open(out / 'config.json', 'w'), indent=2)

    src = Path('/home/terrobyte/admul_data/data/VUA_All')
    inputs = {'source_gdrive_id': '12grrfN1BJOcU6ClH4yJxJSymvaF9DY4j',
              'VUA_All_sha256': {f'{s}.tsv': sha256(src / f'{s}.tsv')
                                 for s in ['train', 'val', 'test']},
              'roppt_repo_url': 'https://github.com/MajiBear000/RoPPT.git',
              'roppt_repo_commit': 'f29e1f2833bfdef832ff2a32ad80c50f334fd6ff'}
    json.dump(inputs, open(out / 'inputs.json', 'w'), indent=2)

    print(json.dumps({'results': results, 'selection': {'epoch': best['epoch'],
                         'dev_f1': best['dev']['f1']},
                      'epochs': len(history)}, indent=2))


if __name__ == '__main__':
    main()
