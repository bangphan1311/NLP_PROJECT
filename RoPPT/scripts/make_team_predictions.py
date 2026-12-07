"""Build the team's shared prediction file from RoPPT's raw dump and score it.

Input dump (written by main.py): idx, pred, gold, ori_index, ori_pos, ori_aspect, ori_sentence
Team format: admul_row_id, sentence, target_loc, pos, gold, pred  (1-based test.tsv order)
Also computes P/R/F1/accuracy overall and per POS, same definitions as AdMul's evaluator.
"""
import argparse
import csv
import json
from collections import Counter


def metrics(gold, pred):
    c = Counter(zip(gold, pred))
    tn, fp, fn, tp = [c[k] for k in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    return dict(n=len(gold),
                precision=100 * tp / (tp + fp) if tp + fp else 0.0,
                recall=100 * tp / (tp + fn) if tp + fn else 0.0,
                f1=100 * 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                accuracy=100 * (tp + tn) / len(gold) if gold else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_tsv', required=True)
    ap.add_argument('--dump', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--metrics_json')
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.test_tsv, encoding='utf-8'), delimiter='\t'))
    dump = list(csv.DictReader(open(args.dump, encoding='utf-8'), delimiter='\t'))
    if len(rows) != len(dump):
        raise SystemExit(f'row count mismatch: tsv={len(rows)} dump={len(dump)}')

    problems = Counter()
    gold, pred, pos = [], [], []
    with open(args.out, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['admul_row_id', 'sentence', 'target_loc', 'pos', 'gold', 'pred'])
        for i, (r, d) in enumerate(zip(rows, dump), 1):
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

    table = []
    for p in ['ALL', 'VERB', 'ADJ', 'ADV', 'NOUN']:
        idx = [i for i, x in enumerate(pos) if p == 'ALL' or x == p]
        m = metrics([gold[i] for i in idx], [pred[i] for i in idx])
        table.append(dict(POS=p, **{k: round(v, 2) for k, v in m.items()}))

    print(json.dumps(table, indent=2))
    if args.metrics_json:
        with open(args.metrics_json, 'w', encoding='utf-8') as f:
            json.dump({'rows': len(gold), 'metrics_by_pos': table}, f, indent=2)
            f.write('\n')


if __name__ == '__main__':
    main()
