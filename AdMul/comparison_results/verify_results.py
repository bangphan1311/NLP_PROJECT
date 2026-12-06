"""Verify the published AdMul CSV, sample, metrics and timing using stdlib only."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import re


def read_rows(path, delimiter=','):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score(rows):
    c = Counter((int(r['gold']), int(r['pred'])) for r in rows)
    tn, fp, fn, tp = [c[k] for k in [(0,0),(0,1),(1,0),(1,1)]]
    return dict(n=len(rows), TP=tp, FP=fp, FN=fn, TN=tn,
        precision=tp/(tp+fp) if tp+fp else 0,
        recall=tp/(tp+fn) if tp+fn else 0,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
        accuracy=(tp+tn)/len(rows) if rows else 0)


def same_metrics(actual, expected):
    for key, value in expected.items():
        require(abs(actual[key]-float(value)) < 1e-12, f'Metric mismatch: {key}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-tsv', type=Path, help='Original VUA_All/test.tsv, optional')
    opts = parser.parse_args()
    root = Path(__file__).resolve().parent
    rows = read_rows(root/'predictions_test.csv')
    expected_fields = ['admul_row_id','sentence','target_loc','pos','gold','pred']
    require(len(rows) == 50175, 'Expected 50,175 predictions')
    require(list(rows[0]) == expected_fields, 'Unexpected CSV columns')
    for i, row in enumerate(rows):
        require(int(row['admul_row_id']) == i, f'Non-contiguous row ID at {i}')
        require(row['gold'] in ('0','1') and row['pred'] in ('0','1'), f'Invalid label at {i}')
    report = load(root/'metrics.json')
    audit = load(root/'verification.json')
    require(digest(root/'predictions_test.csv') == report['predictions_sha256'] == audit['predictions_sha256'], 'CSV SHA-256 mismatch')
    actual = score(rows)
    same_metrics(actual, report['metrics'])
    same_metrics(actual, audit['metrics_recomputed_from_csv'])
    for group in read_rows(root/'metrics_by_pos.csv'):
        selected = rows if group['POS'] == 'ALL' else [r for r in rows if r['pos']==group['POS']]
        same_metrics(score(selected), {k:v for k,v in group.items() if k!='POS'})
    manifest = load(root/'sampling_manifest.json')
    require(manifest['predictions_sha256'] == report['predictions_sha256'], 'Sample source changed')
    samples = read_rows(root/'errors_30_sample.csv')
    require(len(samples)==30, 'Expected 30 annotated examples')
    rng = random.Random(manifest['seed'])
    for kind, gold, pred in [('FP','0','1'),('FN','1','0')]:
        pool = [r for r in rows if r['gold']==gold and r['pred']==pred]
        require(len(pool)==manifest['population'][kind], f'{kind} population changed')
        expected = sorted(rng.sample(pool,15), key=lambda r:int(r['admul_row_id']))
        sampled = [r for r in samples if r['error_type']==kind]
        ids = [int(r['admul_row_id']) for r in sampled]
        require(ids == [int(r['admul_row_id']) for r in expected] == manifest['ids'][kind], f'{kind} sample changed')
        for example, original in zip(sampled,expected):
            require(all(example[k]==original[k] for k in expected_fields), 'Sample data changed')
            words=example['sentence'].split()
            require(example['target']==words[int(example['target_loc'])], 'Incorrect target token')
            require(bool(example['analysis'].strip()), 'Missing analysis')
    history=load(root/'training_history.json')
    timing=load(root/'timing.json')
    require(digest(root/'training_history.json')==timing['history_sha256'], 'History hash mismatch')
    extracted=re.findall(r'^Timing: ([0-9.]+), Epoch: ([0-9]+)$', (root/'training_timing.log').read_text(encoding='utf-8'), re.M)
    table=read_rows(root/'training_timing.csv')
    require([int(e) for _,e in extracted]==[r['epoch'] for r in history]==list(range(1,9)), 'Incomplete timing history')
    require(len(table)==8, 'Expected eight epoch timings')
    for row,(seconds,epoch),h in zip(table,extracted,history):
        require(int(row['epoch'])==int(epoch), 'Timing epoch mismatch')
        require(abs(float(row['training_loop_seconds'])-float(seconds))<1e-9, 'Training time mismatch')
        require(abs(float(row['train_and_evaluation_seconds'])-h['seconds'])<1e-9, 'Epoch time mismatch')
        require(abs(float(row['residual_seconds'])-(h['seconds']-float(seconds)))<1e-9, 'Residual time mismatch')
    require(abs(sum(float(t) for t,e in extracted)-timing['training_loop_seconds'])<1e-8, 'Training total mismatch')
    require(abs(sum(h['seconds'] for h in history)-timing['train_and_evaluation_seconds'])<1e-8, 'Epoch total mismatch')
    require(abs(timing['train_and_evaluation_seconds']-timing['training_loop_seconds']-timing['residual_seconds'])<1e-8, 'Residual total mismatch')
    best=max(history,key=lambda r:r['md_dev']['f1'])
    require(best['epoch']==report['checkpoint_epoch']==audit['selected_epoch']==8, 'Best-dev checkpoint mismatch')
    same_metrics(actual,best['md_test'])
    if opts.test_tsv:
        require(digest(opts.test_tsv)==report['test_tsv_sha256'], 'Test TSV SHA-256 mismatch')
        targets=read_rows(opts.test_tsv,'\t')
        require(len(targets)==len(rows), 'Test TSV row count mismatch')
        for i,(row,target) in enumerate(zip(rows,targets)):
            require(all(row[k]==target[k] for k in ['sentence','target_loc','pos']) and int(row['gold'])==int(target['label']), f'Test target mismatch at {i}')
        print('Original test TSV: 50,175/50,175 targets match.')
    print('OK: CSV hash, row IDs, labels, metrics, POS, 15 FP + 15 FN sample and eight epoch timings.')
    print(json.dumps(actual, indent=2))


if __name__ == '__main__':
    main()
