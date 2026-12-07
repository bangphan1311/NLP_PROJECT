"""Convert AdMul's VUA_All TSVs into RoPPT's TSV layout.

AdMul rows: target_loc, lemma, pos, sentence, label
RoPPT rows: index, label, sentence, POS, w_index

`index` is a synthetic per-row id (RoPPT only uses it while building .raw/.txt;
the target token index is w_index). Labels are kept as 1/0; data_transform_vua.py
maps every non-"1" label to -1 (non-metaphor), matching the authors' pipeline.
"""
import argparse
import csv
import os


def convert(src, dst, split):
    with open(src, encoding='utf-8-sig', newline='') as fin, \
            open(dst, 'w', encoding='utf-8', newline='') as fout:
        reader = csv.reader(fin, delimiter='\t')
        next(reader)
        writer = csv.writer(fout, delimiter='\t', lineterminator='\n')
        writer.writerow(['index', 'label', 'sentence', 'POS', 'w_index'])
        n = 0
        for n, row in enumerate(reader, 1):
            target_loc, _lemma, pos, sentence, label = row
            writer.writerow([f'vuaall-{split}-{n:06d}', label, sentence, pos, target_loc])
    print(f'{dst}: {n} rows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_dir', default='/home/terrobyte/admul_data/data/VUA_All')
    ap.add_argument('--dst_dir', default='data/VUA_All')
    args = ap.parse_args()
    os.makedirs(args.dst_dir, exist_ok=True)
    for split in ['train', 'val', 'test']:
        convert(os.path.join(args.src_dir, f'{split}.tsv'),
                os.path.join(args.dst_dir, f'{split}.tsv'), split)


if __name__ == '__main__':
    main()
