"""Audit incoming images without modifying them or creating training splits.

Requires Pillow only. Run from the repository root; see docs/data_intake.md.
Quality metrics are descriptive and never establish clinical usability or health.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import warnings

from PIL import Image, ImageOps, ImageStat

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
REVIEW_FIELDS = ['clinical_label', 'label_definition', 'label_provenance',
                 'reviewer_id', 'review_status', 'participant_id', 'eye_side',
                 'quality_grade', 'quality_reason', 'modality', 'permission_reference']


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def dhash(image):
    gray = image.convert('L').resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.tobytes())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(pixels[y * 9 + x + 1] > pixels[y * 9 + x])
    return value


def scan(root, source):
    rows = []
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        if path.is_symlink():
            raise ValueError(f'Symlinked file is not allowed: {path}')
        if path.suffix.lower() not in EXTENSIONS:
            continue
        row = dict(source_id=source, relative_path=path.relative_to(root).as_posix(),
                   sha256=sha256(path), size_bytes=path.stat().st_size,
                   decode_status='error', decode_error='', width='', height='',
                   dhash='', mirror_dhash='', mean_luminance='', contrast_std='',
                   candidate_label=path.parent.name, split='', **{k: '' for k in REVIEW_FIELDS})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    image = ImageOps.exif_transpose(image).convert('RGB')
                    gray = image.convert('L').resize((128, 128))
                    stats = ImageStat.Stat(gray)
                    row.update(decode_status='ok', width=image.width, height=image.height,
                               dhash=f'{dhash(image):016x}',
                               mirror_dhash=f'{dhash(ImageOps.mirror(image)):016x}',
                               mean_luminance=round(stats.mean[0], 3),
                               contrast_std=round(stats.stddev[0], 3))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
                Image.DecompressionBombWarning) as exc:
            row['decode_error'] = type(exc).__name__
        rows.append(row)
    return rows


def read_reviews(path):
    if path is None:
        return {}
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    reviews = {}
    for row in rows:
        key = (row.get('relative_path'), row.get('sha256'))
        if not all(key) or key in reviews:
            raise ValueError('Review rows require unique relative_path + sha256 keys')
        reviews[key] = row
    return reviews


def blockers(row, source):
    reasons = []
    if row['decode_status'] != 'ok':
        reasons.append('decode_failure')
    if source.get('permission_status') != 'verified' or not row['permission_reference']:
        reasons.append('permission_pending')
    if row['modality'] != 'external_eye':
        reasons.append('modality_pending_or_mismatch')
    if (row['review_status'] != 'clinician_verified' or not row['clinical_label']
            or any(not row[k] for k in ['reviewer_id', 'label_definition', 'label_provenance'])):
        reasons.append('clinical_review_pending')
    if row['quality_grade'] not in {'usable_low', 'usable_medium', 'usable_high'}:
        reasons.append('quality_review_pending_or_unusable')
    if not row['participant_id']:
        reasons.append('participant_group_missing')
    return reasons


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def audit(root, output, source, reviews=None, references=(), threshold=3):
    root, output = root.resolve(), output.resolve()
    if not root.is_dir():
        raise ValueError(f'Incoming directory does not exist: {root}')
    if output == root or root in output.parents:
        raise ValueError('Output must be outside the incoming directory')
    if output.exists():
        raise ValueError(f'Use a new output directory to preserve previous review: {output}')
    if any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Incoming directory contains symlinks')
    rows = scan(root, source['source_id'])
    if not rows:
        raise ValueError('No supported image files found; an empty audit is not a pass')
    review_map = read_reviews(reviews)
    keys = {(r['relative_path'], r['sha256']) for r in rows}
    if set(review_map) - keys:
        raise ValueError('Reviews contain stale or unknown image paths/checksums')
    for row in rows:
        review = review_map.get((row['relative_path'], row['sha256']), {})
        row.update({k: review.get(k, '') for k in REVIEW_FIELDS})
        row['blockers'] = ';'.join(blockers(row, source))
    refs = []
    for index, ref in enumerate(references):
        ref = ref.resolve()
        if not ref.is_dir():
            raise ValueError(f'Reference directory does not exist: {ref}')
        refs.extend(scan(ref, f'reference_{index}'))
    pairs = []
    duplicate_paths = set()
    # Quadratic comparison is intentional for small intake batches; no image is deleted.
    for i, left in enumerate(rows):
        for right in rows[i + 1:] + refs:
            kind, distance = '', ''
            if left['sha256'] == right['sha256']:
                kind = 'exact'
            elif left['decode_status'] == right['decode_status'] == 'ok':
                distance = min((int(left[a], 16) ^ int(right[b], 16)).bit_count()
                               for a in ['dhash', 'mirror_dhash']
                               for b in ['dhash', 'mirror_dhash'])
                if distance <= threshold:
                    kind = 'near_candidate'
            if kind:
                duplicate_paths.add(left['relative_path'])
                if right['source_id'] == source['source_id']:
                    duplicate_paths.add(right['relative_path'])
                pairs.append(dict(left_path=left['relative_path'], right_source=right['source_id'],
                                  right_path=right['relative_path'], kind=kind, distance=distance))
    for row in rows:
        if row['relative_path'] in duplicate_paths:
            row['blockers'] = ';'.join(filter(None, [row['blockers'], 'duplicate_review_required']))
    by_label = {}
    for label in sorted({r['candidate_label'] for r in rows}):
        items = [r for r in rows if r['candidate_label'] == label and r['decode_status'] == 'ok']
        if items:
            by_label[label] = dict(readable=len(items), min_width=min(r['width'] for r in items),
                                   max_width=max(r['width'] for r in items),
                                   min_height=min(r['height'] for r in items),
                                   max_height=max(r['height'] for r in items),
                                   mean_width=round(sum(r['width'] for r in items) / len(items), 2),
                                   mean_height=round(sum(r['height'] for r in items) / len(items), 2))
    summary = dict(source_id=source['source_id'], images_scanned=len(rows),
                   candidate_label_dimensions=by_label,
                   readable=sum(r['decode_status'] == 'ok' for r in rows),
                   corrupt=sum(r['decode_status'] != 'ok' for r in rows),
                   reference_images=len(refs), reference_comparison_complete=bool(references),
                   near_duplicate_algorithm='64-bit grayscale dHash, horizontal-flip invariant',
                   near_duplicate_hamming_threshold=threshold,
                   duplicate_pairs=len(pairs), candidate_label_counts=dict(Counter(r['candidate_label'] for r in rows)),
                   quality_counts=dict(Counter(r['quality_grade'] or 'pending' for r in rows)),
                   review_complete_images=sum(not r['blockers'] for r in rows),
                   training_ready=False,
                   status='review_required',
                   limitations=['Clinical fields are supplied by the reviewer, not certified by this tool.',
                                'dHash matches are candidates; absence does not establish patient independence.',
                                'No splits are assigned. Cohort design and source-confounding review remain required.'])
    output.mkdir(parents=True)
    write_csv(output / 'manifest.csv', rows, list(rows[0]))
    write_csv(output / 'review.csv', rows, ['relative_path', 'sha256'] + REVIEW_FIELDS)
    write_csv(output / 'duplicate_pairs.csv', pairs,
              ['left_path', 'right_source', 'right_path', 'kind', 'distance'])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--incoming', type=Path, required=True)
    parser.add_argument('--source-id', required=True)
    parser.add_argument('--registry', type=Path, default=Path('configs/data_sources.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--reference', type=Path, action='append', default=[])
    args = parser.parse_args()
    try:
        sources = json.loads(args.registry.read_text())['sources']
        source = next((s for s in sources if s['source_id'] == args.source_id), None)
        if source is None:
            raise ValueError('Unknown source ID; register provenance before intake')
        print(json.dumps(audit(args.incoming, args.output, source, args.reviews, args.reference), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Intake audit failed: {exc}\n')


if __name__ == '__main__':
    main()
