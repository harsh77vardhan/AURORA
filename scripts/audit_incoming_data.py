"""Audit incoming images without modifying them or creating training splits.

Requires Pillow only. Run from the repository root; see docs/data_intake.md.
Quality metrics are descriptive and never establish clinical usability or health.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
                   pixel_sha256='', dhash='', mirror_dhash='', mean_luminance='', contrast_std='',
                   candidate_label=path.parent.name, split='', **{k: '' for k in REVIEW_FIELDS})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    image = ImageOps.exif_transpose(image)
                    if image.mode in {'RGBA', 'LA'} or 'transparency' in image.info:
                        rgba = image.convert('RGBA')
                        background = Image.new('RGBA', rgba.size, 'white')
                        image = Image.alpha_composite(background, rgba).convert('RGB')
                    else:
                        image = image.convert('RGB')
                    gray = image.convert('L').resize((128, 128))
                    stats = ImageStat.Stat(gray)
                    row.update(decode_status='ok', width=image.width, height=image.height,
                               pixel_sha256=hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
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
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def find_duplicate_pairs(rows, refs, threshold=3):
    """Return one strongest match per image pair using an exact four-band index.

    For Hamming distance <=3 at least one of four 16-bit bands is identical.
    Actual distances are checked after lookup. This is a candidate index, not
    an approximate nearest-neighbor search. Near matches still require review.
    """
    if not isinstance(threshold, int) or not 0 <= threshold <= 3:
        raise ValueError('Near-duplicate threshold must be an integer from 0 to 3')
    pool, exact, pixels, bands = [], defaultdict(list), defaultdict(list), defaultdict(set)
    def add(row, is_reference):
        index = len(pool)
        pool.append((row, is_reference))
        exact[row['sha256']].append(index)
        if row.get('pixel_sha256'):
            pixels[row['pixel_sha256']].append(index)
        if row['decode_status'] == 'ok':
            for name in ['dhash', 'mirror_dhash']:
                h = int(row[name], 16)
                for band in range(4):
                    bands[(band, (h >> (band * 16)) & 65535)].add(index)
    for row in refs:
        add(row, True)
    pairs = []
    for left in rows:
        candidates = set(exact[left['sha256']])
        candidates.update(pixels.get(left.get('pixel_sha256'), []))
        if left['decode_status'] == 'ok':
            for name in ['dhash', 'mirror_dhash']:
                h = int(left[name], 16)
                for band in range(4):
                    candidates.update(bands.get((band, (h >> (band * 16)) & 65535), ()))
        for index in sorted(candidates):
            right, is_reference = pool[index]
            kind, distance = '', ''
            if left['sha256'] == right['sha256']:
                kind = 'exact'
            elif left.get('pixel_sha256') and left['pixel_sha256'] == right.get('pixel_sha256'):
                kind = 'pixel_exact'
            elif left['decode_status'] == right['decode_status'] == 'ok':
                distance = min((int(left[a], 16) ^ int(right[b], 16)).bit_count()
                               for a in ['dhash', 'mirror_dhash']
                               for b in ['dhash', 'mirror_dhash'])
                if distance <= threshold:
                    kind = 'near_candidate'
            if kind:
                pairs.append(dict(left_path=left['relative_path'], right_source=right['source_id'],
                                  right_path=right['relative_path'], kind=kind, distance=distance,
                                  scope='reference' if is_reference else 'within_incoming'))
        add(left, False)
    return pairs


def validate_roots(root, output, references):
    """Reject overlap and links before scanning or writing any data."""
    paths = [Path(root), Path(output), *map(Path, references)]
    if any(p.is_symlink() for p in paths):
        raise ValueError('Symlinked input/output/reference roots are not allowed')
    root, output, *refs = [p.resolve() for p in paths]
    inputs = [root, *refs]
    for i, left in enumerate(inputs):
        if not left.is_dir():
            raise ValueError(f'Image directory does not exist: {left}')
        if any(p.is_symlink() for p in left.rglob('*')):
            raise ValueError('Input or reference directory contains symlinks')
        if output == left or left in output.parents or output in left.parents:
            raise ValueError('Output must be disjoint from incoming and reference directories')
        for right in inputs[i+1:]:
            if left == right or left in right.parents or right in left.parents:
                raise ValueError('Incoming/reference directories overlap; this would cause self-matches')
    return root, output, refs


def audit(root, output, source, reviews=None, references=(), threshold=3):
    root, output, references = validate_roots(root, output, references)
    if output.exists():
        raise ValueError(f'Use a new output directory to preserve previous review: {output}')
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
    refs, reference_inventory = [], []
    for index, ref in enumerate(references):
        scanned = scan(ref, f'reference_{index}')
        if not scanned:
            raise ValueError('Reference directory contains no supported images')
        refs.extend(scanned)
        reference_inventory.append(dict(source_id=f'reference_{index}', directory_name=ref.name,
                                        images=len(scanned)))
    pairs = find_duplicate_pairs(rows, refs, threshold)
    duplicate_paths = {p['left_path'] for p in pairs}
    duplicate_paths.update(p['right_path'] for p in pairs if p['scope'] == 'within_incoming')
    reference_pairs = [p for p in pairs if p['scope'] == 'reference']
    exact_reference_paths = {p['left_path'] for p in reference_pairs if p['kind'] == 'exact'}
    pixel_reference_paths = {p['left_path'] for p in reference_pairs if p['kind'] == 'pixel_exact'}
    near_reference_paths = {p['left_path'] for p in reference_pairs if p['kind'] == 'near_candidate'}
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
                   reference_inventory=reference_inventory,
                   technical_audit_complete=True, clinical_reliability_established=False,
                   reference_overlap=dict(exact_incoming_images=len(exact_reference_paths),
                       pixel_exact_incoming_images=len(pixel_reference_paths),
                       near_candidate_incoming_images=len(near_reference_paths),
                       any_match_incoming_images=len(exact_reference_paths | pixel_reference_paths | near_reference_paths),
                       pairs_by_kind=dict(Counter(p['kind'] for p in reference_pairs))),
                   within_incoming_pairs_by_kind=dict(Counter(p['kind'] for p in pairs if p['scope']=='within_incoming')),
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
              ['left_path', 'right_source', 'right_path', 'kind', 'distance', 'scope'])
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
        source = next((s for s in sources if s.get('source_id', s.get('id')) == args.source_id), None)
        if source is not None:
            source = dict(source, source_id=args.source_id)
        if source is None:
            raise ValueError('Unknown source ID; register provenance before intake')
        print(json.dumps(audit(args.incoming, args.output, source, args.reviews, args.reference), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Intake audit failed: {exc}\n')


if __name__ == '__main__':
    main()
