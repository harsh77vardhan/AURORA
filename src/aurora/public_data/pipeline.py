"""Source-aware manifests, conservative deduplication and research-only splits."""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import warnings

import numpy as np
from PIL import Image, ImageOps, ImageStat
from .acquisition import digest

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def rgb(image):
    image = ImageOps.exif_transpose(image)
    if image.mode in {'RGBA', 'LA'} or 'transparency' in image.info:
        rgba = image.convert('RGBA')
        background = Image.new('RGBA', rgba.size, 'white')
        return Image.alpha_composite(background, rgba).convert('RGB')
    return image.convert('RGB')


def dhash(image):
    gray = image.convert('L').resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), 'big')


def scan_source(source, root):
    rows = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlinks are not allowed in raw datasets')
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        relative = path.relative_to(root).as_posix()
        original_label = path.parent.name
        label = source['label_map'].get(original_label, '')
        row = dict(image_id=hashlib.sha256((source['id'] + '/' + relative).encode()).hexdigest()[:24],
                   source_id=source['id'], source_path=relative,
                   source_url=source['source_url'], license=source['publisher_stated_license'],
                   related_source_attribution='',
                   original_label=original_label, label=label,
                   label_status='upstream_public_label', participant_id='',
                   sha256=digest(path), pixel_sha256='', dhash='', mirror_dhash='',
                   width=0, height=0, image_format='', original_mode='', exif_orientation=1,
                   size_bytes=path.stat().st_size, decode_status='error', decode_error='',
                   brightness=0.0, contrast=0.0, edge_energy=0.0,
                   resolution_band='', quality_status='unreviewed',
                   pre_augmented=path.name.lower().startswith('aug_'),
                   group_id='', status='', split='', exclusion_reason='', prepared_path='')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    row.update(image_format=image.format, original_mode=image.mode,
                               exif_orientation=int(image.getexif().get(274, 1)))
                    image = rgb(image)
                    gray = image.convert('L').resize((128, 128))
                    stats = ImageStat.Stat(gray)
                    arr = np.asarray(gray, dtype=np.float32)
                    edges = float(np.mean(np.diff(arr, axis=0) ** 2) + np.mean(np.diff(arr, axis=1) ** 2))
                    # Dimensions included: identical byte grids at different geometry are distinct.
                    ph = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                    size = min(image.size)
                    row.update(decode_status='ok', width=image.width, height=image.height,
                               pixel_sha256=ph, dhash=f'{dhash(image):016x}',
                               mirror_dhash=f'{dhash(ImageOps.mirror(image)):016x}',
                               brightness=round(stats.mean[0], 3), contrast=round(stats.stddev[0], 3),
                               edge_energy=round(edges, 3),
                               resolution_band='under_100px' if size < 100 else '100_to_223px' if size < 224 else '224px_or_more')
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
                Image.DecompressionBombWarning) as exc:
            row['decode_error'] = type(exc).__name__
        rows.append(row)
    if not rows:
        raise ValueError(f'No supported image files in {source["id"]}')
    return rows


def duplicate_groups(rows, threshold=3):
    """Exact + flip-aware near matches via four pigeonhole buckets, not all-pairs."""
    if threshold != 3:
        raise ValueError('The four-band index supports the configured threshold of 3 only')
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    exact, pixels, buckets = {}, {}, defaultdict(list)
    pairs = []
    for i, row in enumerate(rows):
        for field, index in [('sha256', exact), ('pixel_sha256', pixels)]:
            key = row[field]
            if key:
                if key in index:
                    j = index[key]
                    union(i, j)
                    pairs.append((j, i, field, 0))
                else:
                    index[key] = i
        if row['decode_status'] != 'ok':
            continue
        hashes = [int(row[k], 16) for k in ['dhash', 'mirror_dhash']]
        candidates = set()
        for h in hashes:
            for band in range(4):
                candidates.update(buckets[(band, (h >> (16 * band)) & 65535)])
        for j in sorted(candidates):
            distance = min((a ^ int(rows[j][key], 16)).bit_count()
                           for a in hashes for key in ['dhash', 'mirror_dhash'])
            if distance <= threshold:
                union(i, j)
                pairs.append((j, i, 'near_candidate', distance))
        for h in set(hashes):
            for band in range(4):
                buckets[(band, (h >> (16 * band)) & 65535)].append(i)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    for indices in groups.values():
        gid = min(rows[i]['image_id'] for i in indices)
        for i in indices:
            rows[i]['group_id'] = gid
    return list(groups.values()), pairs


def conflicting(labels):
    labels = set(labels) - {''}
    explicit = labels - {'UnspecifiedAbnormal'}
    return len(explicit) > 1 or ('Normal' in labels and 'UnspecifiedAbnormal' in labels)


def prepare_assignments(rows, sources, seed=42, ratios=None):
    ratios = ratios or {'train': .7, 'val': .15, 'test': .15}
    if set(ratios) != {'train', 'val', 'test'} or any(x <= 0 for x in ratios.values()) or abs(sum(ratios.values()) - 1) > 1e-8:
        raise ValueError('Expected positive train/val/test ratios summing to one')
    source_map = {s['id']: s for s in sources}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['group_id']].append(row)
    canonical = []
    for items in grouped.values():
        attribution = ';'.join(sorted({r['source_url'] for r in items}))
        for row in items:
            row['related_source_attribution'] = attribution
        labels = [r['label'] for r in items if r['decode_status'] == 'ok']
        conflict = conflicting(labels)
        candidates = []
        for row in items:
            reason = ('corrupt_image' if row['decode_status'] != 'ok' else
                      'unmapped_label' if not row['label'] else
                      'conflicting_upstream_labels' if conflict else
                      'pre_augmented' if row['pre_augmented'] else '')
            row['status'] = 'quarantined' if reason else 'candidate'
            row['exclusion_reason'] = reason
            if not reason:
                candidates.append(row)
        if not candidates:
            continue
        # Preserve primary-source original over copies in adjacent-task datasets.
        ordered = sorted(candidates, key=lambda r: (
            source_map[r['source_id']]['role'] != 'research_classification',
            -(r['width'] * r['height']), r['image_id']))
        chosen = ordered[0]
        for row in ordered[1:]:
            row.update(status='duplicate_candidate', exclusion_reason='same_similarity_group')
        if source_map[chosen['source_id']]['role'] == 'research_classification':
            chosen['status'] = 'research_retained'
            canonical.append(chosen)
        else:
            chosen.update(status='auxiliary_review', split='auxiliary')
    # Group canonicalization precedes all split assignment.
    strata = defaultdict(list)
    for row in canonical:
        strata[(row['source_id'], row['label'])].append(row)
    for key, items in sorted(strata.items()):
        items.sort(key=lambda r: r['image_id'])
        random.Random(f'{seed}:{key}').shuffle(items)
        n = len(items)
        n_val, n_test = round(n * ratios['val']), round(n * ratios['test'])
        if min(n_val, n_test, n - n_val - n_test) < 1:
            raise ValueError(f'Too few independent groups for three splits: {key}')
        for i, row in enumerate(items):
            row['split'] = 'val' if i < n_val else 'test' if i < n_val + n_test else 'train'
    return rows


def verify_assignments(rows):
    splits = {k: [r for r in rows if r['split'] == k] for k in ['train', 'val', 'test']}
    for name, items in splits.items():
        if not items:
            raise ValueError(f'Empty research split: {name}')
        if any(r['status'] != 'research_retained' or r['decode_status'] != 'ok' or r['pre_augmented'] for r in items):
            raise ValueError('Non-eligible row in research split')
    overlaps = {}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        for key in ['group_id', 'sha256', 'pixel_sha256']:
            count = len({r[key] for r in splits[a]} & {r[key] for r in splits[b]})
            overlaps[f'{a}_{b}_{key}'] = count
            if count:
                raise ValueError('Cross-split overlap detected')
    return {'cross_split_overlaps': overlaps, 'patient_independence_established': False,
            'note': 'Similarity groups are not participant identities. Upstream patient IDs are absent.'}


def csv_write(path, rows, fields=None):
    if not rows and not fields:
        raise ValueError('CSV requires records or an explicit schema')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]), extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def materialize(rows, roots, destination):
    """Save normalized PNGs at original geometry; never resize or rewrite raw data."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Prepared destination exists; use a new output directory')
    destination.mkdir(parents=True)
    for row in rows:
        if row['status'] != 'research_retained':
            continue
        relative = Path(row['split']) / row['label'] / (row['image_id'] + '.png')
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(roots[row['source_id']] / row['source_path']) as image:
            rgb(image).save(target, compress_level=1)
        row['prepared_path'] = relative.as_posix()
    return verify_files(rows, destination)


def verify_files(rows, destination):
    actual = {p.relative_to(destination).as_posix() for p in Path(destination).rglob('*.png')}
    expected = {r['prepared_path'] for r in rows if r['status'] == 'research_retained'}
    if actual != expected:
        raise ValueError('Prepared files do not match the manifest')
    hashes = defaultdict(set)
    for row in rows:
        if row['status'] != 'research_retained':
            continue
        with Image.open(Path(destination) / row['prepared_path']) as image:
            image.load()
            if image.mode != 'RGB' or image.size != (row['width'], row['height']):
                raise ValueError('Image geometry or RGB verification failed')
            ph = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if ph != row['pixel_sha256']:
                raise ValueError('Prepared pixels differ from normalized raw pixels')
            hashes[row['split']].add(ph)
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if hashes[a] & hashes[b]:
            raise ValueError('Prepared pixel overlap across splits')
    return {'prepared_images': len(actual), 'rgb_geometry_and_pixel_checks_passed': True}


def batches(manifest, prepared_root, split, batch_size=32, size=224):
    """Deterministic ImageNet-normalized NCHW float32 CPU batches for inspection.

    Training augmentation stays in aurora.data's PyTorch transforms.
    """
    if split not in {'train', 'val', 'test'} or batch_size < 1 or size < 1:
        raise ValueError('Invalid split, batch size or image size')
    selected = [r for r in manifest if r['split'] == split and r['status'] == 'research_retained']
    classes = {label: i for i, label in enumerate(sorted({r['label'] for r in manifest if r['status'] == 'research_retained'}))}
    for start in range(0, len(selected), batch_size):
        images, labels = [], []
        for row in selected[start:start + batch_size]:
            with Image.open(Path(prepared_root) / row['prepared_path']) as im:
                image = rgb(im)
                scale = min(size / image.width, size / image.height)
                geometry = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                resized = image.resize(geometry, Image.Resampling.BILINEAR)
                image = Image.new('RGB', (size, size), 'black')
                image.paste(resized, ((size - geometry[0]) // 2, (size - geometry[1]) // 2))
                arr = np.asarray(image, dtype=np.float32) / 255
                arr = (arr - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
                images.append(arr.transpose(2, 0, 1))
                labels.append(classes[row['label']])
        yield np.stack(images), np.asarray(labels, dtype=np.int64)
