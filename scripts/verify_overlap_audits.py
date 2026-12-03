"""Independently check intake overlap reports against the pinned public inventory.

Checks every byte/pixel overlap and a seeded near-match sample with brute force.
Does not establish clinical reliability or benchmark duplicate-detection recall.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def verify(public_manifest, audit_dir, incoming_id, reference_ids, sample_size=128):
    public_rows = read_csv(public_manifest)
    expected = {r['source_path']: r for r in public_rows if r['source_id']==incoming_id}
    reference_rows = [r for r in public_rows if r['source_id'] in reference_ids]
    if not expected or not reference_rows:
        raise ValueError('Incoming and reference inventories must both be non-empty')
    actual_rows = read_csv(audit_dir/'manifest.csv')
    actual = {r['relative_path']: r for r in actual_rows}
    if len(actual)!=len(actual_rows) or set(actual)!=set(expected):
        raise ValueError('Incoming path inventory mismatch')
    for path,row in actual.items():
        for key in ['sha256','pixel_sha256','dhash','mirror_dhash','width','height','decode_status']:
            if row[key]!=expected[path][key]:
                raise ValueError(f'Independent pipeline inventory mismatch: {key} in {path}')
    reference_sha = {r['sha256'] for r in reference_rows}
    reference_pixels = {r['pixel_sha256'] for r in reference_rows if r['pixel_sha256']}
    expected_exact = {path for path,r in actual.items() if r['sha256'] in reference_sha}
    expected_pixel_any = {path for path,r in actual.items() if r['pixel_sha256'] and r['pixel_sha256'] in reference_pixels}
    pairs = [r for r in read_csv(audit_dir/'duplicate_pairs.csv') if r['scope']=='reference']
    exact = {r['left_path'] for r in pairs if r['kind']=='exact'}
    pixel = {r['left_path'] for r in pairs if r['kind']=='pixel_exact'}
    if expected_exact!=exact or expected_pixel_any!=(pixel|exact):
        raise ValueError('Exact/pixel overlap differs from independent set intersection')
    selected = random.Random(42).sample(sorted(actual),min(sample_size,len(actual)))
    lookup = {(f'reference_{i}',r['source_path']): r
              for i,sid in enumerate(reference_ids) for r in reference_rows if r['source_id']==sid}
    checked_pairs = 0
    for path in selected:
        row = actual[path]
        expected_matches = set()
        for (sid,ref_path), ref in lookup.items():
            checked_pairs += 1
            if row['sha256']==ref['sha256'] or (row['pixel_sha256'] and row['pixel_sha256']==ref['pixel_sha256']):
                expected_matches.add((sid,ref_path))
            elif row['decode_status']==ref['decode_status']=='ok':
                distance = min((int(row[a],16)^int(ref[b],16)).bit_count()
                               for a in ['dhash','mirror_dhash'] for b in ['dhash','mirror_dhash'])
                if distance<=3:
                    expected_matches.add((sid,ref_path))
        actual_matches = {(p['right_source'],p['right_path']) for p in pairs if p['left_path']==path}
        if actual_matches!=expected_matches:
            raise ValueError('Indexed matches disagree with brute-force sample')
    summary = json.loads((audit_dir/'summary.json').read_text())
    if summary['reference_overlap']['exact_incoming_images']!=len(exact):
        raise ValueError('Summary exact-overlap count mismatch')
    return dict(incoming_source=incoming_id, reference_sources=reference_ids,
                independent_inventory_match=True, exact_and_pixel_sets_match=True,
                all_incoming_records_checked=len(actual), sampled_incoming_records=len(selected),
                brute_force_reference_comparisons=checked_pairs,
                brute_force_sample_matches=True,
                scope='All records for exact/pixel overlap; seeded sample for near-duplicate candidate indexing',
                clinical_reliability_established=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--public-manifest',type=Path,default=Path('reports/public_data/v1/manifest.csv'))
    p.add_argument('--audit-root',type=Path,default=Path('reports/intake'))
    p.add_argument('--output',type=Path,default=Path('reports/overlap_audit/v1'))
    args=p.parse_args()
    if args.output.exists():
        p.exit(1,'Output exists; use a new verification directory\n')
    configs=[('mobile',['primary']),('conjunctivitis',['primary','mobile'])]
    results=[]
    evidence=[]
    for sid,refs in configs:
        audit=args.audit_root/f'reliability_{sid}_v1'
        results.append(verify(args.public_manifest,audit,sid,refs))
        summary=json.loads((audit/'summary.json').read_text())
        evidence.append((sid,summary))
    args.output.mkdir(parents=True)
    for sid,summary in evidence:
        (args.output/f'{sid}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    provenance=dict(public_manifest_sha256=hashlib.sha256(args.public_manifest.read_bytes()).hexdigest(),
                    audit_tool_sha256=hashlib.sha256(Path('scripts/audit_incoming_data.py').read_bytes()).hexdigest(),
                    verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    audits={sid:{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((args.audit_root/f'reliability_{sid}_v1').iterdir()) if p.is_file()}
                            for sid,_ in configs})
    (args.output/'verification.json').write_text(json.dumps(dict(results=results,provenance=provenance),indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
