"""Acquire pinned public archives, inventory, deduplicate, split, prepare, and report.

No model training or clinical label inference. See docs/public_data_pipeline.md.
"""
import argparse
from collections import Counter
import json
import importlib.metadata
import platform
from pathlib import Path
import sys

# Support a fresh clone without an editable package installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from aurora.public_data.acquisition import acquire, digest
from aurora.public_data.pipeline import (
    scan_source, duplicate_groups, prepare_assignments, verify_assignments,
    materialize, csv_write, batches,
)
from aurora.public_data.eda import describe


def run(config, archives, raw, prepared, report, offline=False):
    if report.exists() or prepared.exists():
        raise ValueError('Use new report and prepared directories to preserve existing outputs')
    ids = [s['id'] for s in config['sources']]
    if len(set(ids)) != len(ids) or any(not i or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in i) for i in ids):
        raise ValueError('Source IDs must be unique simple directory names')
    # Overlapping destinations could overwrite inputs or contaminate the image inventory.
    paths=[p.resolve() for p in [archives,raw,prepared,report]]
    if any(a==b or a in b.parents or b in a.parents for i,a in enumerate(paths) for b in paths[i+1:]):
        raise ValueError('Archives, raw, prepared and report directories must be disjoint')
    roots,rows={},[]
    receipts=[]
    for source in config['sources']:
        print('Acquiring and scanning',source['id'],flush=True)
        roots[source['id']]=acquire(source,archives,raw,offline)
        scanned=scan_source(source,roots[source['id']]);rows.extend(scanned)
        receipts.append(dict(source_id=source['id'],source_url=source['source_url'],
                             download_url=source['download_url'],version=source['version'],
                             publisher_stated_license=source['publisher_stated_license'],
                             archive_sha256=source['archive_sha256'],
                             archive_bytes=(archives/(source['id']+'.zip')).stat().st_size,
                             image_count=len(scanned)))
    print('Grouping exact, pixel-identical and perceptual candidates globally',flush=True)
    _,pairs=duplicate_groups(rows,config['near_duplicate_hamming_threshold'])
    prepare_assignments(rows,config['sources'],config['seed'],config['split_ratios'])
    verification=verify_assignments(rows)
    verification['materialization']=materialize(rows,roots,prepared)
    print('Verifying all CPU batches',flush=True)
    verification['batches']={}
    import numpy as np
    for split in ['train','val','test']:
        count=0
        for images,labels in batches(rows,prepared,split):
            if images.dtype!=np.float32 or images.shape[1:]!=(3,224,224) or not np.isfinite(images).all():
                raise ValueError('Invalid normalized CPU batch')
            if labels.ndim!=1 or labels.min()<0 or labels.max()>=len({r['label'] for r in rows if r['status']=='research_retained'}):
                raise ValueError('Invalid class indices in CPU batch')
            count+=len(labels)
        expected=sum(r['split']==split and r['status']=='research_retained' for r in rows)
        if count!=expected:raise ValueError('Batch image count mismatch')
        first_a=next(batches(rows,prepared,split))[0]
        first_b=next(batches(rows,prepared,split))[0]
        if not np.array_equal(first_a,first_b):raise ValueError('Non-deterministic evaluation batch')
        verification['batches'][split]=dict(images=count,shape=['N',3,224,224],dtype='float32',deterministic=True)
    report.mkdir(parents=True)
    csv_write(report/'manifest.csv',rows)
    csv_write(report/'duplicate_pairs.csv',[
        dict(left_id=rows[a]['image_id'],right_id=rows[b]['image_id'],kind=kind,hamming_distance=d)
        for a,b,kind,d in pairs],['left_id','right_id','kind','hamming_distance'])
    csv_write(report/'review_queue.csv',[r for r in rows if r['status'] in {'quarantined','auxiliary_review'}],list(rows[0]))
    (report/'acquisition_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n')
    (report/'config_snapshot.json').write_text(json.dumps(config,indent=2)+'\n')
    environment={'python':platform.python_version(), 'packages':{k:importlib.metadata.version(k) for k in ['Pillow','numpy','matplotlib']}}
    (report/'environment.json').write_text(json.dumps(environment,indent=2)+'\n')
    code_paths=[Path(__file__).resolve()]+sorted((Path(__file__).resolve().parents[1]/'src/aurora/public_data').glob('*.py'))
    code_hashes={p.name:digest(p) for p in code_paths}
    (report/'pipeline_code_checksums.json').write_text(json.dumps(code_hashes,indent=2)+'\n')
    summary=describe(rows,pairs,verification,config,report)
    report_hashes={p.name:digest(p) for p in sorted(report.iterdir()) if p.is_file()}
    (report/'checksums.json').write_text(json.dumps(report_hashes,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['images_scanned','corrupt','statuses','research_split_counts']},indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('configs/public_data.json'))
    p.add_argument('--archives',type=Path,default=Path('data/public_archives'))
    p.add_argument('--raw',type=Path,default=Path('data/public_raw'))
    p.add_argument('--prepared',type=Path,default=Path('data/public_prepared/v1'))
    p.add_argument('--report',type=Path,default=Path('reports/public_data/v1'))
    p.add_argument('--offline',action='store_true')
    args=p.parse_args()
    try:
        run(json.loads(args.config.read_text()),args.archives,args.raw,args.prepared,args.report,args.offline)
    except (OSError,ValueError,KeyError) as exc:
        p.exit(1,f'Public pipeline failed: {exc}\n')


if __name__=='__main__':main()
