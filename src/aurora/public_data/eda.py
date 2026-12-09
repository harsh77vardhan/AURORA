"""Aggregate public-data EDA; charts contain measurements rather than patient photos."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'aurora-public-data-v1'
import matplotlib.pyplot as plt
import numpy as np

from .pipeline import csv_write


def describe(rows, pairs, verification, config, output):
    output = Path(output)
    readable = [r for r in rows if r['decode_status'] == 'ok']
    counts = defaultdict(Counter)
    dimensions = defaultdict(list)
    source_counts = defaultdict(Counter)
    for r in rows:
        counts[r['source_id']][r['original_label']] += 1
        source_counts[r['source_id']][r['status']] += 1
        if r['decode_status'] == 'ok':
            dimensions[(r['source_id'], r['label'])].append(r)
    stats = []
    for (source, label), items in sorted(dimensions.items()):
        widths = [r['width'] for r in items]
        heights = [r['height'] for r in items]
        stats.append(dict(source=source, label=label, images=len(items),
                          min_width=min(widths), max_width=max(widths),
                          median_width=float(np.median(widths)),
                          median_height=float(np.median(heights)),
                          under_100px=sum(min(r['width'], r['height']) < 100 for r in items),
                          median_brightness=float(np.median([r['brightness'] for r in items])),
                          median_edge_energy=float(np.median([r['edge_energy'] for r in items]))))
    pair_types = Counter(p[2] for p in pairs)
    cross_source = Counter()
    for a, b, kind, _ in pairs:
        if rows[a]['source_id'] != rows[b]['source_id']:
            cross_source[' + '.join(sorted([rows[a]['source_id'], rows[b]['source_id']])) + ':' + kind] += 1
    split_counts = Counter(r['split'] for r in rows if r['status'] == 'research_retained')
    class_splits = defaultdict(Counter)
    for r in rows:
        if r['status'] == 'research_retained':
            class_splits[r['label']][r['split']] += 1
    summary = dict(images_scanned=len(rows), readable=len(readable), corrupt=len(rows)-len(readable),
                   source_label_counts={k: dict(v) for k, v in counts.items()},
                   source_status_counts={k: dict(v) for k, v in source_counts.items()},
                   statuses=dict(Counter(r['status'] for r in rows)),
                   exclusions=dict(Counter(r['exclusion_reason'] for r in rows if r['exclusion_reason'])),
                   duplicate_pair_types=dict(pair_types), cross_source_pairs=dict(cross_source),
                   unique_similarity_groups=len({r['group_id'] for r in rows}),
                   research_split_counts=dict(split_counts),
                   class_splits={k: dict(v) for k, v in sorted(class_splits.items())},
                   research_preparation_complete=True, clinical_validation_complete=False,
                   verification=verification,
                   limitations=['Labels are upstream public labels, not independently clinician-verified.',
                                'No patient identifiers: similarity-separated splits are not patient-independent.',
                                'Mobile dataset title is not evidence of a documented smartphone capture protocol.',
                                'Source, resolution, watermark and clinical-photo shortcuts remain possible.',
                                'Resolution bands and edge energy describe images; they do not certify usability.'])
    (output/'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    csv_write(output/'source_class_statistics.csv', stats)
    labels = sorted({r['label'] for r in readable})
    sources = [s['id'] for s in config['sources']]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    x = np.arange(len(labels)); width=.8/len(sources)
    for i, source in enumerate(sources):
        axes[0].bar(x + (i-(len(sources)-1)/2)*width,
                    [sum(r['source_id']==source and r['label']==label for r in readable) for label in labels],
                    width, label=source)
    axes[0].set_xticks(x, labels, rotation=25, ha='right');axes[0].set_ylabel('Raw readable images')
    axes[0].set_title('Source and upstream class coverage');axes[0].legend()
    for source in sources:
        items=[r for r in readable if r['source_id']==source]
        axes[1].scatter([r['width'] for r in items],[r['height'] for r in items],s=8,alpha=.25,label=source)
    axes[1].set_xscale('log');axes[1].set_yscale('log')
    axes[1].set_xlabel('Width (pixels)');axes[1].set_ylabel('Height (pixels)')
    axes[1].set_title('Original resolutions (no quality cutoff)');axes[1].legend()
    fig.savefig(output/'source_coverage.svg', metadata={'Date': None});plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for label in labels:
        items=[r for r in readable if r['label']==label]
        axes[0].hist([min(r['width'],r['height']) for r in items], bins=np.geomspace(30,6000,30),histtype='step',label=label)
    axes[0].set_xscale('log');axes[0].set_title('Resolution by upstream class');axes[0].set_xlabel('Shortest side (px)');axes[0].legend(fontsize=8)
    for source in sources:
        items=[r for r in readable if r['source_id']==source]
        axes[1].hist([r['brightness'] for r in items],bins=30,histtype='step',label=source)
    axes[1].set_title('Descriptive brightness distribution');axes[1].set_xlabel('Mean grayscale luminance');axes[1].legend()
    fig.savefig(output/'image_properties.svg', metadata={'Date': None});plt.close(fig)
    for svg in output.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    # Lightweight charts avoid committing image data or a huge SVG scatter element list twice.
    lines=['# Public-data EDA and representation','',
           'Generated from actual downloaded public archives by `python scripts/run_public_data_pipeline.py`.','',
           '| Source | Original label | Raw images |','| --- | --- | ---: |']
    for source, classes in sorted(counts.items()):
        for label,n in sorted(classes.items()):lines.append(f'| {source} | {label} | {n} |')
    lines += ['',f'Total: **{len(rows):,} images**; readable: **{len(readable):,}**; decode failures: **{len(rows)-len(readable):,}**.','',
              '## Research dataset disposition','', '| Status | Images |','| --- | ---: |']
    lines += [f'| {k} | {v} |' for k,v in summary['statuses'].items()]
    lines += ['', '## Research split representation','', '| Upstream label | Train | Validation | Test |','| --- | ---: | ---: | ---: |']
    for label,c in sorted(class_splits.items()):lines.append(f'| {label} | {c["train"]} | {c["val"]} | {c["test"]} |')
    lines += ['', '![Source coverage](source_coverage.svg)','', '![Image properties](image_properties.svg)','',
              '## Interpretation','',
              'Primary and Mobile overlap; they must not be treated as independent evaluation datasets. Exact byte hashes, normalized pixel hashes and flip-aware perceptual candidates were grouped globally before splitting. Conflicting groups and pre-augmented images were isolated. Perceptual candidates may include false positives; their full pair manifest supports review.', '',
              'Conjunctivitis `Effected` is preserved as `UnspecifiedAbnormal`, not automatically relabeled as Conjunctivitis. That source stays auxiliary because the category includes heterogeneous named conditions and acquisition/label provenance is undocumented.', '',
              'All decodable images retain original geometry in the raw inventory. No resolution or brightness threshold deletes low quality photos. Quality stays unreviewed until a usable/unusable assessment exists; no fake quality labels are inferred.', '',
              'The Normal class now includes larger publicly labeled examples in the research corpus, but this does not prove that the resolution shortcut has been removed. The source/class statistics and plots should be checked alongside later source-held-out and resolution-controlled model evaluation.', '',
              '## Limits',''] + ['- '+s for s in summary['limitations']]
    lines += ['', 'See `summary.json` for exact overlap checks and `manifest.csv` for source attribution, status, group and split for every image.','']
    (output/'README.md').write_text('\n'.join(lines))
    return summary
