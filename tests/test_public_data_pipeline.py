"""Regression checks for public archive and split integrity without PyTorch."""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import stat
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aurora.public_data.acquisition import acquire, digest, extract_zip
from aurora.public_data.pipeline import (
    scan_source, duplicate_groups, prepare_assignments, verify_assignments,
    materialize, verify_files, batches, conflicting,
)


def source(sid='source', role='research_classification'):
    return dict(id=sid, source_url='https://example.test/'+sid,
                publisher_stated_license='fixture', role=role,
                label_map={'Normal':'Normal','Cataract':'Cataract','Effected':'UnspecifiedAbnormal'})


class PublicDataTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name);self.raw=self.base/'raw';self.raw.mkdir()

    def image(self,path,seed=1,size=(75,48)):
        path.parent.mkdir(parents=True,exist_ok=True)
        arr=np.random.default_rng(seed).integers(0,256,(size[1],size[0],3),dtype=np.uint8)
        Image.fromarray(arr).save(path)
        return path

    def corpus(self):
        for label in ['Normal','Cataract']:
            for i in range(12):self.image(self.raw/label/f'{i}.png',seed=i+(label=='Cataract')*100)
        rows=scan_source(source(),self.raw);duplicate_groups(rows)
        return prepare_assignments(rows,[source()])

    def test_safe_extraction_rejects_traversal_and_symlinks(self):
        for name,islink in [('../outside.jpg',False),('link.jpg',True),('C:/file.jpg',False)]:
            archive=self.base/'bad.zip'
            with zipfile.ZipFile(archive,'w') as z:
                info=zipfile.ZipInfo(name)
                if islink:info.external_attr=(stat.S_IFLNK|0o777)<<16
                z.writestr(info,'target')
            with self.assertRaises(ValueError):extract_zip(archive,self.base/'out')
            self.assertFalse((self.base/'out').exists())

    def test_archive_budget_checked_before_writing(self):
        archive=self.base/'large.zip'
        with zipfile.ZipFile(archive,'w') as z:z.writestr('a.jpg',b'x'*100)
        with self.assertRaises(ValueError):extract_zip(archive,self.base/'out',max_bytes=20)

    def test_acquisition_checks_cached_hash_and_raw_tampering(self):
        archives=self.base/'archives';archives.mkdir();archive=archives/'source.zip'
        with zipfile.ZipFile(archive,'w') as z:z.writestr('Normal/a.jpg',b'fixture')
        s=source();s.update(archive_sha256=digest(archive),download_url='https://example.test/archive.zip')
        extracted=acquire(s,archives,self.base/'extracted',offline=True)
        (extracted/'Normal/a.jpg').write_bytes(b'tamper')
        with self.assertRaisesRegex(ValueError,'raw files changed'):
            acquire(s,archives,self.base/'extracted',offline=True)
        s['archive_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'checksum'):
            acquire(s,archives,self.base/'other',offline=True)

    def test_pixel_duplicates_and_mirrors_are_grouped(self):
        a=self.image(self.raw/'Normal/a.png')
        with Image.open(a) as im:
            im.save(self.raw/'Normal/b.bmp');ImageOps.mirror(im).save(self.raw/'Normal/c.png')
        rows=scan_source(source(),self.raw);groups,pairs=duplicate_groups(rows)
        self.assertEqual(len(groups),1)
        self.assertTrue(any(p[2]=='pixel_sha256' for p in pairs))

    def test_bucket_index_matches_brute_force(self):
        rng=random.Random(7);rows=[]
        hashes=[rng.getrandbits(64) for _ in range(40)]
        hashes += [h ^ (1<<2) ^ (1<<20) ^ (1<<52) for h in hashes[:10]]
        for i,h in enumerate(hashes):
            rows.append(dict(image_id=str(i),sha256=str(i),pixel_sha256=str(i),
                             decode_status='ok',dhash=f'{h:016x}',mirror_dhash=f'{h:016x}'))
        _,pairs=duplicate_groups(rows)
        actual={(a,b) for a,b,kind,_ in pairs if kind=='near_candidate'}
        expected={(a,b) for a in range(len(rows)) for b in range(a+1,len(rows))
                  if (hashes[a]^hashes[b]).bit_count()<=3}
        self.assertEqual(actual,expected)

    def test_cross_source_conflicting_labels_quarantined(self):
        p=self.image(self.raw/'Normal/a.png')
        other=self.base/'other';(other/'Cataract').mkdir(parents=True)
        (other/'Cataract/b.png').write_bytes(p.read_bytes())
        rows=scan_source(source(),self.raw)+scan_source(source('other'),other)
        duplicate_groups(rows);prepare_assignments(rows,[source(),source('other')])
        self.assertTrue(all(r['exclusion_reason']=='conflicting_upstream_labels' for r in rows))

    def test_broad_abnormal_label_not_forced_to_specific_disease(self):
        self.assertFalse(conflicting(['Cataract','UnspecifiedAbnormal']))
        self.assertTrue(conflicting(['Normal','UnspecifiedAbnormal']))
        self.image(self.raw/'Effected/a.png')
        s=source(role='candidate_provenance_review')
        rows=scan_source(s,self.raw);duplicate_groups(rows);prepare_assignments(rows,[s])
        self.assertEqual(rows[0]['label'],'UnspecifiedAbnormal')
        self.assertEqual(rows[0]['split'],'auxiliary')

    def test_corrupt_and_pre_augmented_quarantined(self):
        self.image(self.raw/'Normal/aug_1.png')
        (self.raw/'Normal/bad.jpg').write_bytes(b'not an image')
        rows=scan_source(source(),self.raw);duplicate_groups(rows);prepare_assignments(rows,[source()])
        self.assertEqual({r['exclusion_reason'] for r in rows},{'corrupt_image','pre_augmented'})

    def test_low_resolution_retained_and_all_batches_valid(self):
        rows=self.corpus();verification=verify_assignments(rows)
        self.assertFalse(verification['patient_independence_established'])
        out=self.base/'prepared';materialize(rows,{'source':self.raw},out)
        for split in ['train','val','test']:
            bs=list(batches(rows,out,split,batch_size=3))
            self.assertEqual(sum(len(y) for _,y in bs),sum(r['split']==split for r in rows))
            self.assertTrue(all(x.dtype==np.float32 and x.shape[1:]==(3,224,224) and np.isfinite(x).all() for x,_ in bs))
        with self.assertRaises(ValueError):materialize(rows,{'source':self.raw},out)
        (out/rows[0]['prepared_path']).unlink()
        with self.assertRaises(ValueError):verify_files(rows,out)

    def test_same_seed_reproduces_assignments(self):
        first=self.corpus()
        second=scan_source(source(),self.raw);duplicate_groups(second);prepare_assignments(second,[source()])
        self.assertEqual([(r['image_id'],r['split']) for r in first],[(r['image_id'],r['split']) for r in second])

    def test_deliberate_overlap_is_rejected(self):
        rows=self.corpus()
        a=next(r for r in rows if r['split']=='train')
        b=next(r for r in rows if r['split']=='val')
        b['group_id']=a['group_id']
        with self.assertRaisesRegex(ValueError,'overlap'):verify_assignments(rows)


    def test_end_to_end_report_and_batches_from_cached_archive(self):
        for label in ['Normal','Cataract']:
            for i in range(10):self.image(self.raw/label/f'{i}.png',seed=i+(label=='Cataract')*100)
        archives=self.base/'archives';archives.mkdir();archive=archives/'source.zip'
        with zipfile.ZipFile(archive,'w') as z:
            for p in sorted(self.raw.rglob('*.png')):z.write(p,p.relative_to(self.raw))
        s=source();s.update(archive_sha256=digest(archive),download_url='https://example.test/a.zip',version=1)
        config=dict(seed=42,split_ratios={'train':.7,'val':.15,'test':.15},near_duplicate_hamming_threshold=3,sources=[s])
        spec=importlib.util.spec_from_file_location('public_runner',Path(__file__).parents[1]/'scripts/run_public_data_pipeline.py')
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        report=self.base/'report'
        result=runner.run(config,archives,self.base/'extracted',self.base/'prepared',report,offline=True)
        self.assertEqual(result['images_scanned'],20)
        self.assertEqual(sum(result['research_split_counts'].values()),20)
        receipts=json.loads((report/'checksums.json').read_text())
        self.assertTrue(all(digest(report/name)==sha for name,sha in receipts.items()))
        self.assertTrue((report/'source_coverage.svg').is_file())
        with self.assertRaises(ValueError):runner.run(config,archives,self.base/'extracted',self.base/'prepared',report,offline=True)

    def test_invalid_ratios_rejected(self):
        rows=self.corpus()
        with self.assertRaises(ValueError):prepare_assignments(rows,[source()],ratios={'train':1,'val':0,'test':0})


if __name__=='__main__':unittest.main()
