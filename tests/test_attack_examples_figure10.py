"""Check sample-only evidence, figure pixels, and scoped human review."""
import hashlib
import json
import shutil
from uuid import uuid4

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest

from scripts import plot_figure10 as f
from scripts import plot_publication_figures as p

ROOT=f.ROOT
OUTPUT=ROOT/'final_results/publication_figures'


@pytest.fixture(scope='module')
def visual_data():
    return f.verified_visual_data()


def test_original_cases_and_sample_predictions(visual_data):
    rows, record=visual_data
    cases={c['experiment']:c for c in record['cases']}
    assert {k:v['status'] for k,v in cases.items()}=={'resnet_untargeted':'NOT VERIFIED','resnet_targeted':'NOT VERIFIED','vgg_targeted':'PASS'}
    assert all(cases[k]['checkpoint_actual_sha256'] is None for k in ('resnet_untargeted','resnet_targeted'))
    assert [r['item']['test_index'] for r in rows]==[342,0]
    assert [(r['item']['ground_truth'],r['item']['clean_prediction'],r['item']['patched_prediction'],r['item']['target_class'],r['item']['success']) for r in rows]==[(2,2,0,0,True),(3,3,3,0,False)]


def test_rendered_pixel_arrays_and_labels(visual_data):
    rows,_=visual_data
    fig=f.render_figure(rows)
    try:
        for i,row in enumerate(rows):
            assert np.array_equal(row['original'][:29,:,:],row['patched'][:29,:,:])
            assert np.array_equal(row['original'][29:,:29,:],row['patched'][29:,:29,:])
            assert np.array_equal(row['patch'],row['patched'][29:,29:,:])
            for j,key in enumerate(('original','patch','patched')):
                assert np.array_equal(fig.axes[3*i+j].images[0].get_array(),row[key])
                assert fig.axes[3*i+j].images[0].get_interpolation()=='nearest'
            assert ('Success' if row['item']['success'] else 'Failure') in fig.axes[3*i+2].get_title()
    finally:plt.close(fig)


def test_manifest_caption_and_audit_agree(visual_data):
    manifest=json.loads((OUTPUT/'figure_manifest.json').read_text(encoding='utf-8'))
    entry=next(x for x in manifest['figures'] if x['id']==f.NAME)
    assert entry['example_indices']==[342,0] and entry['human_visual_review']['status']=='COMPLETED'
    assert f.CAPTION in (OUTPUT/'figure_captions.md').read_text(encoding='utf-8')
    assert len(entry['excluded'])==2 and entry['coverage']==['VGG16-BN targeted']
    for name,digest in entry['input_sha256'].items():assert p.accepted_input_revision(manifest,name,digest,f.sha(ROOT/name))
    for name,digest in entry['output_sha256'].items():assert f.sha(OUTPUT/name)==digest
    assert (OUTPUT/(f.NAME+'.pdf')).read_bytes().startswith(b'%PDF')
    with Image.open(OUTPUT/(f.NAME+'.png')) as image:assert image.info['dpi'][0]==pytest.approx(300,abs=.1)
    report=json.loads((ROOT/'final_results/audit/audit_results.json').read_text(encoding='utf-8'))
    assert [x['prediction_status'] for x in report['example_component_checks']]==['NOT VERIFIED','NOT VERIFIED','PASS']
    assert report['human_visual_review']['date']=='2026-11-27'
    assert report['human_visual_review']['status']=='COMPLETED'
    assert report['human_visual_review']['figure_10_review']['status']=='COMPLETED'
    assert 'scientific' in report['human_visual_review']['exclusions']


def test_preserve_review_on_publication_rerun(monkeypatch):
    temp=ROOT/'results'/('figure-review-test-'+uuid4().hex)
    shutil.copytree(OUTPUT,temp)
    try:
        ledger=json.loads((temp/'human_visual_review.json').read_text(encoding='utf-8'))
        before={name:f.sha(temp/name) for name in ledger['reviewed_output_sha256']}
        figure10={name:f.sha(temp/name) for name in (f.NAME+'.png',f.NAME+'.pdf')}
        manifest=p.build(temp)
        assert manifest['human_visual_review']['status']=='COMPLETED'
        assert all(x['human_visual_review']['status']=='COMPLETED' for x in manifest['figures'])
        assert before=={name:f.sha(temp/name) for name in before}
        assert figure10=={name:f.sha(temp/name) for name in figure10}
        monkeypatch.setattr(f,'render_figure',lambda *args:pytest.fail('Reviewed Figure 10 must not be rendered again'))
        preserved=f.build(temp)
        assert preserved['example_indices']==[342,0]
        assert before=={name:f.sha(temp/name) for name in before}
        assert figure10=={name:f.sha(temp/name) for name in figure10}
        assert json.loads((temp/'figure_manifest.json').read_text(encoding='utf-8'))['human_visual_review']['status']=='COMPLETED'
        name=next(iter(before));(temp/name).write_bytes((temp/name).read_bytes()+b'changed')
        prior=(temp/'figure_manifest.json').read_bytes()
        with pytest.raises(ValueError):p.build(temp)
        assert (temp/'figure_manifest.json').read_bytes()==prior
    finally:shutil.rmtree(temp)


def test_figure10_tampering_rejected_before_render(monkeypatch):
    temp=ROOT/'results'/('figure-review-test-'+uuid4().hex)
    shutil.copytree(OUTPUT,temp)
    try:
        png=temp/(f.NAME+'.png')
        png.write_bytes(png.read_bytes()+b'changed')
        prior=(temp/'figure_manifest.json').read_bytes()
        monkeypatch.setattr(f,'render_figure',lambda *args:pytest.fail('Tampered Figure 10 must not be rendered'))
        with pytest.raises(ValueError):f.build(temp)
        assert (temp/'figure_manifest.json').read_bytes()==prior
    finally:shutil.rmtree(temp)


def test_audit_regeneration_preserves_visual_review(monkeypatch):
    from scripts import audit_final_results as audit
    temp=ROOT/'results'/('audit-review-test-'+uuid4().hex)
    temp.mkdir()
    try:
        source=json.loads((ROOT/'final_results/audit/audit_results.json').read_text(encoding='utf-8'))
        monkeypatch.setattr(audit,'run_audit',lambda:source.copy())
        monkeypatch.setattr('sys.argv',['audit_final_results','--output',str(temp)])
        audit.main()
        report=json.loads((temp/'audit_results.json').read_text(encoding='utf-8'))
        assert report['human_visual_review']['figure_10_review']['status']=='COMPLETED'
        text=(temp/'final_results_audit.md').read_text(encoding='utf-8')
        assert 'Felix Xu completed visual review' in text and 'not an independent rerun' in text
    finally:shutil.rmtree(temp)


def test_tampered_prediction_evidence_rejected():
    path=ROOT/'results'/('tampered-evidence-'+uuid4().hex+'.json')
    record=json.loads((ROOT/f.EVIDENCE).read_text(encoding='utf-8'))
    record['cases'][2]['samples'][0]['patched_prediction']=3
    path.write_text(json.dumps(record),encoding='utf-8')
    try:
        with pytest.raises(ValueError):f.verified_visual_data(evidence_path=path)
    finally:path.unlink()


def test_task_start_protected_files_are_unchanged():
    snapshot=json.loads((ROOT/'final_results/audit/figure10_task_integrity.json').read_text(encoding='utf-8'))
    assert snapshot['unchanged'] and snapshot['baseline_files']==snapshot['current_files']==138
    assert len(snapshot['task_start_sha256'])==138
    report=json.loads((ROOT/'final_results/audit/audit_results.json').read_text(encoding='utf-8'))
    revisions={x['path']:x for x in report['metadata_change_history']}
    permitted={'final_results/consolidated/README.md','final_results/consolidated/summary.json','final_results/vgg/targeted/evaluation_manifest.json','final_results/vgg/targeted/final_test_summary.md'}
    assert set(revisions).issubset(permitted)
    for name,digest in snapshot['task_start_sha256'].items():
        current=f.sha(ROOT/name)
        if current != digest:
            assert name in revisions and revisions[name]['original_sha256']==digest and revisions[name]['current_sha256']==current


def test_metadata_revision_rejects_numerical_changes():
    name="final_results/consolidated/summary.json"
    path=ROOT/"results"/("metadata-check-"+uuid4().hex+".json")
    data=json.loads((ROOT/name).read_text(encoding="utf-8"))
    try:
        before=p.semantic_input_sha256(name,ROOT/name)
        data["human_review"]["scope"]="A metadata-only edit"
        path.write_text(json.dumps(data),encoding="utf-8")
        assert p.semantic_input_sha256(name,path)==before
        data["attack_summary"][0]["learned_asr_pct"]+=1
        path.write_text(json.dumps(data),encoding="utf-8")
        assert p.semantic_input_sha256(name,path)!=before
    finally:
        path.unlink()
