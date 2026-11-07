"""Offline checks for official labels, fixed split, pixel space, and isolation."""

from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from datasets import official_cifar10 as official
from scripts.official_cifar10_experiment import OfficialTrainConfig, plan
from training.vgg import TrainConfig
from scripts import official_cifar10_experiment as experiment


def test_stratified_split_is_complete_disjoint_balanced_and_repeatable():
    labels=np.tile(np.arange(10),5000)
    train,val=official.stratified_indices(labels)
    assert (len(train),len(val))==(45000,5000)
    assert not np.intersect1d(train,val).size
    assert np.array_equal(np.sort(np.r_[train,val]),np.arange(50000))
    assert np.array_equal(np.bincount(labels[train]),np.full(10,4500))
    assert np.array_equal(np.bincount(labels[val]),np.full(10,500))
    assert all(np.array_equal(a,b) for a,b in zip((train,val),official.stratified_indices(labels)))
    assert not np.array_equal(val,official.stratified_indices(labels,seed=43)[1])


@pytest.mark.parametrize("classes",[list(reversed(official.CLASS_NAMES)),["incorrect"]*10])
def test_rejects_nonofficial_semantic_order(classes):
    with pytest.raises(ValueError,match="ordering"):
        official.verify_classes(SimpleNamespace(classes=classes,class_to_idx=dict(zip(classes,range(10)))))


def test_official_test_is_not_available():
    with pytest.raises(ValueError,match="test"):
        official.OfficialCIFAR10("unused","test")


def test_offline_adapter_preserves_numeric_labels_pixels_and_manifest(tmp_path,monkeypatch):
    labels=np.tile(np.arange(10),5000)
    train,val=official.stratified_indices(labels)
    np.savez(tmp_path/"split_seed42.npz",train=train,val=val)
    provenance={"dataset_source":"official_cifar10","split_file_sha256":official.sha256(tmp_path/"split_seed42.npz")}
    (tmp_path/"provenance.json").write_text(json.dumps(provenance))
    base=np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3)
    data=np.broadcast_to(base,(50000,32,32,3))
    calls=[]
    def fake_cifar(root,train,download):
        calls.append((train,download))
        return SimpleNamespace(data=data,targets=labels,classes=official.CLASS_NAMES,
                               class_to_idx=dict(zip(official.CLASS_NAMES,range(10))))
    monkeypatch.setattr(official,"CIFAR10",fake_cifar)
    dataset=official.OfficialCIFAR10(tmp_path,"val")
    image,label=dataset[0]
    assert calls==[(True,False)] and len(dataset)==5000
    assert image.shape==(3,32,32) and image.dtype==torch.float32 and image.is_contiguous()
    assert image.min()==0 and image.max()==1 and label.dtype==torch.int64
    assert label.item()==labels[val[0]]
    torch.testing.assert_close(image,torch.from_numpy(base.copy()).permute(2,0,1).float()/255,rtol=0,atol=0)
    image.zero_()
    assert dataset[0][0].max()==1
    assert np.array_equal(dataset.labels,labels[val])
    np.savez(tmp_path/"split_seed42.npz",train=train,val=val[::-1])
    with pytest.raises(ValueError,match="changed"):
        official.OfficialCIFAR10(tmp_path,"val")


def test_preparation_refuses_existing_files(tmp_path):
    original=tmp_path/"keep.txt";original.write_text("user work")
    with pytest.raises(ValueError,match="existing files"):
        official.prepare_dataset(tmp_path)
    assert original.read_text()=="user work"


def test_official_config_and_matrix_do_not_change_course_defaults():
    old=TrainConfig("course","unused")
    config=OfficialTrainConfig("official","unused",split_sha256="verified")
    assert "dataset_source" not in asdict(old)
    assert config.dataset_source=="official_cifar10" and config.class_names==official.CLASS_NAMES
    assert (config.max_epochs,config.learning_rate,config.momentum,config.weight_decay,config.batch_size,config.seed)==(100,.1,.9,.0005,128,42)
    cases=plan()
    assert len(cases)==44 and len({(r['target'],r['size'],r['seed']) for r in cases})==44
    assert sum(r["group"]=="main" for r in cases)==40
    assert {(r["target"],r["size"],r["seed"]) for r in cases if r["group"]=="repeat"}=={
        (0,size,seed) for size in (7,16) for seed in (43,44)}


@pytest.mark.parametrize("bad_field",["dataset_source","split_sha256","class_names"])
def test_checkpoint_source_split_and_class_metadata_are_required(tmp_path,monkeypatch,bad_field):
    (tmp_path/"provenance.json").write_text(json.dumps({"split_file_sha256":"expected"}))
    config={"dataset_source":"official_cifar10","split_sha256":"expected","class_names":official.CLASS_NAMES}
    config.pop(bad_field)
    monkeypatch.setattr(experiment,"VGG16BN",lambda:torch.nn.Linear(1,1))
    monkeypatch.setattr(experiment,"load_checkpoint",lambda *a:{"config":config})
    with pytest.raises(ValueError,match="official dataset"):
        experiment.verified_model("unused",tmp_path,"cpu")


def test_case_names_preserve_existing_official_paths():
    assert experiment.case_name({"target":0,"size":7,"seed":42})=="target_0_size_7_seed_42"
    assert experiment.case_name({"target":9,"size":16,"seed":44})=="target_9_size_16_seed_44"
    assert len({experiment.case_name(spec) for spec in plan()})==44
