"""Shared dimension selection and checkpoint behavior for both prediction heads."""
import argparse

import pytest
import torch

from probe.model import MultitaskPROBEModel
from probe.pca import (ModelWithPCA, add_pca_arguments, make_pca, restore_model)
from probe.regression import ErrorRegressor


@pytest.mark.parametrize('option', ['--embedding-dim', '--pca-dim'])
@pytest.mark.parametrize('dim', [8, 16, 32, 64, 95])
def test_dimension_aliases(option, dim):
    parser = argparse.ArgumentParser()
    add_pca_arguments(parser)
    assert parser.parse_args([option, str(dim)]).pca_dim == dim
    assert parser.parse_args([]).pca_dim is None


@pytest.mark.parametrize('option', ['--embedding-dim', '--pca-dim', '--pca-max-atoms'])
@pytest.mark.parametrize('value', ['0', '-1', '3.5'])
def test_invalid_dimensions_rejected_during_parsing(option, value):
    parser = argparse.ArgumentParser()
    add_pca_arguments(parser)
    with pytest.raises(SystemExit) as error:
        parser.parse_args([option, value])
    assert error.value.code == 2


@pytest.mark.parametrize('model_type', [MultitaskPROBEModel, ErrorRegressor])
@pytest.mark.parametrize('dim', [8, 16, 32, 64, 95])
def test_training_and_checkpoint_at_requested_dimension(tmp_path, model_type, dim):
    torch.manual_seed(42)
    features = torch.randn(2, 64, 96)
    mask = torch.ones(2, 64, dtype=torch.bool)
    mask[0, -1] = False
    projection, info = make_pca(
        lambda batch, device: batch, [(features, mask)], 'cpu', dim, 96,
    )
    assert info['n_training_atoms'] == 127
    config = dict(backbone_dim=dim, atom_encoder_hidden=[8],
                  atom_encoder_output_dim=8, mol_attention_heads=2,
                  classifier_hidden=[8], atom_force_head_hidden=[8], dropout=0.)
    model = ModelWithPCA(model_type(**config), projection)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = model.probe.atom_encoder[0].weight.detach().clone()
    loss = sum(output.square().mean() for output in model(features, mask))
    loss.backward()
    optimizer.step()
    assert not torch.equal(before, model.probe.atom_encoder[0].weight)
    assert model.probe.atom_encoder[0].in_features == dim
    checkpoint = dict(model_config=config, pca_dim=dim, original_dim=96,
                      model_state_dict=model.state_dict())
    path = tmp_path / 'model.pt'
    torch.save(checkpoint, path)
    restored = restore_model(model_type, torch.load(path, weights_only=True), 'cpu').eval()
    model.eval()
    for expected, actual in zip(model(features, mask), restored(features, mask)):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('dim', [8, 16, 32, 64])
def test_regression_entry_points_restore_dimension(monkeypatch, tmp_path, dim):
    """Exercise CLI, training, resume, and inference without requiring DeePMD."""
    import csv
    import sys
    import numpy as np
    import train_dpa3_regression as training
    import infer_dpa3_regression as inference

    class Extractor:
        type_map = ['H']
        feat_dim = None

        def forward_structure(self, positions, numbers, cell=None, compute_force=True):
            x = torch.tensor(positions, dtype=torch.float32)
            raw = torch.cat([x, torch.ones(len(x), 1)], dim=1).repeat(1, 24)
            return dict(node_feats=raw, pred_energy=x.square().sum(), pred_forces=-2*x)

    frames = [dict(positions=np.ones((3, 3)) * i / 100,
                   atomic_numbers=np.ones(3, dtype=np.int32), cell=None,
                   true_energy=float(i + 1), true_forces=np.ones((3, 3)))
              for i in range(32)]
    monkeypatch.setattr(training, 'read_frames', lambda path: frames)
    monkeypatch.setattr(inference, 'read_frames', lambda path: frames[:2])
    monkeypatch.setattr(training, 'load_backbone', lambda *args: Extractor())
    monkeypatch.setattr(inference, 'load_backbone', lambda *args: Extractor())
    backbone = tmp_path / 'backbone.pt'
    backbone.write_bytes(b'simulated DPA3 model')
    data = tmp_path / 'training.xyz'
    data.write_text('simulated frames supplied by the test reader')
    out = tmp_path / 'trained'
    args = ['train', '--model', str(backbone), '--train-xyz', str(data),
            '--output-dir', str(out), '--device', 'cpu', '--batch-size', '16',
            '--valid-fraction', '.25', '--atom-encoder-hidden', '8',
            '--atom-encoder-output-dim', '8', '--mol-attention-heads', '2',
            '--classifier-hidden', '8', '--atom-force-head-hidden', '8', '--dropout', '0']
    monkeypatch.setattr(sys, 'argv', args + ['--epochs', '1', '--embedding-dim', str(dim)])
    training.main()
    before = torch.load(out / 'last_checkpoint.pt', weights_only=False)
    assert before['model_config']['backbone_dim'] == dim
    assert before['original_dim'] == 96

    def no_fit(*args, **kwargs):
        raise AssertionError('PCA refitted during resume')

    monkeypatch.setattr(training, 'make_pca', no_fit)
    monkeypatch.setattr(sys, 'argv', args + ['--epochs', '2', '--resume', str(out / 'last_checkpoint.pt')])
    training.main()
    after = torch.load(out / 'last_checkpoint.pt', weights_only=False)
    for key in ('pca.mean', 'pca.components'):
        torch.testing.assert_close(before['model_state_dict'][key], after['model_state_dict'][key])
    monkeypatch.setattr(sys, 'argv', args + ['--resume', str(out / 'last_checkpoint.pt'),
                                          '--embedding-dim', str(dim + 1)])
    with pytest.raises(ValueError, match='unchanged PCA dimension'):
        training.main()
    pred = tmp_path / 'predictions'
    monkeypatch.setattr(sys, 'argv', ['infer', '--model', str(backbone),
        '--checkpoint', str(out / 'best_regressor.pt'), '--test-xyz', str(data),
        '--output-dir', str(pred), '--device', 'cpu'])
    inference.main()
    with (pred / 'predictions_structure_regression.csv').open() as f:
        assert len(list(csv.DictReader(f))) == 2
    with (pred / 'predictions_atom_regression.csv').open() as f:
        assert len(list(csv.DictReader(f))) == 6
