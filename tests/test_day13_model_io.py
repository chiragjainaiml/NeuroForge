import pytest
import torch
from torch import nn

from training.model_io import (
    ModelManager, load_model, predict, predict_batches, save_model
)


def make_model():
    torch.manual_seed(13)
    return nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))


def test_save_and_load_preserves_predictions(tmp_path):
    model = make_model().eval()
    sample = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    before = predict(model, sample)
    path = tmp_path / "nested" / "model.pt"
    save_model(model, path, {"purpose": "day13"})
    restored, metadata = load_model(make_model(), path, return_metadata=True)
    after = predict(restored, sample)
    torch.testing.assert_close(before, after)
    assert metadata == {"purpose": "day13"}
    assert not restored.training


def test_save_creates_parent_directory(tmp_path):
    path = tmp_path / "new" / "folder" / "model.pt"
    save_model(make_model(), path)
    assert path.is_file()


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(make_model(), tmp_path / "missing.pt")


def test_load_rejects_wrong_model_architecture(tmp_path):
    save_model(make_model(), tmp_path / "model.pt")
    wrong = nn.Linear(2, 1)
    with pytest.raises(RuntimeError):
        load_model(wrong, tmp_path / "model.pt")


def test_metadata_must_be_dictionary(tmp_path):
    with pytest.raises(TypeError, match="metadata"):
        save_model(make_model(), tmp_path / "model.pt", metadata="bad")


def test_predict_accepts_python_list():
    output = predict(make_model(), [[1.0, 2.0]])
    assert output.shape == (1, 1)
    assert output.device.type == "cpu"


def test_predict_accepts_tensor_and_is_detached():
    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    output = predict(make_model(), x)
    assert not output.requires_grad


def test_predict_empty_input_rejected():
    with pytest.raises(ValueError, match="empty"):
        predict(make_model(), torch.empty(0, 2))


def test_predict_preserves_training_mode():
    model = make_model().train()
    predict(model, [[1.0, 2.0]])
    assert model.training


def test_predict_batches_returns_each_batch():
    model = make_model()
    outputs = predict_batches(model, [torch.ones(2, 2), torch.zeros(1, 2)])
    assert [tuple(x.shape) for x in outputs] == [(2, 1), (1, 1)]


def test_predict_batches_accepts_dataloader_style_batches():
    model = make_model()
    outputs = predict_batches(model, [(torch.ones(2, 2), torch.zeros(2, 1))])
    assert len(outputs) == 1
    assert outputs[0].shape == (2, 1)


def test_model_manager_facade(tmp_path):
    path = tmp_path / "facade.pt"
    ModelManager.save(make_model(), path)
    loaded = ModelManager.load(make_model(), path)
    assert ModelManager.predict(loaded, [[0.0, 0.0]]).shape == (1, 1)


def test_load_rejects_invalid_checkpoint(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"not_a_checkpoint": True}, path)
    with pytest.raises(ValueError, match="checkpoint"):
        load_model(make_model(), path)


def test_save_rejects_non_torch_model(tmp_path):
    with pytest.raises(TypeError, match="torch.nn.Module"):
        save_model(object(), tmp_path / "bad.pt")


def test_predict_rejects_non_tensor_output():
    class BadModel(nn.Module):
        def forward(self, x):
            return "not a tensor"
    with pytest.raises(TypeError, match="output"):
        predict(BadModel(), [[1.0]])
