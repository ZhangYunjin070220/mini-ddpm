from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_pil_image

import src.data as data_module
from src.data import (
    build_mnist_transform,
    create_data_loader,
    get_mnist_dataloaders,
)


def test_transform_pads_normalizes_and_uses_expected_dtype() -> None:
    image = build_mnist_transform()(to_pil_image(torch.zeros(28, 28)))

    assert image.shape == (1, 32, 32)
    assert image.dtype == torch.float32
    assert torch.equal(image[0, 0, :], torch.zeros(32))
    assert torch.equal(image[0, :, 0], torch.zeros(32))
    assert torch.allclose(image[0, 2:30, 2:30], -torch.ones(28, 28))


def test_data_loader_is_seeded_and_cpu_compatible() -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(20).float().unsqueeze(1))

    def collect_order(seed: int) -> list[int]:
        loader = create_data_loader(
            dataset,
            batch_size=4,
            num_workers=0,
            seed=seed,
            shuffle=True,
        )
        return torch.cat([features for features, in loader]).flatten().int().tolist()

    first = collect_order(123)
    second = collect_order(123)

    assert first == second
    assert sorted(first) == list(range(20))


def test_data_loader_worker_process_runs_on_cpu() -> None:
    dataset = torch.utils.data.TensorDataset(torch.arange(8).float().unsqueeze(1))
    loader = create_data_loader(
        dataset,
        batch_size=2,
        num_workers=1,
        seed=11,
        shuffle=False,
    )

    loaded = torch.cat([features for features, in loader]).flatten()

    assert torch.equal(loaded, torch.arange(8).float())


def test_get_mnist_dataloaders_builds_train_and_test_splits(
    monkeypatch,
) -> None:
    calls: list[tuple[str, bool]] = []

    class FakeDataset(Dataset):
        def __init__(self, train: bool) -> None:
            self.train = train
            self.length = 8 if train else 4

        def __len__(self) -> int:
            return self.length

        def __getitem__(self, index: int):
            value = float(index) if self.train else -float(index)
            return torch.tensor([value]), index

    class FakeMNIST(FakeDataset):
        def __init__(self, root: str, train: bool, download: bool, transform) -> None:
            super().__init__(train)
            calls.append((root, download))

    monkeypatch.setattr(data_module.datasets, "MNIST", FakeMNIST)
    train_loader, test_loader = get_mnist_dataloaders(
        data_dir=Path("unused-test-data"),
        batch_size=4,
        num_workers=0,
        seed=7,
    )

    assert len(train_loader.dataset) == 8
    assert len(test_loader.dataset) == 4
    assert calls == [
        (str(Path("unused-test-data").resolve()), True),
        (str(Path("unused-test-data").resolve()), True),
    ]
