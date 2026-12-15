"""Dataset loading, deterministic sharding, and batch sampling.

Two datasets:
  medmnist6  six MedMNIST modalities, one per hospital site (the medical setup)
  cifar10    CIFAR-10, the benchmark the system was first built and tuned on

Images stay as uint8 in memory and are normalized per batch. Loading needs only
numpy and torch, not torchvision or the medmnist package.
"""

import hashlib
import pickle
import shutil
import tarfile
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"
TRAIN_BATCHES = tuple(f"data_batch_{i}" for i in range(1, 6))
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


# MedMNIST v3 (28x28), https://medmnist.com. One modality per hospital site. Each site keeps its
# own label range in a shared 41-way output layer: (file, site name, classes, MD5).
MEDMNIST_URL = "https://zenodo.org/records/10519652/files/{name}.npz?download=1"
MEDMNIST_SITES = (
    ("pathmnist", "pathology", 9, "a8b06965200029087d5bd730944a56c1"),
    ("dermamnist", "dermatoscopy", 7, "0744692d530f8e62ec473284d019b0c7"),
    ("bloodmnist", "blood-cells", 8, "7053d0359d879ad8a5505303e11de1dc"),
    ("octmnist", "retinal-oct", 4, "c68d92d5b585d8d81f7112f81e2d0842"),
    ("pneumoniamnist", "chest-xray", 2, "28209eda62fecd6e6a2d98b1501bb15f"),
    ("organamnist", "abdominal-ct", 11, "68e3f8846a6bd62f0c9bf841c0d9eacc"),
)
# Per-channel statistics of the merged six-site training set (28x28 pixels, before padding).
MEDMNIST_MEAN = torch.tensor([0.4834, 0.3944, 0.4602]).view(1, 3, 1, 1)
MEDMNIST_STD = torch.tensor([0.3200, 0.2691, 0.3000]).view(1, 3, 1, 1)

DATASETS = ("medmnist6", "cifar10")
NUM_CLASSES = {"cifar10": 10, "medmnist6": sum(site[2] for site in MEDMNIST_SITES)}


class Dataset:
    """Images as uint8 (N, 3, 32, 32) and labels as int64 (N,).

    mean/std normalize each batch, and hflip says whether horizontal flips are a safe
    augmentation (they are not for abdominal CT, which has left/right organ labels).

    Multi-site data also carries:
      groups       int64 (N,), the site of each image
      group_names  site names, indexed by site id
      class_mask   bool (num_sites, num_classes), the classes each site can predict
    """

    def __init__(self, images, labels, num_classes=10, mean=MEAN, std=STD, hflip=True,
                 groups=None, group_names=None, class_mask=None):
        self.images = images
        self.labels = labels
        self.num_classes = num_classes
        self.mean, self.std, self.hflip = mean, std, hflip
        self.groups, self.group_names, self.class_mask = groups, group_names, class_mask

    def __len__(self):
        return len(self.labels)

    def subset(self, indices):
        indices = torch.as_tensor(indices, dtype=torch.long)
        groups = None if self.groups is None else self.groups[indices]
        return Dataset(self.images[indices], self.labels[indices], self.num_classes, self.mean,
                       self.std, self.hflip, groups, self.group_names, self.class_mask)

    def site(self, name_or_id):
        """The images of one site."""
        site_id = name_or_id if isinstance(name_or_id, int) else self.site_id(name_or_id)
        return self.subset(torch.nonzero(self.groups == site_id).view(-1))

    def site_id(self, name):
        """Site id from its name (e.g. chest-xray) or, for medmnist6, its file (e.g. pneumoniamnist)."""
        names = list(self.group_names or [])
        if name in names:
            return names.index(name)
        files = [site[0] for site in MEDMNIST_SITES]
        if names == [site[1] for site in MEDMNIST_SITES] and name in files:
            return files.index(name)
        raise ValueError(f"unknown site {name!r}; sites are {names}")

    def label_mask(self, indices):
        """bool (len(indices), num_classes) of the classes each image's site can predict, or None."""
        if self.class_mask is None:
            return None
        return self.class_mask[self.groups[indices]]


def _md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_cifar10(root="data"):
    root = Path(root)
    folder = root / "cifar-10-batches-py"
    if folder.exists():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"Downloading CIFAR-10 to {archive} ...")
        urllib.request.urlretrieve(CIFAR_URL, archive)
    if _md5(archive) != CIFAR_MD5:
        archive.unlink()
        raise RuntimeError("CIFAR-10 archive checksum mismatch; deleted it, try again")
    # Copy only the known batch files. The packaged Python 3.11 on the worker
    # image does not support tarfile's extraction filter.
    with TemporaryDirectory(dir=root) as staging, tarfile.open(archive) as tar:
        staged_folder = Path(staging) / folder.name
        staged_folder.mkdir()
        for name in (*TRAIN_BATCHES, "test_batch"):
            member = tar.getmember(f"{folder.name}/{name}")
            if not member.isfile():
                raise RuntimeError(f"CIFAR-10 batch is not a regular file: {name}")
            with tar.extractfile(member) as source, (staged_folder / name).open("wb") as target:
                shutil.copyfileobj(source, target)

        # Publish the cache only after all batches are ready.
        try:
            staged_folder.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
    return folder


def _read_batches(folder, names):
    images, labels = [], []
    for name in names:
        with open(folder / name, "rb") as handle:
            # Official CIFAR-10 python format is pickled; the archive was MD5-verified above.
            batch = pickle.load(handle, encoding="bytes")
        images.append(batch[b"data"])
        labels.extend(batch[b"labels"])
    images = np.concatenate(images).reshape(-1, 3, 32, 32)
    return Dataset(torch.from_numpy(images), torch.tensor(labels, dtype=torch.long))


def load_cifar10(root="data"):
    folder = download_cifar10(root)
    train = _read_batches(folder, TRAIN_BATCHES)
    test = _read_batches(folder, ["test_batch"])
    return train, test


def _md5_checked_download(url, target, md5):
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {target.name} ...")
    urllib.request.urlretrieve(url, partial)
    if _md5(partial) != md5:
        partial.unlink()
        raise RuntimeError(f"{target.name} checksum mismatch; deleted it, try again")
    partial.rename(target)
    return target


def _medmnist_split(arrays, split, offset):
    images = arrays[f"{split}_images"]
    if images.ndim == 3:                      # grayscale: copy into three channels
        images = np.repeat(images[:, None], 3, axis=1)
    else:
        images = images.transpose(0, 3, 1, 2)
    images = np.pad(images, ((0, 0), (0, 0), (2, 2), (2, 2)))   # 28x28 -> 32x32, same CNN as CIFAR-10
    labels = arrays[f"{split}_labels"].reshape(-1).astype(np.int64) + offset
    return images, labels


def load_medmnist6(root="data"):
    """Six MedMNIST modalities merged into one dataset, with the site of every image.

    About 360 MB to download and 0.85 GB in memory. The test set is shuffled once with a
    fixed seed so a partial evaluation (eval_limit) still covers every site.
    """
    num_classes = NUM_CLASSES["medmnist6"]
    parts = {"train": ([], [], []), "test": ([], [], [])}
    class_mask = torch.zeros(len(MEDMNIST_SITES), num_classes, dtype=torch.bool)
    offset = 0
    for site_id, (name, _, classes, md5) in enumerate(MEDMNIST_SITES):
        path = _md5_checked_download(MEDMNIST_URL.format(name=name), Path(root) / "medmnist" / f"{name}.npz", md5)
        with np.load(path) as arrays:
            for split, (images, labels, groups) in parts.items():
                x, y = _medmnist_split(arrays, split, offset)
                images.append(x)
                labels.append(y)
                groups.append(np.full(len(y), site_id, dtype=np.int64))
        class_mask[site_id, offset:offset + classes] = True
        offset += classes

    names = [site[1] for site in MEDMNIST_SITES]
    out = []
    for split, (images, labels, groups) in parts.items():
        images, labels, groups = (np.concatenate(a) for a in (images, labels, groups))
        if split == "test":
            order = np.random.default_rng(0).permutation(len(labels))
            images, labels, groups = images[order], labels[order], groups[order]
        out.append(Dataset(torch.from_numpy(np.ascontiguousarray(images)), torch.from_numpy(labels),
                           num_classes, MEDMNIST_MEAN, MEDMNIST_STD, hflip=False,
                           groups=torch.from_numpy(groups), group_names=names, class_mask=class_mask))
    return tuple(out)


def load_dataset(name="medmnist6", root="data"):
    """(train, test) for one of DATASETS."""
    if name == "cifar10":
        return load_cifar10(root)
    if name == "medmnist6":
        return load_medmnist6(root)
    raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")


def synthetic_dataset(n=512, seed=0, num_classes=10):
    """Tiny learnable fake dataset for tests: the label sets the brightness of one channel."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, num_classes, (n,), generator=generator)
    images = torch.randint(0, 60, (n, 3, 32, 32), generator=generator, dtype=torch.uint8)
    images[:, labels % 3] = 0
    images[torch.arange(n), labels % 3] += (labels * 20).to(torch.uint8).view(-1, 1, 1)
    return Dataset(images, labels)


def synthetic_sites(n=512, seed=0, sites=3, classes_per_site=2):
    """Tiny multi-site version of synthetic_dataset: each site has its own label range."""
    base = synthetic_dataset(n, seed, num_classes=sites * classes_per_site)
    groups = base.labels // classes_per_site
    class_mask = torch.zeros(sites, sites * classes_per_site, dtype=torch.bool)
    for site in range(sites):
        class_mask[site, site * classes_per_site:(site + 1) * classes_per_site] = True
    return Dataset(base.images, base.labels, sites * classes_per_site, hflip=False, groups=groups,
                   group_names=[f"site{i}" for i in range(sites)], class_mask=class_mask)


def shard_indices(labels, num_shards, seed=0, mode="iid", alpha=0.5, groups=None):
    """Split example indices into disjoint shards, one per worker.

    iid:       shuffle and deal out evenly.
    dirichlet: non-IID; each class is split across shards with Dirichlet(alpha)
               proportions. Smaller alpha means more skew.
    site:      each worker is a hospital that holds whole sites (`groups`): site g goes to
               shard g % num_shards. With as many shards as sites, one site per worker.
    The same (labels, num_shards, seed, mode, alpha, groups) always gives the same shards.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    if mode == "site":
        if groups is None:
            raise ValueError("site sharding needs a dataset with sites (e.g. medmnist6)")
        groups = np.asarray(groups)
        num_sites = int(groups.max()) + 1
        if num_shards > num_sites:
            raise ValueError(f"site sharding: {num_shards} shards but only {num_sites} sites")
        return [np.flatnonzero(groups % num_shards == shard) for shard in range(num_shards)]
    if mode == "iid":
        order = rng.permutation(len(labels))
        return [np.sort(part) for part in np.array_split(order, num_shards)]
    if mode != "dirichlet":
        raise ValueError(f"unknown shard mode {mode!r}")
    shards = [[] for _ in range(num_shards)]
    for cls in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == cls))
        proportions = rng.dirichlet(np.full(num_shards, alpha))
        cuts = (np.cumsum(proportions)[:-1] * len(members)).astype(int)
        for shard, part in zip(shards, np.split(members, cuts)):
            shard.extend(part.tolist())
    return [np.sort(np.array(shard, dtype=np.int64)) for shard in shards]


def make_shards(dataset, num_shards, seed=0, mode="iid", alpha=0.5):
    """shard_indices for a Dataset, passing its sites along."""
    groups = None if dataset.groups is None else dataset.groups.numpy()
    return shard_indices(dataset.labels.numpy(), num_shards, seed, mode, alpha, groups)


def to_float(images, mean=MEAN, std=STD):
    return (images.float() / 255.0 - mean) / std


def augment(batch, generator, hflip=True):
    """Random horizontal flip (if hflip) plus random 4-pixel-padded crop (one shift per batch)."""
    if hflip:
        flip = torch.rand(batch.shape[0], generator=generator) < 0.5
        batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(3), batch)
    dx, dy = torch.randint(-4, 5, (2,), generator=generator).tolist()
    padded = torch.nn.functional.pad(batch, (4, 4, 4, 4))
    return padded[:, :, 4 + dy:36 + dy, 4 + dx:36 + dx]


def batch_stream(dataset, batch_size, generator, train=True):
    """Endless stream of (x, y, mask) batches, reshuffled each pass, driven by `generator`.

    mask is dataset.label_mask(idx): None for single-task data like CIFAR-10.
    """
    while True:
        order = torch.randperm(len(dataset), generator=generator)
        for start in range(0, len(order) - batch_size + 1, batch_size):
            idx = order[start:start + batch_size]
            x = to_float(dataset.images[idx], dataset.mean, dataset.std)
            if train:
                x = augment(x, generator, dataset.hflip)
            yield x, dataset.labels[idx], dataset.label_mask(idx)
