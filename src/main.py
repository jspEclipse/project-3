# DATASET SETUP — run this cell once.
# Output variables: train_dataset, val_dataset, test_dataset,
# train_loader, val_loader, test_loader, CLASS_NAMES, NUM_CLASSES, DEVICE.

import random
import shutil
import tarfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import copy
import time

from torchinfo import summary
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import matplotlib.pyplot as plt

SEED = 353
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_ROOT = Path("/content/project3_data") if Path("/content").exists() else Path("project3_data")
DATA_ROOT.mkdir(parents=True, exist_ok=True)
ARCHIVE_URL = "https://github.com/bazylhorsey/gtsrb/archive/refs/tags/0.0.0.tar.gz"
MODEL_OUT = Path("models/full_resnet50.pt")

ORIGINAL_CLASSES = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]
CLASS_NAMES = [
    "Speed 30", "Speed 50", "Speed 60", "Speed 70", "Speed 80",
    "Speed 100", "Speed 120", "No passing", "No passing (trucks)",
    "Priority at next intersection", "Priority road", "Yield",
]
LABEL_MAP = {original: new for new, original in enumerate(ORIGINAL_CLASSES)}
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 64
BATCH_SIZE = 64

def prepare_images():
    output = DATA_ROOT / "selected_gtsrb"
    if (output / "complete.txt").exists():
        return output
    output.mkdir(parents=True, exist_ok=True)
    archive = DATA_ROOT / "gtsrb_archive.tar.gz"
    if not archive.exists():
        print("Downloading GTSRB (~600 MB on first run)...")
        partial = DATA_ROOT / "gtsrb_archive.partial"
        urllib.request.urlretrieve(ARCHIVE_URL, partial)
        partial.replace(archive)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if (len(parts) != 4 or parts[1] != "Train" or not member.isfile()
                    or not parts[2].isdigit() or int(parts[2]) not in LABEL_MAP
                    or Path(parts[3]).suffix.lower() != ".png"):
                continue
            destination = output / parts[2] / parts[3]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    (output / "complete.txt").write_text("complete\n")
    return output

class SignDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = list(samples)
        self.transform = transform
        self.targets = [LABEL_MAP[label] for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, original_label = self.samples[i]
        with Image.open(path) as image:
            image = image.convert("RGB")
        
        return self.transform(image), LABEL_MAP[original_label]

class HistDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = list(samples)
        self.transform = transform
        self.targets = [LABEL_MAP[label] for _, label in self.samples]

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, i):
        path, original_label = self.samples[i]
        with Image.open(path) as image:
            image = image.convert("RGB")
        
        arr = np.array(image)

        histogram = []
        for channel in range(3):
            hist, _ = np.histogram(arr[:, :, channel], bins=16, range=(0, 256))
            histogram.append(hist)
        feature_vector = np.concatenate(histogram).astype(np.float32)
        
        feature_vector /= feature_vector.sum()

        return feature_vector, LABEL_MAP[original_label]

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

# Group consecutive images of the same physical sign together. This prevents
# near-duplicate frames from being split across training and evaluation.
groups = defaultdict(lambda: defaultdict(list))
image_folder = prepare_images()
for original_label in ORIGINAL_CLASSES:
    for path in sorted((image_folder / str(original_label)).glob("*.png")):
        fields = path.stem.split("_")  # class_track_frame.png
        if len(fields) != 3 or not all(s.isdigit() for s in fields):
            raise ValueError(f"Unexpected filename: {path.name}")
        groups[original_label][fields[1]].append((path, original_label))

split_samples = {"train": [], "val": [], "test": []}
for original_label in ORIGINAL_CLASSES:
    tracks = sorted(groups[original_label])
    if len(tracks) < 20:
        raise RuntimeError(f"Not enough sign tracks in class {original_label}")
    selected = random.Random(SEED + original_label).sample(tracks, 20)
    for split, chosen in (("train", selected[:14]), # 50%: 7, 21.4%: 3
                          ("val", selected[14:17]),
                          ("test", selected[17:20])):
        for track in chosen:
            split_samples[split].extend(groups[original_label][track])

train_dataset = SignDataset(split_samples["train"], image_transform) # use HistDataset to get histogram instead
val_dataset = SignDataset(split_samples["val"], image_transform)
test_dataset = SignDataset(split_samples["test"], image_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print("Device:", DEVICE)
print("Classes:", NUM_CLASSES)
print("Train / validation / test:", len(train_dataset), len(val_dataset), len(test_dataset))
#print("Input tensor shape:", tuple(train_dataset[0][0].shape))


def make_resnet(fine_tune=False, cpu=False):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    if fine_tune:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    return model.to(DEVICE if not cpu else "cpu")

def train_model(model, epochs=10, learning_rate=1e-3,
                training_loader=train_loader, validation_loader=val_loader):
    t1 = time.time()
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_weights = None

    for epoch in range(epochs):
        model.train()
        # Frozen BatchNorm layers must also keep their running statistics fixed.
        for layer in model.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                if not any(p.requires_grad for p in layer.parameters()):
                    layer.eval()

        correct, total = 0, 0
        for images, labels in training_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            scores = model(images)
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()
            correct += (scores.argmax(1) == labels).sum().item()
            total += len(labels)
        train_accuracy = correct / total

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in validation_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                scores = model(images)
                correct += (scores.argmax(1) == labels).sum().item()
                total += len(labels)
        val_accuracy = correct / total
        print(f"Epoch {epoch + 1:2d}: train={train_accuracy:.3f}, val={val_accuracy:.3f}")

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = copy.deepcopy(model.state_dict())
    t2 = time.time()
    model.load_state_dict(best_weights)
    print(f"Best validation accuracy: {best_accuracy:.3f}")
    print(model)
    print("Time=%s" % (t2-t1))
    torch.save(model.state_dict(), MODEL_OUT)
    return model


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Flatten()
        self.hidden1 = nn.Linear(3*64*64, 256)
        self.activate1 = nn.ReLU()
        self.hidden2 = nn.Linear(256, 128)
        self.activate2 = nn.ReLU()
        self.classify = nn.Linear(128, 12)

    def forward(self, input):
        flatten = self.input(input);
        hid1 = self.hidden1(flatten);
        act1 = self.activate1(hid1);
        hid2 = self.hidden2(act1);
        act2 = self.activate2(hid2);
        out1 = self.classify(act2);
        return out1;

class Hist_MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Flatten()
        self.hidden1 = nn.Linear(48, 256)
        self.hidden2 = nn.Linear(256, 128)
        self.classify = nn.Linear(128, 12)
        self.activate = nn.ReLU()
    
    def forward(self, input):
        flatten = self.input(input);
        hid1 = self.hidden1(flatten);
        act1 = self.activate(hid1);
        hid2 = self.hidden2(act1)
        act2 = self.activate(hid2);
        out = self.classify(act2)
        return out



class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,16,3, padding=1)
        self.conv2 = nn.Conv2d(16,32,3, padding=1)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.classify = nn.Linear(16*16*32, 12)
    
    def forward(self, input):
        c1 = self.relu(self.conv1(input));
        p_c1 = self.pool(c1);
        c2 = self.relu(self.conv2(p_c1))
        p_c2 = self.pool(c2);
        out = self.classify(torch.flatten(p_c2, start_dim=1));
        return out;
        

class CNN_CHAN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,16,3, padding=1)
        self.conv2 = nn.Conv2d(16,64,3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.classify = nn.Linear(16*16*64, 12)
    
    def forward(self, input):
        c1 = self.relu(self.conv1(input));
        p_c1 = self.pool(c1);
        c2 = self.relu(self.conv2(p_c1))
        p_c2 = self.pool(c2);
        out = self.classify(torch.flatten(p_c2, start_dim=1));
        return out;

class CNN_DEEP(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,16,3, padding=1)
        self.conv2 = nn.Conv2d(16,32,3, padding=1)
        self.conv3 = nn.Conv2d(32,64,3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.classify = nn.Linear(16*16*64, 12)
    
    def forward(self, input):
        c1 = self.relu(self.conv1(input));
        p_c1 = self.pool(c1);
        c2 = self.relu(self.conv2(p_c1))
        p_c2 = self.pool(c2);
        c3 = self.relu(self.conv3(p_c2))
        out = self.classify(torch.flatten(c3, start_dim=1));
        return out;


# mlp = MLP();
# hist_mlp = Hist_MLP();
# cnn = CNN();
# chan_cnn = CNN_CHAN();
# deep_cnn = CNN_DEEP();
# resnet = make_resnet(fine_tune=False)
# full_resnet = models.resnet18(weights = models.ResNet18_Weights.DEFAULT)
# full_resnet50 = models.resnet50(weights = models.ResNet50_Weights.DEFAULT)
# tune_res = make_resnet(fine_tune=True)
# summary(fine_res, input_size=(BATCH_SIZE, 3, 64, 64))
# train_model(full_resnet50);

