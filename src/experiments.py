import random
from pathlib import Path
from main import MLP, CNN, DEVICE, make_resnet, split_samples, image_transform, HistDataset, Hist_MLP, SignDataset, CNN_CHAN, CNN_DEEP
import csv
import base64

import torch
from sklearn.metrics import confusion_matrix
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import numpy as np
import matplotlib.pyplot as plt

SEED = 353
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device

# part 1
# MODEL_PATH = [Path("models/mlp.pt"), Path("models/scratch.pt"), Path("models/van_res.pt"), Path("models/tune_res.pt")]
# part 2 part 1
#MODEL_PATH = [Path("models/scratch_chan.pt"), Path("models/scratch.pt"), Path("models/scratch_deep.pt")]
MODEL_PATH = [Path("models/hist_mlp.pt")]
ORIGINAL_CLASSES = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]
CLASS_NAMES = [
    "Speed 30", "Speed 50", "Speed 60", "Speed 70", "Speed 80",
    "Speed 100", "Speed 120", "No passing", "No passing (trucks)",
    "Priority at next intersection", "Priority road", "Yield",
]

# mlp = MLP();
mlp_hist = Hist_MLP()
#cnn = CNN();
#deep_cnn = CNN_DEEP();
#chan_cnn = CNN_CHAN();
# vanilla = make_resnet(fine_tune=False, cpu=True);
# tuned = make_resnet(fine_tune=True, cpu=True);

correct_class = []
mlp_hist_class = []
# mlp_class = []
# cnn_class = []
# chan_class = []
# deep_class = []
# vanilla_class = []
# tuned_class = []

#mlp.load_state_dict(torch.load(MODEL_PATH[0], weights_only=True))
mlp_hist.load_state_dict(torch.load(MODEL_PATH[0], weights_only=True))

# cnn.load_state_dict(torch.load(MODEL_PATH[1], weights_only=True))
# chan_cnn.state_dict(torch.load(MODEL_PATH[0], weights_only=True))
# deep_cnn.load_state_dict(torch.load(MODEL_PATH[2], weights_only=True))
# vanilla.load_state_dict(torch.load(MODEL_PATH[2], weights_only=True))
# tuned.load_state_dict(torch.load(MODEL_PATH[3], weights_only=True))

#mlp.eval()
mlp_hist.eval()
# cnn.eval()
# chan_cnn.eval()
# deep_cnn.eval()
# vanilla.eval()
# tuned.eval()

def image_classify(model, i, model_name, model_class) -> dict:
    rng = np.random.default_rng(SEED)
    
    print(split_samples["test"][i])
    img_data = HistDataset([split_samples["test"][i]], image_transform)

    img = np.asarray(Image.open(split_samples["test"][i][0]))
    img_loader = DataLoader(img_data)
    
   

    #plt.imshow(img);
    output = None
    with torch.no_grad():
        for images, labels in img_loader:
            scores = model(images)
            guess = scores.argmax(1)
            output = {
                "Image": "data:image/png;base64," + base64.b64encode(split_samples["test"][i][0].read_bytes()).decode("utf-8"),
                "Answer": CLASS_NAMES[labels[0]] + ": " + str(labels[0].item()),
                "Guess": CLASS_NAMES[guess[0]] + ": " + str(guess[0].item()),
                "isCorrect": (labels[0] == guess[0]),
                "Scores": scores,
                "Model": model_name,
            }
            if len(correct_class)-1 != i:
                correct_class.append(labels[0].item())
            model_class.append(guess[0].item())
            #print(CLASS_NAMES[guess])
            #print(CLASS_NAMES[labels])

    #plt.show()
    return output


    # img_tensor = test_dataset.__getitem__(1)[0]
    # img = transforms.functional.to_pil_image(img_tensor)
    # fig, axes = plt.subplots(1, 4, figsize=(12, 9))
    # candidates = [i for i, label in enumerate(test_dataset.targets) if label == class_id]
    # # sample = rng.choice(candidates, size=min(60, len(candidates)), replace=False)
    # # brightness = []
    # # for position in sample:
    # #     path, _ = test_dataset.samples[int(position)]
    # #     with Image.open(path) as image:
    # #         rgb = np.asarray(image.convert("RGB").resize((32,32)), dtype=np.float32) / 255
    # #     brightness.append((rgb * np.array([0.2126, 0.7152, 0.0722])).sum(axis=2).mean())
    # #     mid = np.median(brightness)
    # #     chosen = int(sample[np.argmin(np.abs(np.array(brightness) - mid))])
    # #     image, label = test_dataset[chosen]
    # #     axes[0].imshow((image * std + mean).clamp(0, 1).permute(1, 2, 0))
    # #     axes[0].set_title(f"{label}: {CLASS_NAMES[label]} {output}", fontsize=10)
    # #     axes[0].axis("off")
    # with torch.no_grad():
    #     output = model(img_tensor)
    # print(output)
    # axes[0].imshow(img)
    # plt.tight_layout()
    # plt.show()
    # # brightness = []
    # # for position in sample:
    # #     path, _ = train_dataset.samples[int(position)]
    # #     with

# def prof_func():
#     rng = np.random.default_rng(SEED)
#     mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
#     std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
#     fig, axes = plt.subplots(3, 4, figsize=(12, 9))
#     for class_id, ax in enumerate(axes.flat):
#         candidates = [i for i, label in enumerate(train_dataset.targets) if label == class_id]
#         sample = rng.choice(candidates, size=min(60, len(candidates)), replace=False)
#         brightness = []
#         for position in sample:
#             path, _ = train_dataset.samples[int(position)]
#             with Image.open(path) as image:
#                 rgb = np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32) / 255
#             brightness.append((rgb * np.array([0.2126, 0.7152, 0.0722])).sum(axis=2).mean())
#         mid = np.median(brightness)
#         chosen = int(sample[np.argmin(np.abs(np.array(brightness) - mid))])
#         image, label = train_dataset[chosen]
#         ax.imshow((image * std + mean).clamp(0, 1).permute(1, 2, 0))
#         ax.set_title(f"{label}: {CLASS_NAMES[label]}", fontsize=10)
#         ax.axis("off")
#     plt.tight_layout()
#     plt.show()


#train_features, train_labels = test_dataset
#print()

# print(image_classify(vanilla,0 , "vanilla"))
def populate_csv():
    output = []
    for i in range(len(split_samples["test"])):
        # output.append(image_classify(mlp, i, "mlp", mlp_class))
        output.append(image_classify(mlp_hist, i, "mlp_hist", mlp_hist_class))
        # output.append(image_classify(cnn, i, "cnn", cnn_class))
        # output.append(image_classify(vanilla, i, "vanilla", vanilla_class))
        # output.append(image_classify(tuned, i, "tuned", tuned_class))
        # output.append(image_classify(chan_cnn, i, "channel+ increase", chan_class))
        # output.append(image_classify(deep_cnn, i, "deeper convolution", deep_class))
    return output


fields = ["Image", "Answer", "Guess", "isCorrect", "Scores", "Model"]
filename = "results2.csv"
result_dict = populate_csv();

# with open(filename, 'w') as csvfile:
#     writer = csv.DictWriter(csvfile, fieldnames = fields)
#     writer.writeheader()
#     writer.writerows(result_dict)


# mlp_confusion = confusion_matrix(correct_class, mlp_class)
mlp_hist_confusion = confusion_matrix(correct_class, mlp_hist_class)
# cnn_confusion = confusion_matrix(correct_class, cnn_class)
# chan_confusion = confusion_matrix(correct_class, chan_class)
# deep_confusion = confusion_matrix(correct_class, deep_class)
# vanilla_confusion = confusion_matrix(correct_class, vanilla_class)
# tuned_confusion = confusion_matrix(correct_class, tuned_class)

# print(mlp_confusion)
print(mlp_hist_confusion)
# print(cnn_confusion)
# print(chan_confusion)
# print(deep_confusion)
# print(vanilla_confusion)
# print(tuned_confusion)
#img = transforms.functional.to_pil_image(train_features[0])
#img.show()

#print(train_labels[0])