import torch
import torch.nn as nn
from dataset import get_dataloaders
from model import AccentClassifier
from sklearn.metrics import f1_score, confusion_matrix
import matplotlib.pyplot as plt
from pathlib import Path

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, label_map = get_dataloaders(batch_size=8, num_workers=4)

model = AccentClassifier(num_classes=len(label_map)).to(device)
model.load_state_dict(torch.load("checkpoints/best_model.pt", map_location=device))

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        x, labels = batch
        x = x.to(device)
        labels = labels.to(device)
        
        output = model(x)
        predicted = output.argmax(dim=1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
f1 = f1_score(all_labels, all_preds, average="macro")

print(f"Test Accuracy: {accuracy:.4f}")
print(f"Macro F1: {f1:.4f}")

Path("results").mkdir(exist_ok=True)

class_names = [name for name, idx in sorted(label_map.items(), key=lambda x: x[1])]

cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.colorbar(im)

ax.set_xticks(range(len(class_names)))
ax.set_yticks(range(len(class_names)))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)

ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Accent Classifier Confusion Matrix")

plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)
print("Saved confusion matrix to results/confusion_matrix.png")