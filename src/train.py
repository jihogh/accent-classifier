import torch
import torch.nn as nn
from dataset import get_dataloaders
from model import AccentClassifier
from pathlib import Path
from collections import Counter
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, val_loader, test_loader, label_map = get_dataloaders(batch_size=8, num_workers=4)

model = AccentClassifier(num_classes=len(label_map)).to(device)

class_counts = Counter(train_loader.dataset.df["label"].tolist())
weights = [1.0 / class_counts[i] for i in range(len(label_map))]
weights = torch.tensor(weights, dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

num_epochs = 20

best_val_acc = 0
patience = 3
epochs_without_improvement = 0

Path("checkpoints").mkdir(exist_ok=True)

for epoch in range(num_epochs):
    # training
    model.train()
    total_loss = 0
    for batch in train_loader:
        x, labels = batch
        x = x.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()

    # validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            x, labels = batch
            x = x.to(device)
            labels = labels.to(device)
            
            output = model(x)
            predicted = output.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    val_acc = correct / total
    print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")
    
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "checkpoints/best_model.pt")
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement > patience:
            break
        