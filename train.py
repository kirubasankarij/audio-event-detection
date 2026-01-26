import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from data_loader import ESC50Dataset, train_idx, val_idx
from model import AudioCNN
from sklearn.metrics import accuracy_score
import numpy as np

device = torch.device('cpu')

train_ds = torch.utils.data.Subset(ESC50Dataset(), train_idx)
val_ds = torch.utils.data.Subset(ESC50Dataset(), val_idx)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

model = AudioCNN(num_classes=3).to(device)
opt = Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()

print("🚀 Training 3-class model (dog / glass / other)...")
for epoch in range(40):  # more epochs
    model.train()
    total_loss = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        opt.step()
        total_loss += loss.item()
    
    model.eval()
    accs = []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)
            accs.append(accuracy_score(y.cpu().numpy(), pred.cpu().numpy()))
    
    print(f"Epoch {epoch+1}/20 Loss:{total_loss/len(train_loader):.3f} ValAcc:{np.mean(accs):.3f}")

torch.save(model.state_dict(), 'model_3class.pth')
print("✅ Saved model_3class.pth")
