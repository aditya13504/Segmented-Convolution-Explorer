import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
import torch.optim as optim
import numpy as np
import cv2
import copy
from torch.utils.data import TensorDataset, DataLoader
class KernelNet(nn.Module):
    def __init__(self):
        super(KernelNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 16 * 16, 32)
        self.fc2 = nn.Linear(32, 7)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 16 * 16)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def generate_synthetic_data(num_samples=700):
    """
    Generate synthetic data for 7 classes:
    0: blur3, 1: sharpen3, 2: edge3, 3: emboss3, 4: gaussian3, 5: sobel_x, 6: sobel_y
    """
    X = []
    y = []
    
    for i in range(num_samples):
        base = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        cv2.circle(base, (np.random.randint(10, 54), np.random.randint(10, 54)), 10, 255, -1)
        
        label = i % 7
        if label == 0:
            img = cv2.GaussianBlur(base, (7, 7), 2.0)
        elif label == 1:
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            img = cv2.filter2D(base, -1, kernel)
        elif label == 2:
            img = cv2.Canny(base, 100, 200)
        elif label == 3:
            kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]])
            img = cv2.filter2D(base, -1, kernel)
        elif label == 4:
            img = cv2.GaussianBlur(base, (3, 3), 1.0)
        elif label == 5:
            img = cv2.Sobel(base, cv2.CV_64F, 1, 0, ksize=3)
            img = cv2.convertScaleAbs(img)
        else:
            img = cv2.Sobel(base, cv2.CV_64F, 0, 1, ksize=3)
            img = cv2.convertScaleAbs(img)
            
        img = img.astype(np.float32) / 255.0
        X.append(img)
        y.append(label)
        
    X = torch.tensor(np.array(X)).unsqueeze(1)
    y = torch.tensor(np.array(y), dtype=torch.long)
    return X, y

def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0

def train_model(model, loader, epochs=30):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        for inputs, labels in loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

def train_and_prune():
    model = KernelNet()
    X, y = generate_synthetic_data(1400)
    
    train_x, train_y, val_x, val_y = [], [], [], []
    for c in range(7):
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(len(idx))]
        split = int(0.8 * len(idx))
        train_x.append(X[idx[:split]])
        train_y.append(y[idx[:split]])
        val_x.append(X[idx[split:]])
        val_y.append(y[idx[split:]])
        
    train_dataset = TensorDataset(torch.cat(train_x), torch.cat(train_y))
    val_dataset = TensorDataset(torch.cat(val_x), torch.cat(val_y))
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    initial_state_dict = copy.deepcopy(model.state_dict())
    
    train_model(model, train_loader, epochs=30)
    acc_before = evaluate(model, val_loader)
    
    parameters_to_prune = (
        (model.conv1, 'weight'),
        (model.conv2, 'weight'),
        (model.fc1, 'weight'),
        (model.fc2, 'weight'),
    )
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=0.5,
    )
    
    with torch.no_grad():
        for name, module in model.named_modules():
            if hasattr(module, 'weight_orig'):
                module.weight_orig.copy_(initial_state_dict[name + '.weight'])
                
    train_model(model, train_loader, epochs=30)
    acc_after = evaluate(model, val_loader)
    
    for module, name in parameters_to_prune:
        prune.remove(module, name)
        
    model.eval()
    return model, acc_before, acc_after

def predict_kernel(model, image_bgr):
    """
    Given an OpenCV BGR image, predict the kernel.
    Returns: kernel_name, confidence_score
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64)).astype(np.float32) / 255.0
    tensor = torch.tensor(resized).unsqueeze(0).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        
    class_map = {0: 'blur3', 1: 'sharpen3', 2: 'edge3', 3: 'emboss3', 4: 'gaussian3', 5: 'sobel_x', 6: 'sobel_y'}
    return class_map[pred.item()], conf.item()
