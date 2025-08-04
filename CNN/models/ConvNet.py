import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        # 1️⃣ First Conv Layer: Input = 3 channels (RGB), Output = 64 feature maps, Kernel size = 5x5
        self.conv1 = nn.Conv2d(3, 64, 5)
        # ↓ Max pooling with 2x2 kernel and stride 2 → halves width and height
        self.pool = nn.MaxPool2d(2, 2)

        # 2️⃣ Second Conv Layer: Input = 64 channels, Output = 128 feature maps, Kernel size = 5x5
        self.conv2 = nn.Conv2d(64, 128, 5)

        # 3️⃣ Third Conv Layer: Input = 128 channels, Output = 256 feature maps, Kernel size = 5x5
        self.conv3 = nn.Conv2d(128, 256, 5)

        # 4️⃣ Fully connected layer: input must match final output shape after convolutions
        # Here it's 256 channels * 1 * 1 spatial size (flattened)
        self.fc1 = nn.Linear(256 * 1 * 1, 120)

        # 5️⃣ Fully connected hidden layer
        self.fc2 = nn.Linear(120, 84)

        # 6️⃣ Output layer: 10 classes (e.g., for CIFAR-10)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        # Convolution → ReLU → Pool
        x = self.pool(F.relu(self.conv1(x)))  # (3x32x32) → (64x28x28) → pool → (64x14x14)

        # Convolution → ReLU → Pool
        x = self.pool(F.relu(self.conv2(x)))  # (128x10x10) → pool → (128x5x5)

        # Convolution → ReLU (no pool)
        x = F.relu(self.conv3(x))             # (256x1x1) if original input was 32x32

        # Flatten: (Batch, Channels, H, W) → (Batch, Channels * H * W)
        x = x.view(-1, 256 * 1 * 1)

        # Fully connected layers
        x = F.relu(self.fc1(x))               # 256 → 120
        x = F.relu(self.fc2(x))               # 120 → 84
        return self.fc3(x)                    # 84 → 10 (logits)



# What Happens If You Modify...
#     self.conv1 = nn.Conv2d(3, 64, 5)

#     Increase 64 → 128: More filters → more feature extraction power but higher compute and memory cost

#     Kernel 5 → 3: Smaller receptive field (focus on finer patterns)

#     self.pool = nn.MaxPool2d(2, 2)

#     No pooling: Keep more spatial detail, but slower and more prone to overfitting

#     Bigger pool (e.g., 3x3): Aggressive downsampling → risk losing information

#     self.conv2 = nn.Conv2d(64, 128, 5)

#     Same logic: more filters = more expressive power

#     Risk of overfitting if too deep for small datasets

#      self.conv3 = nn.Conv2d(128, 256, 5)

#     After this, spatial size becomes very small, so you must match it in fc1

#     self.fc1 = nn.Linear(256 * 1 * 1, 120)

#     If your input image is not 32x32, this 1*1 shape might be wrong! You'll need to calculate the new flattened size

#     Increase 120 → 512: More capacity, longer training

#      self.fc3 = nn.Linear(84, 10)

#     10 = number of classes. Change it if your dataset has a different number

