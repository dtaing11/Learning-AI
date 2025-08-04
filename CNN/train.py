import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn

from models.ConvNet import CNN
from utils import accuracy

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

epochs = 10
batch_size =4 
learning_rate = 0.001


transforms = transforms.Compose(
    [transforms.ToTensor(), 
     transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))]
)

train_dataset = torchvision.datasets.CIFAR10(root= './data', train= True, download=True, transform=transforms)
test_dataset = torchvision.datasets.CIFAR10(root= './data', train= False, download=True, transform=transforms)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size = batch_size, shuffle = False)


classes = ('plane', 'car', 'bird', 'cat', 'deer','dog', 'frog', 'horse', 'ship', 'truck')

model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range (epochs):
    running_loss = 0.0
    model.train()
    for i, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if i % 1000 == 999:
            print(f"[ epoch: {epoch+1} / {epochs} , {i+1}] loss: {running_loss / 1000:.3f}")
            running_loss = 0.0
torch.save(model.state_dict(), "cnn_cifar10.pth")