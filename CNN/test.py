from utils import accuracy
import torch
import torchvision.transforms as transforms
import torchvision
from models.ConvNet import CNN

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load trained model
model = CNN().to(device)
model.load_state_dict(torch.load("cnn_cifar10.pth"))
model.eval()

# Define transform
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)
])

# Load test data
test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=4, shuffle=False)

# Class labels
classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

# Init counters
correct_per_class = [0] * 10
total_per_class = [0] * 10

# Evaluation loop
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        for label, prediction in zip(labels, predicted):
            total_per_class[label.item()] += 1
            if prediction == label:
                correct_per_class[label.item()] += 1

# Print results
print("\n🔍 Accuracy per class:")
for i in range(10):
    acc = 100 * correct_per_class[i] / total_per_class[i]
    print(f"{classes[i]:<6}: {acc:.2f}%")

# Overall accuracy (if you still want it)
total_correct = sum(correct_per_class)
total = sum(total_per_class)
overall_acc = 100 * total_correct / total
print(f"\n🎯 Overall accuracy: {overall_acc:.2f}%")
