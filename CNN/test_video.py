import cv2
import torch
import torchvision.transforms as transforms
from models.ConvNet import CNN

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = CNN().to(device)
model.load_state_dict(torch.load("cnn_cifar10.pth"))
model.eval()

# CIFAR-10 class names
classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

# Image transform (match training)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((32, 32)),  # Resize to CIFAR-10 size
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3)
])

# Load downloaded video file
video_path = 'video.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Failed to open video: {video_path}")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break  # end of video

    # Convert and preprocess
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img_rgb).unsqueeze(0).to(device)  # [1, 3, 32, 32]

    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        _, pred = torch.max(output, 1)
        label = classes[pred.item()]

    # Overlay label on video
    cv2.putText(frame, f"Prediction: {label}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Video Classification", frame)

    # Exit on Q key
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
