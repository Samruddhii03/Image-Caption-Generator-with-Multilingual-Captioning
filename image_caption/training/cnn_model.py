import torch
import torchvision.models as models
import torchvision.transforms as transforms

FEATURE_SIZE = 2048


class CNNFeatureExtractor:
    """Turns images into 2048 numbers each, with a pretrained ResNet50. It is not trained further."""

    def __init__(self, weights=models.ResNet50_Weights.IMAGENET1K_V1, device="cpu"):
        self.device = device
        model = models.resnet50(weights=weights)
        self.model = torch.nn.Sequential(*list(model.children())[:-1])  # Remove the classification layer
        self.model.eval().to(device)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_features(self, images):
        """A list of PIL images in, a tensor with one row per image out."""
        batch = torch.stack([self.transform(image) for image in images]).to(self.device)
        with torch.inference_mode():
            return self.model(batch).flatten(1).cpu().clone()
