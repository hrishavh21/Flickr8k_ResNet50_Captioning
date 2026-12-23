
import torch
import torch.nn as nn
from torchvision import models

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "training"))

from lstm_decoder import LSTMDecoder


class CNNEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )

       
        self.cnn = nn.Sequential(
            *list(resnet.children())[:-1]
        )

        
        for parameter in self.cnn.parameters():
            parameter.requires_grad = False

    def forward(self, images):

        
        with torch.no_grad():
            features = self.cnn(images)

        
        features = features.squeeze(-1).squeeze(-1)

        return features


class ImageCaptionModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        feature_size=2048,
        embedding_size=256,
        hidden_size=512
    ):
        super().__init__()

        
        self.encoder = CNNEncoder()

        
        self.decoder = LSTMDecoder(
            feature_size=feature_size,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            vocab_size=vocab_size
        )

    def forward(self, images, captions):

        
        features = self.encoder(images)

        
        outputs = self.decoder(features, captions)

        return outputs
