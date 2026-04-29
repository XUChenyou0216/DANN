from __future__ import annotations

import torch
from torch import nn


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs: torch.Tensor, lambda_: float):
        ctx.lambda_ = float(lambda_)
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output.neg() * ctx.lambda_, None


class FeatureExtractor(nn.Module):
    def __init__(self, input_dim: int = 310, hidden_dim: int = 100):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class LabelPredictor(nn.Module):
    def __init__(self, feature_dim: int = 100, hidden_dim: int = 100, num_classes: int = 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class DomainClassifier(nn.Module):
    def __init__(self, feature_dim: int = 100, hidden_dim: int = 100, num_domains: int = 2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, features: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
        reversed_features = GradientReversalFunction.apply(features, lambda_)
        return self.network(reversed_features)


class EEGDANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = FeatureExtractor()
        self.label_predictor = LabelPredictor()
        self.domain_classifier = DomainClassifier()

    def forward(self, inputs: torch.Tensor, lambda_: float = 1.0):
        features = self.feature_extractor(inputs)
        class_logits = self.label_predictor(features)
        domain_logits = self.domain_classifier(features, lambda_)
        return class_logits, domain_logits, features
