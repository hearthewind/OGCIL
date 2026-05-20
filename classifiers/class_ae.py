import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassAE(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_classes, reconst_weight):
        super(ClassAE, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        # Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        # Decoder network
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

        self.reconst_weight = reconst_weight

    def update(self, old_ae):
        """
        Update the parameters of the current AE using the parameters of the old AE.

        Args:
            old_ae (ClassAE): The old AE with a smaller number of classes.
        """
        # Copy encoder parameters
        self.encoder.load_state_dict(old_ae.encoder.state_dict())

        # Copy decoder parameters
        self.decoder.load_state_dict(old_ae.decoder.state_dict())

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def get_loss(self, x, labels):
        # Forward pass through the encoder and decoder
        z = self.encode(x)
        recon_x = self.decode(z)

        # Compute MSE loss
        loss = self.reconst_weight * F.mse_loss(x, recon_x, reduction='mean')

        self.class_latent_std = self.get_class_std(z, labels)

        return loss

    def get_class_std(self, z, labels):
        # Compute class-wise latent std dynamically
        latent_dim = z.size(1)
        unique_classes = torch.unique(labels)
        class_latent_std = torch.zeros((self.num_classes, latent_dim), device=z.device)

        for cls in unique_classes:
            mask = (labels == cls)
            z_class = z[mask]  # Latent representations for this class
            if z_class.size(0) > 1:  # Compute std if there are enough samples
                std = z_class.std(dim=0)
            else:
                std = torch.ones(latent_dim, device=z.device)  # Default std if insufficient samples
            class_latent_std[cls] = std

        return class_latent_std


