import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassConditionalVAE(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_classes, kl_reconst_weight, kl_loss_weight):
        super(ClassConditionalVAE, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.kl_reconst_weight = kl_reconst_weight
        self.kl_loss_weight = kl_loss_weight

        self.class_embedding = nn.Embedding(num_classes, hidden_dim // 4)

        # Encoder network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.mu_enc_layer = nn.Linear(hidden_dim // 2, hidden_dim // 2)
        self.log_var_enc_layer = nn.Linear(hidden_dim // 2, hidden_dim // 2)

        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

        # Shared variance for prior
        #self.log_var_prior = nn.Parameter(torch.zeros(1))  # Shared log variance
        self.log_var_prior = nn.Embedding(num_classes, 1)

    def update(self, old_vae):
        """
        Update the parameters of the current VAE using the parameters of the old VAE.

        Args:
            old_vae (ClassConditionalVAE): The old VAE with a smaller number of classes.
        """
        # Copy encoder parameters
        self.encoder.load_state_dict(old_vae.encoder.state_dict())
        self.mu_enc_layer.load_state_dict(old_vae.mu_enc_layer.state_dict())
        self.log_var_enc_layer.load_state_dict(old_vae.log_var_enc_layer.state_dict())

        # Copy decoder parameters
        # The decoder's input dimension remains the same, so we can directly copy the weights
        self.decoder.load_state_dict(old_vae.decoder.state_dict())

        # Copy shared log variance prior
        # Update log_var_prior (shared or class-specific)
        if isinstance(self.log_var_prior, nn.Embedding):  # Class-specific prior
            old_num_classes = old_vae.num_classes
            new_num_classes = self.num_classes

            # Expand embedding weights to accommodate new classes
            new_weights = torch.zeros(new_num_classes, 1)
            new_weights[:old_num_classes] = old_vae.log_var_prior.weight.data  # Copy old weights
            nn.init.constant_(new_weights[old_num_classes:], 0.0)  # Initialize new weights to 0 (log of variance = 1)

            # Update embedding with expanded weights
            self.log_var_prior = nn.Embedding.from_pretrained(new_weights, freeze=False)

        else:  # Shared prior (single parameter)
            self.log_var_prior.data = old_vae.log_var_prior.data.clone()

        # Update class embedding
        # Expand the embedding layer to accommodate the new classes
        old_num_classes = old_vae.num_classes
        new_weights = torch.zeros(self.num_classes, self.hidden_dim // 4)
        new_weights[:old_num_classes] = old_vae.class_embedding.weight.data  # Copy old weights
        nn.init.normal_(new_weights[old_num_classes:])  # Initialize new weights
        self.class_embedding = nn.Embedding.from_pretrained(new_weights, freeze=False)

    def encode(self, x, norm=False):
        h = self.encoder(x)
        mu_enc = self.mu_enc_layer(h)
        log_var_enc = self.log_var_enc_layer(h)

        if norm:
            mu_enc = F.normalize(mu_enc, dim=-1)
            #log_var_enc = F.normalize(log_var_enc, dim=-1)
        return mu_enc, log_var_enc

    def reparameterize(self, mu_enc, log_var_enc):
        std = torch.exp(0.5 * log_var_enc)
        eps = torch.randn_like(std)
        return mu_enc + eps * std

    # def decode(self, z, y):
    #     #y_onehot = F.one_hot(y, num_classes=self.num_classes).float().to(z.device)
    #     y_feature = self.class_embedding(y)
    #     return self.decoder(torch.cat([z, y_feature], dim=1))

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, y, norm=False):
        mu_enc, log_var_enc = self.encode(x, norm=norm)
        z = self.reparameterize(mu_enc, log_var_enc)
        #recon_x = self.decode(z, y)
        recon_x = self.decode(z)
        return recon_x, mu_enc, log_var_enc, z

    def compute_kl_loss(self, mu_enc, log_var_enc, y, prototype_y=None):

        if prototype_y is None:
            prototype_y = torch.zeros_like(mu_enc).to(mu_enc.device)

        #log_var_prior = self.log_var_prior(y)  # Shared variance
        #
        # kl_loss = 0.5 * torch.sum(
        #     log_var_prior - log_var_enc +
        #     (torch.exp(log_var_enc) + (mu_enc - prototype_y) ** 2) / torch.exp(log_var_prior) - 1,
        #     dim=1  # Sum over latent dimensions
        # )

        #kl_loss = -0.5 * torch.mean(1 + log_var_enc - mu_enc.pow(2) - log_var_enc.exp())

        kl_loss = -0.5 * torch.mean(1 + log_var_enc - (mu_enc - prototype_y).pow(2) - log_var_enc.exp())

        return kl_loss.mean()

    def get_loss(self, node_embeddings, labels, prototypes=None, norm=False):
        reconst_node_embeddings, mu_enc, log_var_enc, project_node_embeddings = self.forward(node_embeddings, labels, norm=norm)

        recon_loss = F.mse_loss(node_embeddings, reconst_node_embeddings, reduction='mean')
        if prototypes is not None:
            kl_loss = self.compute_kl_loss(mu_enc, log_var_enc, labels, prototypes[labels])
        else:
            kl_loss = self.compute_kl_loss(mu_enc, log_var_enc, labels)
        total_loss = self.kl_loss_weight * kl_loss + self.kl_reconst_weight * recon_loss
        return total_loss

