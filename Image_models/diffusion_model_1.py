import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def create_data_loader(root="./data", batch_size=64):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    train_dataset = datasets.FashionMNIST(
        root=root,
        train=True,
        download=True,
        transform=transform,
    )
    return DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )


class Diffusion:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        if timesteps <= 0:
            raise ValueError("timesteps must be greater than zero")
        if not 0 < beta_start < beta_end < 1:
            raise ValueError(
                "beta_start and beta_end must satisfy "
                "0 < beta_start < beta_end < 1"
            )

        self.timesteps = timesteps
        self.betas = torch.linspace(
            beta_start,
            beta_end,
            timesteps,
            dtype=torch.float32,
        )
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(
            1.0 - self.alpha_bars
        )

        alpha_bars_prev = torch.cat(
            [torch.ones(1, dtype=torch.float32), self.alpha_bars[:-1]],
            dim=0,
        )
        self.posterior_variance = (
            self.betas
            * (1.0 - alpha_bars_prev)
            / (1.0 - self.alpha_bars)
        )

    def forward_diffusion(self, images, t, noise=None):
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")

        device = images.device
        t = torch.as_tensor(t, dtype=torch.long, device=device)
        if t.ndim != 1 or t.numel() != images.size(0):
            raise ValueError("t must have shape [batch_size]")
        if torch.any((t < 0) | (t >= self.timesteps)).item():
            raise ValueError(f"t must contain values in [0, {self.timesteps})")

        if noise is None:
            noise = torch.randn_like(images)
        elif noise.shape != images.shape:
            raise ValueError("noise must have the same shape as images")

        signal = self.sqrt_alpha_bars.to(device)[t]
        noise_factor = self.sqrt_one_minus_alpha_bars.to(device)[t]
        signal = signal.view(-1, 1, 1, 1)
        noise_factor = noise_factor.view(-1, 1, 1, 1)

        noisy_images = signal * images + noise_factor * noise
        return noisy_images, noise

    def reverse_diffusion(self, model, x_t, t_val):
        if isinstance(t_val, bool) or not isinstance(t_val, int):
            raise TypeError("t_val must be an integer")
        if not 0 <= t_val < self.timesteps:
            raise ValueError(
                f"t_val must be in [0, {self.timesteps})"
            )

        device = x_t.device
        t_tensor = torch.full(
            (x_t.size(0),),
            t_val,
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():
            predicted_noise = model(x_t, t_tensor)

        beta_t = self.betas[t_val].to(device)
        alpha_t = self.alphas[t_val].to(device)
        alpha_bar_t = self.alpha_bars[t_val].to(device)
        mean = (
            x_t
            - (beta_t / torch.sqrt(1.0 - alpha_bar_t))
            * predicted_noise
        ) / torch.sqrt(alpha_t)

        if t_val > 0:
            variance = self.posterior_variance[t_val].to(device)
            noise = torch.randn_like(x_t)
            return mean + torch.sqrt(variance) * noise
        return mean


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError("dim must be a positive even integer")

        self.dim = dim

    def forward(self, time):
        half_dim = self.dim // 2
        denominator = max(half_dim - 1, 1)
        frequencies = math.log(10000) / denominator
        embeddings = torch.exp(
            torch.arange(half_dim, device=time.device) * -frequencies
        )
        embeddings = time[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)


class SimpleModel(nn.Module):
    def __init__(self, time_emb_dim=32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU(),
        )
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.time_proj1 = nn.Linear(time_emb_dim, 32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.time_proj2 = nn.Linear(time_emb_dim, 32)
        self.conv3 = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        h = self.conv1(x)
        h = h + self.time_proj1(t_emb).view(-1, 32, 1, 1)
        h = self.relu(h)

        h = self.conv2(h)
        h = h + self.time_proj2(t_emb).view(-1, 32, 1, 1)
        h = self.relu(h)
        return self.conv3(h)


def train_model(model, diffusion, data_loader, num_epochs=10, device=None):
    if num_epochs <= 0:
        raise ValueError("num_epochs must be greater than zero")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, _ in data_loader:
            images = images.to(device)
            batch_size = images.size(0)
            t = torch.randint(
                0,
                diffusion.timesteps,
                (batch_size,),
                device=device,
            )

            noisy_images, noise = diffusion.forward_diffusion(images, t)
            predicted_noise = model(noisy_images, t)
            loss = loss_fn(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_size

        epoch_loss = running_loss / len(data_loader.dataset)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}")

    return model


def show_batch(images, labels, show=True):
    fig, axes = plt.subplots(2, 5, figsize=(5, 5))
    for i, ax in enumerate(axes.flat):
        image = (images[i].squeeze(0) + 1) / 2
        ax.imshow(image, cmap="gray")
        ax.set_title(f"Label: {labels[i].item()}")
        ax.axis("off")

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def visualize_forward_diffusion(
    diffusion,
    image,
    label,
    timesteps=(0, 100, 300, 600, 999),
    show=True,
):
    if not timesteps:
        raise ValueError("timesteps must not be empty")

    image = image.unsqueeze(0)
    noise = torch.randn_like(image)
    fig, axes = plt.subplots(1, len(timesteps) + 1, figsize=(15, 3))

    axes[0].imshow(image[0, 0].numpy(), cmap="gray", vmin=-1, vmax=1)
    axes[0].set_title(f"Original: {label}")
    axes[0].axis("off")

    for ax, t in zip(axes[1:], timesteps):
        t_tensor = torch.tensor([t], dtype=torch.long)
        noisy_image, _ = diffusion.forward_diffusion(
            image,
            t_tensor,
            noise=noise,
        )
        ax.imshow(
            noisy_image[0, 0].detach().numpy(),
            cmap="gray",
            vmin=-1,
            vmax=1,
        )
        ax.set_title(f"t = {t}")
        ax.axis("off")

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def generate_sample(model, diffusion, device, save_steps=(999, 750, 500, 250, 100, 0), show=True):
    if len(save_steps) != len(set(save_steps)):
        raise ValueError("save_steps must not contain duplicates")
    if any(t < 0 or t >= diffusion.timesteps for t in save_steps):
        raise ValueError("save_steps contains a timestep outside the schedule")

    model.eval()
    x_t = torch.randn(1, 1, 28, 28, device=device)
    fig, axes = plt.subplots(1, len(save_steps), figsize=(15, 3))
    plot_idx = 0

    for t_val in reversed(range(diffusion.timesteps)):
        x_t = diffusion.reverse_diffusion(model, x_t, t_val)
        if t_val in save_steps:
            image = (x_t[0, 0].cpu().detach().numpy() + 1.0) / 2.0
            axes[plot_idx].imshow(
                image.clip(0, 1),
                cmap="gray",
            )
            axes[plot_idx].set_title(f"t = {t_val}")
            axes[plot_idx].axis("off")
            plot_idx += 1

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def main():
    train_loader = create_data_loader()
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Minimum pixel value: {images.min().item()}")
    print(f"Maximum pixel value: {images.max().item()}")
    show_batch(images, labels)

    diffusion = Diffusion(timesteps=1000)
    image, label = train_loader.dataset[0]
    visualize_forward_diffusion(diffusion, image, label)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    model = SimpleModel(time_emb_dim=32)
    trained_model = train_model(
        model,
        diffusion,
        train_loader,
        num_epochs=20,
        device=device,
    )
    generate_sample(trained_model, diffusion, torch.device(device))


if __name__ == "__main__":
    main()
