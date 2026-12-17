import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import torch.optim as optim

# 1. Convert images into tensors and normalize them
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 2. Download and load the training dataset
train_dataset = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# 3. Create batches of images
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)


# 4. Inspect one batch
images, labels = next(iter(train_loader))
print(images.shape)

fig,axes = plt.subplots(2,5,figsize=(5,5))

for i,ax in enumerate(axes.flat):
   image = images[i].squeeze(0)
   image = (image + 1) / 2

   ax.imshow(image, cmap="gray")
   ax.set_title(f"Label: {labels[i].item()}")
   ax.axis("off")

plt.tight_layout()
plt.show()

print("Batch shape:", images.shape)
print("Labels shape:", labels.shape)
print("Minimum pixel value:", images.min().item())
print("Maximum pixel value:", images.max().item())


class Diffusion:
    def __init__(
        self,
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
    ):
        self.timesteps = timesteps

        # Define the noise schedule
        self.betas = torch.linspace(
            beta_start,
            beta_end,
            timesteps,
        )

        # Calculate alpha values
        self.alphas = 1.0 - self.betas

        # Calculate cumulative alpha products
        self.alpha_bars = torch.cumprod(
            self.alphas,
            dim=0,
        )

        # Precompute square roots
        self.sqrt_alpha_bars = torch.sqrt(
            self.alpha_bars
        )

        self.sqrt_one_minus_alpha_bars = torch.sqrt(
            1.0 - self.alpha_bars
        )

        #previous cumulative product

        self.alpha_bars_prev = torch.cat(
            [torch.tensor([1.0]), self.alpha_bars[:-1]],
            dim=0,
        )

        # Posterior variance
        self.posterior_variance = (
            self.betas * (1.0 - self.alpha_bars_prev)
            / (1.0 - self.alpha_bars)
        )


    def forward_diffusion(self, images, t, noise=None):
        """
        Add Gaussian noise to images at timestep t.

        images: [batch_size, channels, height, width]
        t:      [batch_size]
        """
        device = images.device

        # Generate random Gaussian noise
        if noise is None:
            noise = torch.randn_like(images)

        # Get the coefficients for the selected timesteps and ensure they are on the correct device
        signal = self.sqrt_alpha_bars.to(device)[t]
        noise_factor = self.sqrt_one_minus_alpha_bars.to(device)[t]

        # Reshape for broadcasting across image dimensions
        signal = signal.view(-1, 1, 1, 1)
        noise_factor = noise_factor.view(-1, 1, 1, 1)

        # Apply the forward diffusion equation
        noisy_images = (
            signal * images
            + noise_factor * noise
        )

        return noisy_images, noise

    def reverse_diffusion(self, model, x_t, t_val):
      """
        Predict the noise and generate x_(t-1) from x_t.
        t_val: integer representing the current timestep
      """
      device = x_t.device
      # Create a batch-sized tensor of current timestep
      t_tensor = torch.full((x_t.size(0),), t_val, dtype=torch.long, device=device)

      with torch.no_grad():
          predicted_noise = model(x_t, t_tensor)

      # Extract parameters at timestep t
      beta_t = self.betas[t_val].to(device)
      alpha_t = self.alphas[t_val].to(device)
      alpha_bar_t = self.alpha_bars[t_val].to(device)

      # Calculate reverse mean
      mean = (
          x_t
          - (beta_t / torch.sqrt(1.0 - alpha_bar_t))
          * predicted_noise
      ) / torch.sqrt(alpha_t)

      # Extract posterior variance
      variance = self.posterior_variance[t_val].to(device)

       # Add Gaussian noise except at final step (t=0)
      if t_val > 0:
          noise = torch.randn_like(x_t)
          x_previous = mean + torch.sqrt(variance) * noise
      else:
          x_previous = mean

      return x_previous



import torch
import matplotlib.pyplot as plt

# Initialize your diffusion process
diffusion = Diffusion(timesteps=1000)

# Load one MNIST image
image, label = train_dataset[0]

# Add batch dimension: [1, 28, 28] -> [1, 1, 28, 28]
image = image.unsqueeze(0)

# Select timesteps to visualize
timesteps = [0, 100, 300, 600, 999]

# Generate one noise tensor and reuse it at every timestep
noise = torch.randn_like(image)

fig, axes = plt.subplots(1, 6, figsize=(15, 3))


# Display original image
axes[0].imshow(
    image[0, 0].numpy(),
    cmap="gray",
    vmin=-1,
    vmax=1
)
axes[0].set_title(f"Original: {label}")
axes[0].axis("off")

# Display noisy images
for ax, t in zip(axes[1:], timesteps):

    # One timestep for the one image in this batch
    t_tensor = torch.tensor([t], dtype=torch.long)

    noisy_image, _ = diffusion.forward_diffusion(
        image,
        t_tensor,
        noise=noise
    )

    ax.imshow(
        noisy_image[0, 0].detach().numpy(),
        cmap="gray",
        vmin=-1,
        vmax=1
    )

    ax.set_title(f"t = {t}")
    ax.axis("off")

plt.tight_layout()
plt.show()



import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# Improved model for diffusion with timestep embeddings
class SimpleModel(nn.Module):
    def __init__(self, time_emb_dim=32):
        super().__init__()
        # Timestep embedding MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )

        # Network layers with projection of timestep embeddings added onto feature maps
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.time_proj1 = nn.Linear(time_emb_dim, 32)

        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.time_proj2 = nn.Linear(time_emb_dim, 32)

        self.conv3 = nn.Conv2d(32, 1, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        # 1. Embed the timesteps
        t_emb = self.time_mlp(t)  # Shape: [batch_size, time_emb_dim]

        # 2. First block
        h = self.conv1(x)
        # Shape after projecting t_emb: [batch_size, 32, 1, 1] for channel-wise addition
        h = h + self.time_proj1(t_emb).view(-1, 32, 1, 1)
        h = self.relu(h)

        # 3. Second block
        h = self.conv2(h)
        h = h + self.time_proj2(t_emb).view(-1, 32, 1, 1)
        h = self.relu(h)

        # 4. Final output projection
        return self.conv3(h)


import torch.nn as nn

def train_model(model, diffusion, data_loader, num_epochs=10, device="cuda"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(num_epochs):
      running_loss = 0.0
      for images, _ in data_loader:
        images = images.to(device)
        batch_size = images.size(0)

        # 1. Sample random timesteps for each image in the batch
        t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device)

        # 2. Add noise to the images using forward diffusion
        noisy_images, noise = diffusion.forward_diffusion(images, t)

        # 3. Predict the added noise using the model
        predicted_noise = model(noisy_images, t)

        # 4. Compute loss between predicted noise and actual noise
        loss = loss_fn(predicted_noise, noise)

        # 5. Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_size

      epoch_loss = running_loss / len(data_loader.dataset)
      print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

    return model


import torch

# 1. Choose device (GPU if available)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Re-instantiate model and fixed GPU-compatible diffusion
model = SimpleModel(time_emb_dim=32)
diffusion = Diffusion(timesteps=1000)

# Start training with the fixed diffusion process
trained_model = train_model(model, diffusion, train_loader, num_epochs=20, device=device)

import matplotlib.pyplot as plt

# 3. Generate a sample starting from pure Gaussian noise
trained_model.eval()

# Start with pure random noise
x_t = torch.randn(1, 1, 28, 28, device=device)

# Select intermediate steps to visualize during the denoising generation process
save_steps = [999, 750, 500, 250, 100, 0]
fig, axes = plt.subplots(1, len(save_steps), figsize=(15, 3))
plot_idx = 0

# Step backward from T-1 down to 0
for t_val in reversed(range(diffusion.timesteps)):
    x_t = diffusion.reverse_diffusion(trained_model, x_t, t_val)

    if t_val in save_steps:
        ax = axes[plot_idx]
        # Rescale the image from [-1, 1] to [0, 1] for visualization
        img_to_show = (x_t[0, 0].cpu().detach().numpy() + 1.0) / 2.0
        # Clip to ensure valid range
        img_to_show = img_to_show.clip(0, 1)

        ax.imshow(img_to_show, cmap="gray")
        ax.set_title(f"t = {t_val}")
        ax.axis("off")
        plot_idx += 1

plt.tight_layout()
plt.show()
    