import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert image to RGB
image = cv2.imread("images.jpg")     # Reads the image in BGR format
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)      # Converts the image to RGB for proper visualization

# Add Gaussian noise
noise = np.random.normal(0, 100, image.shape)    # Adds random Gaussian noise
noisy_image = np.clip(image + noise, 0, 255).astype(np.uint8)      # Ensures pixel values remain in the valid range

# SVD Denoising Function
def svd_denoise(img, k=30):
    # Denoise each color channel (R, G, B)
    channels = []
    for i in range(3):
        U, S, Vt = np.linalg.svd(img[:, :, i], full_matrices=False)
        S[k:] = 0  # discards the less significant singular values
        channel = np.dot(U, np.dot(np.diag(S), Vt))
        channels.append(channel)       # Combine the denoised R, G, and B channels back into a single image
        
    # Combine denoised channels and smooth
    denoised = cv2.merge([np.clip(c, 0, 255).astype(np.uint8) for c in channels])
    return cv2.bilateralFilter(denoised, d=5, sigmaColor=50, sigmaSpace=50)

# Apply SVD denoising
denoised_image = svd_denoise(noisy_image, k=70)

# Display results 
titles = ["Original", "Noisy", "Denoised"]
images = [image, noisy_image, denoised_image]

for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(images[i])
    plt.title(titles[i])
    plt.axis("off")

plt.show()
