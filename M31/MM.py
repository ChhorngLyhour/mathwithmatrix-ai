import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image in color
image = cv2.imread('imageing.jpg')  # Read the image (BGR format)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

# Split image into R, G, B channels
channels = cv2.split(image)

# Create an empty list to store sharpened channels
sharpened_channels = []

# Define parameters
radius = 30  # Define radius for HPF
# Controls how strongly the high-frequency components (details) are enhanced in the image.
boost_factor = 1.5  # Sharpening intensity 

for channel in channels:
    # Apply FFT to convert image to frequency domain
    f_transform = np.fft.fft2(channel) #FFT (Fast Fourier Transform) is applied using np.fft.fft2() (pixels)
    f_shift = np.fft.fftshift(f_transform)  # Shift DC component to center

    # Create a High-Pass Filter (HPF) with a soft transition
    rows, cols = channel.shape
    crow, ccol = rows // 2, cols // 2

    hpf = np.ones((rows, cols), np.float32)
    # center is a low-frequency region (removed by setting it to 0),rest of the image is left with high-frequency components.

    cv2.circle(hpf, (ccol, crow), radius, 0, -1)  # Create a circular mask (low frequencies removed)

    # Smooth HPF with Gaussian Blur (for better visual quality)
    hpf = cv2.GaussianBlur(hpf, (15, 15), 0) #to make the transition from low to high frequencies more gradual

    # Boost High Frequencies with controlled sharpening
    boosted_f = f_shift * (1 + boost_factor * hpf) #boost factor controls how much the high frequencies are enhanced

    # Apply Inverse FFT to reconstruct the sharpened image
    f_ishift = np.fft.ifftshift(boosted_f)
    #np.fft.ifft2()) is applied to convert the sharpened frequency domain image back to the spatial domain (pixel space).
    channel_sharpened = np.fft.ifft2(f_ishift)
    #  np.abs() is used to extract the magnitude (real part)
    channel_sharpened = np.abs(channel_sharpened)  # Get magnitude

    # Normalize to 0-255 for better display
    # normalized to the range [0, 255] (typical for image display)
    channel_sharpened = (channel_sharpened - np.min(channel_sharpened)) / (np.max(channel_sharpened) - np.min(channel_sharpened)) * 255
    channel_sharpened = np.uint8(channel_sharpened) #  values are then converted the standard format for images.

    # Store the processed channel
    sharpened_channels.append(channel_sharpened)

# Merge sharpened channels back into a color image
image_sharpened = cv2.merge(sharpened_channels) # cv2.merge() to create the final sharpened image.


# Display results
plt.figure(figsize=(12, 6))
plt.subplot(1, 3, 1), plt.imshow(image), plt.title('Original Image')
plt.subplot(1, 3, 2), plt.imshow(np.log(1 + np.abs(f_shift)), cmap='gray'), plt.title('FFT of One Channel')
plt.subplot(1, 3, 3), plt.imshow(image_sharpened), plt.title('Sharpened Image')
plt.show()
