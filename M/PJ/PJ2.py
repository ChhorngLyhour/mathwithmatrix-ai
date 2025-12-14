import numpy as np
import matplotlib.pyplot as plt
from skimage import io, util

# Load and normalize image
image = io.imread("image.jpg") / 255.0

# Add Gaussian noise
noisy_image = util.random_noise(image, mode='gaussian', var=0.08)

# Function to apply SVD denoising on a channel
def denoise_channel(channel, k): #This function applies SVD to a single channel (Red, Green, or Blue) of the image.
    U, S, Vt = np.linalg.svd(channel, full_matrices=False) #performs SVD on the input channel. This decomposes the matrix into U, S, and Vt.
    # U&Vt mean orthogonal matrices, S mean singuler value
    S_k = np.zeros_like(S)#first k singular values by creating a new vector S_k.
    S_k[:k] = S[:k]
    return np.dot(U, np.dot(np.diag(S_k), Vt))#use recontruction denoising it by truncating less significant components.

# Apply SVD denoising to each color channel
k = 30#This applies the denoising function to each of the three color channels (Red, Green, and Blue) of the noisy image. The value k=70 indicates how many singular values to keep.
denoised_image = np.stack([denoise_channel(noisy_image[:,:,i], k) for i in range(3)], axis=2)
                #np.stack combines the three denoised channels back into a single image.
  
# Plot Original, Noisy, and Denoised Images
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(image) 
ax[0].set_title("Original")
ax[1].imshow(np.clip(denoised_image, 0, 1))#ensures that the pixel values are clipped to the range [0, 1]
ax[1].set_title(f"Denoised (k={k})")
ax[2].imshow(noisy_image)
ax[2].set_title("Noisy")

for a in ax: a.axis("off")#This hides the axes of the plots for a cleaner view.
plt.show()#displays the images.
