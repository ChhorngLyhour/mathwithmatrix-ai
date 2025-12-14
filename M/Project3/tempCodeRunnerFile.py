import numpy as np
import cv2
import matplotlib.pyplot as plt

# Step 1: Load the image
image_path = 'images.JPG'  # Update with your image's path if it's not in the same folder
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Read the image in grayscale

# Step 2: Check if the image is loaded correctly
if image is None:
    print(f"Error: Image not loaded. Please check the file path: {image_path}")
else:
    # Step 3: Initialize a denoised image (same shape as the original)
    denoised_image = np.zeros_like(image)

    # Step 4: Perform SVD and denoise (no need for channel iteration, since it's grayscale)
    # Perform Singular Value Decomposition on the image
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    
    # Step 5: Truncate the singular values (choose top k singular values)
    k = 20  # Number of singular values to keep
    S_truncated = np.zeros_like(S)
    S_truncated[:k] = S[:k]  # Keep the top k singular values
    S_truncated = np.diag(S_truncated)

    # Step 6: Reconstruct the denoised image using truncated SVD
    denoised_image = np.dot(U, np.dot(S_truncated, Vt))

    # Clip the values to ensure they're in the valid range [0, 255] for an image
    denoised_image = np.clip(denoised_image, 0, 255)

    # Step 7: Plot the original and denoised images
    fig, axs = plt.subplots(1, 3, figsize=(15, 10))

    axs[0].imshow(image, cmap='gray')  # Display grayscale image
    axs[0].set_title('Original Image')
    axs[0].axis('off')  # Hide axis labels

    axs[1].imshow(image, cmap='gray')  # Display the noisy image (same as original here)
    axs[1].set_title('Noisy Grayscale Image')
    axs[1].axis('off')

    axs[2].imshow(denoised_image.astype(np.uint8), cmap='gray')  # Convert to uint8 for display
    axs[2].set_title('Denoised Image using SVD')
    axs[2].axis('off')

    plt.tight_layout()  # Adjust subplots to fit the window
    plt.show()
