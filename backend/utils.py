import cv2
import numpy as np
import base64
from PIL import Image
import io

def preprocess_image(base64_str):
    # Decode base64
    img_data = base64.b64decode(base64_str.split(',')[1])
    img = Image.open(io.BytesIO(img_data)).convert('L') # Convert to grayscale
    
    # Convert to numpy array
    img_np = np.array(img)
    
    # Invert colors if necessary (MNIST/EMNIST are white on black)
    # Most canvas drawings are black on white, so we invert
    # We check if the background is mostly white
    if np.mean(img_np) > 127:
        img_np = 255 - img_np
    
    # Find bounding box to crop and center
    coords = cv2.findNonZero(img_np)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        img_np = img_np[y:y+h, x:x+w]
        
        # Add padding to maintain aspect ratio and prevent edge effects
        pad = int(max(w, h) * 0.2)
        img_np = cv2.copyMakeBorder(img_np, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    # Resize to 28x28
    img_np = cv2.resize(img_np, (28, 28), interpolation=cv2.INTER_AREA)
    
    # Normalize
    img_np = img_np.astype('float32') / 255.0
    img_np = img_np.reshape(1, 28, 28, 1)
    
    return img_np
