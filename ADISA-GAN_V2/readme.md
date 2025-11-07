# 🚀 ADISA-GAN: An Intelligent Inspection Method for Aircraft Damage Defect Based on Small Sample Data Augmentation

ADISA-GAN is a multi-scale generative adversarial network designed to synthesize high-fidelity damage images from limited (or even single) samples. This implementation is modified to include a Damage Feature Capture Module (DFCM) in the discriminator. The DFCM enhances the network's sensitivity to structural features and spatial gradients, making it particularly effective for learning and generating complex damage textures like cracks, scratches, and peeling.

This repository provides the code for training ADISA-GAN and generating augmented image samples.

## 📦 Installation

1.  Clone this repository:
    ```bash
    git clone https://github.com/THU-lcw/Plane_Damage_Inspection.git
    cd ADISA-GAN_V2
    ```
2.  Install the required dependencies. We recommend using a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    pip install -r requirements.txt
    ```
  

## 📖 How to Run

1. Training ADISA-GAN

To train a new ADISA-GAN model on a single damage image:

 (1) Place your training image (e.g., ```crack_01.png```) inside the ```Input/Images/``` directory.

 (2) Run ```main_train.py```, specifying the input image name:

    python main_train.py --input_name crack_01.png --mode train
 (3)The trained models for each scale will be saved in the ```Output/``` directory, in a folder named after your image (e.g., ```Output/crack_01/```).

2. Generating Random Samples

Once the model is trained, you can generate new, diverse samples.

(1) Run ```random_samples.py```, specifying the name of the trained model (which corresponds to the input image name):

    
    python random_samples.py --input_name crack_01.png --mode random_samples
    
(2) The generated samples will be saved in ```Output/crack_01/RandomSamples/```.
