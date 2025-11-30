import numpy as np
import random
from typing import Optional

# Define constants for the rule-based thresholds
# NOTE: These values are arbitrary and would be determined through
# extensive statistical analysis on thousands of labeled X-ray images.

# R1: Image quality threshold (low contrast)
CONTRAST_QUALITY_THRESHOLD = 0.05 

# R4: Maximum pixel value for high density detection (out of 1.0 max)
HIGH_DENSITY_THRESHOLD = 0.95 

# R5: Maximum acceptable misalignment angle (degrees)
ABNORMAL_ALIGNMENT_ANGLE = 10 

# R8: Minimum average pixel value for osteopenia detection (out of 1.0 max)
LOW_DENSITY_THRESHOLD = 0.30 

# R10: Maximum acceptable joint distance (mock unit)
MAX_JOINT_DISTANCE = 5.0 

# Global variables to store simulated complex feature values for manual testing
simulated_texture_irregularity = 0.0
simulated_sharpness_score = 0.0
simulated_misalignment_angle = 0.0
simulated_length_ratio_deviation = 0.0
simulated_discontinuity_score = 0.0
simulated_bone_density = 0.0
simulated_joint_distance = 0.0


def load_image_by_path(image_path: str) -> Optional[np.ndarray]:
    """
    Simulates loading and feature extraction based on the input image path.
    In a real system, this would use PIL/OpenCV to read the file.

    Args:
        image_path: The file path to the image.

    Returns:
        A mock numpy array (H, W) or None if the path is invalid.
    """
    global simulated_texture_irregularity, simulated_sharpness_score
    global simulated_misalignment_angle, simulated_discontinuity_score
    global simulated_bone_density, simulated_joint_distance

    print(f"\n[Loader] Loading and pre-calculating features for: {image_path}")
    
    # 1. Create a mock image array (100x100)
    mock_image = np.random.rand(100, 100)

    # 2. Set the random seed based on the path to make tests repeatable
    if "negative_example" in image_path:
        random.seed(42)
    elif "positive_example" in image_path:
        random.seed(101)
    else:
        random.seed(random.randint(0, 1000))

    # 3. Simulate Complex Feature Extraction (setting global variables)
    # R2: Simulated Texture Irregularity
    simulated_texture_irregularity = random.uniform(0.01, 0.50) 
    # R3: Simulated Sharpness Feature
    simulated_sharpness_score = random.uniform(0.01, 0.40) 
    # R5: Simulated Abnormal Alignment
    simulated_misalignment_angle = random.uniform(0.0, 20.0) 
    # R6: Simulated Bone Length Ratio
    simulated_length_ratio_deviation = random.uniform(0.0, 0.10) 
    # R7: Simulated Bone Discontinuity Score
    simulated_discontinuity_score = random.uniform(0.0, 0.80)
    # R8: Simulated Mean Density in a Bone ROI
    simulated_bone_density = random.uniform(0.25, 0.80) 
    # R10: Simulated Joint Distance
    simulated_joint_distance = random.uniform(1.0, 10.0) 

    # For the Positive Case, we manually force key features to trigger POSITIVE rules (R5 and R7)
    if "positive_example" in image_path:
        simulated_misalignment_angle = 15.0  # > 10.0 (triggers R5)
        simulated_discontinuity_score = 0.75 # > 0.6 (triggers R7)
        print(f"[Loader] Overriding features for Positive Test: Misalignment={simulated_misalignment_angle}, Discontinuity={simulated_discontinuity_score}")
    
    return mock_image


def rule_based_mura_classifier(image_data: np.ndarray) -> int:
    """
    Applies 10 IF-THEN rules to classify a MURA X-ray image (0: Negative, 1: Positive).

    Args:
        image_data: A numpy array (H, W) representing the image pixel data (0.0 to 1.0).

    Returns:
        The final predicted class (0 or 1).
    """
    print("\n--- Applying 10 Rule-Based Conditions ---")
    
    # --------------------------------------------------------
    # FEATURE EXTRACTION (Global Features calculated from input)
    # --------------------------------------------------------
    
    # R1: Overall Image Contrast (Standard deviation of pixel intensities)
    global_contrast = np.std(image_data)

    # R4: Maximum density in the image
    max_density = np.max(image_data)
    
    # R9: Check if R1 passes the minimum quality threshold
    is_poor_quality = global_contrast < CONTRAST_QUALITY_THRESHOLD

    # --------------------------------------------------------
    # RULE EVALUATION (IF-THEN Logic)
    # --------------------------------------------------------
    
    # R1: Low Quality Check (Usually performed first)
    if is_poor_quality:
        print(f"R1: [IGNORED] Contrast ({global_contrast:.4f}) too low. Classified Negative (0).")
        return 0 

    # R2: Irregular Texture (Swelling/Inflammation)
    if simulated_texture_irregularity > 0.35:
        print(f"R2: [POSITIVE] High texture irregularity detected ({simulated_texture_irregularity:.4f}).")
        return 1

    # R3: Indistinct Bone Outline (Fracture/Blur)
    if simulated_sharpness_score < 0.15:
        print(f"R3: [POSITIVE] Bone outline sharpness is low ({simulated_sharpness_score:.4f}).")
        return 1

    # R4: Localized High Density (Metal/Calcification)
    if max_density > HIGH_DENSITY_THRESHOLD:
        print(f"R4: [POSITIVE] Excessive high density detected ({max_density:.4f}).")
        return 1

    # R5: Abnormal Alignment Angle (Dislocation/Severe Fracture)
    if simulated_misalignment_angle > ABNORMAL_ALIGNMENT_ANGLE:
        print(f"R5: [POSITIVE] Misalignment angle too high ({simulated_misalignment_angle:.2f}°).")
        return 1

    # R6: Bone Length Ratio (Deformity/Shortening)
    if simulated_length_ratio_deviation > 0.07:
        print(f"R6: [POSITIVE] Bone length deviation too large ({simulated_length_ratio_deviation:.3f}).")
        return 1
    
    # R7: Bone Discontinuities (The classic fracture pattern)
    if simulated_discontinuity_score > 0.6:
        print(f"R7: [POSITIVE] Significant bone discontinuity detected ({simulated_discontinuity_score:.4f}).")
        return 1

    # R8: Low Bone Density (Osteopenia/Bone Loss)
    if simulated_bone_density < LOW_DENSITY_THRESHOLD:
        print(f"R8: [POSITIVE] Low bone density in ROI ({simulated_bone_density:.4f}).")
        return 1
    
    # R10: Joint Widening (Effusion/Ligament Damage)
    if simulated_joint_distance > MAX_JOINT_DISTANCE:
        print(f"R10: [POSITIVE] Joint distance is abnormally wide ({simulated_joint_distance:.2f}).")
        return 1

    # R9: Default Negative (No Abnormality Found)
    print("R9: [NEGATIVE] No primary abnormality rules were triggered.")
    return 0


def main():
    # --- Example Usage ---
    
    # 1. Define image paths for testing (These paths would point to your cleaned MURA images)
    path_negative = "/Users/yasirkhan/Developer/ISD_Project/Assignment 2/processed_dataset/train/XR_ELBOW/patient00011_study1_negative_image1.png"
    path_positive = "/Users/yasirkhan/Developer/ISD_Project/Assignment 2/processed_dataset/train/XR_ELBOW/patient00069_study1_positive_image4.png"
    
    # --- Test Case 1: Likely Negative Image ---
    
    # Load and generate mock data/features based on the path
    image_data_negative = load_image_by_path(path_negative)
    
    print("\n--- Running Test Case 1: Negative Expectation ---")
    result_negative = rule_based_mura_classifier(image_data_negative)
    print(f"\nFinal Classification Result for NEGATIVE PATH: {'Positive' if result_negative == 1 else 'Negative'}")
    
    print("\n" + "="*40)
    
    # --- Test Case 2: Likely Positive Image (Fracture/Misalignment) ---
    
    # Load and generate mock data/features based on the path
    image_data_positive = load_image_by_path(path_positive)
    
    print("\n--- Running Test Case 2: Positive Expectation ---")
    result_positive = rule_based_mura_classifier(image_data_positive)
    print(f"\nFinal Classification Result for POSITIVE PATH: {'Positive' if result_positive == 1 else 'Negative'}")


if __name__ == "__main__":
    main()