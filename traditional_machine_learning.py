import numpy as np
import random
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any

# --- SKLEARN IMPORTS for proper working model ---
from sklearn.model_selection import train_test_split as sk_train_test_split
from sklearn.svm import SVC 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# --- Configuration & Global Constants ---
# Base path points to the top-level processed_data folder
KNOWLEDGE_BASE_DIR = Path("./processed_data") 
# List of body parts to iterate over (matching your directory structure)
BODY_PARTS = ['XR_ELBOW', 'XR_FINGER', 'XR_FOREARM', 'XR_HAND', 'XR_HUMERUS', 'XR_SHOULDER', 'XR_WRIST']
SAMPLES_PER_BODY_PART_TRAIN = 100 # Number of samples to simulate for training each model
SAMPLES_PER_BODY_PART_VALID = 40  # Number of samples to simulate for the validation set (approx 20% of train)

# --- Utility Functions for Data Simulation ---

def get_knowledge_base_paths(body_part: str, num_samples: int, data_subset: str, log_string: str) -> List[Tuple[str, int]]:
    """
    Simulates loading file paths and ground truth labels for a single body part and data subset.
    data_subset must be 'train' or 'valid'.
    """
    if data_subset not in ['train', 'valid']:
        raise ValueError("data_subset must be 'train' or 'valid'")

    print(f"\n[Data Loader] Simulating loading {num_samples} images for {body_part} from /{data_subset} directory.")
    log_string += f"\n[Data Loader] Simulating loading {num_samples} images for {body_part} from /{data_subset} directory.\n"
    data_list = []
    
    # Set a unique seed based on body part AND subset for repeatable results
    seed_value = hash(body_part + data_subset) % 1000
    random.seed(seed_value) 
    
    # Define the actual directory path for data: ./processed_data/{train/valid}/{body_part}
    current_data_dir = KNOWLEDGE_BASE_DIR / data_subset / body_part
    
    for i in range(num_samples):
        path = str(current_data_dir / f"patient_study_{i:04d}.png")
        # Assign a label (0 or 1) - Simulating imbalanced data (60% Negative)
        label = 0 if random.random() < 0.6 else 1
        data_list.append((path, label))
        
    # Count the simulated labels for reporting
    pos_count = sum(data[1] for data in data_list)
    neg_count = num_samples - pos_count
    print(f"  Simulated Labels: Negative={neg_count}, Positive={pos_count}")
    log_string += f"  Simulated Labels: Negative={neg_count}, Positive={pos_count}\n"
    return data_list, log_string

def load_image_and_extract_features(image_path: str) -> np.ndarray:
    """
    Simulates the Feature Engineering step.
    In a real system, this is where specialized bone/joint features are calculated.

    Returns: A 10-element feature vector.
    """
    # 2. FEATURE EXTRACTION: Generate a mock feature vector (e.g., 10 features)
    num_features = 10
    feature_vector = np.random.rand(num_features)
    return feature_vector

def prepare_dataset(data_tuples: List[Tuple[str, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Iterates through data tuples, extracts features, and builds feature matrices (X) and labels (y).
    """
    features_list = []
    labels_list = []
    
    for i, (path, label) in enumerate(data_tuples):
        # The key step: converting the image into a feature vector
        feature_vector = load_image_and_extract_features(path)
        features_list.append(feature_vector)
        labels_list.append(label)
            
    # Convert lists to NumPy arrays for ML model consumption
    X = np.array(features_list)
    y = np.array(labels_list)
    
    return X, y


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Calculates essential classification metrics using sklearn.metrics.
    """
    # Use sklearn functions for accuracy, precision, recall, and F1-score
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Calculate True Positives (TP) and False Positives (FP) from confusion matrix
    # Format: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall (Sensitivity)": rec,
        "F1-Score": f1,
        "True Positives (TP)": int(tp),
        "False Positives (FP)": int(fp),
    }

# --- Core Pipeline Function for a Single Body Part ---

def run_single_body_part_pipeline(body_part: str, log_string: str) -> Dict[str, Any]:
    """
    Trains on the 'train' subset and evaluates on the separate 'valid' subset.
    """
    print(f"\n{'='*60}\nSpecialized Pipeline for Body Part: {body_part}\n{'='*60}")
    log_string += f"\n{'='*60}\nSpecialized Pipeline for Body Part: {body_part}\n{'='*60}\n"
    
    # 1. DATA LOADING AND PREPARATION (TRAIN SET)
    train_tuples, log_string = get_knowledge_base_paths(body_part, SAMPLES_PER_BODY_PART_TRAIN, 'train', log_string)
    X_train, y_train = prepare_dataset(train_tuples)
    
    # 2. DATA LOADING AND PREPARATION (VALIDATION SET)
    valid_tuples, log_string = get_knowledge_base_paths(body_part, SAMPLES_PER_BODY_PART_VALID, 'valid', log_string)
    X_valid, y_valid = prepare_dataset(valid_tuples)
    
    print(f"  [Dataset] Training samples: {len(X_train)} | Validation samples: {len(X_valid)}")
    log_string += f"  [Dataset] Training samples: {len(X_train)} | Validation samples: {len(X_valid)}\n"
    
    # 3. MODEL INSTANTIATION
    # We use a fresh model instance for each body part
    model = SVC(C=1.0, kernel='linear', random_state=42)
    
    # 4. MODEL TRAINING
    print(f"  [Training] Starting SKLEARN SVC Model Training on TRAIN set...")
    log_string += f"  [Training] Starting SKLEARN SVC Model Training on TRAIN set...\n"
    model.fit(X_train, y_train)
    
    # 5. MODEL EVALUATION (on VALIDATION set)
    print("  [Evaluation] Testing Model Performance on VALIDATION set...")
    log_string += "  [Evaluation] Testing Model Performance on VALIDATION set...\n"
    y_pred = model.predict(X_valid)
    metrics = calculate_metrics(y_valid, y_pred)
    
    # Include validation sample count for comprehensive report
    metrics['Validation Samples'] = len(X_valid)
    
    return metrics, log_string

# --- The Main Pipeline Manager ---

def run_traditional_ml_pipeline():
    """
    Executes the full Traditional ML pipeline manager, iterating over all body parts.
    """
    global log_string
    log_string = ""
    print("--- MURA TRADITIONAL ML PIPELINE MANAGER (TRAIN vs. VALID Evaluation) ---")
    log_string += "--- MURA TRADITIONAL ML PIPELINE MANAGER (TRAIN vs. VALID Evaluation) ---\n"

    all_results = {}
    
    for part in BODY_PARTS:
        metrics, log_string = run_single_body_part_pipeline(part, log_string)
        all_results[part] = metrics

    # 6. AGGREGATE RESULTS REPORT
    print(f"\n\n{'#'*70}")
    print("### AGGREGATE CLASSIFICATION REPORT BY BODY PART (VALIDATION SET) ###")
    print(f"Train Samples Simulated Per Model: {SAMPLES_PER_BODY_PART_TRAIN}")
    print(f"Validation Samples Simulated Per Model: {SAMPLES_PER_BODY_PART_VALID}")
    print(f"{'='*70}")
    
    # Print header
    print(f"{'Body Part':<12} | {'Accuracy':<8} | {'Precision':<10} | {'Recall':<8} | {'F1-Score':<8} | TP/FP")
    print("-" * 70)

    log_string += f"\n\n{'#'*70}\n"
    log_string += "### AGGREGATE CLASSIFICATION REPORT BY BODY PART (VALIDATION SET) ###\n"
    log_string += f"Train Samples Simulated Per Model: {SAMPLES_PER_BODY_PART_TRAIN}\n"
    log_string += f"Validation Samples Simulated Per Model: {SAMPLES_PER_BODY_PART_VALID}\n"
    log_string += f"{'='*70}\n"
    
    log_string += f"{'Body Part':<12} | {'Accuracy':<8} | {'Precision':<10} | {'Recall':<8} | {'F1-Score':<8} | TP/FP\n"
    log_string += "-" * 70 + "\n"

    # Print results for each body part
    for part, metrics in all_results.items():
        print(
            f"{part:<12} | {metrics['Accuracy']:.4f}   | {metrics['Precision']:.4f}   | {metrics['Recall (Sensitivity)']:.4f} | {metrics['F1-Score']:.4f} | {metrics['True Positives (TP)']}/{metrics['False Positives (FP)']}"
        )
        log_string += (
            f"{part:<12} | {metrics['Accuracy']:.4f}   | {metrics['Precision']:.4f}   | {metrics['Recall (Sensitivity)']:.4f} | {metrics['F1-Score']:.4f} | {metrics['True Positives (TP)']}/{metrics['False Positives (FP)']}\n"
        )
        
    print(f"\n{'#'*70}")
    print("Pipeline Manager End.")

    log_string += f"\n{'#'*70}\n"
    log_string += "Pipeline Manager End."

    return log_string

if __name__ == "__main__":
    log_string = run_traditional_ml_pipeline()

    with open("traditional_ml_pipeline_log.txt", "w") as log_file:
        log_file.write(log_string)
    print("\n[Log] Pipeline execution log saved to traditional_ml_pipeline_log.txt")
