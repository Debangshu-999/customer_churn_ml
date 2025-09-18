"""
Functional Model Training and Evaluation Script for Kaggle Telco Customer Churn
- Pure function-based approach (no classes)
- Uses hyperparameters from YAML config file
- Handles path resolution robustly
- MLflow experiment tracking
- Saves best model and artifacts
"""

import os
import yaml
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Sklearn imports
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, confusion_matrix
)

# ML model imports
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print(" XGBoost not available. Install with: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print(" LightGBM not available. Install with: pip install lightgbm")


def setup_project_paths():
    """Setup project root and all required paths"""
    # Determine project root directory
    try:
        project_root = Path(__file__).resolve().parents[2]
    except NameError:
        cwd = Path.cwd()
        if cwd.name == "notebooks":
            project_root = cwd.parent
        else:
            project_root = cwd    

    print(f" Project root: {project_root}")

    # Setup all paths
    paths = {
        'project_root': project_root,
        'config_path': project_root / "config" / "config_kaggle.yaml",
        'processed_data_path': project_root / "data" / "processed" / "processed_data.joblib",
        'preprocessor_path': project_root / "models" / "preprocessor.joblib",
        'models_dir': project_root / "models"
    }



    print(f" Processed data path: {paths['processed_data_path']}")
    print(f" Preprocessor path: {paths['preprocessor_path']}")
    print(f" Models directory: {paths['models_dir']}")

    return paths


def load_config(config_path):
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f" Config loaded from: {config_path}")
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ Config file not found: {config_path}")


def load_preprocessed_data(paths):
    """Load preprocessed data and preprocessor artifacts"""
    print("\n LOADING DATA AND PREPROCESSOR")
    print("=" * 45)

    # Check if files exist
    if not paths['processed_data_path'].exists():
        raise FileNotFoundError(f"❌ Processed data not found: {paths['processed_data_path']}")

    if not paths['preprocessor_path'].exists():
        raise FileNotFoundError(f"❌ Preprocessor not found: {paths['preprocessor_path']}")

    # Load processed data
    processed_data = joblib.load(paths['processed_data_path'])
    print(f" Loaded processed data: {processed_data['X_transformed'].shape}")

    # Load preprocessor artifacts  
    preprocessor_artifacts = joblib.load(paths['preprocessor_path'])
    print(f" Loaded preprocessor artifacts")

    data = {
        'X': processed_data['X_transformed'],
        'y': processed_data['y_encoded'],
        'preprocessor': preprocessor_artifacts['preprocessor'],
        'label_encoder': preprocessor_artifacts['label_encoder'],
        'feature_names': processed_data.get('feature_names', [])
    }

    print(f" Dataset shape: {data['X'].shape}")
    print(f" Target distribution: {np.bincount(data['y'])}")

    # Calculate class distribution
    churn_rate = (data['y'] == 1).mean() * 100
    print(f" Churn rate: {churn_rate:.1f}%")

    return data


def create_train_test_split(X, y, config):
    """Create stratified train-test split"""
    print("\n CREATING TRAIN-TEST SPLIT")
    print("=" * 35)

    test_size = config['data'].get('train_test_split', 0.2)
    validation_split = config['data'].get('validation_split', 0.1)
    random_state = config['data'].get('random_state', 42)

    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )

    # Second split: separate train and validation
    val_size_adjusted = validation_split / (1 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=y_temp
    )

    print(f"Train samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    # Verify class distributions
    train_churn_rate = (y_train == 1).mean() * 100
    val_churn_rate = (y_val == 1).mean() * 100
    test_churn_rate = (y_test == 1).mean() * 100

    print(f" Train churn rate: {train_churn_rate:.1f}%")
    print(f" Validation churn rate: {val_churn_rate:.1f}%")
    print(f" Test churn rate: {test_churn_rate:.1f}%")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test
    }


def initialize_models(config):
    """Initialize models based on config and availability"""
    print("\n INITIALIZING MODELS")
    print("=" * 25)

    models = {}
    param_grids = {}

    random_state = config['data'].get('random_state', 42)

    # Logistic Regression
    if 'logistic_regression' in config['models']['algorithms']:
        models['logistic_regression'] = LogisticRegression(
            max_iter=1000, 
            random_state=random_state
        )
        print(" Logistic Regression initialized")

    # Random Forest
    if 'random_forest' in config['models']['algorithms']:
        models['random_forest'] = RandomForestClassifier(
            random_state=random_state,
            n_jobs=-1
        )
        param_grids['random_forest'] = config['models']['random_forest']
        print(" Random Forest initialized")

    # XGBoost
    if 'xgboost' in config['models']['algorithms'] and XGBOOST_AVAILABLE:
        models['xgboost'] = XGBClassifier(
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        param_grids['xgboost'] = config['models']['xgboost']
        print(" XGBoost initialized")
    elif 'xgboost' in config['models']['algorithms']:
        print(" XGBoost requested but not available")

    # LightGBM
    if 'lightgbm' in config['models']['algorithms'] and LIGHTGBM_AVAILABLE:
        models['lightgbm'] = LGBMClassifier(
            random_state=random_state,
            verbose=-1
        )
        param_grids['lightgbm'] = config['models']['lightgbm']
        print(" LightGBM initialized")
    elif 'lightgbm' in config['models']['algorithms']:
        print(" LightGBM requested but not available")

    print(f" Total models to train: {len(models)}")

    return models, param_grids


def evaluate_model(model, X_test, y_test):
    """Comprehensive model evaluation"""

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
    }

    if y_prob is not None:
        metrics['roc_auc'] = roc_auc_score(y_test, y_prob)

    # Classification report and confusion matrix
    class_report = classification_report(y_test, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred)

    return metrics, class_report, conf_matrix, y_pred, y_prob


def train_single_model(name, model, param_grid, data_splits, config):
    """Train a single model with optional hyperparameter tuning"""
    print(f"\nTraining {name.upper()}")
    print("=" * 30)

    start_time = datetime.now()

    X_train = data_splits['X_train']
    y_train = data_splits['y_train']
    X_val = data_splits['X_val']
    y_val = data_splits['y_val']

    if param_grid and config['models'].get('hyperparameter_tuning', False):
        # Hyperparameter tuning with GridSearchCV
        print("🔍 Performing hyperparameter tuning...")

        cv_folds = config['models'].get('cv_folds', 5)

        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
            scoring='f1',
            n_jobs=-1,
            verbose=1,
            error_score='raise'
        )

        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_

        print(f" Best parameters: {grid_search.best_params_}")
        print(f" Best CV F1 score: {grid_search.best_score_:.4f}")

    else:
        # Train with default parameters
        print("🏃 Training with default parameters...")
        best_model = model.fit(X_train, y_train)

    training_time = (datetime.now() - start_time).total_seconds()
    print(f" Training time: {training_time:.2f} seconds")

    # Evaluate on validation set
    val_metrics, val_class_report, val_conf_matrix, val_y_pred, val_y_prob = evaluate_model(
        best_model, X_val, y_val
    )

    print(f"\n {name.upper()} VALIDATION RESULTS:")
    for metric, value in val_metrics.items():
        print(f"  {metric.capitalize()}: {value:.4f}")

    return {
        'model': best_model,
        'metrics': val_metrics,
        'class_report': val_class_report,
        'conf_matrix': val_conf_matrix,
        'training_time': training_time
    }


def train_all_models(models, param_grids, data_splits, config):
    """Train all models and track with MLflow"""
    print("\nTRAINING ALL MODELS")
    print("=" * 25)

    # Set MLflow experiment
    experiment_name = config['mlflow']['experiment_name']
    mlflow.set_experiment(experiment_name)

    results = {}
    best_f1_score = -1
    best_model_name = None

    with mlflow.start_run(run_name=f"Multi_Model_Training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):

        for name, model in models.items():
            param_grid = param_grids.get(name, None)

            # Train model
            result = train_single_model(name, model, param_grid, data_splits, config)

            # Log metrics to MLflow
            with mlflow.start_run(run_name=name, nested=True):
                for metric_name, value in result['metrics'].items():
                    mlflow.log_metric(metric_name, value)

                mlflow.log_metric('training_time_seconds', result['training_time'])
                mlflow.sklearn.log_model(result['model'], name)

            # Store results
            results[name] = result

            # Track best model
            if result['metrics']['f1_score'] > best_f1_score:
                best_f1_score = result['metrics']['f1_score']
                best_model_name = name

    print(f"\n BEST MODEL: {best_model_name.upper()}")
    print(f"Best F1 Score: {best_f1_score:.4f}")

    return results, best_model_name, best_f1_score


def test_final_model(results, best_model_name, data_splits):
    """Evaluate best model on held-out test set"""
    print("\nFINAL TEST EVALUATION")
    print("=" * 25)

    best_model = results[best_model_name]['model']
    X_test = data_splits['X_test']
    y_test = data_splits['y_test']

    # Evaluate on test set
    test_metrics, test_class_report, test_conf_matrix, test_y_pred, test_y_prob = evaluate_model(
        best_model, X_test, y_test
    )

    print(f"\n{best_model_name.upper()} TEST RESULTS:")
    for metric, value in test_metrics.items():
        print(f"  {metric.capitalize()}: {value:.4f}")

    print("\n Detailed Classification Report:")
    print(classification_report(y_test, test_y_pred))

    print(f"\nConfusion Matrix:")
    print(test_conf_matrix)

    # Store test results
    results[best_model_name]['test_metrics'] = test_metrics
    results[best_model_name]['test_class_report'] = test_class_report
    results[best_model_name]['test_conf_matrix'] = test_conf_matrix

    return results


def save_model_artifacts(results, best_model_name, paths):
    """Save trained models and results"""
    print("\n SAVING ARTIFACTS")
    print("=" * 20)

    models_dir = paths['models_dir']

    # Save best model
    best_model_path = models_dir / f"{best_model_name}_best_model.joblib"
    joblib.dump(results[best_model_name]['model'], best_model_path)
    print(f"Best model saved: {best_model_path}")

    # Save all models
    for name, result in results.items():
        model_path = models_dir / f"{name}_model.joblib"
        joblib.dump(result['model'], model_path)
        print(f"{name} model saved: {model_path}")

    # Save training results
    results_path = models_dir / "training_results.joblib"
    joblib.dump(results, results_path)
    print(f"Training results saved: {results_path}")

    return models_dir


def create_summary_report(results, paths):
    """Create summary report of all models"""
    print("\n MODEL COMPARISON SUMMARY")
    print("=" * 35)

    summary_data = []
    for name, result in results.items():
        metrics = result['metrics']
        summary_data.append({
            'Model': name.replace('_', ' ').title(),
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1 Score': f"{metrics['f1_score']:.4f}",
            'ROC AUC': f"{metrics.get('roc_auc', 'N/A')}" if metrics.get('roc_auc') != None else 'N/A',
            'Training Time (s)': f"{result['training_time']:.2f}"
        })

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    # Save summary
    summary_path = paths['models_dir'] / "model_comparison_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n Summary saved: {summary_path}")

    return summary_df


def main():
    """Main training pipeline function"""
    print( "STARTING TELCO CHURN MODEL TRAINING PIPELINE")
    print("=" * 55)

    try:
        # Setup paths
        paths = setup_project_paths()

        # Load configuration
        config = load_config(paths['config_path'])

        # Load data
        data = load_preprocessed_data(paths)

        # Create train-test split
        data_splits = create_train_test_split(data['X'], data['y'], config)

        # Initialize models
        models, param_grids = initialize_models(config)

        # Train all models
        results, best_model_name, best_f1_score = train_all_models(
            models, param_grids, data_splits, config
        )

        # Final test evaluation
        results = test_final_model(results, best_model_name, data_splits)

        # Save artifacts
        save_model_artifacts(results, best_model_name, paths)

        # Create summary report
        create_summary_report(results, paths)

        print("\n TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print(f" Best model: {best_model_name}")
        print(f" Best F1 score: {best_f1_score:.4f}")

        return True

    except Exception as e:
        print(f"\n ERROR IN TRAINING PIPELINE: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()

    if success:
        print("\n Training completed successfully!")
    else:
        print("\nTraining failed!")
