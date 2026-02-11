"""
==========================================
بخش 6: ML Models
File: src/models/ml_models.py
==========================================

مدل‌های یادگیری ماشین برای Classification و Clustering
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple
import joblib

# ML Models
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# XGBoost
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning(" XGBoost not available")

# SHAP for explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning(" SHAP not available")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================
# Classification Model
# ==========================================

class CandidateClassifier:
    """
    مدل Classification برای پیش‌بینی موفقیت کاندیدا
    """
    
    def __init__(self, model_type: str = 'xgboost'):
        """
        Args:
            model_type: 'random_forest', 'xgboost', 'gradient_boosting'
        """
        self.model_type = model_type
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            )
        
        elif model_type == 'xgboost' and XGBOOST_AVAILABLE:
            self.model = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
        
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=5,
                random_state=42
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.feature_importance = None
        self.explainer = None
        self.is_trained = False
        
        logger.info(f" Classifier initialized: {model_type}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: Optional[np.ndarray] = None,
             y_val: Optional[np.ndarray] = None,
             tune_hyperparameters: bool = False) -> Dict:
        """
        آموزش مدل
        
        Returns:
            دیکشنری حاوی metrics
        """
        logger.info(" Training classifier...")
        logger.info(f"   Training samples: {len(X_train)}")
        logger.info(f"   Features: {X_train.shape[1]}")
        
        # Hyperparameter tuning (اختیاری)
        if tune_hyperparameters:
            logger.info(" Tuning hyperparameters...")
            self.model = self._tune_hyperparameters(X_train, y_train)
        
        # آموزش
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = self.model.feature_importances_
        
        # Cross-validation score
        cv_scores = cross_val_score(
            self.model, X_train, y_train, 
            cv=5, scoring='f1'
        )
        
        logger.info(f" Training complete!")
        logger.info(f"   CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Evaluation
        metrics = {
            'cv_f1_mean': cv_scores.mean(),
            'cv_f1_std': cv_scores.std()
        }
        
        if X_val is not None and y_val is not None:
            val_metrics = self.evaluate(X_val, y_val)
            metrics.update(val_metrics)
        
        # Initialize SHAP explainer
        if SHAP_AVAILABLE and hasattr(self.model, 'predict_proba'):
            try:
                self.explainer = shap.TreeExplainer(self.model)
                logger.info(" SHAP explainer initialized")
            except Exception as e:
                logger.warning(f" Could not initialize SHAP: {e}")
        
        return metrics
    
    def _tune_hyperparameters(self, X: np.ndarray, y: np.ndarray):
        """Hyperparameter tuning با Grid Search"""
        
        if self.model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15],
                'min_samples_split': [2, 5, 10]
            }
        
        elif self.model_type == 'xgboost':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.3]
            }
        
        else:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.3]
            }
        
        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=3,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X, y)
        
        logger.info(f"   Best params: {grid_search.best_params_}")
        logger.info(f"   Best score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """پیش‌بینی کلاس"""
        if not self.is_trained:
            raise ValueError("Model not trained yet!")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """پیش‌بینی احتمال"""
        if not self.is_trained:
            raise ValueError("Model not trained yet!")
        
        return self.model.predict_proba(X)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """ارزیابی مدل"""
        
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, average='binary'),
            'recall': recall_score(y, y_pred, average='binary'),
            'f1': f1_score(y, y_pred, average='binary'),
            'roc_auc': roc_auc_score(y, y_proba)
        }
        
        logger.info("\n Evaluation Metrics:")
        for metric, value in metrics.items():
            logger.info(f"   {metric}: {value:.4f}")
        
        # Classification report
        logger.info("\n" + classification_report(y, y_pred))
        
        return metrics
    
    def get_feature_importance(self, feature_names: List[str], 
                              top_n: int = 20) -> pd.DataFrame:
        """دریافت اهمیت features"""
        
        if self.feature_importance is None:
            logger.warning(" Feature importance not available")
            return pd.DataFrame()
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.feature_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def explain_prediction(self, X_sample: np.ndarray, 
                          feature_names: List[str]) -> pd.DataFrame:
        """توضیح پیش‌بینی با SHAP"""
        
        if not SHAP_AVAILABLE or self.explainer is None:
            logger.warning(" SHAP not available")
            return pd.DataFrame()
        
        shap_values = self.explainer.shap_values(X_sample)
        
        # برای binary classification
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        explanation_df = pd.DataFrame({
            'feature': feature_names,
            'shap_value': shap_values[0] if len(shap_values.shape) > 1 else shap_values
        }).sort_values('shap_value', key=abs, ascending=False)
        
        return explanation_df
    
    def save_model(self, filepath: str):
        """ذخیره مدل"""
        joblib.dump({
            'model': self.model,
            'model_type': self.model_type,
            'feature_importance': self.feature_importance,
            'is_trained': self.is_trained
        }, filepath)
        
        logger.info(f" Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """بارگذاری مدل"""
        state = joblib.load(filepath)
        
        self.model = state['model']
        self.model_type = state['model_type']
        self.feature_importance = state['feature_importance']
        self.is_trained = state['is_trained']
        
        logger.info(f" Model loaded from {filepath}")


# ==========================================
# Clustering Model
# ==========================================

class CandidateClustering:
    """
    مدل Clustering برای گروه‌بندی کاندیداها
    """
    
    def __init__(self, method: str = 'kmeans', n_clusters: int = 5):
        """
        Args:
            method: 'kmeans', 'dbscan', 'hierarchical'
            n_clusters: تعداد clusters (فقط برای kmeans و hierarchical)
        """
        self.method = method
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        
        if method == 'kmeans':
            self.model = KMeans(
                n_clusters=n_clusters,
                random_state=42,
                n_init=10,
                max_iter=300
            )
        
        elif method == 'dbscan':
            self.model = DBSCAN(
                eps=0.5,
                min_samples=5,
                metric='euclidean'
            )
        
        elif method == 'hierarchical':
            self.model = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage='ward'
            )
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.labels_ = None
        self.cluster_centers_ = None
        self.is_fitted = False
        
        logger.info(f" Clustering initialized: {method}")
    
    def fit(self, X: np.ndarray) -> 'CandidateClustering':
        """آموزش مدل clustering"""
        
        logger.info(f" Running {self.method} clustering...")
        logger.info(f"   Samples: {len(X)}, Features: {X.shape[1]}")
        
        # نرمال‌سازی
        X_scaled = self.scaler.fit_transform(X)
        
        # Clustering
        self.labels_ = self.model.fit_predict(X_scaled)
        
        # Cluster centers (فقط برای kmeans)
        if hasattr(self.model, 'cluster_centers_'):
            self.cluster_centers_ = self.model.cluster_centers_
        
        self.is_fitted = True
        
        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        logger.info(f" Found {n_clusters} clusters")
        
        # آمار clusters
        unique, counts = np.unique(self.labels_, return_counts=True)
        logger.info("   Cluster sizes:")
        for cluster_id, count in zip(unique, counts):
            logger.info(f"     Cluster {cluster_id}: {count} samples")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """پیش‌بینی cluster برای داده‌های جدید"""
        
        if not self.is_fitted:
            raise ValueError("Model not fitted yet!")
        
        X_scaled = self.scaler.transform(X)
        
        if hasattr(self.model, 'predict'):
            return self.model.predict(X_scaled)
        else:
            # برای hierarchical و dbscan که predict ندارند
            logger.warning(" This model doesn't support prediction on new data")
            return None
    
    def get_cluster_statistics(self, X: np.ndarray, 
                               df_original: pd.DataFrame) -> pd.DataFrame:
        """محاسبه آمار هر cluster"""
        
        if self.labels_ is None:
            raise ValueError("Model not fitted yet!")
        
        df = df_original.copy()
        df['cluster'] = self.labels_
        
        cluster_stats = []
        
        for cluster_id in sorted(df['cluster'].unique()):
            if cluster_id == -1:  # noise در DBSCAN
                continue
            
            cluster_data = df[df['cluster'] == cluster_id]
            
            stats = {
                'cluster_id': cluster_id,
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df) * 100
            }
            
            # آمار عددی
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if col in cluster_data.columns and col != 'cluster':
                    stats[f'avg_{col}'] = cluster_data[col].mean()
            
            cluster_stats.append(stats)
        
        stats_df = pd.DataFrame(cluster_stats)
        
        return stats_df
    
    def visualize_clusters_2d(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        کاهش بعد با PCA برای visualization
        
        Returns:
            (X_pca, labels)
        """
        if self.labels_ is None:
            raise ValueError("Model not fitted yet!")
        
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.fit_transform(X_scaled)
        
        return X_pca, self.labels_
    
    def save_model(self, filepath: str):
        """ذخیره مدل"""
        joblib.dump({
            'model': self.model,
            'method': self.method,
            'scaler': self.scaler,
            'pca': self.pca,
            'labels_': self.labels_,
            'is_fitted': self.is_fitted
        }, filepath)
        
        logger.info(f" Clustering model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """بارگذاری مدل"""
        state = joblib.load(filepath)
        
        self.model = state['model']
        self.method = state['method']
        self.scaler = state['scaler']
        self.pca = state['pca']
        self.labels_ = state['labels_']
        self.is_fitted = state['is_fitted']
        
        logger.info(f" Clustering model loaded from {filepath}")


# ==========================================
# Model Trainer - Helper Class
# ==========================================

class ModelTrainer:
    """
    کلاس کمکی برای آموزش و ارزیابی مدل‌ها
    """
    
    @staticmethod
    def prepare_data(df: pd.DataFrame,
                    feature_cols: List[str],
                    target_col: str,
                    test_size: float = 0.2,
                    random_state: int = 42) -> Tuple:
        """
        آماده‌سازی داده برای آموزش
        
        Returns:
            (X_train, X_test, y_train, y_test)
        """
        logger.info(" Preparing data...")
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )
        
        logger.info(f" Data prepared:")
        logger.info(f"   Train: {len(X_train)} samples")
        logger.info(f"   Test: {len(X_test)} samples")
        logger.info(f"   Features: {len(feature_cols)}")
        
        return X_train, X_test, y_train, y_test
    
    @staticmethod
    def compare_models(X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        """مقایسه مدل‌های مختلف"""
        
        logger.info(" Comparing models...")
        
        models = {
            'Random Forest': CandidateClassifier('random_forest'),
            'Gradient Boosting': CandidateClassifier('gradient_boosting')
        }
        
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = CandidateClassifier('xgboost')
        
        results = []
        
        for name, model in models.items():
            logger.info(f"\n   Training {name}...")
            
            model.train(X_train, y_train)
            metrics = model.evaluate(X_test, y_test)
            
            results.append({
                'Model': name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1': metrics['f1'],
                'ROC-AUC': metrics['roc_auc']
            })
        
        results_df = pd.DataFrame(results)
        
        logger.info("\n Model Comparison:")
        logger.info("\n" + results_df.to_string(index=False))
        
        return results_df


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    print(" ML Models module loaded")
    print("\nClassification Usage:")
    print("  classifier = CandidateClassifier('xgboost')")
    print("  classifier.train(X_train, y_train, X_val, y_val)")
    print("  predictions = classifier.predict(X_test)")
    print("  classifier.save_model('models/classifier.pkl')")
    
    print("\nClustering Usage:")
    print("  clustering = CandidateClustering('kmeans', n_clusters=5)")
    print("  clustering.fit(X)")
    print("  stats = clustering.get_cluster_statistics(X, df)")
    print("  clustering.save_model('models/clustering.pkl')")