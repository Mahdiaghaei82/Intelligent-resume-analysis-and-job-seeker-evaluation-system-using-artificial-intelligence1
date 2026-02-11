"""
==========================================
بخش 2: Data Preprocessing
File: src/data_processing/preprocessing.py
==========================================

ماژول پاکسازی و نرمال‌سازی داده‌ها
"""

import pandas as pd
import numpy as np
import re
import logging
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from typing import List, Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    کلاس اصلی برای پیش‌پردازش داده‌ها
    """
    
    def __init__(self, scaling_method: str = 'standard'):
        """
        Args:
            scaling_method: 'standard' or 'minmax'
        """
        if scaling_method == 'standard':
            self.scaler = StandardScaler()
        elif scaling_method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")
        
        self.label_encoders = {}
        self.is_fitted = False
    
    # ==========================================
    # Text Cleaning
    # ==========================================
    
    def clean_text(self, text: str) -> str:
        """پاکسازی متن"""
        if pd.isna(text) or text is None:
            return ""
        
        text = str(text)
        
        # حذف کاراکترهای خاص
        text = re.sub(r'[^\w\s\-\.]', ' ', text)
        
        # حذف فاصله‌های اضافی
        text = re.sub(r'\s+', ' ', text)
        
        # lowercase
        text = text.lower().strip()
        
        return text
    
    def clean_text_column(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """پاکسازی ستون‌های متنی"""
        logger.info(f" Cleaning text columns: {columns}")
        
        df_clean = df.copy()
        
        for col in columns:
            if col in df.columns:
                df_clean[col] = df_clean[col].apply(self.clean_text)
        
        return df_clean
    
    # ==========================================
    # Missing Values
    # ==========================================
    
    def handle_missing_values(self, df: pd.DataFrame, 
                             strategy: Dict[str, str] = None) -> pd.DataFrame:
        """
        مدیریت مقادیر گمشده
        
        Args:
            strategy: {'column_name': 'mean'|'median'|'mode'|'drop'|'fill_value'}
        """
        logger.info(" Handling missing values...")
        
        df_clean = df.copy()
        
        if strategy is None:
            strategy = {}
        
        # آمار اولیه
        missing_before = df_clean.isnull().sum().sum()
        logger.info(f"   Missing values before: {missing_before}")
        
        # Numerical columns
        numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if df_clean[col].isnull().any():
                if col in strategy:
                    method = strategy[col]
                    if method == 'mean':
                        df_clean[col].fillna(df_clean[col].mean(), inplace=True)
                    elif method == 'median':
                        df_clean[col].fillna(df_clean[col].median(), inplace=True)
                    elif method == 'drop':
                        df_clean.dropna(subset=[col], inplace=True)
                    elif isinstance(method, (int, float)):
                        df_clean[col].fillna(method, inplace=True)
                else:
                    # default: median
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
        
        # Categorical columns
        categorical_cols = df_clean.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if df_clean[col].isnull().any():
                if col in strategy:
                    method = strategy[col]
                    if method == 'mode':
                        mode_val = df_clean[col].mode()
                        if len(mode_val) > 0:
                            df_clean[col].fillna(mode_val[0], inplace=True)
                    elif method == 'drop':
                        df_clean.dropna(subset=[col], inplace=True)
                    elif isinstance(method, str):
                        df_clean[col].fillna(method, inplace=True)
                else:
                    # default: mode or 'Unknown'
                    mode_val = df_clean[col].mode()
                    fill_value = mode_val[0] if len(mode_val) > 0 else "Unknown"
                    df_clean[col].fillna(fill_value, inplace=True)
        
        missing_after = df_clean.isnull().sum().sum()
        logger.info(f"   Missing values after: {missing_after}")
        logger.info(f" Handled {missing_before - missing_after} missing values")
        
        return df_clean
    
    # ==========================================
    # Outlier Detection & Removal
    # ==========================================
    
    def detect_outliers_iqr(self, df: pd.DataFrame, 
                           column: str, 
                           multiplier: float = 1.5) -> pd.Series:
        """تشخیص outliers با IQR method"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
        
        return outliers
    
    def detect_outliers_zscore(self, df: pd.DataFrame, 
                              column: str, 
                              threshold: float = 3.0) -> pd.Series:
        """تشخیص outliers با Z-score method"""
        mean = df[column].mean()
        std = df[column].std()
        
        z_scores = np.abs((df[column] - mean) / std)
        outliers = z_scores > threshold
        
        return outliers
    
    def remove_outliers(self, df: pd.DataFrame, 
                       columns: List[str], 
                       method: str = 'iqr',
                       **kwargs) -> pd.DataFrame:
        """حذف outliers"""
        logger.info(f" Removing outliers from {columns} using {method}")
        
        df_clean = df.copy()
        initial_count = len(df_clean)
        
        for col in columns:
            if col not in df_clean.columns:
                logger.warning(f" Column {col} not found")
                continue
            
            if method == 'iqr':
                outliers = self.detect_outliers_iqr(
                    df_clean, col, 
                    kwargs.get('multiplier', 1.5)
                )
            elif method == 'zscore':
                outliers = self.detect_outliers_zscore(
                    df_clean, col,
                    kwargs.get('threshold', 3.0)
                )
            else:
                raise ValueError(f"Unknown method: {method}")
            
            df_clean = df_clean[~outliers]
        
        removed_count = initial_count - len(df_clean)
        logger.info(f" Removed {removed_count} outliers ({removed_count/initial_count*100:.2f}%)")
        
        return df_clean
    
    # ==========================================
    # Feature Scaling
    # ==========================================
    
    def normalize_features(self, df: pd.DataFrame, 
                          feature_cols: List[str],
                          fit: bool = True) -> pd.DataFrame:
        """نرمال‌سازی ویژگی‌های عددی"""
        logger.info(f" Normalizing features: {feature_cols}")
        
        df_normalized = df.copy()
        
        # فقط ستون‌هایی که وجود دارند
        existing_cols = [col for col in feature_cols if col in df.columns]
        
        if not existing_cols:
            logger.warning(" No valid columns to normalize")
            return df_normalized
        
        if fit:
            df_normalized[existing_cols] = self.scaler.fit_transform(
                df[existing_cols]
            )
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            df_normalized[existing_cols] = self.scaler.transform(
                df[existing_cols]
            )
        
        logger.info(f" Normalized {len(existing_cols)} features")
        
        return df_normalized
    
    # ==========================================
    # Categorical Encoding
    # ==========================================
    
    def encode_categorical(self, df: pd.DataFrame, 
                          columns: List[str],
                          method: str = 'label') -> pd.DataFrame:
        """
        Encoding متغیرهای categorical
        
        Args:
            method: 'label' or 'onehot'
        """
        logger.info(f" Encoding categorical features: {columns}")
        
        df_encoded = df.copy()
        
        if method == 'label':
            for col in columns:
                if col not in df.columns:
                    continue
                
                le = LabelEncoder()
                df_encoded[col + '_encoded'] = le.fit_transform(
                    df[col].astype(str)
                )
                self.label_encoders[col] = le
        
        elif method == 'onehot':
            df_encoded = pd.get_dummies(
                df_encoded, 
                columns=columns, 
                prefix=columns
            )
        
        else:
            raise ValueError(f"Unknown encoding method: {method}")
        
        logger.info(f" Encoded {len(columns)} categorical features")
        
        return df_encoded
    
    # ==========================================
    # Data Validation
    # ==========================================
    
    def validate_data(self, df: pd.DataFrame, 
                     required_columns: List[str]) -> bool:
        """بررسی صحت داده‌ها"""
        logger.info("  Validating data...")
        
        missing_cols = set(required_columns) - set(df.columns)
        
        if missing_cols:
            logger.error(f" Missing columns: {missing_cols}")
            return False
        
        # بررسی تعداد سطرها
        if len(df) == 0:
            logger.error(" DataFrame is empty")
            return False
        
        # بررسی duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f" Found {duplicates} duplicate rows")
        
        logger.info(" Data validation passed")
        return True
    
    # ==========================================
    # Full Pipeline
    # ==========================================
    
    def preprocess_pipeline(self, df: pd.DataFrame,
                           numerical_cols: List[str],
                           categorical_cols: List[str],
                           text_cols: List[str] = None,
                           remove_outliers_from: List[str] = None,
                           missing_value_strategy: Dict = None) -> pd.DataFrame:
        """
        Pipeline کامل پیش‌پردازش
        
        Returns:
            DataFrame پردازش شده
        """
        logger.info("=" * 70)
        logger.info(" Starting Data Preprocessing Pipeline")
        logger.info("=" * 70)
        
        df_processed = df.copy()
        
        # 1. Clean text columns
        if text_cols:
            df_processed = self.clean_text_column(df_processed, text_cols)
        
        # 2. Handle missing values
        df_processed = self.handle_missing_values(
            df_processed, 
            strategy=missing_value_strategy
        )
        
        # 3. Remove outliers
        if remove_outliers_from:
            df_processed = self.remove_outliers(
                df_processed,
                remove_outliers_from,
                method='iqr'
            )
        
        # 4. Encode categorical
        if categorical_cols:
            df_processed = self.encode_categorical(
                df_processed,
                categorical_cols,
                method='label'
            )
        
        # 5. Normalize numerical
        if numerical_cols:
            df_processed = self.normalize_features(
                df_processed,
                numerical_cols,
                fit=True
            )
        
        logger.info("=" * 70)
        logger.info(" Preprocessing Pipeline Complete!")
        logger.info(f"   Initial rows: {len(df)}")
        logger.info(f"   Final rows: {len(df_processed)}")
        logger.info(f"   Columns: {len(df_processed.columns)}")
        logger.info("=" * 70)
        
        return df_processed
    
    # ==========================================
    # Save/Load Preprocessor
    # ==========================================
    
    def save_preprocessor(self, filepath: str):
        """ذخیره preprocessor"""
        import joblib
        
        state = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(state, filepath)
        logger.info(f" Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str):
        """بارگذاری preprocessor"""
        import joblib
        
        state = joblib.load(filepath)
        
        self.scaler = state['scaler']
        self.label_encoders = state['label_encoders']
        self.is_fitted = state['is_fitted']
        
        logger.info(f" Preprocessor loaded from {filepath}")


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    print(" Data Preprocessing module loaded")
    print("\nUsage:")
    print("  preprocessor = DataPreprocessor(scaling_method='standard')")
    print("  df_clean = preprocessor.preprocess_pipeline(")
    print("      df,")
    print("      numerical_cols=['age', 'salary'],")
    print("      categorical_cols=['education', 'department'],")
    print("      text_cols=['description']")
    print("  )")