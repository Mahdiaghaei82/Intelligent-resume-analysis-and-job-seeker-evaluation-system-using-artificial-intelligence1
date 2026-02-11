"""
==========================================
بخش 3: Feature Extraction
File: src/data_processing/feature_extractor.py
==========================================

استخراج ویژگی‌های عددی و متنی از رزومه‌ها
"""

import pandas as pd
import numpy as np
import json
import logging
from typing import List, Dict, Optional
from sklearn.feature_extraction.text import TfidfVectorizer

# BERT embeddings
try:
    from sentence_transformers import SentenceTransformer
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False
    logging.warning(" sentence-transformers not installed. BERT features disabled.")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureExtractor:
    """
    کلاس استخراج ویژگی‌های پیشرفته از رزومه‌ها
    """
    
    def __init__(self, use_bert: bool = True, bert_model: str = 'all-MiniLM-L6-v2'):
        """
        Args:
            use_bert: استفاده از BERT embeddings
            bert_model: نام مدل BERT
        """
        self.use_bert = use_bert and BERT_AVAILABLE
        
        if self.use_bert:
            try:
                logger.info(f" Loading BERT model: {bert_model}")
                self.bert_model = SentenceTransformer(bert_model)
                logger.info(" BERT model loaded successfully")
            except Exception as e:
                logger.error(f" Failed to load BERT: {e}")
                self.use_bert = False
                self.bert_model = None
        else:
            self.bert_model = None
        
        self.tfidf_vectorizer = TfidfVectorizer(max_features=100)
    
    # ==========================================
    # Numerical Features
    # ==========================================
    
    def extract_numerical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        استخراج ویژگی‌های عددی ساده
        """
        logger.info(" Extracting numerical features...")
        
        features = pd.DataFrame()
        
        # 1. تعداد مهارت‌ها
        if 'skills' in df.columns:
            features['num_skills'] = df['skills'].apply(
                lambda x: len(json.loads(x)) if x and isinstance(x, str) else 0
            )
        
        # 2. سال‌های تجربه
        if 'experience_years' in df.columns:
            features['experience_years'] = df['experience_years'].fillna(0)
        
        # 3. سطح تحصیلات (Ordinal)
        if 'education_level' in df.columns:
            education_map = {
                'Unknown': 0,
                'High School': 1,
                'Associate': 2,
                'Bachelors': 3,
                'Masters': 4,
                'PhD': 5
            }
            features['education_score'] = df['education_level'].map(education_map).fillna(0)
        
        # 4. تعداد شرکت‌ها
        if 'num_companies' in df.columns:
            features['num_companies'] = df['num_companies'].fillna(0)
        
        # 5. تعداد گواهینامه‌ها
        if 'num_certifications' in df.columns:
            features['num_certifications'] = df['num_certifications'].fillna(0)
        
        # 6. طول متن رزومه (تعداد کلمات)
        if 'text_length' in df.columns:
            features['text_length'] = df['text_length'].fillna(0)
        
        logger.info(f" Extracted {len(features.columns)} numerical features")
        
        return features
    
    # ==========================================
    # Derived Features
    # ==========================================
    
    def extract_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        ویژگی‌های مشتق شده (محاسباتی)
        """
        logger.info(" Extracting derived features...")
        
        features = pd.DataFrame()
        
        # 1. تنوع مهارت (Skill Diversity)
        if 'skills' in df.columns:
            features['skill_diversity'] = df['skills'].apply(
                lambda x: len(set(json.loads(x))) / max(len(json.loads(x)), 1) 
                if x and isinstance(x, str) else 0
            )
        
        # 2. نرخ رشد شغلی (Career Growth Rate)
        # تعداد شرکت‌ها / سال‌های تجربه
        if 'num_companies' in df.columns and 'experience_years' in df.columns:
            features['career_growth_rate'] = df.apply(
                lambda row: row['num_companies'] / max(row['experience_years'], 1),
                axis=1
            )
        
        # 3. Job Hopping Score (بالاتر = زیاد جابجا شده)
        if 'num_companies' in df.columns and 'experience_years' in df.columns:
            features['job_hopping_score'] = df.apply(
                lambda row: min(row['num_companies'] / max(row['experience_years'], 1) * 10, 10),
                axis=1
            )
        
        # 4. تراکم مهارت (Skill Density)
        # تعداد مهارت‌ها نسبت به طول رزومه
        if 'num_skills' in df.columns and 'text_length' in df.columns:
            features['skill_density'] = df.apply(
                lambda row: row['num_skills'] / max(row['text_length'], 1) * 1000,
                axis=1
            )
        
        # 5. Experience per Company (میانگین سابقه در هر شرکت)
        if 'experience_years' in df.columns and 'num_companies' in df.columns:
            features['avg_tenure'] = df.apply(
                lambda row: row['experience_years'] / max(row['num_companies'], 1),
                axis=1
            )
        
        # 6. Education to Experience Ratio
        if 'education_score' in df.columns and 'experience_years' in df.columns:
            features['edu_exp_ratio'] = df.apply(
                lambda row: row['education_score'] / max(row['experience_years'], 1),
                axis=1
            )
        
        logger.info(f" Extracted {len(features.columns)} derived features")
        
        return features
    
    # ==========================================
    # Text Embeddings
    # ==========================================
    
    def extract_bert_embeddings(self, texts: List[str], 
                                batch_size: int = 32) -> np.ndarray:
        """
        تولید BERT embeddings
        
        Args:
            texts: لیست متن‌ها
            batch_size: اندازه batch برای پردازش
        
        Returns:
            ماتریس embeddings (n_samples, embedding_dim)
        """
        if not self.use_bert:
            logger.warning(" BERT not available")
            return np.zeros((len(texts), 384))  # dummy embeddings
        
        logger.info(f" Generating BERT embeddings for {len(texts)} texts...")
        
        # پاکسازی متن‌های None
        clean_texts = [str(text) if text else "" for text in texts]
        
        # تولید embeddings با batch processing
        embeddings = self.bert_model.encode(
            clean_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        logger.info(f" Generated embeddings: shape {embeddings.shape}")
        
        return embeddings
    
    def extract_tfidf_features(self, texts: List[str], 
                               fit: bool = True) -> np.ndarray:
        """
        استخراج TF-IDF features
        
        Args:
            texts: لیست متن‌ها
            fit: آیا vectorizer را fit کنیم؟
        
        Returns:
            ماتریس TF-IDF
        """
        logger.info(f" Extracting TF-IDF features...")
        
        # پاکسازی
        clean_texts = [str(text) if text else "" for text in texts]
        
        if fit:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(clean_texts)
        else:
            tfidf_matrix = self.tfidf_vectorizer.transform(clean_texts)
        
        logger.info(f" TF-IDF features: shape {tfidf_matrix.shape}")
        
        return tfidf_matrix.toarray()
    
    # ==========================================
    # Skill Matching Features
    # ==========================================
    
    def calculate_skill_match_features(self, df: pd.DataFrame,
                                      job_skills: List[str]) -> pd.DataFrame:
        """
        محاسبه features مربوط به تطابق مهارت با Job Description
        
        Args:
            df: DataFrame حاوی ستون 'skills'
            job_skills: لیست مهارت‌های مورد نیاز شغل
        
        Returns:
            DataFrame با features تطابق
        """
        logger.info(" Calculating skill match features...")
        
        features = pd.DataFrame()
        
        job_skills_set = set([s.lower() for s in job_skills])
        
        def calculate_match(skills_json):
            if not skills_json or not isinstance(skills_json, str):
                return {
                    'skill_match_ratio': 0.0,
                    'matched_skills_count': 0,
                    'missing_skills_count': len(job_skills_set),
                    'extra_skills_count': 0
                }
            
            candidate_skills = json.loads(skills_json)
            candidate_skills_set = set([s.lower() for s in candidate_skills])
            
            matched = candidate_skills_set.intersection(job_skills_set)
            missing = job_skills_set - candidate_skills_set
            extra = candidate_skills_set - job_skills_set
            
            match_ratio = len(matched) / len(job_skills_set) if job_skills_set else 0.0
            
            return {
                'skill_match_ratio': match_ratio,
                'matched_skills_count': len(matched),
                'missing_skills_count': len(missing),
                'extra_skills_count': len(extra)
            }
        
        if 'skills' in df.columns:
            match_results = df['skills'].apply(calculate_match)
            
            features['skill_match_ratio'] = [r['skill_match_ratio'] for r in match_results]
            features['matched_skills_count'] = [r['matched_skills_count'] for r in match_results]
            features['missing_skills_count'] = [r['missing_skills_count'] for r in match_results]
            features['extra_skills_count'] = [r['extra_skills_count'] for r in match_results]
        
        logger.info(f" Calculated skill match features")
        
        return features
    
    # ==========================================
    # Main Feature Matrix Creation
    # ==========================================
    
    def create_feature_matrix(self, df: pd.DataFrame,
                             include_embeddings: bool = True,
                             include_tfidf: bool = False,
                             job_skills: Optional[List[str]] = None) -> pd.DataFrame:
        """
        ایجاد ماتریس ویژگی‌های کامل
        
        Args:
            df: DataFrame اصلی
            include_embeddings: شامل BERT embeddings
            include_tfidf: شامل TF-IDF features
            job_skills: مهارت‌های Job Description
        
        Returns:
            DataFrame کامل با تمام features
        """
        logger.info("=" * 70)
        logger.info(" Creating Feature Matrix")
        logger.info("=" * 70)
        
        all_features = []
        
        # 1. Numerical features
        numerical_features = self.extract_numerical_features(df)
        all_features.append(numerical_features)
        logger.info(f" Numerical: {len(numerical_features.columns)} features")
        
        # 2. Derived features
        derived_features = self.extract_derived_features(df)
        all_features.append(derived_features)
        logger.info(f" Derived: {len(derived_features.columns)} features")
        
        # 3. Skill matching (if job_skills provided)
        if job_skills:
            skill_match_features = self.calculate_skill_match_features(df, job_skills)
            all_features.append(skill_match_features)
            logger.info(f" Skill Match: {len(skill_match_features.columns)} features")
        
        # 4. BERT embeddings
        if include_embeddings and self.use_bert:
            if 'raw_text' in df.columns:
                embeddings = self.extract_bert_embeddings(df['raw_text'].tolist())
                
                embedding_df = pd.DataFrame(
                    embeddings,
                    columns=[f'bert_dim_{i}' for i in range(embeddings.shape[1])]
                )
                all_features.append(embedding_df)
                logger.info(f" BERT: {embeddings.shape[1]} dimensions")
        
        # 5. TF-IDF features (optional)
        if include_tfidf:
            if 'raw_text' in df.columns:
                tfidf_features = self.extract_tfidf_features(df['raw_text'].tolist())
                
                tfidf_df = pd.DataFrame(
                    tfidf_features,
                    columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])]
                )
                all_features.append(tfidf_df)
                logger.info(f" TF-IDF: {tfidf_features.shape[1]} features")
        
        # ترکیب همه features
        features_df = pd.concat(all_features, axis=1)
        
        logger.info("=" * 70)
        logger.info(f" Feature Matrix Complete!")
        logger.info(f"   Total features: {len(features_df.columns)}")
        logger.info(f"   Samples: {len(features_df)}")
        logger.info("=" * 70)
        
        return features_df
    
    # ==========================================
    # Save/Load
    # ==========================================
    
    def save_extractor(self, filepath: str):
        """ذخیره feature extractor"""
        import joblib
        
        state = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'use_bert': self.use_bert,
        }
        
        joblib.dump(state, filepath)
        logger.info(f" Feature extractor saved to {filepath}")
    
    def load_extractor(self, filepath: str):
        """بارگذاری feature extractor"""
        import joblib
        
        state = joblib.load(filepath)
        self.tfidf_vectorizer = state['tfidf_vectorizer']
        
        logger.info(f" Feature extractor loaded from {filepath}")


# ==========================================
# Utility Functions
# ==========================================

def create_feature_report(features_df: pd.DataFrame) -> pd.DataFrame:
    """
      تولید گزارش آماری  features
    """
    report = pd.DataFrame({
        'Feature': features_df.columns,
        'Type': features_df.dtypes,
        'Non-Null': features_df.count(),
        'Null %': (features_df.isnull().sum() / len(features_df) * 100).round(2),
        'Mean': features_df.mean().round(2),
        'Std': features_df.std().round(2),
        'Min': features_df.min().round(2),
        'Max': features_df.max().round(2)
    })
    
    return report.reset_index(drop=True)


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    print(" Feature Extraction module loaded")
    print("\nUsage:")
    print("  extractor = FeatureExtractor(use_bert=True)")
    print("  features_df = extractor.create_feature_matrix(")
    print("      df,")
    print("      include_embeddings=True,")
    print("      job_skills=['python', 'machine learning']")
    print("  )")
    print("\n  # Generate report")
    print("  report = create_feature_report(features_df)")
    print("  print(report)")