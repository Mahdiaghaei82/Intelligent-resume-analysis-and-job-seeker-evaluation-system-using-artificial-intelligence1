"""
==========================================
بخش 8: Job Matching Engine
File: src/matching/job_matcher.py
==========================================

موتور تطبیق هوشمند کاندیداها با مشاغل
"""

import pandas as pd
import numpy as np
import logging
from typing import List, Dict, Optional, Tuple

# BERT for semantic matching
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False
    logging.warning(" sentence-transformers not available")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class JobMatchingEngine:
    """
    موتور تطبیق کاندیداها با موقعیت‌های شغلی
    """
    
    def __init__(self, use_bert: bool = True):
        """
        Args:
            use_bert: استفاده از BERT برای semantic matching
        """
        self.use_bert = use_bert and BERT_AVAILABLE
        
        if self.use_bert:
            try:
                logger.info(" Loading BERT for job matching...")
                self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info(" BERT loaded")
            except Exception as e:
                logger.error(f" BERT failed: {e}")
                self.use_bert = False
                self.bert_model = None
        else:
            self.bert_model = None
        
        self.job_embeddings = {}
        self.jobs_data = {}
    
    # ==========================================
    # Job Database Management
    # ==========================================
    
    def add_job(self, job_id: str, 
                job_title: str,
                job_description: str,
                required_skills: List[str],
                required_experience: int = 0,
                required_education: str = "Bachelors",
                location: Optional[str] = None,
                salary_range: Optional[Tuple[int, int]] = None):
        """
        اضافه کردن یک موقعیت شغلی
        """
        job_data = {
            'job_id': job_id,
            'title': job_title,
            'description': job_description,
            'required_skills': required_skills,
            'required_experience': required_experience,
            'required_education': required_education,
            'location': location,
            'salary_range': salary_range
        }
        
        self.jobs_data[job_id] = job_data
        
        # Generate embedding
        if self.use_bert:
            embedding = self.bert_model.encode([job_description])[0]
            self.job_embeddings[job_id] = embedding
        
        logger.info(f" Job added: {job_id} - {job_title}")
    
    def load_jobs_from_dataframe(self, jobs_df: pd.DataFrame):
        """
        بارگذاری مشاغل از DataFrame
        
        Expected columns:
            - job_id
            - job_title
            - job_description
            - required_skills (JSON string or list)
            - required_experience
            - required_education
        """
        logger.info(f" Loading {len(jobs_df)} jobs...")
        
        for idx, row in jobs_df.iterrows():
            # Parse skills if JSON string
            skills = row.get('required_skills', [])
            if isinstance(skills, str):
                import json
                try:
                    skills = json.loads(skills)
                except:
                    skills = []
            
            self.add_job(
                job_id=row.get('job_id', f"JOB{idx:03d}"),
                job_title=row.get('job_title', 'Unknown'),
                job_description=row.get('job_description', ''),
                required_skills=skills,
                required_experience=row.get('required_experience', 0),
                required_education=row.get('required_education', 'Bachelors'),
                location=row.get('location'),
                salary_range=row.get('salary_range')
            )
        
        logger.info(f" Loaded {len(self.jobs_data)} jobs")
    
    # ==========================================
    # Matching Algorithms
    # ==========================================
    
    def calculate_skill_match(self, candidate_skills: List[str],
                              required_skills: List[str]) -> float:
        """
        محاسبه تطابق مهارتی
        
        Returns:
            score 0-100
        """
        if not required_skills:
            return 50.0
        
        candidate_set = set([s.lower() for s in candidate_skills])
        required_set = set([s.lower() for s in required_skills])
        
        matched = candidate_set.intersection(required_set)
        
        match_ratio = len(matched) / len(required_set)
        
        return match_ratio * 100
    
    def calculate_semantic_similarity(self, resume_text: str,
                                     job_description: str) -> float:
        """
        محاسبه تشابه معنایی
        
        Returns:
            similarity 0-1
        """
        if not self.use_bert:
            return 0.0
        
        resume_embedding = self.bert_model.encode([resume_text])
        job_embedding = self.bert_model.encode([job_description])
        
        similarity = cosine_similarity(resume_embedding, job_embedding)[0][0]
        
        return float(similarity)
    
    def calculate_experience_match(self, candidate_years: int,
                                   required_years: int) -> float:
        """
        محاسبه تطابق تجربه
        
        Returns:
            score 0-100
        """
        if required_years == 0:
            return 100.0
        
        if candidate_years >= required_years:
            # بونوس برای تجربه بیشتر
            bonus = min((candidate_years - required_years) * 5, 20)
            return min(100 + bonus, 120)
        else:
            # جریمه برای کمبود
            return (candidate_years / required_years) * 100
    
    def calculate_education_match(self, candidate_level: str,
                                  required_level: str) -> float:
        """
        محاسبه تطابق تحصیلات
        
        Returns:
            score 0-100
        """
        edu_hierarchy = {
            'Unknown': 0,
            'High School': 1,
            'Associate': 2,
            'Bachelors': 3,
            'Masters': 4,
            'PhD': 5
        }
        
        candidate_score = edu_hierarchy.get(candidate_level, 0)
        required_score = edu_hierarchy.get(required_level, 3)
        
        if candidate_score >= required_score:
            return 100.0
        elif candidate_score == required_score - 1:
            return 80.0
        else:
            return 50.0
    
    def calculate_overall_match(self, candidate: Dict, 
                               job: Dict) -> Dict:
        """
        محاسبه امتیاز کلی تطابق
        
        Returns:
            {
                'overall_match': float,
                'skill_match': float,
                'experience_match': float,
                'education_match': float,
                'semantic_similarity': float,
                'matched_skills': list,
                'missing_skills': list
            }
        """
        # 1. Skill Match (40% وزن)
        candidate_skills = candidate.get('skills', [])
        if isinstance(candidate_skills, str):
            import json
            try:
                candidate_skills = json.loads(candidate_skills)
            except:
                candidate_skills = []
        
        required_skills = job.get('required_skills', [])
        
        skill_match = self.calculate_skill_match(candidate_skills, required_skills)
        
        # پیدا کردن matched و missing skills
        candidate_set = set([s.lower() for s in candidate_skills])
        required_set = set([s.lower() for s in required_skills])
        
        matched_skills = list(candidate_set.intersection(required_set))
        missing_skills = list(required_set - candidate_set)
        
        # 2. Experience Match (30% وزن)
        experience_match = self.calculate_experience_match(
            candidate.get('experience_years', 0),
            job.get('required_experience', 0)
        )
        
        # 3. Education Match (20% وزن)
        education_match = self.calculate_education_match(
            candidate.get('education_level', 'Unknown'),
            job.get('required_education', 'Bachelors')
        )
        
        # 4. Semantic Similarity (10% وزن)
        semantic_sim = 0.0
        if self.use_bert and 'raw_text' in candidate:
            semantic_sim = self.calculate_semantic_similarity(
                candidate.get('raw_text', ''),
                job.get('description', '')
            ) * 100
        
        # Overall Match (weighted average)
        overall_match = (
            skill_match * 0.40 +
            min(experience_match, 100) * 0.30 +
            education_match * 0.20 +
            semantic_sim * 0.10
        )
        
        return {
            'overall_match': round(overall_match, 2),
            'skill_match': round(skill_match, 2),
            'experience_match': round(min(experience_match, 100), 2),
            'education_match': round(education_match, 2),
            'semantic_similarity': round(semantic_sim, 2),
            'matched_skills': matched_skills,
            'missing_skills': missing_skills
        }
    
    # ==========================================
    # Candidate-Job Matching
    # ==========================================
    
    def find_best_jobs_for_candidate(self, candidate: Dict,
                                     top_k: int = 3) -> List[Dict]:
        """
        پیدا کردن بهترین مشاغل برای یک کاندیدا
        
        Returns:
            لیست مشاغل مرتب شده بر اساس تطابق
        """
        if not self.jobs_data:
            logger.warning(" No jobs in database")
            return []
        
        matches = []
        
        for job_id, job_data in self.jobs_data.items():
            match_result = self.calculate_overall_match(candidate, job_data)
            
            matches.append({
                'job_id': job_id,
                'job_title': job_data['title'],
                'match_score': match_result['overall_match'],
                'skill_match': match_result['skill_match'],
                'experience_match': match_result['experience_match'],
                'education_match': match_result['education_match'],
                'semantic_similarity': match_result['semantic_similarity'],
                'matched_skills': match_result['matched_skills'],
                'missing_skills': match_result['missing_skills'],
                'location': job_data.get('location'),
                'salary_range': job_data.get('salary_range')
            })
        
        # مرتب‌سازی بر اساس match_score
        matches = sorted(matches, key=lambda x: x['match_score'], reverse=True)
        
        return matches[:top_k]
    
    def find_best_candidates_for_job(self, job_id: str,
                                     candidates_df: pd.DataFrame,
                                     top_k: int = 10) -> pd.DataFrame:
        """
        پیدا کردن بهترین کاندیداها برای یک شغل
        
        Returns:
            DataFrame مرتب شده بر اساس تطابق
        """
        if job_id not in self.jobs_data:
            logger.error(f" Job {job_id} not found")
            return pd.DataFrame()
        
        job_data = self.jobs_data[job_id]
        
        logger.info(f" Finding candidates for: {job_data['title']}")
        
        results = []
        
        for idx, candidate in candidates_df.iterrows():
            candidate_dict = candidate.to_dict()
            
            match_result = self.calculate_overall_match(candidate_dict, job_data)
            
            result = {
                'candidate_id': candidate.get('candidate_id', idx),
                'match_score': match_result['overall_match'],
                'skill_match': match_result['skill_match'],
                'experience_match': match_result['experience_match'],
                'education_match': match_result['education_match'],
                'matched_skills_count': len(match_result['matched_skills']),
                'missing_skills_count': len(match_result['missing_skills']),
                'missing_skills': ', '.join(match_result['missing_skills'][:5])
            }
            
            results.append(result)
        
        results_df = pd.DataFrame(results)
        
        # مرتب‌سازی
        results_df = results_df.sort_values('match_score', ascending=False)
        results_df['rank'] = range(1, len(results_df) + 1)
        
        logger.info(f" Found {len(results_df)} candidates")
        logger.info(f"   Top match score: {results_df['match_score'].max():.2f}")
        
        return results_df.head(top_k)
    
    def match_all_candidates(self, candidates_df: pd.DataFrame) -> pd.DataFrame:
        """
        تطبیق تمام کاندیداها با بهترین شغل
        
        Returns:
            DataFrame با ستون‌های best_job_match
        """
        logger.info(f" Matching {len(candidates_df)} candidates with jobs...")
        
        results = []
        
        for idx, candidate in candidates_df.iterrows():
            candidate_dict = candidate.to_dict()
            
            best_jobs = self.find_best_jobs_for_candidate(candidate_dict, top_k=3)
            
            if best_jobs:
                result = {
                    'candidate_id': candidate.get('candidate_id', idx),
                    'best_job_match': best_jobs[0]['job_title'],
                    'best_job_id': best_jobs[0]['job_id'],
                    'match_score': best_jobs[0]['match_score'],
                    'top_3_matches': [j['job_title'] for j in best_jobs]
                }
            else:
                result = {
                    'candidate_id': candidate.get('candidate_id', idx),
                    'best_job_match': None,
                    'best_job_id': None,
                    'match_score': 0,
                    'top_3_matches': []
                }
            
            results.append(result)
        
        results_df = pd.DataFrame(results)
        
        logger.info(" Matching complete")
        
        return results_df
    
    # ==========================================
    # Save/Load
    # ==========================================
    
    def save_jobs(self, filepath: str):
        """ذخیره jobs database"""
        import joblib
        
        joblib.dump({
            'jobs_data': self.jobs_data,
            'job_embeddings': self.job_embeddings
        }, filepath)
        
        logger.info(f" Jobs database saved: {filepath}")
    
    def load_jobs(self, filepath: str):
        """بارگذاری jobs database"""
        import joblib
        
        state = joblib.load(filepath)
        self.jobs_data = state['jobs_data']
        self.job_embeddings = state['job_embeddings']
        
        logger.info(f" Jobs database loaded: {len(self.jobs_data)} jobs")


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    print(" Job Matching Engine module loaded")
    print("\nUsage:")
    print("  matcher = JobMatchingEngine(use_bert=True)")
    print("")
    print("  # Add jobs")
    print("  matcher.add_job(")
    print("      job_id='DS001',")
    print("      job_title='Senior Data Scientist',")
    print("      job_description='...',")
    print("      required_skills=['python', 'machine learning'],")
    print("      required_experience=5")
    print("  )")
    print("")
    print("  # Match candidates")
    print("  results = matcher.find_best_candidates_for_job('DS001', candidates_df)")
    print("  print(results)")