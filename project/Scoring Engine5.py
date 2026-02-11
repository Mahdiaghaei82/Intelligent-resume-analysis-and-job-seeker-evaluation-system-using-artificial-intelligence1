"""
==========================================
بخش 5: Scoring Engine
File: src/scoring/scoring_engine.py
==========================================

موتور امتیازدهی و رتبه‌بندی کاندیداها
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ScoringEngine:
    """
    موتور امتیازدهی چندبعدی برای کاندیداها
    """
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Args:
            weights: وزن هر بعد (باید جمع آنها = 1.0)
        """
        # وزن‌های پیش‌فرض
        self.weights = weights or {
            'technical_skills': 0.30,
            'experience': 0.25,
            'education': 0.15,
            'interview_performance': 0.20,
            'cultural_fit': 0.10
        }
        
        # اعتبارسنجی
        total_weight = sum(self.weights.values())
        if abs(total_weight - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")
        
        logger.info(" Scoring Engine initialized")
        logger.info(f"   Weights: {self.weights}")
    
    # ==========================================
    # Individual Dimension Scoring
    # ==========================================
    
    def score_technical_skills(self, 
                               num_skills: int,
                               required_skills: int,
                               matched_skills: int,
                               skill_diversity: float = 0.5) -> float:
        """
        امتیازدهی مهارت‌های فنی
        
        Args:
            num_skills: تعداد کل مهارت‌های کاندیدا
            required_skills: تعداد مهارت‌های مورد نیاز
            matched_skills: تعداد مهارت‌های match شده
            skill_diversity: تنوع مهارت (0-1)
        
        Returns:
            امتیاز 0-100
        """
        if required_skills == 0:
            return 50.0  # امتیاز خنثی
        
        # 1. Match ratio (60% وزن)
        match_ratio = matched_skills / required_skills
        match_score = min(match_ratio * 100, 100)
        
        # 2. Skill quantity bonus (20% وزن)
        quantity_bonus = min((num_skills / required_skills) * 20, 20)
        
        # 3. Diversity bonus (20% وزن)
        diversity_bonus = skill_diversity * 20
        
        total_score = (match_score * 0.6) + quantity_bonus + diversity_bonus
        
        return min(total_score, 100.0)
    
    def score_experience(self,
                        years_experience: int,
                        required_years: int,
                        num_companies: int = 1,
                        has_leadership: bool = False) -> float:
        """
        امتیازدهی تجربه
        
        Returns:
            امتیاز 0-100
        """
        if required_years == 0:
            required_years = 1
        
        # 1. Years match (70% وزن)
        if years_experience >= required_years:
            years_score = 100
            # بونوس برای تجربه بیشتر (حداکثر +10)
            extra_years = years_experience - required_years
            years_score += min(extra_years * 2, 10)
        else:
            # جریمه برای کمبود تجربه
            years_score = (years_experience / required_years) * 100
        
        years_score = min(years_score, 110) * 0.7
        
        # 2. Career progression (20% وزن)
        # تعداد بهینه شرکت: 1 شرکت per 2-3 سال
        optimal_companies = max(1, years_experience // 2.5)
        
        if num_companies == 0:
            progression_score = 0
        elif num_companies <= optimal_companies * 1.5:
            # خوب: تعداد شرکت معقول
            progression_score = 20
        else:
            # Job hopping زیاد
            progression_score = max(10, 20 - (num_companies - optimal_companies) * 2)
        
        # 3. Leadership (10% وزن)
        leadership_score = 10 if has_leadership else 5
        
        total_score = years_score + progression_score + leadership_score
        
        return min(total_score, 100.0)
    
    def score_education(self,
                       candidate_level: str,
                       required_level: str,
                       relevant_major: bool = False) -> float:
        """
        امتیازدهی تحصیلات
        
        Returns:
            امتیاز 0-100
        """
        education_hierarchy = {
            'Unknown': 0,
            'High School': 1,
            'Associate': 2,
            'Bachelors': 3,
            'Masters': 4,
            'PhD': 5
        }
        
        candidate_score = education_hierarchy.get(candidate_level, 0)
        required_score = education_hierarchy.get(required_level, 3)
        
        # Base score
        if candidate_score >= required_score:
            base_score = 100
            # بونوس برای تحصیلات بالاتر
            extra_levels = candidate_score - required_score
            base_score += extra_levels * 5
        elif candidate_score == required_score - 1:
            base_score = 80
        elif candidate_score == required_score - 2:
            base_score = 60
        else:
            base_score = 40
        
        base_score = min(base_score, 110)
        
        # Major relevance bonus
        major_bonus = 10 if relevant_major else 0
        
        total_score = base_score + major_bonus
        
        return min(total_score, 100.0)
    
    def score_interview_performance(self,
                                   interview_score: float,
                                   communication_score: Optional[float] = None,
                                   technical_assessment: Optional[float] = None) -> float:
        """
        امتیازدهی عملکرد مصاحبه
        
        Args:
            interview_score: امتیاز کلی مصاحبه (0-100)
            communication_score: امتیاز ارتباطات (0-100)
            technical_assessment: امتیاز ارزیابی فنی (0-100)
        
        Returns:
            امتیاز 0-100
        """
        # اگر فقط interview_score داریم
        if communication_score is None and technical_assessment is None:
            return min(max(interview_score, 0), 100)
        
        # ترکیب امتیازات
        scores = [interview_score]
        weights = [0.5]
        
        if communication_score is not None:
            scores.append(communication_score)
            weights.append(0.25)
        
        if technical_assessment is not None:
            scores.append(technical_assessment)
            weights.append(0.25)
        
        # نرمال‌سازی weights
        total_weight = sum(weights)
        weights = [w/total_weight for w in weights]
        
        # محاسبه weighted average
        total_score = sum(s*w for s, w in zip(scores, weights))
        
        return min(max(total_score, 0), 100)
    
    def score_cultural_fit(self,
                          cultural_fit_score: Optional[float] = None,
                          personality_match: Optional[float] = None,
                          values_alignment: Optional[float] = None) -> float:
        """
        امتیازدهی تناسب فرهنگی
        
        Returns:
            امتیاز 0-100
        """
        if cultural_fit_score is not None:
            return min(max(cultural_fit_score, 0), 100)
        
        # اگر جزئیات داریم
        scores = []
        
        if personality_match is not None:
            scores.append(personality_match)
        
        if values_alignment is not None:
            scores.append(values_alignment)
        
        if not scores:
            return 50.0  # امتیاز خنثی
        
        return min(max(np.mean(scores), 0), 100)
    
    # ==========================================
    # Overall Scoring
    # ==========================================
    
    def calculate_overall_score(self, dimension_scores: Dict[str, float]) -> Dict:
        """
        محاسبه امتیاز کلی با وزن‌دهی
        
        Args:
            dimension_scores: {'technical_skills': 85, 'experience': 90, ...}
        
        Returns:
            {
                'overall_score': float,
                'grade': str,
                'recommendation': str,
                'dimension_scores': dict,
                'strengths': list,
                'weaknesses': list
            }
        """
        # محاسبه weighted score
        weighted_score = 0.0
        
        for dimension, score in dimension_scores.items():
            if dimension in self.weights:
                weighted_score += score * self.weights[dimension]
        
        # Grade
        if weighted_score >= 95:
            grade = 'A+'
        elif weighted_score >= 90:
            grade = 'A'
        elif weighted_score >= 85:
            grade = 'A-'
        elif weighted_score >= 80:
            grade = 'B+'
        elif weighted_score >= 75:
            grade = 'B'
        elif weighted_score >= 70:
            grade = 'B-'
        elif weighted_score >= 65:
            grade = 'C+'
        elif weighted_score >= 60:
            grade = 'C'
        else:
            grade = 'D'
        
        # Recommendation
        if weighted_score >= 90:
            recommendation = 'Strong Hire'
        elif weighted_score >= 80:
            recommendation = 'Hire'
        elif weighted_score >= 70:
            recommendation = 'Maybe'
        elif weighted_score >= 60:
            recommendation = 'Weak Maybe'
        else:
            recommendation = 'Reject'
        
        # Identify strengths and weaknesses
        strengths = []
        weaknesses = []
        
        for dimension, score in dimension_scores.items():
            if score >= 85:
                strengths.append(dimension)
            elif score < 60:
                weaknesses.append(dimension)
        
        return {
            'overall_score': round(weighted_score, 2),
            'grade': grade,
            'recommendation': recommendation,
            'dimension_scores': {k: round(v, 2) for k, v in dimension_scores.items()},
            'weights': self.weights,
            'strengths': strengths,
            'weaknesses': weaknesses
        }
    
    # ==========================================
    # Batch Scoring
    # ==========================================
    
    def score_candidate(self, candidate: Dict, job_requirements: Dict) -> Dict:
        """
        امتیازدهی یک کاندیدا
        
        Args:
            candidate: اطلاعات کاندیدا
            job_requirements: نیازمندی‌های شغل
        
        Returns:
            دیکشنری حاوی تمام امتیازات
        """
        dimension_scores = {}
        
        # 1. Technical Skills
        dimension_scores['technical_skills'] = self.score_technical_skills(
            num_skills=candidate.get('num_skills', 0),
            required_skills=job_requirements.get('required_skills_count', 5),
            matched_skills=candidate.get('matched_skills_count', 0),
            skill_diversity=candidate.get('skill_diversity', 0.5)
        )
        
        # 2. Experience
        dimension_scores['experience'] = self.score_experience(
            years_experience=candidate.get('experience_years', 0),
            required_years=job_requirements.get('required_experience', 3),
            num_companies=candidate.get('num_companies', 1),
            has_leadership=candidate.get('has_leadership', False)
        )
        
        # 3. Education
        dimension_scores['education'] = self.score_education(
            candidate_level=candidate.get('education_level', 'Unknown'),
            required_level=job_requirements.get('required_education', 'Bachelors'),
            relevant_major=candidate.get('relevant_major', False)
        )
        
        # 4. Interview Performance
        dimension_scores['interview_performance'] = self.score_interview_performance(
            interview_score=candidate.get('interview_score', 50),
            communication_score=candidate.get('communication_score'),
            technical_assessment=candidate.get('technical_score')
        )
        
        # 5. Cultural Fit
        dimension_scores['cultural_fit'] = self.score_cultural_fit(
            cultural_fit_score=candidate.get('cultural_fit_score', 50)
        )
        
        # Calculate overall
        result = self.calculate_overall_score(dimension_scores)
        result['candidate_id'] = candidate.get('candidate_id', 'Unknown')
        
        return result
    
    def score_batch(self, candidates_df: pd.DataFrame,
                   job_requirements: Dict) -> pd.DataFrame:
        """
        امتیازدهی دسته‌جمعی
        
        Returns:
            DataFrame با امتیازات و رتبه‌بندی
        """
        logger.info(f" Scoring {len(candidates_df)} candidates...")
        
        results = []
        
        for idx, candidate in candidates_df.iterrows():
            candidate_dict = candidate.to_dict()
            result = self.score_candidate(candidate_dict, job_requirements)
            results.append(result)
        
        # تبدیل به DataFrame
        results_df = pd.DataFrame(results)
        
        # رتبه‌بندی
        results_df['rank'] = results_df['overall_score'].rank(
            ascending=False, 
            method='min'
        ).astype(int)
        
        # مرتب‌سازی
        results_df = results_df.sort_values('overall_score', ascending=False)
        
        logger.info(" Scoring complete")
        logger.info(f"   Average score: {results_df['overall_score'].mean():.2f}")
        logger.info(f"   Top score: {results_df['overall_score'].max():.2f}")
        logger.info(f"   Recommendation breakdown:")
        for rec, count in results_df['recommendation'].value_counts().items():
            logger.info(f"     - {rec}: {count}")
        
        return results_df


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    print(" Scoring Engine module loaded")
    print("\nUsage:")
    print("  # Custom weights")
    print("  engine = ScoringEngine(weights={")
    print("      'technical_skills': 0.35,")
    print("      'experience': 0.30,")
    print("      'education': 0.15,")
    print("      'interview_performance': 0.15,")
    print("      'cultural_fit': 0.05")
    print("  })")
    print("\n  # Score candidates")
    print("  results_df = engine.score_batch(candidates_df, job_requirements)")
    print("  print(results_df[['candidate_id', 'overall_score', 'rank', 'recommendation']])")