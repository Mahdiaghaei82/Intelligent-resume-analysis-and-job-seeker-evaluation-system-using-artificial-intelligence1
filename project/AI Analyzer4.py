"""
==========================================
بخش 4: AI Analyzer
File: src/ai/analyzer.py
==========================================

ماژول تحلیل هوشمند با NLP و AI
"""

import logging
from typing import List, Dict, Optional
import numpy as np

# NLP
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

# BERT
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AIAnalyzer:
    """
    تحلیل هوشمند رزومه با AI
    """
    
    def __init__(self, use_bert: bool = True, use_spacy: bool = False):
        """
        Args:
            use_bert: استفاده از BERT برای semantic analysis
            use_spacy: استفاده از spaCy برای NER
        """
        self.use_bert = use_bert and BERT_AVAILABLE
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        
        # Initialize BERT
        if self.use_bert:
            try:
                logger.info(" Loading BERT model...")
                self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info(" BERT loaded")
            except Exception as e:
                logger.error(f" BERT failed: {e}")
                self.use_bert = False
                self.bert_model = None
        else:
            self.bert_model = None
        
        # Initialize spaCy
        if self.use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                logger.info(" spaCy loaded")
            except Exception as e:
                logger.warning(f" spaCy failed: {e}")
                self.use_spacy = False
                self.nlp = None
        else:
            self.nlp = None
    
    # ==========================================
    # Skill Analysis
    # ==========================================
    
    def extract_key_skills(self, text: str, 
                          skill_database: set,
                          top_n: int = 15) -> List[Dict]:
        """
        استخراج مهارت‌های کلیدی با frequency
        
        Returns:
            لیست دیکشنری {'skill': str, 'frequency': int}
        """
        import re
        
        text_lower = text.lower()
        found_skills = []
        
        for skill in skill_database:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            matches = re.findall(pattern, text_lower)
            
            if matches:
                found_skills.append({
                    'skill': skill,
                    'frequency': len(matches)
                })
        
        # مرتب‌سازی بر اساس frequency
        found_skills = sorted(
            found_skills, 
            key=lambda x: x['frequency'], 
            reverse=True
        )
        
        return found_skills[:top_n]
    
    def categorize_skills(self, skills: List[str]) -> Dict[str, List[str]]:
        """
        دسته‌بندی مهارت‌ها
        
        Returns:
            {'programming': [...], 'frameworks': [...], 'tools': [...]}
        """
        categories = {
            'programming_languages': [],
            'frameworks': [],
            'databases': [],
            'cloud': [],
            'tools': [],
            'soft_skills': [],
            'other': []
        }
        
        # دسته‌بندی ساده
        prog_langs = {'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'go', 'rust'}
        frameworks = {'react', 'vue', 'angular', 'django', 'flask', 'spring', 'express'}
        databases = {'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch'}
        cloud = {'aws', 'azure', 'gcp', 'docker', 'kubernetes'}
        tools = {'git', 'jira', 'jenkins', 'terraform', 'ansible'}
        soft = {'leadership', 'communication', 'teamwork', 'problem solving'}
        
        for skill in skills:
            skill_lower = skill.lower()
            
            if skill_lower in prog_langs:
                categories['programming_languages'].append(skill)
            elif skill_lower in frameworks:
                categories['frameworks'].append(skill)
            elif skill_lower in databases:
                categories['databases'].append(skill)
            elif skill_lower in cloud:
                categories['cloud'].append(skill)
            elif skill_lower in tools:
                categories['tools'].append(skill)
            elif skill_lower in soft:
                categories['soft_skills'].append(skill)
            else:
                categories['other'].append(skill)
        
        return categories
    
    # ==========================================
    # Semantic Analysis
    # ==========================================
    
    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        محاسبه تشابه معنایی بین دو متن
        
        Returns:
            similarity score (0-1)
        """
        if not self.use_bert:
            logger.warning(" BERT not available, returning 0")
            return 0.0
        
        # Encode
        embedding1 = self.bert_model.encode([text1])
        embedding2 = self.bert_model.encode([text2])
        
        # Cosine similarity
        similarity = cosine_similarity(embedding1, embedding2)[0][0]
        
        return float(similarity)
    
    def find_similar_sections(self, resume_text: str, 
                             query: str,
                             top_k: int = 3) -> List[Dict]:
        """
        پیدا کردن مشابه‌ترین بخش‌های رزومه به یک query
        
        Returns:
            لیست {'text': str, 'similarity': float}
        """
        if not self.use_bert:
            return []
        
        # تقسیم رزومه به پاراگراف‌ها
        paragraphs = [p.strip() for p in resume_text.split('\n\n') if p.strip()]
        
        if not paragraphs:
            return []
        
        # Encode query
        query_embedding = self.bert_model.encode([query])
        
        # Encode paragraphs
        para_embeddings = self.bert_model.encode(paragraphs)
        
        # محاسبه similarity
        similarities = cosine_similarity(query_embedding, para_embeddings)[0]
        
        # مرتب‌سازی
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                'text': paragraphs[idx],
                'similarity': float(similarities[idx])
            })
        
        return results
    
    # ==========================================
    # Named Entity Recognition
    # ==========================================
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        استخراج موجودیت‌ها (شرکت‌ها، مکان‌ها، تاریخ‌ها)
        """
        if not self.use_spacy or not self.nlp:
            return {}
        
        doc = self.nlp(text)
        
        entities = {
            'organizations': [],
            'locations': [],
            'dates': [],
            'persons': [],
            'money': [],
            'products': []
        }
        
        for ent in doc.ents:
            if ent.label_ == 'ORG':
                entities['organizations'].append(ent.text)
            elif ent.label_ == 'GPE':
                entities['locations'].append(ent.text)
            elif ent.label_ == 'DATE':
                entities['dates'].append(ent.text)
            elif ent.label_ == 'PERSON':
                entities['persons'].append(ent.text)
            elif ent.label_ == 'MONEY':
                entities['money'].append(ent.text)
            elif ent.label_ == 'PRODUCT':
                entities['products'].append(ent.text)
        
        # حذف تکراری
        for key in entities:
            entities[key] = list(set(entities[key]))
        
        return entities
    
    # ==========================================
    # Experience Analysis
    # ==========================================
    
    def analyze_experience_quality(self, text: str) -> Dict[str, any]:
        """
        تحلیل کیفیت تجربه کاری
        
        Returns:
            {
                'has_leadership': bool,
                'has_quantifiable_achievements': bool,
                'action_verbs_count': int,
                'technical_depth_score': float
            }
        """
        text_lower = text.lower()
        
        # Leadership indicators
        leadership_words = [
            'led', 'managed', 'supervised', 'directed', 'coordinated',
            'mentored', 'trained', 'team lead', 'manager'
        ]
        has_leadership = any(word in text_lower for word in leadership_words)
        
        # Quantifiable achievements (numbers/percentages)
        import re
        numbers = re.findall(r'\d+%|\d+x|\$\d+[kKmMbB]?', text)
        has_quantifiable = len(numbers) > 0
        
        # Action verbs
        action_verbs = [
            'developed', 'created', 'designed', 'implemented', 'built',
            'improved', 'optimized', 'reduced', 'increased', 'achieved',
            'delivered', 'launched', 'established', 'automated'
        ]
        action_count = sum(1 for verb in action_verbs if verb in text_lower)
        
        # Technical depth (presence of specific technical terms)
        technical_terms = [
            'architecture', 'algorithm', 'optimization', 'scalability',
            'performance', 'infrastructure', 'deployment', 'integration'
        ]
        tech_depth = sum(1 for term in technical_terms if term in text_lower) / len(technical_terms)
        
        return {
            'has_leadership': has_leadership,
            'has_quantifiable_achievements': has_quantifiable,
            'action_verbs_count': action_count,
            'technical_depth_score': round(tech_depth, 2)
        }
    
    # ==========================================
    # Gap Analysis
    # ==========================================
    
    def identify_skill_gaps(self, candidate_skills: List[str],
                           required_skills: List[str]) -> Dict[str, List[str]]:
        """
        شناسایی شکاف مهارتی
        
        Returns:
            {
                'matched': [...],
                'missing': [...],
                'extra': [...]
            }
        """
        candidate_set = set([s.lower() for s in candidate_skills])
        required_set = set([s.lower() for s in required_skills])
        
        matched = list(candidate_set.intersection(required_set))
        missing = list(required_set - candidate_set)
        extra = list(candidate_set - required_set)
        
        return {
            'matched': matched,
            'missing': missing,
            'extra': extra
        }
    
    # ==========================================
    # Comprehensive Analysis
    # ==========================================
    
    def analyze_resume(self, resume_text: str,
                      job_description: Optional[str] = None,
                      skill_database: Optional[set] = None) -> Dict:
        """
        تحلیل جامع یک رزومه
        
        Returns:
            دیکشنری حاوی تمام تحلیل‌ها
        """
        logger.info(" Analyzing resume...")
        
        analysis = {
            'text_stats': {
                'length': len(resume_text.split()),
                'paragraphs': len([p for p in resume_text.split('\n\n') if p.strip()])
            }
        }
        
        # 1. Key skills
        if skill_database:
            analysis['key_skills'] = self.extract_key_skills(
                resume_text, 
                skill_database
            )
        
        # 2. Entities
        if self.use_spacy:
            analysis['entities'] = self.extract_entities(resume_text)
        
        # 3. Experience quality
        analysis['experience_quality'] = self.analyze_experience_quality(resume_text)
        
        # 4. Job matching (if job_description provided)
        if job_description and self.use_bert:
            analysis['semantic_similarity'] = self.calculate_semantic_similarity(
                resume_text, 
                job_description
            )
            
            analysis['relevant_sections'] = self.find_similar_sections(
                resume_text,
                job_description,
                top_k=3
            )
        
        logger.info(" Analysis complete")
        
        return analysis
    
    # ==========================================
    # Batch Analysis
    # ==========================================
    
    def analyze_batch(self, resumes: List[str],
                     job_description: Optional[str] = None) -> List[Dict]:
        """
        تحلیل دسته‌جمعی رزومه‌ها
        """
        logger.info(f" Analyzing {len(resumes)} resumes...")
        
        results = []
        
        for i, resume in enumerate(resumes, 1):
            if i % 10 == 0:
                logger.info(f"   Progress: {i}/{len(resumes)}")
            
            analysis = self.analyze_resume(resume, job_description)
            results.append(analysis)
        
        logger.info(" Batch analysis complete")
        
        return results


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    print("AI Analyzer module loaded")
    print("\nUsage:")
    print("  analyzer = AIAnalyzer(use_bert=True, use_spacy=True)")
    print("  analysis = analyzer.analyze_resume(")
    print("      resume_text,")
    print("      job_description='...',")
    print("      skill_database=SkillDatabase.get_all_skills()")
    print("  )")
    print("\n  print(analysis['semantic_similarity'])")
    print("  print(analysis['key_skills'])")
    print("  print(analysis['experience_quality'])")