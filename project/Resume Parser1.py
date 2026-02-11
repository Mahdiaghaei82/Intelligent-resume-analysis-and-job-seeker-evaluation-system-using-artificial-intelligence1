"""
==========================================
بخش 1: Resume Parser
File: src/data_processing/resume_parser.py
==========================================

این ماژول مسئول پارس رزومه‌های PDF و DOCX است
"""

import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass, field
import json

# PDF Parsing
try:
    import pdfplumber
    PDF_PARSER = 'pdfplumber'
except ImportError:
    import PyPDF2
    PDF_PARSER = 'PyPDF2'

# DOCX Parsing
import docx

# NLP (optional)
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ResumeData:
    """ساختار داده رزومه  """
    filename: str
    candidate_id: Optional[str] = None
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    skills: List[str] = field(default_factory=list)
    experience_years: int = 0
    education_level: str = "Unknown"
    education_details: Dict = field(default_factory=dict)
    companies: List[str] = field(default_factory=list)
    certifications: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    raw_text: str = ""
    parsing_success: bool = True
    errors: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """تبدیل به dictionary برای ذخیره در CSV"""
        return {
            'filename': self.filename,
            'candidate_id': self.candidate_id,
            'name': self.name,
            'email': self.email,
            'phone': self.phone,
            'skills': json.dumps(self.skills) if self.skills else None,
            'num_skills': len(self.skills),
            'experience_years': self.experience_years,
            'education_level': self.education_level,
            'education_details': json.dumps(self.education_details),
            'companies': json.dumps(self.companies),
            'num_companies': len(self.companies),
            'certifications': json.dumps(self.certifications),
            'num_certifications': len(self.certifications),
            'languages': json.dumps(self.languages),
            'raw_text': self.raw_text,
            'text_length': len(self.raw_text.split()),
            'parsing_success': self.parsing_success,
            'errors': json.dumps(self.errors) if self.errors else None
        }


class SkillDatabase:
    """پایگاه داده مهارت‌های رایج"""
    
    TECHNICAL_SKILLS = {
        # Programming Languages
        'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'c', 
        'ruby', 'php', 'swift', 'kotlin', 'go', 'rust', 'scala', 'r',
        'matlab', 'perl', 'shell', 'bash',
        
        # Web Frontend
        'html', 'css', 'react', 'reactjs', 'vue', 'vuejs', 'angular', 
        'jquery', 'bootstrap', 'tailwind', 'sass', 'less',
        
        # Web Backend
        'node.js', 'nodejs', 'express', 'django', 'flask', 'fastapi',
        'spring', 'spring boot', 'asp.net', '.net', 'laravel',
        
        # Databases
        'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'cassandra',
        'elasticsearch', 'oracle', 'sqlite', 'dynamodb', 'mariadb',
        
        # Data Science & ML
        'machine learning', 'deep learning', 'neural networks', 'nlp',
        'computer vision', 'data science', 'data analysis', 'statistics',
        'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'pandas', 
        'numpy', 'scipy', 'matplotlib', 'seaborn', 'plotly',
        
        # Cloud & DevOps
        'aws', 'azure', 'gcp', 'google cloud', 'docker', 'kubernetes', 
        'jenkins', 'ci/cd', 'terraform', 'ansible', 'vagrant',
        'git', 'github', 'gitlab', 'bitbucket',
        
        # Mobile
        'android', 'ios', 'react native', 'flutter', 'xamarin',
        
        # Big Data
        'hadoop', 'spark', 'kafka', 'airflow', 'hive', 'pig',
        
        # Other
        'agile', 'scrum', 'jira', 'confluence', 'restful api', 
        'graphql', 'microservices', 'api', 'rest',
        'linux', 'unix', 'windows server'
    }
    
    SOFT_SKILLS = {
        'leadership', 'communication', 'teamwork', 'team collaboration',
        'problem solving', 'critical thinking', 'time management',
        'project management', 'collaboration', 'adaptability',
        'creativity', 'analytical thinking', 'decision making',
        'conflict resolution', 'mentoring', 'coaching'
    }
    
    @classmethod
    def get_all_skills(cls) -> set:
        return cls.TECHNICAL_SKILLS.union(cls.SOFT_SKILLS)


class ResumeParser:
    """Parser اصلی برای تحلیل رزومه‌ها"""
    
    def __init__(self, use_spacy: bool = False):
        self.skill_database = SkillDatabase.get_all_skills()
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        
        if self.use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                logger.info("spaCy loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load spaCy: {e}")
                self.use_spacy = False
                self.nlp = None
        else:
            self.nlp = None
    
    # ==========================================
    # File Reading
    # ==========================================
    
    def read_pdf(self, file_path: str) -> str:
        """خواندن PDF"""
        try:
            if PDF_PARSER == 'pdfplumber':
                with pdfplumber.open(file_path) as pdf:
                    text = "\n".join([
                        page.extract_text() or "" 
                        for page in pdf.pages
                    ])
            else:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text = "\n".join([
                        page.extract_text() or "" 
                        for page in pdf_reader.pages
                    ])
            
            return text.strip()
        except Exception as e:
            logger.error(f"Error reading PDF {file_path}: {e}")
            raise
    
    def read_docx(self, file_path: str) -> str:
        """خواندن DOCX"""
        try:
            doc = docx.Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
            
            # استخراج از جداول
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += "\n" + cell.text
            
            return text.strip()
        except Exception as e:
            logger.error(f"Error reading DOCX {file_path}: {e}")
            raise
    
    def read_file(self, file_path: Union[str, Path]) -> str:
        """خواندن فایل (auto-detect format)"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        suffix = file_path.suffix.lower()
        
        if suffix == '.pdf':
            return self.read_pdf(str(file_path))
        elif suffix == '.docx':
            return self.read_docx(str(file_path))
        else:
            raise ValueError(f"Unsupported format: {suffix}")
    
    # ==========================================
    # Information Extraction
    # ==========================================
    
    def extract_email(self, text: str) -> Optional[str]:
        """استخراج ایمیل"""
        pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        emails = re.findall(pattern, text)
        return emails[0] if emails else None
    
    def extract_phone(self, text: str) -> Optional[str]:
        """استخراج شماره تلفن"""
        patterns = [
            r'\+?1?\s*\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-]?(\d{4})',
            r'\+?(\d{1,3})[\s.-]?(\d{3})[\s.-]?(\d{3})[\s.-]?(\d{4})',
            r'\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}',
        ]
        
        for pattern in patterns:
            phones = re.findall(pattern, text)
            if phones:
                if isinstance(phones[0], tuple):
                    return ''.join(phones[0])
                return phones[0]
        
        return None
    
    def extract_name(self, text: str) -> Optional[str]:
        """استخراج نام"""
        if self.use_spacy and self.nlp:
            doc = self.nlp(text[:500])
            persons = [ent.text for ent in doc.ents if ent.label_ == 'PERSON']
            if persons:
                return persons[0]
        
        # Fallback: خط اول
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        if lines:
            first_line = lines[0]
            if len(first_line.split()) <= 4 and re.match(r'^[A-Za-z\s]+$', first_line):
                return first_line
        
        return None
    
    def extract_skills(self, text: str) -> List[str]:
        """استخراج مهارت‌ها"""
        text_lower = text.lower()
        found_skills = []
        
        for skill in self.skill_database:
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, text_lower):
                found_skills.append(skill)
        
        return sorted(list(set(found_skills)))
    
    def extract_experience_years(self, text: str) -> int:
        """استخراج سال‌های تجربه"""
        patterns = [
            r'(\d+)\+?\s*(years?|yrs?)\s*(of\s*)?(experience|exp)',
            r'(experience|exp)[:\s]+(\d+)\+?\s*(years?|yrs?)',
            r'(\d{4})\s*-\s*(\d{4}|present|current)',
        ]
        
        max_years = 0
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    if isinstance(match, tuple):
                        numbers = [int(x) for x in match if x.isdigit()]
                        if numbers:
                            if len(numbers) == 2 and numbers[0] > 1990:
                                year_diff = 2024 - numbers[0]
                                max_years = max(max_years, year_diff)
                            else:
                                max_years = max(max_years, numbers[0])
                except (ValueError, IndexError):
                    continue
        
        return min(max_years, 50)
    
    def extract_education(self, text: str) -> Dict:
        """استخراج تحصیلات"""
        text_lower = text.lower()
        
        education_levels = {
            'PhD': ['phd', 'ph.d', 'doctorate', 'doctoral'],
            'Masters': ['master', 'masters', 'msc', 'ms', 'ma', 'm.sc', 'm.a'],
            'Bachelors': ['bachelor', 'bachelors', 'bsc', 'bs', 'ba', 'b.sc', 'b.a'],
            'Associate': ['associate', 'aa', 'as'],
            'High School': ['high school', 'diploma']
        }
        
        found_level = 'Unknown'
        found_degree = None
        
        for level, keywords in education_levels.items():
            for keyword in keywords:
                pattern = r'\b' + re.escape(keyword) + r'\b'
                if re.search(pattern, text_lower):
                    found_level = level
                    found_degree = keyword
                    break
            if found_level != 'Unknown':
                break
        
        majors = []
        major_keywords = [
            'computer science', 'engineering', 'mathematics',
            'physics', 'business', 'management', 'economics',
            'data science', 'information technology'
        ]
        
        for major in major_keywords:
            if major in text_lower:
                majors.append(major)
        
        return {
            'level': found_level,
            'degree': found_degree,
            'majors': majors
        }
    
    def extract_companies(self, text: str) -> List[str]:
        """استخراج نام شرکت‌ها"""
        if not self.use_spacy or not self.nlp:
            return []
        
        doc = self.nlp(text)
        companies = [ent.text for ent in doc.ents if ent.label_ == 'ORG']
        return sorted(list(set(companies)))
    
    def extract_certifications(self, text: str) -> List[str]:
        """استخراج گواهینامه‌ها"""
        cert_keywords = [
            'aws certified', 'azure certified', 'google cloud certified',
            'pmp', 'cissp', 'ceh', 'ccna', 'ccnp', 'ccie',
            'cfa', 'cpa', 'six sigma', 'scrum master', 'csm', 'pmi'
        ]
        
        text_lower = text.lower()
        found_certs = []
        
        for cert in cert_keywords:
            if cert in text_lower:
                found_certs.append(cert.upper())
        
        return list(set(found_certs))
    
    def extract_languages(self, text: str) -> List[str]:
        """استخراج زبان‌ها"""
        languages = [
            'english', 'spanish', 'french', 'german', 'chinese',
            'japanese', 'arabic', 'russian', 'portuguese', 'italian'
        ]
        
        text_lower = text.lower()
        found_langs = []
        
        for lang in languages:
            if lang in text_lower:
                found_langs.append(lang.capitalize())
        
        return list(set(found_langs))
    
    # ==========================================
    # Main Parsing
    # ==========================================
    
    def parse_resume(self, file_path: Union[str, Path],
                    candidate_id: Optional[str] = None) -> ResumeData:
        """پارس کامل یک رزومه"""
        file_path = Path(file_path)
        logger.info(f" Parsing: {file_path.name}")
        
        result = ResumeData(
            filename=file_path.name,
            candidate_id=candidate_id
        )
        
        try:
            # خواندن فایل
            text = self.read_file(file_path)
            result.raw_text = text
            
            if not text:
                result.parsing_success = False
                result.errors.append("Empty text")
                return result
            
            # استخراج اطلاعات
            result.email = self.extract_email(text)
            result.phone = self.extract_phone(text)
            result.name = self.extract_name(text)
            result.skills = self.extract_skills(text)
            result.experience_years = self.extract_experience_years(text)
            
            education = self.extract_education(text)
            result.education_level = education['level']
            result.education_details = education
            
            result.certifications = self.extract_certifications(text)
            result.languages = self.extract_languages(text)
            
            if self.use_spacy:
                result.companies = self.extract_companies(text)
            
            logger.info(f" Parsed: {file_path.name}")
            logger.info(f" Skills: {len(result.skills)}, "
                       f"Experience: {result.experience_years}y, "
                       f"Education: {result.education_level}")
            
        except Exception as e:
            logger.error(f"Error: {file_path.name}: {e}")
            result.parsing_success = False
            result.errors.append(str(e))
        
        return result
    
    def parse_batch(self, directory: Union[str, Path],
                   candidate_id_prefix: str = "C") -> List[ResumeData]:
        """پارس دسته‌جمعی"""
        directory = Path(directory)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        files = list(directory.glob('*.pdf')) + list(directory.glob('*.docx'))
        
        logger.info("=" * 60)
        logger.info(f"Batch Processing: {len(files)} files")
        logger.info("=" * 60)
        
        results = []
        
        for i, file_path in enumerate(files, 1):
            candidate_id = f"{candidate_id_prefix}{i:03d}"
            
            try:
                resume_data = self.parse_resume(file_path, candidate_id)
                results.append(resume_data)
            except Exception as e:
                logger.error(f"Failed: {file_path.name}: {e}")
                error_result = ResumeData(
                    filename=file_path.name,
                    candidate_id=candidate_id,
                    parsing_success=False,
                    errors=[str(e)]
                )
                results.append(error_result)
        
        success = sum(1 for r in results if r.parsing_success)
        logger.info("=" * 60)
        logger.info(f"Complete: {success}/{len(files)} successful")
        logger.info("=" * 60)
        
        return results


if __name__ == "__main__":
    print("Resume Parser module loaded")
    print("Usage:")
    print("  parser = ResumeParser(use_spacy=True)")
    print("  result = parser.parse_resume('resume.pdf')")
    print("  results = parser.parse_batch('data/raw/resumes/')")