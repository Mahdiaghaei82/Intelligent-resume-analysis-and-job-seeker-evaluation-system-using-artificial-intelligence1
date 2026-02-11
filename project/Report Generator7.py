"""
==========================================
بخش 7: Report Generator
File: src/reporting/report_generator.py
==========================================

تولید گزارش‌های تحلیلی و نمودارها
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# PDF Generation
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, 
    TableStyle, PageBreak, Image
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    کلاس تولید گزارش‌های جامع
    """
    
    def __init__(self, output_dir: str = 'outputs'):
        """
        Args:
            output_dir: پوشه خروجی گزارش‌ها
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # تنظیمات رنگ
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff9800',
            'info': '#17a2b8'
        }
        
        # تنظیمات Matplotlib
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        logger.info(f" Report Generator initialized")
        logger.info(f"   Output directory: {self.output_dir}")
    
    # ==========================================
    # Statistical Analysis
    # ==========================================
    
    def calculate_statistics(self, df: pd.DataFrame, 
                            column: str) -> Dict:
        """
        محاسبه آمار توصیفی کامل
        
        Returns:
            دیکشنری حاوی تمام آمارها
        """
        data = df[column].dropna()
        
        if len(data) == 0:
            return {}
        
        stats = {
            'count': len(data),
            'mean': data.mean(),
            'median': data.median(),
            'mode': data.mode()[0] if len(data.mode()) > 0 else np.nan,
            'std': data.std(),
            'variance': data.var(),
            'min': data.min(),
            'max': data.max(),
            'range': data.max() - data.min(),
            'q25': data.quantile(0.25),
            'q75': data.quantile(0.75),
            'iqr': data.quantile(0.75) - data.quantile(0.25),
            'skewness': data.skew(),
            'kurtosis': data.kurtosis()
        }
        
        return stats
    
    def generate_statistical_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        تولید گزارش آماری برای تمام متغیرهای عددی
        """
        logger.info(" Generating statistical report...")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        report_data = []
        
        for col in numerical_cols:
            stats = self.calculate_statistics(df, col)
            if stats:
                stats['variable'] = col
                report_data.append(stats)
        
        if not report_data:
            return pd.DataFrame()
        
        report_df = pd.DataFrame(report_data)
        
        # ترتیب ستون‌ها
        cols = ['variable', 'count', 'mean', 'std', 'min', 
                'q25', 'median', 'q75', 'max']
        report_df = report_df[[c for c in cols if c in report_df.columns]]
        
        logger.info(f" Statistical report generated for {len(report_df)} variables")
        
        return report_df.round(2)
    
    # ==========================================
    # Visualizations
    # ==========================================
    
    def create_score_distribution(self, df: pd.DataFrame,
                                  score_col: str = 'overall_score') -> go.Figure:
        """نمودار توزیع امتیازات"""
        
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(go.Histogram(
            x=df[score_col],
            nbinsx=20,
            name='Distribution',
            marker_color=self.colors['primary'],
            opacity=0.7
        ))
        
        # میانگین
        mean_score = df[score_col].mean()
        fig.add_vline(
            x=mean_score,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_score:.2f}",
            annotation_position="top"
        )
        
        # میانه
        median_score = df[score_col].median()
        fig.add_vline(
            x=median_score,
            line_dash="dot",
            line_color="green",
            annotation_text=f"Median: {median_score:.2f}",
            annotation_position="bottom"
        )
        
        fig.update_layout(
            title='توزیع امتیازات کاندیداها',
            xaxis_title='Overall Score',
            yaxis_title='Frequency',
            showlegend=True,
            height=400
        )
        
        return fig
    
    def create_comparison_chart(self, df: pd.DataFrame,
                               top_n: int = 10) -> go.Figure:
        """نمودار مقایسه Top N کاندیدا"""
        
        df_top = df.nlargest(top_n, 'overall_score')
        
        fig = go.Figure()
        
        # نمودار میله‌ای گروهی
        dimensions = [col for col in df_top.columns 
                     if col.endswith('_score') or col.endswith('_skills')]
        
        for dim in dimensions[:5]:  # حداکثر 5 بعد
            if dim in df_top.columns:
                fig.add_trace(go.Bar(
                    name=dim.replace('_', ' ').title(),
                    x=df_top['candidate_id'],
                    y=df_top[dim],
                    text=df_top[dim].round(1),
                    textposition='auto'
                ))
        
        fig.update_layout(
            title=f'مقایسه Top {top_n} کاندیدا',
            xaxis_title='Candidate',
            yaxis_title='Score',
            barmode='group',
            height=500
        )
        
        return fig
    
    def create_radar_chart(self, dimension_scores: Dict[str, float]) -> go.Figure:
        """نمودار رادار برای یک کاندیدا"""
        
        categories = list(dimension_scores.keys())
        values = list(dimension_scores.values())
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            name='Candidate Profile',
            line_color=self.colors['primary']
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            showlegend=False,
            title='پروفایل چندبعدی کاندیدا',
            height=400
        )
        
        return fig
    
    def create_correlation_heatmap(self, df: pd.DataFrame,
                                   features: List[str]) -> go.Figure:
        """نقشه حرارتی همبستگی"""
        
        # فقط ستون‌هایی که وجود دارند
        existing_features = [f for f in features if f in df.columns]
        
        if len(existing_features) < 2:
            logger.warning(" Not enough features for correlation")
            return go.Figure()
        
        corr_matrix = df[existing_features].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 10},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title='ماتریس همبستگی',
            height=600,
            width=700
        )
        
        return fig
    
    def create_ranking_table(self, df: pd.DataFrame,
                            top_n: int = 20) -> go.Figure:
        """جدول رتبه‌بندی"""
        
        df_top = df.nlargest(top_n, 'overall_score')
        
        # رنگ‌بندی بر اساس recommendation
        colors_map = {
            'Strong Hire': 'lightgreen',
            'Hire': 'lightblue',
            'Maybe': 'lightyellow',
            'Weak Maybe': 'lightcoral',
            'Reject': 'lightgray'
        }
        
        cell_colors = []
        for rec in df_top['recommendation']:
            color = colors_map.get(rec, 'white')
            cell_colors.append([color] * 5)
        
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=['Rank', 'Candidate', 'Score', 'Grade', 'Recommendation'],
                fill_color='paleturquoise',
                align='center',
                font=dict(size=12, color='black')
            ),
            cells=dict(
                values=[
                    df_top['rank'],
                    df_top['candidate_id'],
                    df_top['overall_score'].round(2),
                    df_top['grade'],
                    df_top['recommendation']
                ],
                fill_color=cell_colors,
                align='center',
                font=dict(size=11)
            )
        )])
        
        fig.update_layout(
            title=f'Top {top_n} Candidates',
            height=min(600, 100 + top_n * 25)
        )
        
        return fig
    
    def create_cluster_visualization(self, X_pca: np.ndarray,
                                    labels: np.ndarray,
                                    candidate_ids: List[str] = None) -> go.Figure:
        """Visualization نتایج clustering"""
        
        df_plot = pd.DataFrame({
            'PC1': X_pca[:, 0],
            'PC2': X_pca[:, 1],
            'Cluster': labels
        })
        
        if candidate_ids:
            df_plot['Candidate'] = candidate_ids
        
        fig = px.scatter(
            df_plot,
            x='PC1',
            y='PC2',
            color='Cluster',
            hover_data=['Candidate'] if candidate_ids else None,
            title='Clustering Visualization (PCA)',
            labels={'PC1': 'First Principal Component',
                   'PC2': 'Second Principal Component'}
        )
        
        fig.update_layout(height=500)
        
        return fig
    
    # ==========================================
    # PDF Report Generation
    # ==========================================
    
    def generate_pdf_report(self, df: pd.DataFrame,
                           output_filename: str = 'analysis_report.pdf',
                           company_name: str = "Your Company") -> str:
        """
        تولید گزارش PDF کامل
        """
        logger.info(" Generating PDF report...")
        
        filepath = self.output_dir / output_filename
        
        doc = SimpleDocTemplate(
            str(filepath),
            pagesize=A4,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )
        
        story = []
        styles = getSampleStyleSheet()
        
        # استایل‌های سفارشی
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f77b4'),
            spaceAfter=30,
            alignment=1
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#2c3e50'),
            spaceBefore=12,
            spaceAfter=6
        )
        
        # 1. عنوان
        title = Paragraph(
            f"{company_name}<br/>Resume Analysis Report",
            title_style
        )
        story.append(title)
        story.append(Spacer(1, 0.2*inch))
        
        # 2. تاریخ
        date_text = Paragraph(
            f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles['Normal']
        )
        story.append(date_text)
        story.append(Spacer(1, 0.3*inch))
        
        # 3. خلاصه اجرایی
        summary_title = Paragraph("Executive Summary", heading_style)
        story.append(summary_title)
        
        summary_text = f"""
        <b>Total Candidates Analyzed:</b> {len(df)}<br/>
        <b>Average Score:</b> {df['overall_score'].mean():.2f}<br/>
        <b>Recommended for Hire:</b> {len(df[df['recommendation'].isin(['Strong Hire', 'Hire'])])}<br/>
        <b>Top Score:</b> {df['overall_score'].max():.2f}<br/>
        <b>Date Range:</b> {datetime.now().strftime('%B %Y')}
        """
        
        story.append(Paragraph(summary_text, styles['Normal']))
        story.append(Spacer(1, 0.3*inch))
        
        # 4. آمار توصیفی
        stats_title = Paragraph("Statistical Summary", heading_style)
        story.append(stats_title)
        
        stats_df = self.generate_statistical_report(df)
        
        if not stats_df.empty:
            # تبدیل به جدول
            table_data = [stats_df.columns.tolist()] + stats_df.values.tolist()
            
            table = Table(table_data, repeatRows=1)
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            
            story.append(table)
        
        story.append(PageBreak())
        
        # 5. Top 10 کاندیدا
        top10_title = Paragraph("Top 10 Candidates", heading_style)
        story.append(top10_title)
        
        df_top10 = df.nlargest(10, 'overall_score')[
            ['rank', 'candidate_id', 'overall_score', 'grade', 'recommendation']
        ]
        
        table_data = [df_top10.columns.tolist()] + df_top10.values.tolist()
        
        table = Table(table_data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f77b4')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey])
        ]))
        
        story.append(table)
        story.append(PageBreak())
        
        # 6. Recommendations Breakdown
        rec_title = Paragraph("Recommendations Breakdown", heading_style)
        story.append(rec_title)
        
        rec_counts = df['recommendation'].value_counts()
        rec_text = "<br/>".join([
            f"<b>{rec}:</b> {count} candidates ({count/len(df)*100:.1f}%)"
            for rec, count in rec_counts.items()
        ])
        
        story.append(Paragraph(rec_text, styles['Normal']))
        
        # ساخت PDF
        doc.build(story)
        
        logger.info(f" PDF report saved: {filepath}")
        
        return str(filepath)
    
    # ==========================================
    # Excel Export
    # ==========================================
    
    def export_to_excel(self, df: pd.DataFrame,
                       output_filename: str = 'candidates_report.xlsx') -> str:
        """Export کامل به Excel"""
        
        logger.info(" Exporting to Excel...")
        
        filepath = self.output_dir / output_filename
        
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            # Sheet 1: All Candidates
            df.to_excel(writer, sheet_name='All Candidates', index=False)
            
            # Sheet 2: Top 20
            df_top = df.nlargest(20, 'overall_score')
            df_top.to_excel(writer, sheet_name='Top 20', index=False)
            
            # Sheet 3: Statistical Summary
            stats_df = self.generate_statistical_report(df)
            if not stats_df.empty:
                stats_df.to_excel(writer, sheet_name='Statistics', index=False)
            
            # Sheet 4-7: By Recommendation
            for rec in df['recommendation'].unique():
                df_rec = df[df['recommendation'] == rec]
                sheet_name = rec.replace(' ', '_')[:31]
                df_rec.to_excel(writer, sheet_name=sheet_name, index=False)
        
        logger.info(f" Excel report saved: {filepath}")
        
        return str(filepath)
    
    # ==========================================
    # Complete Report Generation
    # ==========================================
    
    def generate_complete_report(self, df: pd.DataFrame,
                                company_name: str = "Your Company") -> Dict[str, str]:
        """
        تولید گزارش کامل (PDF + Excel + Charts)
        
        Returns:
            دیکشنری حاوی مسیر فایل‌ها
        """
        logger.info("=" * 70)
        logger.info(" Generating Complete Report")
        logger.info("=" * 70)
        
        outputs = {}
        
        # 1. PDF Report
        pdf_path = self.generate_pdf_report(df, company_name=company_name)
        outputs['pdf'] = pdf_path
        
        # 2. Excel Export
        excel_path = self.export_to_excel(df)
        outputs['excel'] = excel_path
        
        # 3. Visualizations
        # Score Distribution
        fig1 = self.create_score_distribution(df)
        path1 = self.output_dir / 'score_distribution.html'
        fig1.write_html(str(path1))
        outputs['score_dist'] = str(path1)
        
        # Comparison Chart
        fig2 = self.create_comparison_chart(df, top_n=10)
        path2 = self.output_dir / 'top_10_comparison.html'
        fig2.write_html(str(path2))
        outputs['comparison'] = str(path2)
        
        # Ranking Table
        fig3 = self.create_ranking_table(df, top_n=20)
        path3 = self.output_dir / 'ranking_table.html'
        fig3.write_html(str(path3))
        outputs['ranking'] = str(path3)
        
        # Correlation Heatmap
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) >= 2:
            fig4 = self.create_correlation_heatmap(df, numerical_cols[:10].tolist())
            path4 = self.output_dir / 'correlation_heatmap.html'
            fig4.write_html(str(path4))
            outputs['correlation'] = str(path4)
        
        logger.info("=" * 70)
        logger.info(" Complete Report Generated!")
        logger.info(f"   Files saved to: {self.output_dir}")
        logger.info("=" * 70)
        
        return outputs


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    print(" Report Generator module loaded")
    print("\nUsage:")
    print("  generator = ReportGenerator(output_dir='outputs')")
    print("  outputs = generator.generate_complete_report(df)")
    print("  print(outputs)")