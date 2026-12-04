"""Render the editable five-page report draft. Never silently treat smoke as final results."""
import argparse
import csv
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle,getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image

ROOT=Path(__file__).resolve().parents[1]


def build(args):
    source=(ROOT/'reports/REPORT_DRAFT.md').read_text();pages=source.split('<!-- PAGE -->')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='BodyDraft',fontName='Helvetica',fontSize=9.1,leading=12.1,spaceAfter=7))
    styles.add(ParagraphStyle(name='TitleDraft',fontName='Helvetica-Bold',fontSize=17,leading=20,spaceAfter=10,textColor=colors.HexColor('#173b50')))
    styles.add(ParagraphStyle(name='HeadDraft',fontName='Helvetica-Bold',fontSize=11.5,leading=15,spaceAfter=9,spaceBefore=6,textColor=colors.HexColor('#173b50')))
    styles.add(ParagraphStyle(name='CellDraft',fontSize=8,leading=10,fontName='Helvetica'))
    width=A4[0]-96
    def para(text,style='BodyDraft'):
        text=html.escape(text)
        text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
        return Paragraph(text,styles[style])
    def table(rows,widths=None):
        data=[[para(str(x),'CellDraft') for x in row] for row in rows]
        t=Table(data,colWidths=widths or [width/len(rows[0])]*len(rows[0]),repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5eef3')),('VALIGN',(0,0),(-1,-1),'TOP'),
                              ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#54798d')),('BOTTOMPADDING',(0,0),(-1,-1),5),
                              ('TOPPADDING',(0,0),(-1,-1),5),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f9fa')])]))
        return t
    aggregate=[];summary=Path(args.summary) if args.summary else None
    if summary:
        per=list(csv.DictReader(open(summary/'per_run.csv')))
        if any(r['purpose']!='full' for r in per):raise ValueError('Report insertion requires full runs; smoke is not a scientific result')
        aggregate=list(csv.DictReader(open(summary/'aggregate.csv')))
    def fmt(row,key):
        mean=row.get(key+'_mean');sd=row.get(key+'_sd')
        return f'{float(mean):.3f} ({float(sd):.3f})' if mean and sd else (f'{float(mean):.3f} (n/a)' if mean else 'Pending')
    def results(rl=False):
        selected=[r for r in aggregate if r['model'].startswith('R')==rl]
        header=['Model','Seeds','Accuracy','Macro-F1','UAR']
        if selected:rows=[header]+[[r['model'],r['n_seeds'],fmt(r,'accuracy'),fmt(r,'macro_f1'),fmt(r,'uar')] for r in selected]
        else:
            names=['R0 soft','R0 hard','R1 reward','R2 reward + evidence'] if rl else ['HW3 B','HW3 C','M1 mean','M2 attention','M3 slots','M4 evidence']
            rows=[header]+[[name,'3 planned','Pending','Pending','Pending'] for name in names]
        return table(rows,[155,47,100,100,width-402])
    story=[]
    for page_idx,page in enumerate(pages):
        lines=page.strip().splitlines();i=0
        while i<len(lines):
            line=lines[i].strip();i+=1
            if not line:continue
            if line=='{{RESULTS_TABLE}}':story.extend([results(),Spacer(1,7)]);continue
            if line=='{{DIAGNOSTIC_TABLE}}':story.extend([results(True),Spacer(1,7)]);continue
            if line=='{{RESULTS_FIGURE}}':
                if summary and (summary/'macro_f1.png').exists():story.append(Image(str(summary/'macro_f1.png'),width=width,height=width*.4))
                else:story.append(table([['Figure placeholder'],['Insert the final main-result chart or one application screenshot. Do not insert smoke metrics.']],[width]))
                story.append(Spacer(1,8));continue
            figure=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',line)
            if figure:
                path=Path(figure.group(2))
                if not path.is_absolute():path=ROOT/'reports'/path
                pic=Image(str(path))
                pic.drawHeight=width*pic.imageHeight/pic.imageWidth
                pic.drawWidth=width
                story.extend([pic,Spacer(1,8)])
                continue
            if line.startswith('|'):
                rows=[]
                while True:
                    if not re.match(r'^\|[\s:|\-]+\|$',line):rows.append([x.strip() for x in line.strip('|').split('|')])
                    if i>=len(lines) or not lines[i].strip().startswith('|'):break
                    line=lines[i].strip();i+=1
                story.extend([table(rows),Spacer(1,8)]);continue
            if line.startswith('# '):story.append(para(line[2:],'TitleDraft'))
            elif line.startswith('## '):story.append(para(line[3:],'HeadDraft'))
            else:story.append(para(line))
        if page_idx<len(pages)-1:story.append(PageBreak())
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    def footer(c,doc):
        c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#617482'))
        c.drawString(48,26,'DS7400 HW4 | Editable draft; complete pending analysis before submission')
        c.drawRightString(A4[0]-48,26,str(doc.page))
    SimpleDocTemplate(str(out),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=38,bottomMargin=44).build(story,onFirstPage=footer,onLaterPages=footer)
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summary');p.add_argument('--out',default=str(ROOT/'reports/REPORT_TEMPLATE.pdf'))
    build(p.parse_args())
