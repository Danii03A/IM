"""Rebuild section bodies and bibliography from executed notebooks and frozen tables."""
from pathlib import Path
import base64, hashlib, json, re, shutil, subprocess
import pandas as pd

root = Path(__file__).resolve().parents[1]
a = root/'appendix'
d = root/'outputs/PROD'
refs = {}
sources = []

def md(text):
    def link(match):
        title, url = match.groups()
        key = 'source' + str(list(refs).index(url)+1 if url in refs else len(refs)+1)
        refs[url] = (key,title)
        return title + ' ' + r'\citep{' + key + '}'
    text = re.sub(r'\[([^\]]+)\]\((https?://[^\s]+?)\)(?=[\s.,;:]|$)',link,text)
    text = re.sub(r'^#{1,4}\s+(?:\d+\s*[·|]\s*)?', '## ',text,flags=re.M)
    return subprocess.check_output(['pandoc','-f','markdown+raw_tex','-t','latex','--wrap=none'],input=text,text=True).replace('\\tightlist','')

def esc(v):
    return str(v).replace('&',r'\&').replace('_',r'\_').replace('%',r'\%').replace('#',r'\#')

def table(file, cols, title, first=None, where=None):
    f=d/file
    sources.append(f)
    df=pd.read_csv(f,sep=',' if file.startswith('step1/') else ';')
    if where: df=df.query(where)
    df=df[cols.split()].head(first) if first else df[cols.split()]
    def fmt(x):
        if pd.isna(x): return '--'
        return esc(f'{x:.5g}' if isinstance(x,float) else x)
    rows=[' & '.join(esc(x.replace('_',' ')) for x in df.columns)+r' \\ \midrule']
    rows+=[' & '.join(map(fmt,row))+r' \\' for row in df.itertuples(index=False,name=None)]
    tab=r'\begin{tabular}{'+'l'*len(df.columns)+'}\n'+r'\toprule'+'\n'+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}'
    if len(cols.split())>=5 or any(len(str(x))>23 for x in df.iloc[:,0]): tab=r'\resizebox{\linewidth}{!}{'+tab+'}'
    return '\n'+r'\begin{table}[H]\centering\small\caption{'+esc(title)+'}\n'+tab+'\n'+r'\par\smallskip{\scriptsize\path{'+file+r'}}\end{table}'+'\n'

def fig(path,caption):
    return '\n'+r'\begin{figure}[H]\centering\includegraphics[width=0.93\linewidth,height=.53\textheight,keepaspectratio]{appendix/figures/'+path+r'}\caption{'+esc(caption)+r'}\end{figure}'+'\n'

intro = r"""The TIP production query selects patent applications with a positive DOCDB identifier and earliest filing year between 1990 and 2026. A direct storage CPC prefix, broad storage and grid-context prefixes on the same application, or a sector phrase in its English title or abstract can trigger retrieval. The resulting family identifiers are expanded to all PI members. TLS201 supplies applications, TLS202 and TLS203 text, TLS224 CPC, TLS207 and TLS206 applicant links and identities, and TLS211 and TLS212 publication-to-publication citation links. Only positive applicant sequence numbers enter. Distinct citing and cited families supply outgoing and incoming counts after removing within-family links \citep{patstat}.

The earliest valid filing year proxies priority. Family counts use distinct applications and unions of country, office and CPC tokens. Among members with an English abstract, the representative prefers an available title, then WO/EP/US, then longer text and smaller application ID. This can underrepresent national filings. Recent priority cohorts from 2024 are flagged for the roughly 18-month publication lag; complete-year comparisons end in 2023.

For normalized family embedding $v_f$ and anchor set $A_j$, let
\begin{equation}
s_{fj}=\max_{a\in A_j}v_f^\top v_a,\qquad
I_f=\mathbf{1}\{\exists j\in\{\mathrm{plant,software}\}:s_{fj}\ge0.65,\ s_{fj}-s_{f,\mathrm{out}}\ge0.05\}.
\end{equation}
Generic traction, residential systems and component-level inventions can enter retrieval; negative anchors and the margin govern final inclusion. A randomly sampled manual review uses a stratified calibration/holdout split. The grid maximizes calibration F1, then balanced accuracy and precision, with lower thresholds breaking remaining ties. The holdout estimates discrimination within retrieved English-text families. It cannot measure missed inventions outside retrieval. Both positive anchors may qualify.

\paragraph{Reproduction.} Run \texttt{python src/step0.py prepare --env PROD} on TIP, complete the manual review, then run \texttt{python src/step0.py finalize --env PROD}. The checkpoint digest guards the manual-label join. The production output filename is \path{step0_utility_scale_storage_dataset.csv}; the analysis checkout uses \path{outputs/PROD/dataset.csv}. Preserve the review and checkpoint before repeating preparation.
"""
equations = {
1:r'\[\mathrm{CAGR}_{a,b}=(N_b/N_a)^{1/(b-a)}-1,\quad I_k=\sum_f1_{k\in K_f}/N,\quad C_k=\sum_{f:k\in K_f}1/|K_f|.\] Incidence counts each matching family; fractional composition allocates one unit across its subclasses. Report the unclassified stratum explicitly.',
2:r'For applicant credits $x_i$, shares $s_i=x_i/\sum_jx_j$, and ascending Lorenz coordinates $(u_i,L_i)$, \[H=\sum_i s_i^2,\quad N_{\rm eff}=1/H,\quad CR_k=100\sum_{i=1}^{k}s_{(i)},\quad CV=\mathrm{sd}(x)/\bar x.\] Here $(i)$ indexes descending shares. $G=1-\sum_i(u_i-u_{i-1})(L_i+L_{i-1})$. The Lotka slope regresses log applicant frequency on log integer portfolio size for occupied sizes only. Fractional counts split one family credit among the distinct entities retained in each sensitivity cut.',
3:r'For dimension rank $r_{ij}$ among $n$ peers, \[ P_i=100\sum_j w_j(n+1)/(n+r_{ij}),\quad w=(0.20,0.30,0.20,0.30).\] The alternative is $100\sum_j w_j x_{ij}/\bar x_j$. Neither index has monetary units.',
4:r'Let $y_f=1$ for three-year citation counts strictly above the cohort 80th percentile. Cells with fewer than 30 families or tied offices use the year threshold. For predicted probability $p_f$, \[F_i=\frac{1}{n_i}\sum_{f\in i}p_f,\quad B=\frac{1}{N}\sum_f(p_f-y_f)^2,\quad AP=\sum_k(R_k-R_{k-1})P_k.\] Precision $P_k$ and recall $R_k$ are evaluated at successive score thresholds.',
5:r'Plot $(F_i,P_i)$. A coordinate is high only if strictly greater than its available-panel median. The eight horizontal observations and nine vertical observations therefore have different reference sets.',
6:r'For segment $k$, $RTA_{ik}=(N_{ik}/N_i)/(N_{\cdot k}/N_{\rm sector})$ \citep{patel}. Related technical knowledge informs absorptive capacity \citep{cohen90}; manufacturing, deployment and service capabilities condition the returns to IP \citep{teece}.'
}
spec={
0:[('retrieval_flow.csv','stage families','DOCDB retrieval audit'),('holdout_metrics.csv','n_holdout TP FP TN FN precision recall f1','Manual holdout at the selected thresholds')],
1:[('step1/tables/subclass_rank.csv','subclass families incidence_pct share_pct','Dominant subclasses in complete cohorts',6),('step1/tables/protection.csv','period wo_share mean_offices applications','Protection routes and mean family breadth')],
2:[('step2/tables/sensitivity.csv','scope counting HHI CR4_pct CR8_pct Gini CV Lotka','Recent-window concentration under the published perimeter cuts'),('step2/tables/trends.csv','Scope Indicator Tau Tau_p Slope Slope_p','Annual concentration trends, 2005--2023'),('step2/tables/top20.csv','entity previous recent first_year','Largest recent applicants with historical entry dates',10)],
3:[('step3/tables/label_check.csv','split manual_label labelled step0 focus','Audit of the focused stationary perimeter'),('step3/tables/step4_handoff.csv','entity families volume influence success globalization present_score','Present strength and underlying indicators'),('step3/tables/rank_checks.csv','entity Baseline Equal Ratios norm_external adjusted multi','Rank sensitivity to weighting and indicator definitions')],
4:[('step4/validation.csv','sample method families AP Brier linear_minus_low linear_minus_high','Chronological validation and paired AP difference intervals',None,"method in ['Linear','Kernel logistic','Forest','Boosting','Chance','breadth']"),('step4/stability.csv','method common_firms rho shared_top3','Agreement across future score specifications'),('step4/rolling_freezes.csv','freeze method outcome firms rho shuffle05 shuffle95','Forecast correlations against shuffled reference intervals',None,"method == 'forecast'")],
5:[('step5/quadrant_positions.csv','entity quadrant mature_families families present_score future_score share_draws_above_future_median','Quadrant positions and conditional bootstrap support')],
6:[('step6/tables/core_competences.csv','entity mature_count active_years CPC_subclasses US_families EP_families known_self_share','Evidence supporting the shortlist and partnership decision')]}
captions={'volume':'Family filings, the PCT route and incomplete cohorts','mix':'Fractional CPC composition','annual_trends':'Annual and rolling concentration','lorenz_roles':'Applicant inequality and semantic roles','entry':'Entry and subsequent inactivity','indexing':'Exposure to revised classification','segment_growth':'Segment growth and scale','present':'Contribution to present strength','maturity':'Citation and grant maturity','uncertainty':'Rank intervals under weight and family resampling','future_potential':'Future potential in the primary publication cohort','magic_quadrant':'Independent axes of portfolio assessment','shortlist':'Mature and recent evidence for the shortlisted firms','specialization':'Specialization relative to sector incidence'}
spec[2].append(('step2/tables/entry_by_category.csv','category applicants families applicant_pct family_pct','Applicant and family participation in the last complete year',None,'earliest_priority_year == 2023'))
spec[3].append(('step3/tables/selection.csv','entity mature recent track','Examples of portfolio eligibility and benchmark decisions',None,"entity in ['STATE GRID','CATL','LG ENERGY SOLUTION','LG CHEM','LG ELECTRONICS','SUNGROW POWER SUPPLY']"))
spec[3].append(('step3/tables/citation_diagnostics.csv','entity document5 c5 blocking5','Document-date and preferred five-year citation diagnostics. Dashes denote unavailable blocking categories'))
spec[6].append(('step6/tables/core_competences.csv','entity shared_Enel_subclasses segments applicant examiner','CPC overlap with Enel and mean applicant/examiner citation counts'))
for i in range(7):
    blocks=[r'\label{sec:step'+str(i)+'}']
    if i==0:
        blocks+= [intro]
        cfg=json.loads((d/'run_config.json').read_text())
        blocks.append(md('**Embedding provenance.** '+cfg['model']+' at revision `'+cfg['model_revision']+'`. The complete positive and negative anchors, keyword phrases and CPC prefixes are distributed in `config/sector.yaml`. The two semantic roles inherit uncertainty from both retrieval and threshold selection.'))
    else:
        cells=json.loads((root/f'notebooks/step{i}.ipynb').read_text())['cells']
        blocks.append(equations[i])
        if i==4:
            blocks.append('The feature vector records applicant count, research participation, early destination count and PCT, CPC breadth, fraction of unseen main-group pairs, shares of hot and young groups, nearest-title distance, distinct prior art, its recent share and observed search evidence. A hot group outgrows the sector between adjacent three-year windows with at least five earlier observations. A young group has less than five years of observed history. Title distance is one minus maximum TF--IDF cosine similarity to eligible earlier titles. Training uses median imputation with missingness indicators. The kernel comparison approximates an RBF kernel before fitting logistic regression. A low Brier loss rewards calibration as well as discrimination.')
        for cell in cells:
            if cell['cell_type']=='markdown':
                s=''.join(cell['source'])
                if s.startswith('# '): s=s.partition('\n')[2]
                blocks.append(md(s))
        if i==1:
            blocks.append('The executed family audit counts 98,402 applications. Absolute plant/software score gaps at the tenth, fiftieth and ninetieth percentiles are 0.041, 0.149 and 0.359. The CN assumption affects 53,142 families, including 6,731 with mixed records. The official subclass descriptions transcribed in the project follow.')
            f=d/'step1/tables/subclass_rank.csv'
            for _,r in pd.read_csv(f).head(6).iterrows(): blocks.append(r'\paragraph{'+r.subclass+'} '+esc(r.meaning))
        if i==2:
            f=d/'step2/tables/PEST.csv'; sources.append(f)
            for _,r in pd.read_csv(f,sep=';').iterrows(): blocks.append(md('**'+r.Dimension+'.** '+r.Evidence+' '+r['Enel diligence']))
    blocks.append(r'\subsection{Numerical evidence}')
    for args in spec[i]: blocks.append(table(*args))
    if i:
        for f in sorted((d/f'step{i}').rglob('*.png')):
            name=f'step{i}_{f.name}'
            shutil.copyfile(f,a/'figures'/name)
            blocks.append(fig(name,captions[f.stem]))
        if i==1:
            for j,name,title in [(16,'segments','Technology media and functions'),(19,'geography','Applicant geography and filing routes')]:
                image=next(o['data']['image/png'] for o in cells[j]['outputs'] if 'image/png' in o.get('data',{}))
                path=f'step1_{name}.png'; (a/'figures'/path).write_bytes(base64.b64decode(image))
                blocks.append(fig(path,title))
    body='\n\n'.join(blocks)
    for symbol,repl in {'−':'-', '≥':r'$\ge$', '≤':r'$\le$', '→':r'$\to$', '×':r'$\times$', '≈':r'$\approx$', 'ρ':r'$\rho$', 'τ':r'$\tau$', '≥':r'$\ge$'}.items():body=body.replace(symbol,repl)
    body=body.replace(r'\texttt{a315e15100a9521ce9f43448bce1974d11a7a209}',r'\path{a315e15100a9521ce9f43448bce1974d11a7a209}')
    (a/f'step{i}.tex').write_text(body+'\n')
items=[r'\begin{thebibliography}{99}']
for url,(key,title) in refs.items():
    label=esc(title).replace('[','(').replace(']',')')
    items.append(r'\bibitem{'+key+'} '+label+r'. \url{'+url+'}.')
for key,label,description in [
    ('patstat','EPO','European Patent Office. PATSTAT Global, TIP production extraction. See run configuration and held-out evaluation in the project repository.'),
    ('patel','Patel and Pavitt(1997)','Patel, P. and Pavitt, K. The technological competencies of the world\'s largest firms: complex and path-dependent, but not much variety. Research Policy, 26, 141--156.'),
    ('teece','Teece(1986)','Teece, D. J. Profiting from technological innovation. Research Policy, 15, 285--305.'),
    ('cohen90','Cohen and Levinthal(1990)','Cohen, W. M. and Levinthal, D. A. Absorptive capacity: a new perspective on learning and innovation. Administrative Science Quarterly, 35, 128--152.'),
    ('epo','IEA and EPO(2020)','IEA and EPO. Innovation in Batteries and Electricity Storage.'),
    ('catalogue','MOFCOM and MOST(2025)','MOFCOM and MOST. Catalogue of Technologies Prohibited and Restricted from Export, revision of 15 July 2025.'),
    ('course','Politecnico di Torino','Innovation Management. Project Work kickoff, tutorials and Step 6 slides; course lecture transcripts, 30 November and 2 December.')]:
    items.append(r'\bibitem{'+key+'} '+description)
(a/'references.tex').write_text('\n\n'.join(items)+ '\n'+r'\end{thebibliography}'+'\n')

inputs = set(sources) | {d/'run_config.json'} | set((root/'notebooks').glob('step*.ipynb'))
inputs.update(f for f in d.glob('step*/**/*.png'))
(a/'input_checksums.tsv').write_text('path\tsha256\n'+''.join(
    f'{f.relative_to(root)}\t{hashlib.sha256(f.read_bytes()).hexdigest()}\n' for f in sorted(inputs)))
