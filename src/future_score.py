"""Forward-looking potential of recent published families."""
import yaml
from pathlib import Path
from itertools import combinations
from collections import Counter
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT_DIR / "config/sector.yaml").read_text(encoding="utf-8"))
    analysis = config["analysis"]
    windows = analysis["windows"]
    cfg = analysis["step4"]
    candidates = [ROOT_DIR / "outputs/PROD" / name for name in analysis["family_files"]]
    family_file = next((p for p in candidates if p.is_file()), None)
    if family_file is None:
        raise FileNotFoundError(f"Missing cleaned family extract. Expected one of {candidates}.")
    data = ROOT_DIR/'outputs/PROD'
    out = data/'step4'
    out.mkdir(exist_ok=True)
    def save(x,name):
        x.to_csv(out/f'{name}.csv',sep=config['CSV_SEP'],float_format='%.8g')
    rng = np.random.default_rng(cfg["seed"])
    ID,Y = 'docdb_family_id','earliest_priority_year'
    f = pd.read_csv(family_file,sep=config['CSV_SEP'],index_col=ID).fillna({'title':'','abstract':''})
    a = pd.read_csv(data/'applications.csv.gz',parse_dates=['earliest_publn_date'])
    a = a[a[ID].isin(f.index)].copy()
    links = pd.read_csv(data/'step2/tables/family_entity_links.csv',sep=config['CSV_SEP'])
    panel = pd.read_csv(data/'step3/tables/step4_handoff.csv',sep=config['CSV_SEP'],index_col='entity')
    assert f.index.is_unique and a.appln_id.is_unique
    text = (f.title+' '+f.abstract).str.lower().str.replace(r'[^a-z0-9]+',' ',regex=True)
    def mentions(pattern):
        return text.str.contains(r'\b(?:' + pattern + r')\b')

    architecture = mentions(analysis["focus"]["architecture"])
    medium = mentions(analysis["focus"]["medium"])
    system = mentions(analysis["focus"]["system"])
    context = mentions(analysis["focus"]["context"])
    other = mentions(analysis["focus"]["other"])
    f['focus'] = (architecture | (medium & (system | context))) & (~other | system)

    f['pub'] = a.groupby(ID).earliest_publn_date.min()
    f['py'] = f.pub.dt.year
    f['asof'] = f.pub + pd.DateOffset(years=cfg["feature_years"])
    assert f.py.eq(f.earliest_publn_year).all()
    cut = pd.Timestamp(windows["observation_end"])  # Step 3's last full year
    early = a[a.earliest_publn_date.eq(a[ID].map(f.pub))].copy()
    first_filings = a[a.appln_filing_year.eq(a.groupby(ID).appln_filing_year.transform('min'))]
    offices = first_filings.groupby(ID).appln_auth.agg(lambda x: '|'.join(sorted(set(x))))
    f['office'] = offices.mask(offices.str.contains('|',regex=False),'Tied')
    f['destinations'] = early[early.appln_auth.ne('WO')].groupby(ID).appln_auth.nunique().reindex(f.index,fill_value=0)
    f['pct'] = f.index.isin(early.loc[early.appln_auth.eq('WO'),ID]).astype(int)
    names = pd.read_csv(data/'step2/tables/applicant_mapping.csv',sep=config['CSV_SEP'])[['original','psn_name','entity']].fillna('')
    people = pd.read_csv(data/'applicants.csv.gz',keep_default_na=False).merge(early[['appln_id',ID]])
    people = people.merge(names,left_on=['clean_applicant','psn_name'],right_on=['original','psn_name'],validate='m:1')
    f['applicants'] = people.groupby(ID).entity.nunique()
    f['research'] = people.assign(public=people.psn_sector.str.contains(cfg['public_research_sector'],case=False)).groupby(ID).public.max().astype(float)

    client_keys = cfg["client_keys"]
    client = links[links.entity.isin(client_keys)].join(f.focus,on=ID)
    print(client.groupby('entity').agg(broad=(ID,'nunique'),focused=('focus','sum')))
    print('Enel distinct families, broad and focused:',client[ID].nunique(),client[client.focus][ID].nunique())

    codes = early.groupby(ID).cpc_list.agg(lambda s:' | '.join(s.dropna()))
    groups = codes.map(lambda s: sorted(set(re.findall(r'\b([A-H]\d{2}[A-Z]\s*\d+)\s*/',s.replace(' ','')))))
    f['groups'] = groups
    f['breadth'] = groups.map(len).replace(0,np.nan)
    rep = f.representative_appln_id.map(a.set_index('appln_id').earliest_publn_date)
    titles = f.title.where(rep.le(f.pub),'')
    counts, first_seen, seen_pairs = {}, {}, set()
    for year, block in f.groupby('py',sort=True):
        past = sum((counts.get(y,Counter()) for y in range(year-cfg["momentum_years"],year)),Counter())
        older = sum((counts.get(y,Counter()) for y in range(year-2*cfg["momentum_years"],year-cfg["momentum_years"])),Counter())
        ratio = (f.py.between(year-cfg["momentum_years"],year-1).sum()+1)/(f.py.between(year-2*cfg["momentum_years"],year-cfg["momentum_years"]-1).sum()+1)
        pairs_now = set()
        for fid, gs in block.groups.items():
            pairs = set(combinations(gs,2))
            if gs:
                f.at[fid,'hot'] = np.mean([older[g]>=cfg["minimum_prior_group_count"] and past[g]/max(1,older[g])>ratio for g in gs])
                f.at[fid,'young'] = np.mean([year-first_seen.get(g,year)<cfg["young_years"] for g in gs])
                f.at[fid,'new_pair'] = len(pairs-seen_pairs)/max(1,len(pairs))
            pairs_now.update(pairs)
        seen_pairs.update(pairs_now)
        counts[year] = Counter(g for gs in block.groups for g in gs)
        for g in counts[year]: first_seen.setdefault(g,year)
        hist = titles[f.py.between(year-cfg["text_lookback"],year-1) & titles.ne('')]
        current = titles[block.index][lambda s:s.ne('')]
        if len(hist)>=cfg["minimum_titles"] and len(current):
            vec = TfidfVectorizer(stop_words='english',min_df=cfg["tfidf_min_df"],sublinear_tf=True)
            reference = vec.fit_transform(hist)
            for i in range(0,len(current),200):
                batch = current.iloc[i:i+200]
                similarity = vec.transform(batch) @ reference.T
                f.loc[batch.index,'text_distance'] = 1-similarity.max(axis=1).toarray().ravel()

    e = pd.read_csv(data/'patent_citation_edges.csv.gz',usecols=['citing_fam','cited_fam','citing_publn_date','cited_publn_date','citn_origin'],
                    parse_dates=['citing_publn_date','cited_publn_date'])
    for date_col in ['citing_publn_date','cited_publn_date']:
        e[date_col] = pd.to_datetime(e[date_col], errors='coerce')
    e = e[e.citing_fam.ne(e.cited_fam)]
    back = e[e.citing_fam.isin(f.index) & e.citn_origin.isin([analysis["query"]["applicant_origin"], *analysis["query"]["search_origins"]])].copy()
    back = back[back.citing_publn_date.between(back.citing_fam.map(f.pub),back.citing_fam.map(f['asof'])) &
                back.cited_publn_date.le(back.citing_publn_date)]
    f['prior_art'] = back.groupby('citing_fam').cited_fam.nunique().reindex(f.index,fill_value=0)
    search = back[back.citn_origin.isin(analysis["query"]["search_origins"])]
    f['search'] = f.index.isin(search.citing_fam).astype(int)
    art = back.groupby(['citing_fam','cited_fam']).cited_publn_date.min().reset_index()
    art['recent'] = art.cited_publn_date >= art.citing_fam.map(f.pub)-pd.DateOffset(years=cfg["reference_years"])
    f['recent_art'] = art.groupby('citing_fam').recent.mean()

    incoming = e[e.cited_fam.isin(f.index) & e.citing_publn_date.le(cut)].copy()
    incoming['start'] = incoming.cited_fam.map(f.pub)
    incoming = incoming[incoming.citing_publn_date.ge(incoming.start)].groupby(['cited_fam','citing_fam']).citing_publn_date.min().reset_index()
    owners = links[links.kind.isin(['Firm','State firm'])][[ID,'entity']]
    pairs = incoming[['cited_fam','citing_fam']].merge(owners.rename(columns={ID:'cited_fam'})).merge(owners.rename(columns={ID:'citing_fam'}))
    incoming = incoming.merge(pairs[['cited_fam','citing_fam']].drop_duplicates().assign(shared=True),how='left')
    for h, years in zip((3, 5), cfg["citation_horizons"], strict=True):
        events = incoming[incoming.citing_publn_date <= incoming.cited_fam.map(f.pub)+pd.DateOffset(years=years)]
        for key, rows in [(f'cit{h}',events), (f'external{h}',events[~events.shared.eq(True)])]:
            f[key] = rows.groupby('cited_fam').size().reindex(f.index,fill_value=0).where(f.pub+pd.DateOffset(years=years)<=cut)

    features = ['applicants','research','destinations','pct','breadth','new_pair','hot','young',
                'text_distance','prior_art','recent_art','search']
    focus = f[f.focus].copy()
    def cohort(lo,hi):
        return focus[focus.py.between(lo,hi)].copy()
    def target(d, outcome='cit3', by_office=True):
        assert d[outcome].notna().all()
        year = d.groupby(Y)[outcome].transform('quantile',q=cfg["quantile"])
        cells = d.groupby([Y,'office'])[outcome]
        q = cells.transform('quantile',q=cfg["quantile"]).where(cells.transform('size').ge(cfg["peer_min"]) & d.office.ne('Tied'),year) if by_office else year
        return d[outcome].gt(q).astype(int)

    train,test,primary,extension = [cohort(*w) for w in [cfg[key] for key in ('train','test','primary','extension')]]
    drift = pd.DataFrame({k:d[features].mean() for k,d in zip(['train','test','primary','extension'],[train,test,primary,extension])})
    save(drift,'signal_means')
    print(drift.round(2))
    from sklearn.kernel_approximation import Nystroem
    def pipeline(classifier,*steps):
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),*steps,classifier)
    def linear():
        return pipeline(LogisticRegression(C=cfg["linear_C"],max_iter=cfg["max_iter"]))
    models = {'Linear':linear(), 'Kernel logistic':pipeline(LogisticRegression(max_iter=cfg["max_iter"]),
              Nystroem(**cfg["kernel"],random_state=cfg["seed"])),
              'Forest':pipeline(RandomForestClassifier(**cfg["forest"],random_state=cfg["seed"],n_jobs=2)),
              'Boosting':pipeline(HistGradientBoostingClassifier(**cfg["boosting"],random_state=cfg["seed"]))}
    models.update({'Year only':linear(),'Exclude known self':linear()})
    def labels(d,key):
        return target(d,'external3' if key=='Exclude known self' else 'cit3',key!='Year only')
    for key, model in models.items():
        model.fit(train[features],labels(train,key))
    def predict(d):
        return pd.DataFrame({k:m.predict_proba(d[features])[:,1] for k,m in models.items()},index=d.index)
    pred = predict(primary)
    latest = predict(extension)

    results = []
    single = {k:pipeline(LogisticRegression(C=cfg["linear_C"])).fit(train[[k]],target(train)) for k in features}
    for name,d in [('Test',test),('Final',primary)]:
        y = target(d)
        scores = predict(d)
        for k,m in single.items(): scores[k] = m.predict_proba(d[[k]])[:,1]
        scores['Chance'] = y.mean()
        # Paired family bootstrap for AP differences against linear, on a common target.
        samples = [rng.integers(len(d),size=len(d)) for _ in range(cfg["paired_draws"])]
        for k in scores:
            diffs = [average_precision_score(y.iloc[ix],scores.Linear.iloc[ix]) -
                     average_precision_score(y.iloc[ix],scores[k].iloc[ix]) for ix in samples]
            results.append([name,k,len(d),y.mean(),average_precision_score(y,scores[k]),
                            brier_score_loss(y,scores[k]),*np.quantile(diffs,cfg["paired_interval"])])
    metrics = pd.DataFrame(results,columns=['sample','method','families','base','AP','Brier','linear_minus_low','linear_minus_high'])
    save(metrics,'validation')
    print(metrics.pivot(index='method',columns='sample',values='AP').round(3))
    linear_model = models['Linear']
    terms = linear_model[0].get_feature_names_out(features)
    coef = pd.Series(linear_model[-1].coef_[0],index=terms,name='standardized_coefficient')
    save(coef,'coefficients')
    imp = permutation_importance(models['Boosting'],test[features],target(test),scoring='average_precision',n_repeats=cfg["importance_repeats"],random_state=cfg["seed"])
    print(pd.concat([coef,pd.Series(imp.importances_mean,index=features,name='boosting_AP_loss')],axis=1).round(3))

    def firm_rows(d,scores):
        rows = owners[owners[ID].isin(d.index)].join(scores,on=ID)
        if d.cit3.notna().all():
            rows = rows.join(target(d).rename('actual'),on=ID)
        return rows
    rows = firm_rows(primary,pred)
    g = rows.groupby('entity')
    firms = g.Linear.agg(families='size',future_score='mean',expected_hits='sum',maximum='max')
    threshold = models['Linear'].predict_proba(train[features])[:,1]
    firms['top_decile_share'] = rows.Linear.gt(np.quantile(threshold,cfg["top_quantile"])).groupby(rows.entity).mean()
    firms['top3_mean'] = g.Linear.apply(lambda s:s.nlargest(3).mean())
    firms['actual_hit_share'] = g.actual.mean()
    handoff = panel[['present_score']].join(firms)
    handoff['families'] = handoff.families.fillna(0).astype(int)
    draws = pd.DataFrame(index=pd.RangeIndex(cfg["draws"],name='draw'),columns=panel.index,dtype=float)
    for entity,group in rows[rows.entity.isin(panel.index)].groupby('entity'):
        draws[entity] = rng.choice(group.Linear,(len(draws),len(group)),replace=True).mean(axis=1)
    handoff['p05'],handoff['p95'] = draws.quantile(analysis["rank_interval"][0]),draws.quantile(analysis["rank_interval"][1])
    def rho(x,y):
        pair = pd.concat([x,y],axis=1).dropna()
        if len(pair)>=cfg["minimum_correlation_pairs"] and pair.nunique().min()>1:
            return spearmanr(pair.iloc[:,0],pair.iloc[:,1]).statistic
        return np.nan
    firm_validation = []
    for k,d in [('panel',handoff),('all firms with 10+',firms[firms.families>=cfg["validation_families"]])]:
        firm_validation.append((k,d.actual_hit_share.count(),rho(d.future_score,d.actual_hit_share)))
    print(pd.DataFrame(firm_validation,columns=['universe','firms','predicted_vs_realized_rho']))
    save(draws,'family_bootstrap')
    print(handoff.sort_values('future_score',ascending=False).round(3))

    w = pd.Series(cfg["recipe"])
    ingredients = rows[rows.entity.isin(panel.index)].join(primary[w.index],on=ID).groupby('entity')[w.index].mean()
    ratios = ingredients.div(ingredients.mean().replace(0,np.nan)).dropna(axis=1,how='all')
    w = w[ratios.columns]/w[ratios.columns].sum()
    handoff['recipe'] = 100*ratios.dot(w)
    reliable = ratios.dropna()
    weight_results = {}
    for k,alpha in [('Around Enel',cfg["recipe_concentration"]*w),('Unconstrained',np.ones(len(w)))]:
        ranks = pd.DataFrame(rng.dirichlet(alpha,cfg["draws"]) @ reliable.T.to_numpy(),columns=reliable.index).rank(axis=1,ascending=False)
        weight_results[k+' top3'] = ranks.le(3).mean()
    for col in w.index:
        other = w.drop(col)
        weight_results['omit '+col] = ratios[other.index].dot(other/other.sum()).rank(ascending=False)
    save(pd.DataFrame(weight_results),'recipe_sensitivity')
    print(ingredients.join(pd.DataFrame(weight_results)).round(2))

    ext_start, ext_end = cfg["extension"]
    extension_label = f"{ext_start}–{str(ext_end)[-2:]} extension"
    comparisons = g[pred.columns].mean().reindex(panel.index)
    comparisons['Recipe'] = handoff.recipe
    comparisons[extension_label] = firm_rows(extension,latest).groupby('entity').Linear.mean()
    stability = []
    for label in comparisons:
        matched = comparisons[['Linear']].join(comparisons[label].rename('alternative')).dropna()
        overlap = len(set(matched.Linear.nlargest(3).index)&set(matched.alternative.nlargest(3).index))
        stability.append([label,len(matched),rho(matched.Linear,matched.alternative),overlap])
    save(pd.DataFrame(stability,columns=['method','common_firms','rho','shared_top3']).set_index('method'),'stability')
    print(pd.DataFrame(stability,columns=['method','common_firms','rho','shared_top3']).round(2))
    handoff['extension_score'] = comparisons[extension_label]
    handoff['extension_families'] = firm_rows(extension,latest).groupby('entity').size().reindex(panel.index,fill_value=0)
    print('Present vs future Spearman',rho(handoff.present_score,handoff.future_score))
    save(handoff,'step5_handoff')
    save(comparisons,'alternative_scores')

    rolling = []
    for freeze in cfg["freeze_years"]:
        before = cohort(cfg["train"][0],freeze-cfg["freeze_score_years"]-cfg["citation_horizons"][0]-1)
        now = cohort(freeze-cfg["freeze_score_years"],freeze-1)
        later = cohort(freeze+1,freeze+cfg["freeze_score_years"])
        assert before.index.intersection(now.index).empty and now.index.intersection(later.index).empty
        assert (before.pub.max()+pd.DateOffset(years=cfg["citation_horizons"][0])).year < now.py.min()
        assert now['asof'].max() <= pd.Timestamp(f'{freeze}-12-31')
        m = linear().fit(before[features],target(before))
        scores = pd.DataFrame({'forecast':m.predict_proba(now[features])[:,1]},index=now.index)
        local = firm_rows(now,scores).join(now.cit5,on=ID)
        agg = local.groupby('entity').agg(forecast=('forecast','mean'),count=(ID,'size'),impact5=('cit5','mean'))
        agg = agg[agg['count']>=cfg['rolling_families']]
        historical = owners.join(target(before).rename('hit'),on=ID).groupby('entity').hit.mean()
        new = owners[owners[ID].isin(later.index)].join(target(later).rename('hit'),on=ID).groupby('entity')
        agg['past_hit_share'] = historical
        agg['later_quality'] = new.hit.mean()
        agg['later_activity'] = new.size().reindex(agg.index,fill_value=0)
        for outcome in ['later_quality','impact5','later_activity']:
            for method in ['forecast','count','past_hit_share']:
                pair = agg[[method,outcome]].dropna()
                corr = rho(pair[method],pair[outcome])
                null = [rho(pair[method].sample(frac=1,random_state=i).set_axis(pair.index),pair[outcome]) for i in range(cfg["permutations"])]
                rolling.append([freeze,method,outcome,len(pair),corr,*np.quantile(null,analysis["rank_interval"])])
    rolling = pd.DataFrame(rolling,columns=['freeze','method','outcome','firms','rho','shuffle05','shuffle95'])
    save(rolling,'rolling_freezes')
    print(rolling.pivot(index=['freeze','outcome'],columns='method',values='rho').round(2))

    fig,ax = plt.subplots(figsize=(8,4))
    plot = handoff.dropna(subset=['future_score']).sort_values('future_score')
    ax.hlines(plot.index,100*plot.p05,100*plot.p95,color='#68aba9',lw=4)
    ax.scatter(100*plot.future_score,plot.index,color='#174966',zorder=3)
    ax.set(xlabel='Mean predicted probability (%)',title=f"Exceptional three-year citation impact · {cfg['primary'][0]}–{str(cfg['primary'][1])[-2:]} publications")
    fig.tight_layout()
    fig.savefig(out/'future_potential.png',dpi=180,bbox_inches='tight')
    plt.close()
    save(pred.assign(realized_hit=target(primary)),'primary_families')
    assert handoff.index.equals(panel.index) and handoff.future_score.dropna().between(0,1).all()
    assert handoff.future_score.isna().equals(handoff.families.eq(0))

    first_reference = search.groupby('citing_fam').citing_publn_date.min()
    audit = f.loc[f.focus,['pub','py','office','search','text_distance','breadth','applicants']].copy()
    audit['lag_days'] = (first_reference-audit.pub).dt.days
    audit['text_available'] = audit.text_distance.notna()
    audit['cpc_available'] = audit.breadth.notna()
    audit['sample'] = np.select([audit.index.isin(train.index),audit.index.isin(test.index),
                                 audit.index.isin(primary.index),audit.index.isin(extension.index)],
                                ['Train','Test','Primary','Extension'],default='Other')
    coverage = audit[audit['sample'].ne('Other')].groupby(['sample','office']).agg(
        families=('pub','size'),search_reference_share=('search','mean'),median_lag_days=('lag_days','median'),
        text_available=('text_available','mean'),cpc_available=('cpc_available','mean'))
    save(coverage,'office_coverage')
    print(coverage.loc['Primary'].nlargest(7,'families').round(2))
    save(pd.DataFrame(firm_validation,columns=['universe','firms','rho']).set_index('universe'),'firm_validation')
    save(client.groupby('entity').agg(broad=(ID,'nunique'),focused=('focus','sum')),'enel_context')
    save(ingredients,'recipe_ingredients')
    assert test.pub.min()>train.pub.max()+pd.DateOffset(years=cfg["citation_horizons"][0])
    assert primary['asof'].max() <= cut and extension['asof'].max() <= cut
    assert all(d.index.intersection(primary.index).empty for d in [train,test,extension])


if __name__ == "__main__":
    main()
