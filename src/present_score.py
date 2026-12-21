"""Mature patent portfolio strength of the selected companies."""
import yaml
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT_DIR / "config/sector.yaml").read_text(encoding="utf-8"))
    analysis = config["analysis"]
    windows = analysis["windows"]
    cfg = analysis["step3"]
    candidates = [ROOT_DIR / "outputs/PROD" / name for name in analysis["family_files"]]
    family_file = next((p for p in candidates if p.is_file()), None)
    if family_file is None:
        raise FileNotFoundError(f"Missing cleaned family extract. Expected one of {candidates}.")
    root = ROOT_DIR
    data = root/'outputs/PROD'
    tables, figures = [data/'step3'/name for name in ('tables', 'figures')]
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)

    def save(frame, name):
        frame.to_csv(tables/f'{name}.csv', sep=config['CSV_SEP'], float_format='%.8g')

    def show(name):
        plt.savefig(figures/f'{name}.png', dpi=160, bbox_inches='tight')
        plt.close()

    plt.rcParams.update({'axes.spines.top':False, 'axes.spines.right':False, 'figure.dpi':105})
    colors = ['#184666', '#00877e', '#e08c34', '#83569b']
    ID, Y = 'docdb_family_id', 'earliest_priority_year'
    f = pd.read_csv(family_file, sep=config['CSV_SEP'], index_col=ID).fillna({'title':'','cpc_codes':''})
    s2 = data/'step2/tables'
    links = pd.read_csv(s2/'family_entity_links.csv', sep=config['CSV_SEP'])
    prior = pd.read_csv(s2/'step3_company_shortlist.csv', sep=config['CSV_SEP'], index_col='entity')
    codes = f.cpc_codes.str.upper().str.replace(r'\s+','',regex=True).str.split('|').explode()
    sub = codes.str.extract(r'^([A-HY]\d{2}[A-Z])',expand=False).dropna().rename('subclass')
    cpc = f[[Y]].join(sub.reset_index().drop_duplicates().set_index(ID)).reset_index()
    cpc = cpc.rename(columns={Y:'year'}).fillna({'subclass':'Unclassified'})
    assert f.index.is_unique and not links.duplicated([ID,'entity']).any()
    assert links[ID].map(f[Y]).eq(links[Y]).all() and set(cpc[ID]) == set(f.index)
    print(len(f), 'families ·', len(f.index.difference(links[ID])), 'without a linked applicant')

    text = (f.title + ' ' + f.abstract).str.lower().str.replace(r'[^a-z0-9]+', ' ', regex=True)
    storage = analysis["segments"]["storage"]
    functions = analysis["segments"]["functions"]
    tags = pd.DataFrame({name: text.str.contains(r'\b(?:' + pattern + r')\b')
                         for name, pattern in {**storage, **functions}.items()})

    for name, prefix in analysis["segments"]["cpc"].items():
        tags[name] |= f.cpc_codes.str.contains(prefix, regex=False)

    def mentions(pattern):
        return text.str.contains(r'\b(?:' + pattern + r')\b')

    architecture = mentions(analysis["focus"]["architecture"])
    medium = mentions(analysis["focus"]["medium"])
    system = mentions(analysis["focus"]["system"])
    context = mentions(analysis["focus"]["context"])
    other = mentions(analysis["focus"]["other"])
    f['focus'] = (architecture | (medium & (system | context))) & (~other | system)

    labels = pd.read_csv(data/'manual_labels_300.csv', sep=config['CSV_SEP'], index_col=ID)
    labels = labels.join(pd.read_csv(data/'validation_split.csv', sep=config['CSV_SEP'], index_col=ID))
    labels['included'] = labels.index.isin(f.index)
    labels['retained'] = labels.index.isin(f.index[f.focus])
    audit = labels.groupby(['split','manual_label']).agg(labelled=('included','size'),
                                                          step0=('included','sum'), focus=('retained','sum'))
    save(audit,'label_check')
    print(audit)
    print(f.focus.value_counts())

    apps = pd.read_csv(data/'applications.csv.gz', usecols=[ID,'appln_id','appln_auth',
                       'appln_filing_year','earliest_publn_date','granted'], parse_dates=['earliest_publn_date'])
    apps = apps[apps[ID].isin(f.index)].copy()
    assert apps.appln_id.is_unique and set(apps[ID]) == set(f.index)
    f['published'] = apps.groupby(ID).earliest_publn_date.min()
    edges = pd.read_csv(data/'patent_citation_edges.csv.gz', usecols=['cited_fam','citing_fam',
                        'citing_publn_date','citn_origin'], parse_dates=['citing_publn_date'])
    edges = edges[edges.cited_fam.isin(f.index) & edges.citing_fam.ne(edges.cited_fam)].copy()
    print('Last citing publication', edges.citing_publn_date.max())
    print(edges.groupby(edges.citing_publn_date.dt.year).size().tail(6))
    cut = pd.Timestamp(windows["observation_end"])
    for h, years in zip((3, 5, 7), cfg["citation_years"], strict=True):
        f[f'ready{h}'] = f.published + pd.DateOffset(years=years) <= cut

    direct = apps[apps.appln_auth.ne('WO')].copy()
    direct['grant'] = direct.granted.map({'Y':1,'N':0})
    direct[Y] = direct[ID].map(f[Y])
    maturity = f[f.focus].groupby(Y).agg(families=('focus','size'), complete5=('ready5','mean'),
                                          complete7=('ready7','mean'))
    maturity = maturity.join(direct[direct[ID].map(f.focus)].groupby(Y).grant.agg(['size','mean'])
                             .rename(columns={'size':'applications','mean':'granted'}))
    save(maturity,'maturity')
    print(maturity.loc[windows["mature"][0]:cut.year].round(3))

    fig, ax = plt.subplots(figsize=(9,3.2))
    trend = maturity.loc[windows["mature"][0]:cut.year]
    ax.axvspan(windows["mature"][0]-.5,windows["mature"][1]+.5,color=colors[1],alpha=.09,label='Scoring period')
    ax.axvspan(windows["recent"][1]+.5,cut.year+.5,color='0.9',label='Publication lag')
    for col,label,color in zip(['complete5','granted'],['Five years observable','Applications granted'],colors):
        ax.plot(trend.index,100*trend[col],marker='o',ms=4,color=color,label=label)
    ax.set(xlim=(windows["mature"][0]-.5,cut.year+.5),ylim=(0,105),ylabel='Share (%)',xlabel='Priority year',
           title='Citation coverage deteriorates before the grant rate falls')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2)
    show('maturity')

    start, end = windows["mature"]
    mature = f[Y].between(start,end)
    base = f.index[mature & f.focus]
    focused = links[links[ID].map(f.focus)]
    pool = links.drop_duplicates('entity').set_index('entity')[['kind','country','country_source']]
    for name, lo, hi in [('mature',start,end), ('previous',*windows["previous"]), ('recent',*windows["recent"])]:
        counts = focused[focused[Y].between(lo,hi)].groupby('entity').size()
        pool[name] = counts.reindex(pool.index,fill_value=0)
    pool['prior_list'] = pool.index.isin(prior.index)
    pool['small'] = pool.mature.lt(cfg["small"])
    mature_min, recent_min = cfg['mature_min'], cfg['recent_min']
    growth_multiple = cfg['rising_growth']
    eligible = pool.query("kind == 'Firm' and mature >= @mature_min and recent >= @recent_min")
    eligible = eligible.sort_index().sort_values('mature',ascending=False,kind='stable')
    rising = eligible.query('prior_list and previous >= @recent_min and recent >= @growth_multiple*previous').nlargest(cfg['rising_seats'],'recent')
    order = rising.index.append(eligible.index.difference(rising.index,sort=False))
    names = order[:cfg["panel_size"]]
    review = pd.read_csv(s2/'identity_review.csv', sep=config['CSV_SEP'], index_col='entity')
    top20 = pd.read_csv(s2/'top20_firms.csv', sep=config['CSV_SEP'], index_col='entity')
    for label, mask in [('broad_mature',mature),('broad_recent',f[Y].between(*windows["recent"]))]:
        counts = links[links[ID].isin(f.index[mask])].groupby('entity').size()
        pool[label] = counts.reindex(pool.index,fill_value=0)
    pool['track'] = np.select([pool.index.isin(rising.index),pool.index.isin(names),
        pool.kind.eq('State firm'), pool.kind.ne('Firm'), pool.broad_mature.lt(mature_min),
        pool.mature.lt(mature_min), pool.broad_recent.lt(recent_min), pool.recent.lt(recent_min)],
        ['Rising','Scale','Benchmark','Outside firm pool','Low mature volume',
         'Mature scope loss','Low recent volume','Recent scope loss'],default='Below scale cutoff')
    inspect = names.union(prior.index,sort=False).union(review.index[review.market_check],sort=False)
    audit_pool = pool.loc[pool.index.isin(inspect.union(eligible.index).union(top20.index)) | pool.kind.eq('State firm')]
    save(audit_pool,'selection')
    print(pool.reindex(inspect)[['broad_mature','mature','previous','broad_recent','recent','track']])

    # Each optional lookup succeeds or fails independently. Use complete batches only.
    try:
        from epo.tipdata.patstat import PatstatClient
        from epo.tipdata.patstat.database.models import TLS201_APPLN as A, TLS211_PAT_PUBLN as P, TLS212_CITATION as C, TLS215_CITN_CATEG as K
        from sqlalchemy import bindparam, text as sql_text
        client = PatstatClient(env=config['PATSTAT_ENV'])
        db = client.orm()
    except Exception as error:
        db = None
        print('TIP PROD unavailable:',type(error).__name__)

    def lookup(label, ids, query):
        if db is None:
            print(label,'skipped offline')
            return None
        ids = list(map(int,pd.unique(ids)))
        try:
            table = db.get_bind().dialect.identifier_preparer.format_table
            cats = analysis["query"]["blocking"]
            sql = analysis["sql"][query].format(application=table(A.__table__), publication=table(P.__table__),
                        citation=table(C.__table__), category=table(K.__table__),
                        categories=" OR ".join(f"k.citn_categ LIKE :cat{i}" for i in range(len(cats))) or "1 = 0")
            statement = sql_text(sql).bindparams(bindparam("ids", expanding=True))
            params = dict(ipr_type=analysis["query"]["ipr_type"], invalid_year=analysis["query"]["invalid_year"])
            params.update({f"cat{i}": f"%{category}%" for i, category in enumerate(cats)})
            parts = []
            for i in range(0, len(ids), config["DB_CHUNK"]):
                rows = db.execute(statement, dict(params, ids=ids[i:i+config["DB_CHUNK"]]))
                parts.append(pd.DataFrame(rows.fetchall(), columns=rows.keys()))
            result = pd.concat(parts,ignore_index=True)
        except Exception as error:
            print(label,'unavailable:',type(error).__name__,str(error)[:140])
            return None
        print(label,len(result),'rows')
        return result

    mature_apps = apps[apps[ID].isin(f.index[mature])]
    first = lookup('Citing family first publications',edges.loc[edges.cited_fam.isin(f.index[mature]),'citing_fam'],'citing_first_publication')
    members = lookup('TLS201 PI family members',f.index[mature],'pi_members')
    blocking = lookup('TLS215 X/I categories',mature_apps.appln_id,'blocking')
    if members is not None:
        audit = mature_apps.merge(members,on=[ID,'appln_id'],how='outer',indicator=True,suffixes=('_local','_tip'))
        both = audit._merge.eq('both')
        for col in ['granted','appln_auth','earliest_publn_date']:
            audit[col+'_diff'] = both & audit[col+'_local'].astype(str).str[:10].ne(audit[col+'_tip'].astype(str).str[:10])
        audit['missing_local'] = audit._merge.eq('right_only')
        audit['missing_tip'] = audit._merge.eq('left_only')
        summary = audit.groupby(ID)[['missing_local','missing_tip','granted_diff','appln_auth_diff','earliest_publn_date_diff']].sum()
        save(summary,'member_check')
        print(summary.sum())


    assert f.published.dt.year.eq(f.earliest_publn_year).all()
    assert edges.groupby('cited_fam').citing_fam.nunique().reindex(f.index,fill_value=0).eq(f.forward_citations).all()
    e = edges.loc[edges.cited_fam.isin(f.index[mature])].copy()
    e['origin_date'] = e.cited_fam.map(f.published)
    document = e[e.citing_publn_date.between(e.origin_date,cut)].copy()
    e['lag_date'] = e.citing_publn_date
    if first is not None:
        citing_first_pub = pd.to_datetime(first.set_index(ID).first_pub,errors='coerce')
        e['lag_date'] = e.citing_fam.map(citing_first_pub).fillna(e.citing_publn_date)
    e = e[e.lag_date.between(e.origin_date,cut) & e.citing_publn_date.le(cut)].copy()
    owners = links[links.kind.isin(['Firm','State firm'])][[ID,'entity']]
    matched = e[['cited_fam','citing_fam']].drop_duplicates()
    matched = matched.merge(owners.rename(columns={ID:'cited_fam'})).merge(owners.rename(columns={ID:'citing_fam'}))
    matched = matched[['cited_fam','citing_fam']].drop_duplicates()
    e = e.merge(matched.assign(shared=True), how='left', on=['cited_fam','citing_fam'])
    e['mapped'] = e.citing_fam.isin(owners[ID]) & e.cited_fam.isin(owners[ID])

    def incoming(rows, h):
        n = rows.groupby('cited_fam').citing_fam.nunique()
        return n.reindex(f.index, fill_value=0).where(f[f'ready{h}'] & mature)

    for h, years in zip((3, 5, 7), cfg["citation_years"], strict=True):
        within = e[e.lag_date <= e.origin_date + pd.DateOffset(years=years)]
        f[f'c{h}'] = incoming(within,h)
        if h == 5:
            five = within
    f['external'] = incoming(five[~five.shared.eq(True)],5)
    f['mapped'] = incoming(five[five.mapped],5)
    f['applicant'] = incoming(five[five.citn_origin.eq(analysis["query"]["applicant_origin"])],5)
    f['examiner'] = incoming(five[five.citn_origin.isin(analysis["query"]["examiner_origins"])],5)
    print('Mapped corporate pairs / all five-year pairs', f.loc[base,'mapped'].sum()/f.loc[base,'c5'].sum())
    f['document5'] = incoming(document[document.citing_publn_date <= document.origin_date + pd.DateOffset(years=cfg["citation_years"][1])],5)
    f['blocking5'] = np.nan
    if blocking is not None:
        blocking['cited_fam'] = blocking.cited_app.map(mature_apps.set_index('appln_id')[ID])
        flagged = five.merge(blocking[['citing_fam','cited_fam']].drop_duplicates())
        f['blocking5'] = incoming(flagged,5)
    diagnostics = links[links.entity.isin(names) & links[ID].isin(base)].join(f[['document5','c5','blocking5']],on=ID)
    diagnostics = diagnostics.groupby('entity')[['document5','c5','blocking5']].mean()
    save(diagnostics,'citation_diagnostics')
    print(diagnostics.round(2))


    citation_cols = ['c3','c5','c7','external']
    def normalized(ids):
        obs = f.loc[ids,citation_cols]
        cells = cpc[cpc[ID].isin(ids) & cpc.subclass.ne('Unclassified')].join(obs,on=ID)
        peers = cells.groupby(['year','subclass'])[citation_cols]
        means = peers.transform('mean').where(peers.transform('count') >= cfg["peer_min"])
        expected = means.where(means > 0).groupby(cells[ID]).mean().reindex(ids)
        fallback = expected.c5.isna() & obs.c5.notna()
        expected = expected.fillna(obs.groupby(f[Y]).transform('mean'))
        result = obs.div(expected.where(expected > 0)).add_prefix('norm_')
        return result.assign(year_only=fallback)

    bench = normalized(base)
    print('Year-only fallbacks', bench.year_only.sum(), 'of', bench.norm_c5.count())

    europe = set(cfg["europe"])
    ep_ids = direct.loc[direct.appln_auth.eq('EP'),ID]
    parallel = direct[ID].isin(ep_ids) & direct.appln_auth.isin(europe - {'EP'})
    routes = direct[~parallel].copy()
    f['breadth'] = routes.groupby(ID).appln_auth.nunique().reindex(f.index,fill_value=0)
    f['uncollapsed'] = direct.groupby(ID).appln_auth.nunique().reindex(f.index,fill_value=0)
    f['pct'] = f.index.isin(apps.loc[apps.appln_auth.eq('WO'),ID])
    regions = [europe, *cfg["other_regions"]]
    f['multi'] = sum(f.index.isin(routes.loc[routes.appln_auth.isin(area),ID]).astype(int)
                     for area in regions) >= cfg["minimum_regions"]
    assert f.breadth.le(f.uncollapsed).all()
    print('Mature families with potential EP duplication',direct.loc[parallel,ID].isin(base).groupby(direct[ID]).any().sum())

    def outcomes(ids):
        a = routes[routes[ID].isin(ids) & routes.appln_filing_year.between(*windows["grant"])].copy()
        assert a.grant.notna().all()
        group = a.groupby(['appln_auth','appln_filing_year']).grant
        a['expected'] = group.transform('mean').where(group.transform('size') >= cfg["peer_min"],
                                                       a.groupby('appln_auth').grant.transform('mean'))
        a['ep'] = a.grant.where(a.appln_auth.eq('EP'))
        return a.groupby(ID).agg(filed=('grant','size'), granted=('grant','sum'), expected=('expected','sum'),
                                 ep_n=('ep','count'),ep_grants=('ep','sum'))

    def portfolio(ids, entities, norm):
        columns = ['c5','mapped','external','applicant','examiner','breadth','uncollapsed','multi','pct']
        family = f.loc[ids,columns].join(norm).join(outcomes(ids))
        rows = links[links.entity.isin(entities) & links[ID].isin(ids)]
        return rows[['entity',ID,Y,'role']].join(family,on=ID)

    panel = portfolio(base,names.union(order[:max(cfg["alternative_panel_sizes"])],sort=False),bench)
    def indicators(rows, total):
        g = rows.groupby('entity')
        x = g[['norm_c5','norm_c3','norm_c7','norm_external','breadth','uncollapsed','multi',
               'pct','applicant','examiner','c5']].mean()
        x = x.rename(columns={'norm_c5':'influence','breadth':'globalization'})
        x['families'] = g.size()
        x['volume'] = 100*x.families/total
        x['n5'], x['n7'] = g.norm_c5.count(), g.norm_c7.count()
        x['mapped_pairs'] = g.mapped.sum()
        x['self_removed'] = g.c5.sum()-g.external.sum()
        x = x.join(g[['filed','granted','expected','ep_n','ep_grants']].sum())
        x['success'] = x.granted/x.filed
        x['adjusted'] = x.granted/x.expected.replace(0,np.nan)
        x['ep_rate'] = x.ep_grants/x.ep_n.replace(0,np.nan)
        return x

    all_stats = indicators(panel,len(base))
    stats = all_stats.loc[names].copy()
    print(stats[['n5','c5','influence','applicant','examiner','mapped_pairs','self_removed','n7']].round(2))
    print(stats[['filed','granted','success','adjusted','ep_n','ep_rate','globalization','multi','pct']].round(2))

    for label, lo, hi in [('early_pct',*windows["early_share"]),('late_pct',*windows["previous"])]:
        ids = f.index[f.focus & f[Y].between(lo,hi)]
        n = panel[panel[ID].isin(ids)].groupby('entity').size()
        stats[label] = 100*n.reindex(names,fill_value=0)/len(ids)
    stats['shift_pp'] = stats.late_pct - stats.early_pct
    weights = pd.Series(cfg["weights"])
    dims = weights.index

    def points(x):
        assert x[dims].notna().all().all()
        return 100*(len(x)+1)/(len(x)+x[dims].rank(ascending=False))

    contribution = points(stats)*weights
    score = contribution.sum(axis=1).rename('present_score')
    ranking = score.sort_values(ascending=False).index
    save(contribution,'score_contributions')
    print(len(base),'mature sector families')
    print(stats.join(score).loc[ranking,['families','early_pct','late_pct','shift_pp',*dims,'present_score']].round(3))

    fig, axes = plt.subplots(1,2,figsize=(12,4),gridspec_kw={'width_ratios':[1,1.4]}, layout='constrained')
    y = np.arange(len(names))
    ax = axes[0]
    ax.hlines(y,stats.loc[ranking,'early_pct'],stats.loc[ranking,'late_pct'],color='0.8')
    period_labels = [f"{lo}–{str(hi)[-2:]}" for lo, hi in (windows["early_share"], windows["previous"])]
    for i,col in enumerate(['early_pct','late_pct']):
        ax.scatter(stats.loc[ranking,col],y,color=colors[i],label=period_labels[i])
    ax.set(yticks=y,yticklabels=ranking,title='Sector share (%)',ylim=(len(y)-.5,-.5))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=2)
    ax = axes[1]
    left = np.zeros(len(y))
    for col,color in zip(dims,colors):
        part = contribution.loc[ranking,col]
        ax.barh(y,part,left=left,color=color,label=col.title(),height=.65)
        left += part.to_numpy()
    for i,value in enumerate(left):
        ax.text(value+1,i,f'{value:.1f}',va='center')
    ax.set(yticks=[],xlim=(0,103),ylim=(len(y)-.5,-.5),title='Present score by contribution')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=2)
    show('present')

    def ranks(values):
        return values.rank(ascending=False)

    scenarios = {'Baseline': ranks(score), 'Equal': ranks(points(stats).mean(axis=1)),
                 'Ratios': ranks((stats[dims]/stats[dims].mean()) @ weights)}
    for dim in dims:
        w = weights.copy()
        w[dim] = 0
        scenarios['Omit '+dim] = ranks(points(stats) @ (w/w.sum()))
    for dim, alternative in [('influence','norm_c3'),('influence','norm_external'),
                             ('success','adjusted'),('globalization','multi'),('globalization','uncollapsed')]:
        changed = stats.copy()
        changed[dim] = stats[alternative]
        scenarios[alternative] = ranks(points(changed) @ weights)

    same = panel.dropna(subset=['norm_c3','norm_c5','norm_c7']).groupby('entity')
    for h, years in zip((3, 5, 7), cfg["citation_years"], strict=True):
        changed = stats.assign(influence=same[f'norm_c{h}'].mean())
        scenarios[f'Matched {years}y'] = ranks(points(changed) @ weights)
    for n in cfg["alternative_panel_sizes"]:
        scenarios[f'Panel {n}'] = ranks(points(all_stats.loc[order[:n]]) @ weights)

    for label, ids in [(period_labels[1],f.index[f.focus & f[Y].between(*windows["previous"])]),
                       ('Step 0',f.index[mature])]:
        alt = indicators(portfolio(ids,names,normalized(ids)),len(ids)).loc[names]
        scenarios[label] = ranks(points(alt) @ weights)
        save(alt,'late_window' if label==period_labels[1] else 'original_scope')
    sensitivity = pd.DataFrame(scenarios)
    save(sensitivity,'rank_checks')
    print(sensitivity.loc[ranking].rename(columns={'norm_external':'Remove known self',
            'norm_c3':'3 years','adjusted':'Office adjusted','multi':'Multi-region',
            'uncollapsed':'All offices'}).T)

    rng = np.random.default_rng(config["RANDOM_SEED"])
    draws = cfg["draws"]
    vary = rng.dirichlet(weights.to_numpy()*cfg["weight_concentration"], draws)
    weight_rank = pd.DataFrame(vary @ points(stats).to_numpy().T, columns=names).rank(axis=1,ascending=False)

    sample = panel[panel.entity.isin(names)].copy()
    idx, unique = pd.factorize(sample[ID])
    resamples = rng.poisson(1,(draws,len(unique)))[:,idx]
    sample['one'] = 1
    sample['seen'] = sample.norm_c5.notna().astype(int)
    metrics = ['one','norm_c5','seen','granted','filed','breadth']
    boot = np.empty((draws,len(names),4))
    for j,name in enumerate(names):
        mask = sample.entity.eq(name)
        # Zero in the numerator for an unobserved horizon also means zero exposure.
        totals = resamples[:,mask] @ sample.loc[mask,metrics].fillna(0).to_numpy()
        n, impact, observed, grants, filed, breadth = totals.T
        with np.errstate(invalid='ignore',divide='ignore'):
            boot[:,j] = np.column_stack([100*n/len(base),impact/observed,grants/filed,breadth/n])
    valid = boot[np.isfinite(boot).all(axis=(1,2))]
    boot_score = sum(w*100*(len(names)+1)/(len(names)+pd.DataFrame(valid[:,:,i],columns=names)
                     .rank(axis=1,ascending=False)) for i,w in enumerate(weights))
    portfolio_rank = boot_score.rank(axis=1,ascending=False)
    print(len(valid),'complete portfolio draws of',draws)

    uncertainty = pd.DataFrame(index=names)
    for label, draws_rank in [('weight',weight_rank),('portfolio',portfolio_rank)]:
        uncertainty[label+'_p05'] = draws_rank.quantile(analysis["rank_interval"][0])
        uncertainty[label+'_p95'] = draws_rank.quantile(analysis["rank_interval"][1])
        uncertainty[label+'_top3'] = draws_rank.le(3).mean()
    print(uncertainty.loc[ranking].round(2))

    fig, ax = plt.subplots(figsize=(8,4))
    for i,label in enumerate(['weight','portfolio']):
        z = uncertainty.loc[ranking]
        ax.hlines(y+.24*i-.12,z[label+'_p05'],z[label+'_p95'],lw=5,
                  color=colors[i],label=label.title()+' variation')
    ax.scatter(sensitivity.loc[ranking,'Baseline'],y,color=colors[2],zorder=3,label='Baseline')
    ax.set(yticks=y,yticklabels=ranking,xticks=y+1,ylim=(len(y)-.5,-.5),xlabel='Rank (1 = strongest)',
           title='Middle 90% of simulated ranks')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3)
    show('uncertainty')

    reference = pd.read_csv(s2/'segment_growth.csv',sep=config['CSV_SEP'],index_col='item')
    assert tags.loc[f[Y].between(*windows["recent"])].sum().eq(reference.recent.reindex(tags.columns)).all()
    incidence = tags.loc[base].mean()
    counts = panel[panel.entity.isin(names)].join(tags,on=ID).groupby('entity')[tags.columns].sum()
    share = counts.div(stats.families,axis=0)
    specialization = share.div(incidence.replace(0,np.nan))
    profiles = pd.concat([frame.rename_axis(columns='segment').stack(future_stack=True).rename(label)
                          for frame,label in [(counts,'families'),(share,'share'),(specialization,'relative')]],axis=1)
    profiles['sector_share'] = profiles.index.get_level_values('segment').map(incidence)
    save(profiles,'technology_profiles')
    strong = profiles[profiles.families >= cfg["profile_min_families"]].sort_values('relative',ascending=False).groupby(level=0).head(2)
    print(strong.sort_index().round(3))

    handoff = pool.loc[names,['country','country_source','track','small','previous','recent']].join(stats)
    handoff = handoff.join(score).join(uncertainty).join(contribution.add_prefix('points_'))
    handoff['rank'] = ranks(score)
    handoff['ratio_score'] = 100*(stats[dims]/stats[dims].mean()) @ weights
    handoff['sector_families'] = len(base)
    handoff['priority_start'], handoff['priority_end'] = start,end
    handoff['recent_2022_23'] = focused[focused[Y].between(*windows["handoff"])].groupby('entity').size().reindex(names,fill_value=0)
    handoff = handoff.loc[ranking]
    handoff_links = links[links.entity.isin(names) & links[Y].between(start,windows["recent"][1])][[ID,'entity',Y,'role','weight']]
    handoff_links = handoff_links.join(f[['focus','ready5']],on=ID)
    assert handoff.index.is_unique and len(handoff) == cfg["panel_size"]
    assert handoff.n5.le(handoff.families).all() and handoff.success.between(0,1).all()
    assert np.allclose(handoff.filter(like='points_').sum(axis=1),handoff.present_score)
    assert panel[ID].isin(base).all() and not panel.duplicated([ID,'entity']).any()
    save(handoff,'step4_handoff')
    save(handoff_links.set_index(ID),'panel_families')
    print(handoff[['rank','present_score','ratio_score','families','small','portfolio_top3','recent_2022_23']].round(3))

    baseline = pd.DataFrame([
        ['ESS TECH', 12, 87.21925, 1],
        ['KOBE STEEL', 49, 80.54446, 2],
        ['MATSUSHITA ELECT IND', 30, 77.86796, 3],
        ['SUMITOMO ELECTRIC INDUSTRIES', 33, 77.61905, 4],
        ['GENERAL ELECTRIC', 32, 76.79487, 5],
        ['HITACHI', 48, 68.2423, 6],
        ['SIEMENS', 53, 67.18137, 7],
        ['SUNGROW POWER SUPPLY', 7, 66.52778, 8],
        ['TOSHIBA', 36, 64.14278, 9]
    ], columns=['entity','old_families','old_score','old_rank']).set_index('entity')
    delta = baseline.join(handoff[['families','present_score','rank']],how='outer')
    delta['change'] = delta.present_score.round(5) - delta.old_score
    save(delta,'score_changes')
    print(delta.sort_values('rank').round(2))


if __name__ == "__main__":
    main()
