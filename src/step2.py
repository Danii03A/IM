"""Applicant identity, concentration and entry in utility-scale storage."""
import yaml
from pathlib import Path
import hashlib, json, os, re
import unicodedata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT_DIR / "config/sector.yaml").read_text(encoding="utf-8"))
    analysis = config["analysis"]
    windows = analysis["windows"]
    cfg = analysis["step2"]
    navy, teal, amber, blue, plum, grey = '#183653', '#00877D', '#DD8828', '#447AB3', '#845A92', '#CBD6DE'
    plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlelocation': 'left', 'axes.titleweight': 'bold', 'legend.frameon': False,
                         'axes.labelcolor': navy, 'text.color': navy, 'font.size': 10})


    ROOT = ROOT_DIR
    DATA = ROOT/'outputs/PROD'
    candidates = [DATA / name for name in analysis["family_files"]]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing cleaned family extract. Expected one of {candidates}.")
    OUT = DATA/'step2'
    TAB, FIG = OUT/'tables', OUT/'figures'
    for folder in (TAB, FIG):
        folder.mkdir(parents=True, exist_ok=True)

    ID, Y = 'docdb_family_id', 'earliest_priority_year'
    start, end = windows["recent"]
    minimum, large, floor = cfg["minimum"], cfg["large"], cfg["floor"]
    ENABLE_PATSTAT_EXTRA = os.getenv('ENABLE_PATSTAT_EXTRA','').lower() in {'1','true','yes'}
    pd.set_option('display.max_columns', 25)
    pd.set_option('display.max_colwidth', 95)
    tables, figures, guards = {}, [], {}

    def save(name, table):
        if not isinstance(table.index,pd.RangeIndex) and table.index.nlevels==1 and not table.index.name:
            table = table.rename_axis('item')
        table.to_csv(TAB/f'{name}.csv', sep=config['CSV_SEP'], index=table.index.name is not None or table.index.nlevels > 1)
        tables[name] = len(table)

    def figure(name):
        plt.savefig(FIG/f'{name}.png', dpi=220, bbox_inches='tight')
        figures.append(name)
        plt.close()

    def restrict(df, source, field='ipr_type'):
        if field not in df:
            guards[source] = f'{field} absent — upstream filter cannot be checked here'
        else:
            keep = df[field].eq(analysis["query"]["ipr_type"]) if field=='ipr_type' else pd.to_numeric(df[field],errors='coerce').ge(analysis['query']['min_applicant_position'])
            guards[source] = f'{field} applied, {(~keep).sum()} rows excluded'
            df = df.loc[keep].copy()
        print(source, guards[source])
        return df

    f = restrict(pd.read_csv(path, sep=config['CSV_SEP'], keep_default_na=False),'Families').set_index(ID,verify_integrity=True)
    apps = restrict(pd.read_csv(DATA/'applications.csv.gz',keep_default_na=False,low_memory=False),'Applications')
    apps = apps.loc[apps[ID].isin(f.index),[ID,'appln_id','appln_auth']].drop_duplicates()
    assert apps.appln_id.is_unique
    f = f.loc[f.index.isin(apps[ID])].copy()
    people = restrict(pd.read_csv(DATA/'applicants.csv.gz',keep_default_na=False,low_memory=False),
                      'Applicants','applt_seq_nr')
    people = people.merge(apps,on='appln_id',validate='m:1')
    year = f[Y]
    late = year.gt(end)
    assert f.is_truncated_lag.eq(late).all() and f.index.to_series().gt(0).all()
    assert f.family_size.ge(1).all() and f.representative_appln_id.is_unique
    print(f'{len(f):,} families | {len(apps):,} applications | {late.sum():,} lagged families')
    coverage_audit = pd.DataFrame({'step0_members':f.family_size,'linked':apps.groupby(ID).size()})
    print('Family-size discrepancies after filters:', coverage_audit.step0_members.ne(coverage_audit.linked).sum())


    physical = f.sim_physical_plant
    grid = f.sim_grid_software
    outside = f.sim_out_of_scope
    assert f[['sim_physical_plant','sim_grid_software','sim_out_of_scope']].abs().le(1).all().all()
    plant_ok = (physical >= analysis["semantic"]["similarity"]) & (physical - outside >= analysis["semantic"]["margin"])
    grid_ok = (grid >= analysis["semantic"]["similarity"]) & (grid - outside >= analysis["semantic"]["margin"])
    assert (plant_ok | grid_ok).all() and (physical != grid).all()
    f['dual'] = plant_ok & grid_ok
    f['role'] = np.where(physical > grid, 'CORE', 'ENABLING')


    complete = ~late
    early = year.between(*windows["previous"])
    recent = year.between(*windows["recent"])
    core = f.role.eq('CORE')
    assert year.min() == config["START_YEAR"] and set(year[complete]) == set(range(config["START_YEAR"],end+1))
    previous_label, recent_label = [f"{lo}–{str(hi)[-2:]}" for lo, hi in (windows["previous"], windows["recent"])]
    period = pd.Series(np.select([early,recent,late], [previous_label,recent_label,'Lag'], f"Before {windows['previous'][0]}"), index=f.index)
    roles = pd.crosstab([period.rename('period'),f.role],f.dual.rename('dual'))
    save('roles',roles)
    print(roles)

    text = (f.title + ' ' + f.abstract).str.lower().str.replace(r'[^a-z0-9]+', ' ', regex=True)
    storage = analysis["segments"]["storage"]
    functions = analysis["segments"]["functions"]
    tags = pd.DataFrame({name: text.str.contains(r'\b(?:' + pattern + r')\b')
                         for name, pattern in {**storage, **functions}.items()})

    conversion_text = tags['Power conversion'].copy()
    for name, prefix in analysis["segments"]["cpc"].items():
        tags[name] |= f.cpc_codes.str.contains(prefix, regex=False)

    coverage = tags.any(axis=1).groupby(period).agg(['sum','size','mean'])
    save('tag_coverage',coverage)
    print(coverage.round(3))

    missing_names = set(cfg["missing_names"])
    original = people.clean_applicant.str.strip()
    people = people.loc[~original.str.upper().isin(missing_names)].copy()
    people['original'] = original.loc[people.index]
    people['basic'] = people.original.str.upper().str.split().str.join(' ')
    people[Y] = people[ID].map(year)
    names = people[['original','basic']].drop_duplicates().copy()

    legal = cfg["legal"]
    def normalise(value):
        s = unicodedata.normalize('NFKC',value).replace('&',' AND ')
        s = re.sub(r"['’]", '', s)
        s = re.sub(r'[^\w]+',' ',s).strip()
        s = ''.join(''.join(v for v in unicodedata.normalize('NFD',ch) if not unicodedata.combining(v)) if unicodedata.name(ch,'').startswith('LATIN') else ch for ch in s)
        key = re.sub(r'(?: '+legal+r')+$','',s).strip()
        return key or value

    names['normalised'] = names.basic.map(normalise)
    names['entity'] = names.normalised
    names['rule'] = 'Name only'

    aliases = cfg["aliases"]
    for entity, pattern in aliases.items():
        match = names.normalised.str.contains(pattern)
        assert names.loc[match,'rule'].eq('Name only').all()
        names.loc[match,['entity','rule']] = [entity,'Explicit · '+entity]
    people = people.merge(names.drop(columns='basic'),on='original',validate='m:1')

    reviewed = cfg["reviewed"]

    people['previous_entity'] = people.entity
    target = people.psn_name.str.strip().str.upper().map(reviewed)
    regional = people.normalised.str.contains(cfg["patterns"]["regional_variant"])
    change = people.normalised.ne('MITSUBOSHI KOGYO') & target.notna() & ~regional & target.ne(people.entity)
    assert people.loc[change,'rule'].eq('Name only').all()
    people.loc[change,'entity'] = target[change]
    people.loc[change,'rule'] = 'Reviewed PSN'
    keys = ['original','basic','normalised','psn_name','previous_entity','entity','rule']
    names = people[keys].drop_duplicates()
    proof = people.loc[change].groupby(['previous_entity','psn_name','person_name','entity'])[ID].nunique()
    save('identity_evidence', proof.rename('families').reset_index())
    history = people[people[Y].le(end)].copy()
    save('identity_transitions',history[history.previous_entity.ne(history.entity)]
         .groupby(['previous_entity','entity'])[ID].nunique().rename('families').reset_index())
    assert not history.entity.isin(['SAMSUNG ELECT','LG ELECT','CO LTD TOSHIBA']).any()

    state = set(cfg["state"])
    verified = dict.fromkeys(state | {'CATL','SUNGROW POWER SUPPLY','HUAWEI DIGITAL POWER'},'CN')
    verified.update(dict.fromkeys(['GREE ELECTRIC APPLIANCES INC OF ZHUHAI','ANHUI YOUSAI TECHNOLOGY',
                                   'BEIJING HONG HUI INTERNATIONAL ENERGY TECHNOLOGY DEVELOPMENT'],'CN'))
    verified.update({'ESS TECH':'US','PRIME PLANET ENERGY AND SOLUTIONS':'JP','TOYOTA MOTOR':'JP','GS YUASA INTERNATIONAL':'JP','KOREA ELECTRIC POWER':'KR'})
    universities = set(cfg["universities"])
    locations = {**verified, **dict.fromkeys(universities,'CN')}

    priority = ['State firm','Firm','University','Public body','Research','Individual','Uncertain']

    sector = history.psn_sector.fillna('').str.upper().str.strip()
    sector = sector.mask(sector.isin(missing_names),'')
    org = history.entity
    utility = org.str.contains(cfg["patterns"]["utility_institute"])
    corporate = history.basic.str.contains(legal+cfg["corporate_script_suffixes"]) | org.isin(verified)
    university = org.isin(universities) | org.str.contains(cfg["patterns"]["university_name"])
    fallback = np.select([corporate|utility, university, org.str.contains(cfg["patterns"]["research_name"]),
                          org.str.contains(cfg["patterns"]["government_name"])],
                         ['Firm','University','Research','Public body'], 'Uncertain')
    public = sector.str.contains(cfg["patterns"]["public_sector"])
    history['vote'] = np.select([
        org.isin(state), sector.str.contains(cfg["patterns"]["company_sector"]) | (public & (corporate|utility)),
        sector.str.contains(cfg["patterns"]["university_sector"]), sector.str.contains(cfg["patterns"]["research_sector"]),
        public, sector.str.contains(cfg["patterns"]["individual_sector"]), sector.eq('')],
        ['State firm','Firm','University','Research','Public body','Individual',fallback], 'Uncertain')
    votes = pd.crosstab(org,history.vote).reindex(columns=priority,fill_value=0)
    valid = votes.drop(columns='Uncertain')
    meta = pd.DataFrame({'kind':valid.idxmax(axis=1).where(valid.sum(axis=1).gt(0),'Uncertain')})
    meta['firm'] = meta.kind.isin(['Firm','State firm'])
    meta['state_owned'] = meta.index.isin(state)
    save('sector_votes',votes)
    print('Rows with missing PSN sector:',sector.eq('').sum())

    organisations = meta.index[~meta.kind.isin(['Individual','Uncertain'])]
    org_links = history.loc[history.entity.isin(organisations),[ID,'entity']].drop_duplicates()
    sizes = org_links.entity.value_counts()
    shared = org_links[org_links[ID].duplicated(False) & org_links.entity.map(sizes).ge(cfg["cofile_min"])]
    pairs = shared.merge(shared,on=ID)
    pairs = pairs[pairs.entity_x < pairs.entity_y].groupby(['entity_x','entity_y']).size().reset_index(name='joint')
    pairs['overlap'] = pairs.joint / np.minimum(pairs.entity_x.map(sizes),pairs.entity_y.map(sizes))
    review = pairs[(pairs.joint>=cfg["cofile_min"])&(pairs.overlap>=cfg["overlap"])].sort_values('joint',ascending=False)
    print(len(review),'pairs for review. Joint filing alone never triggers a merge.')
    print(review.head(10).round(2))
    save('cofiling_review',review.reset_index(drop=True))
    assert review.joint.ge(cfg["cofile_min"]).all() and review.overlap.between(cfg["overlap"],1).all()

    # Only these distinctive tokens were cleared in the co-filing audit.
    approved = set(cfg["approved"])
    def brand_key(name):
        token = name.split()[0]
        return token if token in approved else None

    eligible_pairs = review[review.entity_x.map(brand_key).notna() &
                            review.entity_x.map(brand_key).eq(review.entity_y.map(brand_key)) &
                            review.entity_x.map(meta.kind).eq('Firm') & review.entity_y.map(meta.kind).eq('Firm')]
    changes = {}
    log = []
    used = set()
    for row in eligible_pairs.itertuples():
        keep, drop = sorted([row.entity_x,row.entity_y],key=lambda name:(-sizes[name],name))
        if used.isdisjoint([drop,keep]):
            changes[drop] = keep
            used.update([keep,drop])
            log.append([drop,keep,brand_key(keep),row.joint,row.overlap])
    auto_log = pd.DataFrame(log,columns=['source','target','brand_key','joint','overlap'])
    save('brand_merge_audit',auto_log)
    changed_keys = people.entity.isin(changes)
    people.loc[changed_keys,'rule'] = 'Reviewed co-filing and brand'
    people['entity'] = people.entity.replace(changes)
    history = people[people[Y].le(end)].copy()
    names = people[keys].drop_duplicates()


    sector = history.psn_sector.fillna('').str.upper().str.strip()
    sector = sector.mask(sector.isin(missing_names),'')
    org = history.entity
    utility = org.str.contains(cfg["patterns"]["utility_institute"])
    corporate = history.basic.str.contains(legal+cfg["corporate_script_suffixes"]) | org.isin(verified)
    university = org.isin(universities) | org.str.contains(cfg["patterns"]["university_name"])
    fallback = np.select([corporate|utility, university, org.str.contains(cfg["patterns"]["research_name"]),
                          org.str.contains(cfg["patterns"]["government_name"])],
                         ['Firm','University','Research','Public body'], 'Uncertain')
    public = sector.str.contains(cfg["patterns"]["public_sector"])
    history['vote'] = np.select([
        org.isin(state), sector.str.contains(cfg["patterns"]["company_sector"]) | (public & (corporate|utility)),
        sector.str.contains(cfg["patterns"]["university_sector"]), sector.str.contains(cfg["patterns"]["research_sector"]),
        public, sector.str.contains(cfg["patterns"]["individual_sector"]), sector.eq('')],
        ['State firm','Firm','University','Research','Public body','Individual',fallback], 'Uncertain')
    votes = pd.crosstab(org,history.vote).reindex(columns=priority,fill_value=0)
    valid = votes.drop(columns='Uncertain')
    meta = pd.DataFrame({'kind':valid.idxmax(axis=1).where(valid.sum(axis=1).gt(0),'Uncertain')})
    meta['firm'] = meta.kind.isin(['Firm','State firm'])
    meta['state_owned'] = meta.index.isin(state)
    save('sector_votes',votes)
    print('Rows with missing PSN sector:',sector.eq('').sum())

    country = history.person_ctry_code.str.upper().str.strip()
    excluded = set(cfg["excluded"])
    geo_rows = history.loc[country.str.fullmatch('[A-Z]{2}') & ~country.isin(excluded),['entity','appln_auth']].copy()
    geo_rows['code'] = country.loc[geo_rows.index]
    geo_rows['preferred'] = geo_rows.appln_auth.isin(config["STEP1"]["COUNTRY_PRIORITY_OFFICES"])
    preferred = geo_rows.groupby('entity').preferred.transform('max')
    evidence = geo_rows[geo_rows.preferred.eq(preferred)]
    freq = evidence.groupby(['entity','code']).size()
    modes = freq[freq.eq(freq.groupby(level=0).transform('max'))].reset_index()
    observed = modes[~modes.entity.duplicated(False)].set_index('entity').code
    directory = meta.index.to_series().map(locations)
    meta['country'] = directory.fillna(observed).fillna('CN')
    meta['country_source'] = np.select([directory.notna(),meta.index.isin(observed.index),
                                        meta.index.isin(modes.entity)],['Directory','Observed mode','Tie'],'Missing')
    save('country_evidence',pd.crosstab(meta.kind,meta.country_source))
    print(pd.crosstab(meta.kind,meta.country_source))
    meta['observed_mode'] = observed
    meta['preferred_office'] = evidence.groupby('entity').preferred.first().reindex(meta.index)


    links = people[[ID,'entity',Y]].drop_duplicates().join(f[['role','dual']],on=ID).join(meta,on='entity')
    links['weight'] = 1/links.groupby(ID).entity.transform('size')
    links['is_truncated_lag'] = links[Y].gt(end)
    assert not links.duplicated([ID,'entity']).any()
    assert np.allclose(links.groupby(ID).weight.sum(),1)
    hist = links[~links.is_truncated_lag].astype({'firm':bool,'state_owned':bool})
    prev = hist[hist[Y].between(*windows["previous"])]
    win = hist[hist[Y].ge(start)]
    print('Families with named applicants:',hist[ID].nunique(),'of',complete.sum())
    save('applicant_mapping',names.reset_index(drop=True))
    save('name_counts',history[['original','basic','normalised','entity']].nunique().rename('distinct'))


    watch = cfg["market_review"]
    review = pd.DataFrame()
    for span, years in [('mature',tuple(windows["mature"])), ('recent',tuple(windows["recent"]))]:
        rows = history[history[Y].between(*years)]
        for label, key in [('before','previous_entity'),('after','entity')]:
            counts = rows.groupby(key)[ID].nunique().rename(span+'_'+label)
            review = review.join(counts,how='outer')
    review = review.fillna(0).astype(int).rename_axis('entity')
    affected = set(people.loc[change,'previous_entity']) | set(people.loc[change,'entity'])
    review = review.reindex(sorted(affected.union(watch)),fill_value=0)
    review['market_check'] = review.index.isin(watch)
    save('identity_review', review)
    print(review.loc[watch].drop(columns='market_check'))

    audit = history[history.rule.ne('Name only')].groupby('entity').agg(
        variants=('original','nunique'),families=(ID,'nunique'),
        examples=('original',lambda x:' / '.join(x.value_counts().index[:2])))
    with pd.option_context('display.max_colwidth',None):
        print(audit.sort_values('families',ascending=False))
    save('alias_review',audit)
    basic = history[history[Y].ge(start)].drop_duplicates([ID,'basic'])

    print(auto_log)
    print(len(auto_log),'reviewed brand pairs consolidated')

    def lorenz(counts):
        x = np.sort(counts)
        return np.linspace(0,1,len(x)+1), np.r_[0,x.cumsum()/x.sum()]

    def measures(data, key='entity', fractional=False):
        d = data[[ID,key]].drop_duplicates()
        families = d[ID].nunique()
        credits = d[key].value_counts()
        if fractional:
            w = 1 / d.groupby(ID)[key].transform('size')
            assert np.allclose(w.groupby(d[ID]).sum(),1)
            credits = w.groupby(d[key]).sum().sort_values(ascending=False)
        assert np.isclose(credits.sum(),families if fractional else len(d))
        share = credits / credits.sum()
        hhi = share.pow(2).sum()
        assert np.isclose(share.sum(),1) and 0 < hhi <= 1+1e-10
        x,y = lorenz(credits)
        freq = credits.value_counts()
        slope = r2 = p = np.nan
        if not fractional and len(freq)>=cfg["min_lotka_points"]:
            fit = stats.linregress(np.log(freq.index),np.log(freq))
            slope, r2, p = fit.slope, fit.rvalue**2, fit.pvalue
        return dict(applicants=len(credits),families=families,credits=credits.sum(),HHI=hhi,
                    CR4_pct=100*share.head(4).sum(),CR8_pct=100*share.head(8).sum(),effective=1/hhi,
                    Gini=1-np.sum(np.diff(x)*(y[1:]+y[:-1])),CV=credits.std()/credits.mean(),
                    Lotka=slope,Lotka_R2=r2,Lotka_p=p,leader=share.index[0],leader_pct=100*share.iloc[0])
    toy = pd.DataFrame({ID:[1,1,2], 'entity':['A','B','A']})
    assert np.isclose(measures(toy)['HHI'],5/9)
    assert np.isclose(measures(toy,fractional=True)['HHI'],.625)


    alternatives = history[history[Y]>=start].copy()
    affiliate = alternatives.normalised.str.match(cfg["grid_affiliate_pattern"])
    alternatives['separate'] = alternatives.entity.mask(affiliate,alternatives.normalised)
    legacy = alternatives.entity.eq('CHINA ELECTRICAL EQUIPMENT GROUP')
    alternatives['legacy'] = alternatives.entity.mask(legacy & (alternatives[Y]<cfg["legacy_cutoff"]),'STATE GRID')
    cases = {'Basic':(basic,'basic'), 'Basic firms':(basic[basic.entity.isin(meta.index[meta.firm])],'basic'),
             'All':(win,'entity'),'Firms':(win[win.firm],'entity'),
             'CORE':(win[win.role=='CORE'],'entity'),'ENABLING':(win[win.role=='ENABLING'],'entity'),
             'Without six SOEs':(win[~win.state_owned],'entity'),
             'Separate CEPRI and NARI':(alternatives,'separate'),f"Legacy grid to {cfg['legacy_cutoff']-1}":(alternatives,'legacy')}
    sensitivity = pd.DataFrame([dict(scope=k,counting='Fractional' if frac else 'Full',**measures(d,key,frac))
                                for k,(d,key) in cases.items() for frac in [False,True]]).set_index(['scope','counting'])
    print(sensitivity.round(4))
    save('sensitivity',sensitivity)

    pools = {f"{config['START_YEAR']}–{end}":hist,previous_label:prev,recent_label:win}
    comparison = pd.DataFrame({k:measures(d) for k,d in pools.items()}).T
    print(comparison.astype({c:float for c in comparison if c!='leader'}).round(4))
    years = range(config["START_YEAR"],end+1)
    annual = pd.DataFrame([measures(g) for _,g in hist.groupby(Y)],index=years)
    rolling = pd.DataFrame([measures(hist[hist[Y].between(t-cfg["rolling_years"]+1,t)]) for t in years[cfg["rolling_years"]-1:]],index=years[cfg["rolling_years"]-1:])
    outside_state = pd.DataFrame({t:measures(g) for t,g in hist[~hist.state_owned].groupby(Y)}).T
    save('comparison',comparison)
    save('annual',annual.rename_axis('year'))
    save('rolling',rolling.rename_axis('end_year'))
    save('outside_state',outside_state.rename_axis('year'))

    trends = []
    for label, series in [('All',annual),('Without six SOEs',outside_state)]:
        for metric in ['HHI','CR4_pct','Gini']:
            v = series.loc[windows["trend_start"]:end,metric].astype(float)
            assert len(v)==end-windows["trend_start"]+1
            tau,p = stats.kendalltau(v.index,v)
            fit = stats.linregress(v.index,v)
            trends.append([label,metric,tau,p,fit.slope,fit.pvalue])
    trend = pd.DataFrame(trends,columns=['Scope','Indicator','Tau','Tau_p','Slope','Slope_p'])
    save('trends',trend)
    print(trend.round(6))

    fig,axes = plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for ax,key,title in zip(axes,['HHI','CR4_pct','effective'],['HHI','Top four (%)','Equivalent applicants']):
        ax.plot(annual.index,annual[key],color=blue,alpha=.6,label='Annual')
        ax.plot(rolling.index,rolling[key],color=navy,lw=2.3,label='Three-year pool')
        ax.plot(outside_state.index,outside_state[key],color=amber,ls='--',label='Annual excl. six SOEs')
        ax.set(title=title,xlabel='Final priority year',ylim=(0,None))
    axes[0].legend(fontsize=8,loc='upper center')
    figure('annual_trends')

    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    axes[0].plot([0,1],[0,1],ls='--',color=grey)
    for label,d,color in [('All',win,navy),('Firms',win[win.firm],teal)]:
        axes[0].plot(*lorenz(d.entity.value_counts()),label=label,color=color,lw=2)
    axes[0].set(title=f'Lorenz curves · {recent_label}',xlabel='Cumulative applicant share',ylabel='Cumulative credit share')
    for key,color in [('All',navy),('CORE',blue),('ENABLING',teal)]:
        h = hist if key=='All' else hist[hist.role==key]
        curve = {t:measures(g)['HHI'] for t,g in h[h[Y]>=windows["trend_start"]].groupby(Y)}
        axes[1].plot(list(curve),list(curve.values()),label=key,color=color)
    axes[1].set_xticks(sorted(set(range(windows["trend_start"], end+1, 5)) | {end}))
    axes[1].set(title='Annual HHI by primary role',xlabel='Priority year',ylabel='HHI')
    for ax in axes:
        ax.legend()
    figure('lorenz_roles')

    counts = pd.crosstab(win.entity,win.role)
    top = meta.loc[counts.index].copy()
    top['previous'] = prev.entity.value_counts().reindex(top.index,fill_value=0)
    top['recent'] = counts.sum(axis=1)
    top['history'] = hist.entity.value_counts()
    top['coverage_pct'] = 100*top.recent/recent.sum()
    top['credit_pct'] = 100*top.recent/len(win)
    top['added'] = top.recent-top.previous
    top['growth_pct'] = 100*top.added/top.previous.replace(0,np.nan)
    first = hist.groupby('entity')[Y].min()
    last = hist.groupby('entity')[Y].max()
    top['first_year'],top['last_year'] = first,last
    top['status'] = np.where(top.first_year<start,'Incumbent','Entrant')
    tag_long = tags[recent].rename_axis(columns='segment').stack()
    tag_long = tag_long[tag_long].reset_index()[[ID,'segment']]
    sw = win.merge(tag_long,on=ID)
    assert not sw.duplicated([ID,'entity','segment']).any()
    portfolio = pd.crosstab(sw.entity,sw.segment).reindex(top.index,fill_value=0)

    ordered = sw.groupby(['entity','segment']).size().sort_values(ascending=False).reset_index()
    top['main_segments'] = ordered.groupby('entity').head(2).groupby('entity').segment.agg(' / '.join)
    top['main_segments'] = top.main_segments.fillna('Unmatched')
    top = top.sort_values('recent',ascending=False,kind='stable')
    firms = top[top.firm]
    assert np.isclose(top.credit_pct.sum(),100)
    print(top[['kind','country','country_source','recent','coverage_pct','credit_pct','status']].head(20).round(2))
    print(top[['previous','recent','added','growth_pct','first_year','last_year','main_segments']].head(20).round(1))
    print(f'Leading firms · {recent_label}')
    cols = ['country','country_source','kind','previous','recent','growth_pct','first_year','status','main_segments']
    print(firms[cols].head(20).round(1))
    save('top20',top.head(20))
    save('top20_firms',firms.head(20))
    save('recent_role_counts',counts)


    def tip_history(person_ids):
        from epo.tipdata.patstat import PatstatClient
        from epo.tipdata.patstat.database.models import TLS201_APPLN as A, TLS206_PERSON as P, TLS207_PERS_APPLN as L
        from sqlalchemy import bindparam, text
        db = PatstatClient(env=config['PATSTAT_ENV']).orm()
        table = db.get_bind().dialect.identifier_preparer.format_table
        sql = analysis["sql"]["first_patent"].format(person=table(P.__table__), link=table(L.__table__),
                                                     application=table(A.__table__))
        query = text(sql).bindparams(bindparam("ids", expanding=True))
        parts = []
        for i in range(0, len(person_ids), config["DB_CHUNK"]):
            result = db.execute(query, dict(ids=person_ids[i:i+config["DB_CHUNK"]],
                                min_position=analysis["query"]["min_applicant_position"],
                                ipr_type=analysis["query"]["ipr_type"], invalid_year=analysis["query"]["invalid_year"]))
            parts.append(pd.DataFrame(result.fetchall(), columns=result.keys()))
        return pd.concat(parts,ignore_index=True)

    ids = history[['entity','person_id'] + (['psn_id'] if 'psn_id' in history else [])].drop_duplicates()
    cache = next((p for folder in (TAB,DATA) for p in sorted(folder.glob('*first*ever*.csv*'))
                  if 'evidence' not in p.name and ('psn' in p.name.lower() or 'psn_id' in pd.read_csv(p,nrows=0).columns)),None)
    scope = 'Unavailable'
    ever = pd.DataFrame(columns=['person_id','first_patent_ever'])
    if cache is not None:
        ever = pd.read_csv(cache)
        scope = str(cache.relative_to(ROOT))
    if 'person_id' not in ever and 'psn_id' not in ids:
        print('PSN cache lacks a person crosswalk. Supply person_id or enable TIP.')
        scope = 'Unavailable'
        ever = pd.DataFrame(columns=['person_id','first_patent_ever'])
    if ENABLE_PATSTAT_EXTRA and ever.empty:
        ever = tip_history(ids.person_id.dropna().astype(int).unique().tolist())
        ever.to_csv(TAB/'patstat_first_ever_psn.csv.gz',index=False)
        scope = 'TIP · all person IDs per PSN'
    print('All-field evidence:',scope)

    first_ever = pd.DataFrame({'first_sector':first})
    first_ever['first_patent_ever'] = pd.Series(pd.NA,index=first.index,dtype='Int64')
    first_ever['evidence'] = 'Unknown'
    if not ever.empty:
        key = 'person_id' if 'person_id' in ever else 'psn_id'
        valid_year = ever.first_patent_ever.between(1,end) & ever[key].gt(0)
        if 'psn_id' in ever:
            valid_year &= ever.psn_id.gt(0)
        dates = ever[valid_year].groupby(key).first_patent_ever.min()
        matched = ids.join(dates,on=key).groupby('entity').first_patent_ever
        known = matched.min()
        covered = matched.count().eq(matched.size())
        first_ever['first_patent_ever'] = known.where(covered & known.le(first)).astype('Int64')
        first_ever.loc[known.lt(first),'evidence'] = 'Earlier patent'
        first_ever.loc[covered & known.eq(first),'evidence'] = 'First patent year'
        first_ever.loc[known.gt(first),'evidence'] = 'Date conflict'
    else:
        print(f"Entry means first sector appearance since {config['START_YEAR']}. All-field novelty is unknown.")

    active = hist[['entity',Y]].drop_duplicates().sort_values(Y).copy()
    active['new'] = active[Y].eq(active.entity.map(first))
    active['gone'] = active[Y].eq(active.entity.map(last))
    active['silent'] = active.groupby('entity')[Y].shift(-1).fillna(end+1).gt(active[Y]+cfg["silence_years"])
    entry = active.groupby(Y).agg(active=('entity','size'),entrants=('new','sum'),
                                  disappearing=('gone','sum'),silent_3y=('silent','sum'))
    entry['existing'] = entry.active-entry.entrants
    entry['entrant_pct'] = 100*entry.entrants/entry.active
    entry['families'] = year[complete].value_counts()
    entry['identified'] = hist.groupby(Y)[ID].nunique()
    new_links = hist[hist[Y].eq(hist.entity.map(first))]
    entry['entrant_families'] = new_links.groupby(Y)[ID].nunique().reindex(entry.index,fill_value=0)
    entry['family_pct'] = 100*entry.entrant_families/entry.families
    entry['identified_pct'] = 100*entry.entrant_families/entry.identified
    entry.loc[end-cfg["silence_years"]+1:,['disappearing','silent_3y']] = np.nan
    entry['disappearance_pct'] = 100*entry.disappearing/entry.active
    entry['silence_pct'] = 100*entry.silent_3y/entry.active
    assert (entry.existing>=0).all() and (entry.existing+entry.entrants).equals(entry.active)
    assert entry.filter(like='_pct').stack().between(0,100).all()
    assert entry.disappearing.dropna().index.max()==end-cfg["silence_years"]

    categories = ['First-time patentees','Diversifying entrants','Unknown prior history','Incumbents']
    at_entry = first_ever.evidence.map({'First patent year':categories[0], 'Earlier patent':categories[1]})
    first_ever['entry_type'] = at_entry.fillna(categories[2])
    save('first_patent_evidence',first_ever)
    active['category'] = active.entity.map(first_ever.entry_type).where(active.new, 'Incumbents')
    classified = hist[[Y,ID,'entity']].merge(active[[Y,'entity','category']],on=[Y,'entity'],validate='m:1')

    by_type = classified.groupby([Y,'category']).agg(applicants=('entity','nunique'),families=(ID,'nunique'))
    years_types = pd.MultiIndex.from_product([entry.index,categories],names=[Y,'category'])
    by_type = by_type.reindex(years_types,fill_value=0)
    by_type['applicant_pct'] = 100*by_type.applicants.div(entry.active,level=Y)
    by_type['family_pct'] = 100*by_type.families.div(entry.families,level=Y)
    assert by_type.applicants.groupby(level=Y).sum().eq(entry.active).all()
    assert by_type.xs('Incumbents',level='category').applicants.eq(entry.existing).all()
    assert by_type.filter(like='_pct').stack().between(0,100).all()
    save('entry_by_category',by_type)
    print(by_type.loc[end].round(2))

    first_time = by_type.xs('First-time patentees',level='category')
    entry = first_time.add_prefix('first_time_').join(entry)
    assert entry.entrants.sum()==len(first) and entry.entrant_families.le(entry.identified).all()
    assert entry.disappearing.dropna().le(entry.silent_3y.dropna()).all()
    assert entry.first_time_families.le(entry.entrant_families).all()
    save('entry_exit',entry)
    print(entry.tail(10).round(1))

    fig,axes = plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for ax,metric,title in zip(axes.flat[:3],['applicants','applicant_pct','family_pct'],
                               ['Active applicants','Share of active applicants (%)','Share of families (%)']):
        for label,color in zip(categories,[navy,teal,amber,grey]):
            series = by_type.xs(label,level='category')[metric]
            ax.plot(series.index,series,label=label,color=color,lw=2.5 if label==categories[0] else 1.6)
        total = {'applicants':'entrants','applicant_pct':'entrant_pct','family_pct':'family_pct'}[metric]
        ax.plot(entry.index,entry[total],label='All sector entrants',color=plum,ls='--')
        ax.set(title=title,xlabel='Priority year',ylim=(0,None if metric=='applicants' else 100))
    axes[0,0].legend(fontsize=8,loc='upper left')
    ax = axes[1,1]
    ax.plot(entry.index,entry.disappearance_pct,label=f'Through {end}',color=navy,lw=2)
    ax.plot(entry.index,entry.silence_pct,label='Next three years',color=amber,lw=2)
    ax.set(title='Subsequent inactivity',xlabel='Priority year',ylabel='Active applicants (%)',ylim=(0,100))
    ax.legend(fontsize=8)
    figure('entry')

    next_year = active.groupby('entity')[Y].shift(-1)
    cohort = active.loc[active.new & active[Y].between(*windows["retention"]),[Y,'entity']].copy()
    cohort['repeat'] = next_year.loc[cohort.index].le(cohort[Y]+cfg["retention_years"])
    retention = cohort.groupby(Y).repeat.agg(entrants='size',refiled='sum')
    retention['retention_pct'] = 100*retention.refiled/retention.entrants
    assert retention.entrants.eq(entry.loc[windows["retention"][0]:windows["retention"][1],'entrants']).all()
    save('retention',retention)
    print(retention.round(1))

    emerging = firms[(firms.status=='Entrant') & (firms.recent>=minimum)]
    fast = firms[(firms.previous>=minimum)&(firms.recent>=large)&(firms.growth_pct>=cfg["min_growth_pct"])]
    print('Recent firm portfolio quantiles')
    quantiles = firms.recent.quantile(cfg["firm_quantiles"])
    save('firm_quantiles',quantiles)
    print(quantiles)
    for label,d in [('New to sector',emerging),('Expanding incumbents',fast)]:
        print(label,len(d))
        print(d[cols].head(12).round(1))
    save('emerging',emerging)
    save('fast_growing',fast)

    tokens = f.countries.str.split('|').explode().str.strip().str.upper()
    missing = tokens.isin(['', 'UNKNOWN', 'UNK', 'N/A', 'XX', 'ZZ'])
    f['imputed'] = missing.groupby(level=0).any()
    f['observed_countries'] = tokens[~missing].groupby(level=0).agg(set).reindex(f.index).map(
        lambda x: x if isinstance(x, set) else set())
    f['origins'] = tokens.mask(missing, 'CN').groupby(level=0).agg(set)
    assert tokens[~missing].str.fullmatch('[A-Z]{2}').all()
    print('Imputed families, entire export and recent pool',f.imputed.sum(),f.imputed[recent].sum())
    country_sets = f.loc[recent,['origins','observed_countries']]
    geo = {}
    for field in country_sets:
        z = country_sets[field].explode().dropna()
        weights = 1/z.groupby(level=0).transform('size')
        n = z.index.nunique()
        print(field,'families',n)
        geo[field] = pd.DataFrame({'weight_pct':100*weights.groupby(z).sum()/n,'incidence_pct':100*z.value_counts()/n})
        assert np.isclose(geo[field].weight_pct.sum(),100)
        if field=='origins':
            cn = weights[z=='CN'].reindex(year[recent].index,fill_value=0)
    print(pd.concat(geo,axis=1).sort_values(('origins','weight_pct'),ascending=False).head(10).round(2))
    print('CN weight from observed tokens (percentage points)',round(100*cn[f.observed_countries[recent].map(lambda x:'CN' in x)].sum()/recent.sum(),2))
    print('Recent JP-only filings with missing tokens', (recent & f.imputed & f.filing_offices.eq('JP')).sum())

    save('family_geography',pd.concat(geo,axis=1).set_axis(['corrected_weight','corrected_incidence','observed_weight','observed_incidence'],axis=1))

    known_firms = win[win.firm & win.country_source.isin(['Directory','Observed mode'])]
    print(f'Firm links with entity country evidence {len(known_firms)/win.firm.sum():.1%}')
    country_table = pd.DataFrame({c:measures(d) for c,d in known_firms.groupby('country')
                                  if d.entity.nunique()>=cfg["min_country_entities"]}).T.sort_values('families',ascending=False)
    fields = ['CV','CR4_pct','CR8_pct','HHI','Lotka','Gini']
    print(country_table[['applicants','families']+fields].astype(float).round(3))
    scores = country_table[fields].astype(float)
    scores['Lotka'] = -scores.Lotka.abs()
    print(scores.corr(method='kendall',min_periods=cfg["min_country_pairs"]).round(2))
    save('firm_country',country_table.rename_axis('country'))
    save('country_kendall',scores.corr(method='kendall',min_periods=cfg["min_country_pairs"]))

    routes = apps.loc[apps[ID].isin(f.index[recent]),[ID,'appln_auth']].drop_duplicates()
    route_links = routes.merge(win[[ID,'entity']],on=ID)
    office = pd.DataFrame([dict(office=code,counting='Fractional' if split else 'Full',
                                **measures(d,fractional=split))
                           for code,d in route_links.groupby('appln_auth') for split in (False,True)])
    office['volume'] = office.office.map(routes.appln_auth.value_counts())
    office = office.sort_values('volume',ascending=False).set_index(['office','counting'])
    save('offices',office)
    print(office.xs('Full',level='counting')[['volume','families','applicants','HHI','CR4_pct','leader']].head(10).round(4))

    sector = 100*(recent.sum()/early.sum()-1)
    growth = pd.DataFrame({'previous':tags[early].sum(),'recent':tags[recent].sum()})
    growth['added'] = growth.recent-growth.previous
    growth['growth_pct'] = 100*growth.added/growth.previous.replace(0,np.nan)
    growth['early_pct'] = 100*growth.previous/early.sum()
    growth['recent_pct'] = 100*growth.recent/recent.sum()
    growth['shift_pp'] = growth.recent_pct-growth.early_pct
    growth['vs_sector_pp'] = growth.growth_pct-sector
    growth['small_base'] = growth.previous<floor
    growth['CORE'] = tags[recent & core].sum()
    growth['ENABLING'] = tags[recent & ~core].sum()
    assert (growth.CORE+growth.ENABLING).equals(growth.recent)
    assert tag_long.segment.value_counts().reindex(growth.index).equals(growth.recent)
    assert not np.isinf(growth.growth_pct).any()
    print(growth.sort_values('growth_pct',ascending=False).round(2))
    save('segment_growth',growth)

    fig,ax = plt.subplots(figsize=(12,7),layout='constrained')
    offsets = {'Battery mentions':(12,4), 'Power conversion':(15,-24),
               'Dispatch and control':(-5,10), 'Grid integration':(18,18),
               'Pumped hydro':(-8,37), 'Flywheels':(8,-30),
               'Battery monitoring':(-28,-7), 'Thermal storage':(-2,17),
               'Compressed air':(-32,14), 'Flow batteries':(-15,-11)}
    for group,color,label in [(storage,navy,'Storage'),(functions,teal,'Enabling function')]:
        block = growth.loc[list(group)]
        ax.scatter(block.recent,block.growth_pct,s=65,color=color,label=label,zorder=3)
        for name,row in block.iterrows():
            dx,dy = offsets.get(name,(6,6))
            ax.annotate(name,(row.recent,row.growth_pct),xytext=(dx,dy),textcoords='offset points',
                        fontsize=9,ha='left' if dx>=0 else 'right',color=color,
                        arrowprops=dict(arrowstyle='-',color=color,lw=.7) if name in offsets else None)
    ax.axhline(sector,ls='--',color=amber,label=f'Sector +{sector:.1f}%')
    ax.set(xscale='log',xlabel=f'{recent_label} families (log scale)',ylabel=f'Growth from {previous_label} (%)',
           title='Size and growth of overlapping technology segments')
    ax.margins(x=.22,y=.1)
    ax.legend(loc='upper right')
    figure('segment_growth')

    appliance = top.head(20).index.union(firms.head(20).index)
    appliance = appliance[appliance.str.contains(cfg["patterns"]["appliance_companies"])]
    noise = f.loc[recent,['title']].copy()
    noise['H02M_only'] = tags['Power conversion'] & ~conversion_text
    noise['storage_mention'] = tags[list(storage)].any(axis=1)
    checks = win.loc[win.entity.isin(appliance),['entity',ID]].join(noise,on=ID)
    appliance_check = checks.groupby('entity').agg(families=(ID,'size'),CPC_only=('H02M_only','sum'),
                                                   storage_mentions=('storage_mention','sum'))
    print('All recent conversion tags and CPC-only matches:',growth.at['Power conversion','recent'],noise.H02M_only.sum())
    print(appliance_check)
    examples = checks.sort_values(['H02M_only',ID],ascending=[False,True]).groupby('entity').head(3)
    print(examples[['entity',ID,'title']])
    save('appliance_check',appliance_check)
    save('appliance_examples',examples.reset_index(drop=True))

    symbols = f.cpc_codes[complete].str.split('|',regex=False).explode().str.strip()
    groups = symbols.str.extract(r'^([A-HY]\d{2}[A-Z]\d+)/\d+$')[0]
    print('Nonempty unmapped symbols', (symbols.ne('') & groups.isna()).sum())
    mg = groups.dropna().rename('group').reset_index().drop_duplicates()
    mg[Y] = mg[ID].map(year)
    affected = cfg["affected"]
    flag = mg.group.isin(affected)
    incidence = 100*mg[flag].groupby(Y)[ID].nunique().reindex(years,fill_value=0)/year[complete].value_counts()
    fig,ax = plt.subplots(figsize=(10,3),layout='constrained')
    incidence.sort_index().loc[windows["mature"][0]:].plot.bar(ax=ax,color=blue,rot=0)
    ax.set(title='Exposure to revised H02J indexing blocks',xlabel='Priority year',ylabel='Families (%)')
    figure('indexing')

    save('indexing_exposure',incidence.rename('pct').rename_axis('year'))

    cpc_growth = pd.crosstab(mg.group,mg[ID].map(period)).loc[:,[previous_label,recent_label]]
    cpc_growth.columns = ['previous','recent']
    cpc_growth['growth_pct'] = 100*(cpc_growth.recent/cpc_growth.previous.replace(0,np.nan)-1)
    cpc_growth['affected'] = cpc_growth.index.isin(affected)
    assert not np.isinf(cpc_growth.growth_pct).any()
    stable = cpc_growth[(cpc_growth.previous>=floor)&(cpc_growth.recent>=floor)].sort_values('growth_pct',ascending=False)
    print(f'Both windows ≥{floor} families | all groups, then excluding flagged blocks')
    print(stable.head(10).round(1),stable[~stable.affected].head(10).round(1))
    print(cpc_growth.reindex(affected).round(1))
    new_groups = cpc_growth[(cpc_growth.previous==0)&(cpc_growth.recent>0)]
    print(len(new_groups),f'groups absent in {previous_label}. Earlier activity remains possible.')
    print(new_groups.nlargest(6,'recent'))
    save('cpc_growth',cpc_growth)

    def leading(d,n=2):
        ranked = d.entity.value_counts().head(n)
        return ' / '.join(f'{name} ({count})' for name,count in ranked.items()) or 'None'

    rows = []
    for segment,d in sw.groupby('segment'):
        ids = tag_long.loc[tag_long.segment==segment,ID]
        m = measures(d)
        selected = d[d.entity.isin(emerging.index.union(fast.index)) & ~d.entity.isin(top.head(4).index)]
        rows.append(dict(segment=segment,volume=len(ids),identified=m['families'],applicants=m['applicants'],
                         HHI=m['HHI'],CR4_pct=m['CR4_pct'],CN_pct=100*cn.loc[ids].mean(),
                         applicants_top=leading(d),firms_top=leading(d[d.firm]),emerging_or_fast=leading(selected,1)))
    leaders = pd.DataFrame(rows).set_index('segment').reindex(growth.index)
    assert leaders.volume.equals(growth.recent)
    print(leaders.drop(columns=['firms_top','emerging_or_fast']).round(4))
    with pd.option_context('display.max_colwidth',None):
        print(leaders[['firms_top','emerging_or_fast']])
    save('segment_leaders',leaders)

    specialists = portfolio.loc[firms.index,growth.index[growth.shift_pp>0]]
    focused = specialists.where(specialists.ge(minimum) & specialists.div(firms.recent,axis=0).ge(cfg["min_specialist_share"]))
    focus_rows = [(s,v.idxmax(),int(v.max())) for s,v in focused.items() if v.notna().any()]
    focused_top = pd.DataFrame(focus_rows,columns=['segment','firm','families'])
    save('specialists',focused_top)
    print(focused_top)

    pest = pd.DataFrame([
        ['Political', '[EU Regulation 2023/1542, Art. 12](https://eur-lex.europa.eu/eli/reg/2023/1542/oj) specifies safety evidence for stationary battery systems.', 'Require test reports and trace thermal protection claims to the installed configuration.'],
        ['Economic', '[IEA, Global Critical Minerals Outlook 2026](https://www.iea.org/reports/global-critical-minerals-outlook-2026/executive-summary) finds increased refining concentration for most minerals in 2025.', 'Trace refiners and compare a flow or compressed-air option for suitable sites.'],
        ['Social', '[US DOE, 2024 public comments and responses, p. 14](https://www.energy.gov/sites/default/files/2024-04/doe-10-cfr-1021-final-rule-2024-04-30-final.pdf#page=14) document concerns over fire spread and siting.', 'Involve neighbours and emergency services in layout, isolation and response planning.'],
        ['Technological', '[IEA, Batteries and Secure Energy Transitions, 2024](https://www.iea.org/reports/batteries-and-secure-energy-transitions/executive-summary) discusses LFP and sodium-ion alternatives.', 'Compare warranty, safety and replacement scenarios. Nine recent sodium mentions provide little basis for rejecting that option.']],columns=['Dimension','Evidence','Enel diligence']).set_index('Dimension')
    save('PEST',pest)
    with pd.option_context('display.max_colwidth',None):
        print(pest)

    choices = cfg["choices"]

    shortlist = firms.loc[list(choices),cols+['history','added','last_year']].copy()
    shortlist[['focus','reason']] = pd.DataFrame.from_dict(choices,orient='index')
    shortlist['tagged'] = [portfolio.at[e,s] for e,s in shortlist.focus.items()]
    shortlist['focus_pct'] = 100*shortlist.tagged/shortlist.recent
    shortlist['segment_growth_pct'] = shortlist.focus.map(growth.growth_pct)
    assert shortlist.recent.ge(minimum).all() and shortlist.tagged.gt(0).all()
    print(shortlist[['country','kind','status','history','previous','recent','added','growth_pct','main_segments']].round(1))
    print(shortlist[['focus','tagged','focus_pct','segment_growth_pct','reason']].round(1))
    save('step3_company_shortlist',shortlist)

    test = counts.loc[shortlist.index].copy()
    test['full'] = shortlist.recent
    test['fractional'] = win.groupby('entity').weight.sum()
    test['largest_basic'] = basic.groupby(['entity','basic'])[ID].nunique().groupby(level=0).max()
    test['nonzero_prior'] = shortlist.previous.gt(0)
    for limit in [minimum,cfg["intermediate_cut"],large]:
        test[f'full ≥{limit}'] = test.full.ge(limit)
        test[f'fractional ≥{limit}'] = test.fractional.ge(limit)
    assert (test.CORE+test.ENABLING).equals(test.full)
    print(test.round(1))
    save('shortlist_sensitivity',test)

    for table in [sensitivity,annual,rolling,outside_state,comparison,country_table]:
        assert table.HHI.between(0,1).all()
        assert (table.CR4_pct<=table.CR8_pct+1e-9).all() and table.CR8_pct.le(100+1e-9).all()
        assert np.allclose((table.HHI*table.effective).astype(float),1)
    assert len(hist)==len(prev)+len(win)+hist[Y].lt(windows["previous"][0]).sum()
    assert (win.groupby('entity')[ID].nunique().reindex(top.index)==top.recent).all()
    assert (leaders.CR4_pct.between(0,100) & leaders.HHI.between(0,1)).all()
    assert links[ID].isin(f.index).all()

    assert sensitivity.loc[(slice(None),'Fractional'),'Lotka'].isna().all()
    save('family_entity_links',links.reset_index(drop=True))
    save('applicant_profiles',top)
    assert len(top)>=20 and len(firms)>=20 and len(retention)==1+windows["retention"][1]-windows["retention"][0]
    assert office.HHI.between(0,1).all()
    assert not set(history.original.str.upper()) & missing_names
    assert np.isclose(entry.entrants.sum(),hist.entity.nunique())


    inputs = [path,DATA/'applications.csv.gz',DATA/'applicants.csv.gz']
    manifest = {
        'inputs': {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'filters':guards, 'history':[config['START_YEAR'],end], 'windows':[windows['previous'],[start,end]],
        'min_similarity':analysis['semantic']['similarity'], 'min_margin':analysis['semantic']['margin'],'families':len(f),'complete':int(complete.sum()),
        'dual':int(f.dual.sum()), 'named_recent':int(win[ID].nunique()),
        'first_patent_source':scope, 'all_field_data':bool(first_ever.first_patent_ever.notna().any()),
        'confirmed_first_years':int(first_ever.first_patent_ever.count()), 'recent_dual':int(f.dual[recent].sum()),
        'six_soes':sorted(state), 'group_perimeter':aliases,'reviewed_psn':reviewed,'HHI_scale':'0–1','tables':tables,'figures':figures
    }
    (OUT/'step2_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    print(f'Validated {len(tables)} tables and {len(figures)} figures in {OUT.relative_to(ROOT)}')


if __name__ == "__main__":
    main()
