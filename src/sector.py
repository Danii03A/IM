"""Sector size, technology mix and geographical protection."""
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
    cfg = analysis["step1"]
    candidates = [ROOT_DIR / "outputs/PROD" / name for name in analysis["family_files"]]
    family_file = next((p for p in candidates if p.is_file()), None)
    if family_file is None:
        raise FileNotFoundError(f"Missing cleaned family extract. Expected one of {candidates}.")
    navy, teal, amber, grey = '#173654', '#00847D', '#CA6323', '#75879B'
    plt.rcParams.update({'figure.dpi':115, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.titlelocation':'left', 'axes.titleweight':'bold', 'axes.titlepad':12,
                         'axes.labelcolor':navy, 'text.color':navy, 'legend.frameon':False})
    out = ROOT_DIR/'outputs/PROD/step1/figures'
    out.mkdir(parents=True, exist_ok=True)
    source = family_file
    raw = pd.read_csv(source, sep=config['CSV_SEP'], keep_default_na=False)
    print(raw.shape, raw.columns.tolist())
    blank = raw.select_dtypes(include=['object','string']).apply(lambda s: s.str.strip().eq('').sum())
    print('Blank fields after trimming:', blank[blank.gt(0)].to_dict())

    ID = 'docdb_family_id'
    f = raw.set_index(ID, verify_integrity=True).copy()
    assert f.index.notna().all() and f.family_size.ge(1).all()
    f['year'] = f.earliest_priority_year.astype(int)
    assert f.year.eq(f.earliest_priority_year).all() and f.is_truncated_lag.dtype == bool
    window = cfg["window_length"]
    last = f.loc[~f.is_truncated_lag,'year'].max()
    assert f.is_truncated_lag.eq(f.year.gt(last)).all()
    A, B = f'{last-2*window+1}–{last-window}', f'{last-window+1}–{last}'
    f['window'] = np.select([f.year.between(last-2*window+1,last-window), f.year.between(last-window+1,last)], [A,B], 'Other')
    scores = f[['sim_physical_plant','sim_grid_software','sim_out_of_scope']]
    assert scores.abs().le(1.00001).all().all()
    gap = f.sim_physical_plant - f.sim_grid_software
    assert gap.ne(0).all(), 'Review tied anchors'
    f['role'] = np.where(gap.gt(0),'CORE','ENABLING')
    print(f'{len(f):,} families representing {f.family_size.sum():,} applications. '
          f'{f.year.le(last).sum():,} families through {last}, {f.is_truncated_lag.sum():,} incomplete.')
    print('Publication before priority proxy:', (f.earliest_publn_year < f.year).sum())
    print('Absolute score gap, 10th / 50th / 90th percentiles:', gap.abs().quantile([.1,.5,.9]).round(3).tolist())
    print(scores.groupby(f.role).median().round(3))

    countries = f.countries.str.upper().str.split('|').explode().str.strip()
    unknown = countries.isin(cfg["unknown_countries"])
    assert countries[~unknown].str.fullmatch('[A-Z]{2}').all()
    f['imputed'] = unknown.groupby(level=0).any()
    f['no_known_country'] = unknown.groupby(level=0).all()
    f['observed_CN'] = countries.eq('CN').groupby(level=0).any()
    geo = countries.mask(unknown,'CN').rename('country').reset_index().drop_duplicates().set_index(ID)
    geo['weight'] = 1 / geo.groupby(level=0).country.transform('size')
    assert np.allclose(geo.weight.groupby(level=0).sum(),1)
    f['CN'] = geo.loc[geo.country.eq('CN'),'weight'].reindex(f.index,fill_value=0)
    f['Other'] = 1-f.CN
    f['assumed_CN'] = f.CN.where(~f.observed_CN,0)
    offices = f.filing_offices.str.split('|').explode().str.strip()
    offices = offices[offices.ne('')].rename('office').reset_index().drop_duplicates().set_index(ID)
    f['WO'] = f.index.isin(offices.index[offices.office.eq('WO')])
    f['multi'] = f.office_count.ge(cfg["multi_offices"])
    breadth = offices.office.ne('WO').groupby(level=0).sum()
    assert f.office_count.eq(breadth.reindex(f.index,fill_value=0)).all()
    print(f'{f.imputed.sum():,} families affected, including {f.no_known_country.sum():,} with no known code '
          f'and {(f.imputed & ~f.no_known_country).sum():,} mixed records.')
    complete = f[f.year.le(last)]
    pair = f[f.window.isin([A,B])]
    sizes = pair.window.value_counts()[[A,B]]
    print(pair.groupby('window')[['imputed','no_known_country','observed_CN','assumed_CN','CN']].sum().round(1))

    annual = pd.crosstab(f.year,f.role).reindex(range(f.year.min(),f.year.max()+1),fill_value=0)
    annual['All'] = annual.sum(axis=1)
    annual['WO'] = f.groupby('year').WO.sum().reindex(annual.index,fill_value=0)
    assert annual.All.sum()==len(f)
    trend_begin = cfg["trend_start"]
    rates = []
    for start,end in [(trend_begin,last),(trend_begin,last-2*window+1),(last-2*window+1,last-window),(last-window+1,last)]:
        first, final = annual.loc[[start,end],'All']
        rates.append([f'{start}–{end}',first,final,final-first,100*(final/first-1),100*((final/first)**(1/(end-start))-1)])
    print(pd.DataFrame(rates,columns=['Years','Start','End','Added','Growth %','CAGR %']).round(2))
    growth = annual.loc[last-2*window+1:last].groupby(np.repeat([A,B],window)).sum().T
    growth = pd.concat([growth,pair.groupby('window')[['CN','Other']].sum().T])
    growth['Added'] = growth[B]-growth[A]
    growth['Growth %'] = 100*growth.Added/growth[A]
    growth['% of net additions'] = 100*growth.Added/growth.loc['All','Added']
    print(growth.round(2))

    fig, ax = plt.subplots(figsize=(11,4.4))
    ax.axvspan(last+.5,annual.index.max()+.5,color='#E7EBF0',label='Incomplete')
    for col,color in zip(['All','CORE','ENABLING','WO'],[navy,teal,amber,grey]):
        ax.plot(annual.index,annual[col],color=color,lw=2.3,label=col)
    ax.scatter(last,annual.loc[last,'All'],color=navy)
    ax.annotate(f"{annual.loc[last,'All']:,}",(last,annual.loc[last,'All']),xytext=(-48,3),textcoords='offset points')
    ax.set(title='Family filings by technological emphasis and PCT route',xlabel='Priority year proxy',ylabel='DOCDB families',ylim=(0,None))
    ax.legend(ncol=3,loc='upper left')
    plt.savefig(out/'volume.png', dpi=plt.rcParams["figure.dpi"], bbox_inches='tight')
    plt.close()

    codes = f.cpc_codes.str.upper().str.replace(r'\s+','',regex=True).str.split('|').explode()
    sub = codes.str.extract(r'^([A-HY]\d{2}[A-Z])',expand=False).dropna().rename('CPC')
    sub = sub.reset_index().drop_duplicates().set_index(ID)
    sub = f[['year','role','window']].join(sub,how='left')
    sub['CPC'] = sub.CPC.fillna('Unclassified')
    sub['credit'] = 1/sub.groupby(level=0).CPC.transform('size')
    assert np.allclose(sub.credit.groupby(level=0).sum(),1)
    s = sub[sub.year.le(last)]
    rank = s.groupby('CPC').agg(families=('credit','size'), equivalents=('credit','sum'))
    rank['Incidence %'] = 100*rank.families/len(complete)
    rank['Mix %'] = 100*rank.equivalents/len(complete)
    top = rank.drop(index='Unclassified',errors='ignore').nlargest(6,'Mix %').index
    windows = s.groupby(['CPC','window']).credit.sum().unstack(fill_value=0)[[A,B]].div(sizes)*100
    roles = s.groupby(['CPC','role']).credit.sum().unstack(fill_value=0).div(complete.role.value_counts())*100
    summary = rank.join(windows).join(roles)
    summary['Change pp'] = summary[B]-summary[A]
    print('Families without usable CPC through',last,':',sum(s.CPC=='Unclassified'))
    print(summary.loc[top].round(2))
    titles = cfg["subclass_titles"]
    with pd.option_context('display.max_colwidth',None):
        print(pd.Series(titles,name='Official CPC subclass title').loc[top].to_frame())

    mix = s.groupby(['year','CPC']).credit.sum().unstack(fill_value=0)
    mix = mix.div(annual.All.loc[mix.index],axis=0)*100
    assert np.allclose(mix.sum(axis=1),100)
    plot = mix.loc[trend_begin:,top].copy()
    plot['Other classes'] = mix.loc[trend_begin:].drop(columns=[*top,'Unclassified']).sum(axis=1)
    plot['Unclassified'] = mix.loc[trend_begin:,'Unclassified']
    ax = plot.plot.bar(stacked=True,figsize=(10,4),width=.87,rot=45,
                       color=[navy,teal,amber,'#8E6793','#D5AB49','#5697C6','#C6D3DD','#EFEFEF'])
    ax.set(title=f'Technology composition across complete cohorts since {trend_begin}',ylabel='Family credit (%)',xlabel='Priority year proxy',ylim=(0,100))
    ax.legend(bbox_to_anchor=(1,1))
    plt.savefig(out/'mix.png', dpi=plt.rcParams["figure.dpi"], bbox_inches='tight')
    plt.close()

    text = (f.title+' '+f.abstract).str.lower().str.replace(r'[^a-z0-9]+',' ',regex=True)
    # Each row matches its text pattern OR one of its listed CPC prefixes.
    media = cfg["media"]
    functions = cfg["functions"]
    tags = pd.DataFrame(index=f.index)
    for label,(pattern,prefixes) in {**media,**functions}.items():
        tags[label] = text.str.contains(r'\b(?:'+pattern+r')\b')
        if prefixes:
            tags[label] |= tags.index.isin(codes.index[codes.str.startswith(tuple(prefixes))])
    print(f'At least one tag in {tags.loc[complete.index].any(axis=1).mean():.1%} of complete families')
    counts = tags.loc[pair.index].groupby(pair.window).sum().T
    counts['Added'] = counts[B]-counts[A]
    counts['Growth %'] = 100*counts.Added/counts[A].replace(0,np.nan)
    counts['Earlier %'] = 100*counts[A]/sizes[A]
    counts['Recent %'] = 100*counts[B]/sizes[B]
    counts['Change pp'] = counts['Recent %']-counts['Earlier %']
    recent = pair[pair.window.eq(B)]
    flags = tags.loc[recent.index]
    counts = counts.join(flags.groupby(recent.role).mean().T*100)
    for labels in [media,functions]:
        print(counts.loc[list(labels)].sort_values(B,ascending=False).round(2))

    fig, axes = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    for ax,labels,title in zip(axes,[media,functions],['Storage media and pathways','System functions']):
        subset = counts.loc[list(labels)].sort_values('Recent %')
        ax.hlines(subset.index,subset['Earlier %'],subset['Recent %'],color='#B4C4CE',lw=2)
        ax.scatter(subset['Earlier %'],subset.index,facecolors='white',edgecolors=navy,s=52,label=A)
        ax.scatter(subset['Recent %'],subset.index,color=amber,s=20,label=B)
        ax.set(title=title,xlabel='Families tagged (%)',xlim=(-1,60))
        ax.margins(y=.10)
    axes[1].legend(loc='center right')
    plt.savefig(out/'segments.png', dpi=plt.rcParams["figure.dpi"], bbox_inches='tight')
    plt.close()

    origin = geo.join(pair[['window']],how='inner')
    office = offices.join(pair[['window']],how='inner')
    by_country = origin.groupby(['country','window']).weight.sum().unstack(fill_value=0)[[A,B]]
    by_office = office.groupby(['office','window']).size().unstack(fill_value=0)[[A,B]]
    assert np.allclose(by_country.sum(),sizes)
    drivers = by_country.copy()
    drivers['Added'] = drivers[B]-drivers[A]
    drivers['Net growth %'] = 100*drivers.Added/(sizes[B]-sizes[A])
    print(drivers.nlargest(7,B).round(2))
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,table,title in zip(axes,[by_country,by_office],['Applicant credit · CN assumption','Filing routes · observed']):
        pct = table.div(sizes)*100
        pct.nlargest(7,B).sort_values(B).plot.barh(ax=ax,color=[grey,teal],width=.78)
        ax.set(title=title,xlabel='Share of families (%)',ylabel='',xlim=(0,100))
        ax.legend(loc='lower right')
    plt.savefig(out/'geography.png', dpi=plt.rcParams["figure.dpi"], bbox_inches='tight')
    plt.close()

    audit = pair[['CN','assumed_CN','Other']].copy()
    audit['Recorded CN credit'] = audit.CN-audit.assumed_CN
    audit['No CN office'] = ~pair.index.isin(office.index[office.office.eq('CN')])
    audit['Only CN office'] = pair.filing_offices.str.strip().eq('CN')
    # Sensitivity only: leave known sets intact if a blank accompanies a known code.
    original_codes = countries[~unknown].rename('code').reset_index().drop_duplicates()
    original_n = original_codes.groupby(ID).size().reindex(pair.index)
    audit['CN if only fully missing'] = pair.no_known_country.astype(float) + pair.observed_CN / original_n.fillna(1)
    print(audit.groupby(pair.window).sum().round(1))
    print((audit.groupby(pair.window).mean()*100).round(2))
    regional = recent[['CN','Other']]
    specialisation = flags.astype(float).T.dot(regional).div(regional.sum())*100
    specialisation['Gap pp'] = specialisation.CN-specialisation.Other
    print(specialisation.loc[specialisation['Gap pp'].abs().nlargest(5).index].round(2))

    metrics = recent[['WO','multi','office_count']].astype(float)
    metrics.columns = ['WO %','Multiple offices %','Mean non-WO offices']
    metrics.iloc[:,:2] *= 100
    weights = regional.join(pd.get_dummies(recent.role,dtype=float))
    weights = weights.join(flags[counts.nlargest(6,B).index].astype(float))
    protection = weights.T.dot(metrics).div(weights.sum(),axis=0)
    protection.insert(0,'Family credit',weights.sum())
    print(protection.round(2))
    single = origin[origin.window.eq(B) & origin.weight.eq(1)].join(recent[['filing_offices']])
    single['home_only'] = single.country.eq(single.filing_offices.str.strip())
    home = single.groupby(np.where(single.country.eq('CN'),'CN','Other')).home_only.agg(['size','mean'])
    print(home.rename(columns={'size':'Single-origin families','mean':'Home-only fraction'}).round(3))

    family_view = f[['year','window','is_truncated_lag','role','applicants','countries','imputed',
                     'observed_CN','CN','WO','office_count']].join(tags)
    assert family_view.index.equals(raw.set_index(ID).index)
    assert np.isclose(growth.loc[['CN','Other'],'Added'].sum(),growth.loc['All','Added'])
    tables = out.parent / 'tables'
    tables.mkdir(exist_ok=True)
    for name, result in {'family_volumes': annual, 'window_growth': growth,
                         'subclass_credit': summary, 'segment_windows': counts,
                         'fractional_applicant_origin': by_country, 'office_incidence': by_office,
                         'protection_by_group': protection}.items():
        result.to_csv(tables / f'{name}.csv', sep=config["CSV_SEP"])


if __name__ == "__main__":
    main()
