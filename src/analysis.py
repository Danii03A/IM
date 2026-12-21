"""Strategic fit of shortlisted companies with Enel."""
import yaml
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT_DIR / "config/sector.yaml").read_text(encoding="utf-8"))
    analysis = config["analysis"]
    windows = analysis["windows"]
    cfg = analysis["step6"]
    candidates = [ROOT_DIR / "outputs/PROD" / name for name in analysis["family_files"]]
    family_file = next((p for p in candidates if p.is_file()), None)
    if family_file is None:
        raise FileNotFoundError(f"Missing cleaned family extract. Expected one of {candidates}.")
    root = ROOT_DIR
    data = root/'outputs/PROD'
    out = data/'step6'
    for folder in ['tables', 'figures']:
        (out/folder).mkdir(parents=True, exist_ok=True)

    def read(path):
        return pd.read_csv(data/path, sep=config['CSV_SEP'])

    def save(frame, name):
        frame.to_csv(out/'tables'/f'{name}.csv', sep=config['CSV_SEP'], index=False)

    q = read('step5/quadrant_positions.csv').set_index('entity')
    present = read('step3/tables/step4_handoff.csv').set_index('entity')
    future = read('step4/step5_handoff.csv').set_index('entity')
    assert q.index.is_unique and set(q.index) == set(present.index) == set(future.index)
    for field, source in [('present_score', present), ('future_score', future)]:
        np.testing.assert_allclose(q[field], source.loc[q.index, field], equal_nan=True)
    names = [q.query("quadrant == 'Leader'").present_score.idxmax(),
             q.query("quadrant == 'Visionary'").future_score.idxmax(),
             q.query("quadrant == 'Challenger'").present_score.idxmax()]
    q['shortlisted'] = q.index.isin(names)
    context = q[['quadrant','present_score','future_score','mature_families','families','shortlisted']]
    save(context.reset_index(), 'quadrant_context')
    print(context)

    fid = 'docdb_family_id'
    base = pd.read_csv(family_file, sep=config['CSV_SEP'], usecols=[fid,'cpc_codes','filing_offices','title'])
    links = read('step2/tables/family_entity_links.csv')
    enel = read('step4/enel_context.csv')
    client = links.loc[links.entity.isin(enel.entity), [fid]].drop_duplicates().merge(base, validate='one_to_one')
    assert enel.focused.sum() == 0
    save(client, 'enel_broad_families')
    print(client[[fid,'title']])
    panel = read('step3/tables/panel_families.csv')
    rows = panel[panel.entity.isin(names) & panel.focus & panel.earliest_priority_year.between(*windows["mature"])].merge(base,on=fid,validate='many_to_one')
    assert not rows.duplicated(['entity',fid]).any()
    tech = read('step3/tables/technology_profiles.csv').query('entity in @names').copy()
    tech = tech.rename(columns={'relative':'RTA'})
    save(tech,'technology_specialization')

    def subclasses(series):
        return set(series.dropna().str.findall(r'(?<![A-Z0-9])[A-HY][0-9]{2}[A-Z]').explode().dropna())
    client_cpc = subclasses(client.cpc_codes)
    records = []
    for entity, group in rows.groupby('entity'):
        codes = subclasses(group.cpc_codes)
        offices = group.filing_offices.fillna('').str.findall(r'\b[A-Z]{2}\b')
        records.append(dict(entity=entity, mature_count=len(group), active_years=group.earliest_priority_year.nunique(),
                            CPC_subclasses=len(codes), CPC_classes=len({x[:3] for x in codes}),
                            shared_Enel_subclasses=', '.join(sorted(codes & client_cpc)),
                            other_subclasses=', '.join(sorted(codes - client_cpc)),
                            US_families=sum('US' in x for x in offices), EP_families=sum('EP' in x for x in offices),
                            segments=tech.query('entity == @entity and families > 0').segment.nunique()))
    metrics = pd.DataFrame(records).set_index('entity').loc[names]
    p = present.loc[names]
    assert metrics.mature_count.eq(p.families).all()
    metrics = metrics.join(p[['globalization','influence','norm_external','applicant','examiner','self_removed','mapped_pairs']])
    metrics['known_self_share'] = p.self_removed / (p.c5*p.n5).replace(0,np.nan)
    save(metrics.reset_index(),'core_competences')
    print(metrics.T)

    labels = {"GENERAL ELECTRIC": "General Electric", "SUNGROW POWER SUPPLY": "Sungrow", "ESS TECH": "ESS Tech"}
    short = [labels.get(entity, entity) for entity in names]
    fig, axes = plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
    for ax,field,title,scale in zip(axes,['present_score','future_score'],['Mature portfolio strength','Predicted recent hit probability (%)'],[1,100]):
        values = q.loc[names,field]*scale
        bars = ax.barh(short,values,color=['#195568','#329883','#c4853a'])
        ax.bar_label(bars,fmt='%.1f',padding=3)
        ax.set_xlim(0,values.max()*1.23)
        ax.invert_yaxis()
        ax.set_title(title,fontsize=11)
    fig.savefig(out/'figures/shortlist.png',dpi=180)
    plt.close()
    matrix = tech.pivot(index='segment',columns='entity',values='RTA')[names]
    matrix = matrix.loc[matrix.max(axis=1)>cfg["specialization_threshold"]]
    fig, ax = plt.subplots(figsize=(7,4.2),layout='constrained')
    im = ax.imshow(matrix,cmap='Blues',aspect='auto',vmin=0,vmax=4)
    ax.set_xticks(range(len(names)),short)
    ax.set_yticks(range(len(matrix)),matrix.index)
    for i,row in enumerate(matrix.to_numpy()):
        for j,value in enumerate(row):
            ax.text(j,i,f'{value:.1f}',ha='center',va='center',color='white' if value>2.5 else 'black')
    ax.set_title('Specialization relative to sector · 1 = parity')
    fig.colorbar(im,ax=ax,label='RTA (colour capped at 4)')
    fig.savefig(out/'figures/specialization.png',dpi=180)
    plt.close()

    growth = read('step2/tables/segment_growth.csv')
    annual = read('step2/tables/annual.csv').set_index('year')
    print('Applicant-linked families, 2014–18 and 2019–23:', annual.loc[windows["previous"][0]:windows["previous"][1],'families'].sum(), annual.loc[windows["recent"][0]:windows["recent"][1],'families'].sum())
    print(growth[growth.item.isin(['Dispatch and control','Flow batteries','Power conversion'])][['item','previous','recent','shift_pp']])
    sensitivity = read('step5/quadrant_sensitivity.csv').set_index('entity').loc[names]
    print(sensitivity)
    save(sensitivity.reset_index(),'quadrant_checks')


if __name__ == "__main__":
    main()
