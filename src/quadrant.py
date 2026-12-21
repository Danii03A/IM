"""Present and future scores in the Magic Quadrant."""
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
    ext_start, ext_end = analysis["step4"]["extension"]
    extension_label = f"{ext_start}–{str(ext_end)[-2:]} extension"
    cfg = analysis["step5"]
    data = ROOT_DIR/'outputs/PROD'
    out = data/'step5'
    out.mkdir(exist_ok=True)
    def read(path):
        return pd.read_csv(data/path, sep=config['CSV_SEP'], index_col='entity')

    present = read('step3/tables/step4_handoff.csv')
    q = read('step4/step5_handoff.csv')
    assert present.index.is_unique and q.index.is_unique and set(q.index)==set(present.index)
    assert np.allclose(q.present_score,present.loc[q.index,'present_score'])
    q['mature_families'] = present.families
    assert q.future_score.isna().equals(q.families.eq(0))


    def quadrant(x, y):
        high_x, high_y = x.gt(x.quantile(cfg["split_quantile"])), y.gt(y.quantile(cfg["split_quantile"]))
        labels = np.select([high_x & high_y, high_y, high_x],
                           ['Leader','Challenger','Visionary'], default='Niche player')
        return pd.Series(labels,index=x.index).where(x.notna() & y.notna(),'Unplaced')

    q['quadrant'] = quadrant(q.future_score,q.present_score)
    xm, ym = q.future_score.quantile(cfg["split_quantile"]), q.present_score.quantile(cfg["split_quantile"])
    print(f'Future median {xm:.2%} · Present median {ym:.2f}')
    print(q[['present_score','future_score','mature_families','families','quadrant']].round(3))

    fig, ax = plt.subplots(figsize=(10,6),layout='constrained')
    ax.axvline(100*xm,color='#728497',lw=1,ls='--')
    ax.axhline(ym,color='#728497',lw=1,ls='--')
    palette = {'Leader':'#175979','Challenger':'#368279','Visionary':'#bd652e','Niche player':'#75638c'}
    short = {'SUMITOMO ELECTRIC INDUSTRIES':'Sumitomo Electric','SUNGROW POWER SUPPLY':'Sungrow'}
    for firm,r in q.dropna(subset=['future_score']).iterrows():
        x,y = 100*r.future_score,r.present_score
        ax.scatter(x,y,s=16*r.families,color=palette[r.quadrant],edgecolor='white',zorder=3)
        ax.annotate(short.get(firm,firm.title()),(x,y),xytext=(7,5),textcoords='offset points')
    ax.set(xlim=(9,34),ylim=(61,92),xlabel='Future potential · mean predicted exceptional impact (%)',
           ylabel='Present strength · Step 3 score',title='Utility-scale storage patent portfolios')
    for label,x,y,align in [('Challengers',.02,.96,'left'),('Leaders',.98,.96,'right'),
                            ('Niche players',.02,.04,'left'),('Visionaries',.98,.04,'right')]:
        ax.text(x,y,label,transform=ax.transAxes,ha=align,color='#465a68',weight='bold')
    for size in [2,10,30]:
        ax.scatter([],[],s=16*size,color='#617281',label=str(size))
    ax.legend(title='Recent families',ncol=3,loc='upper center',bbox_to_anchor=(.5,-.13),frameon=False)
    fig.savefig(out/'magic_quadrant.png',dpi=180,bbox_inches='tight')
    plt.close()

    alternatives = read('step4/alternative_scores.csv').loc[q.index]
    checks = alternatives.apply(lambda x: quadrant(x,q.present_score))
    assert checks.Linear.equals(q.quadrant)
    draws = pd.read_csv(data/'step4/family_bootstrap.csv',sep=config['CSV_SEP'],index_col='draw')[q.index]
    q['share_draws_above_future_median'] = draws.gt(xm).mean().where(draws.notna().any())
    q.to_csv(out/'quadrant_positions.csv',sep=config['CSV_SEP'])
    checks.to_csv(out/'quadrant_sensitivity.csv',sep=config['CSV_SEP'])
    print(checks[['Linear','Forest','Recipe',extension_label]])
    print(q[['families','p05','p95','share_draws_above_future_median']].round(3))


if __name__ == "__main__":
    main()
