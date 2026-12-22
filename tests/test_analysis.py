from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from tfopt.fitanalysis.workbook import load_workbook, time_grid, legacy_signals
from tfopt.fitanalysis.regulatory import analyze, remove_regulator, windows
from tfopt.fitanalysis.curves import discrete_frechet, curve_similarity
from tfopt.fitanalysis.networks import build_network

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'notebooks/data/input1.csv'
TIMES=[0,5,10,20,40,60,90,120,180]  # the toy files' own column names (min)


def test_exporter_schema_and_prediction_agreement(workbook_file,problem):
    path,x=workbook_file
    workbook=load_workbook(path,TIMES)
    result=analyze(workbook,RAW,lower_bound=-2,upper_bound=2)
    assert not result.warnings
    expected=workbook.estimated.to_numpy()
    np.testing.assert_allclose(np.stack([result.targets[g]['prediction'] for g in workbook.observed.index]),expected,atol=1e-12)
    assert result.tables['regulatory_effect_summary']['complete'].all()
    assert (result.components['Z9ZZF1']['values'][1]<0).all() # signed site beta retained
    assert len(result.components['Z9ZZF0']['values'])==1 # no additional sites
    np.testing.assert_allclose(result.effects['Z9ZZF0'],problem['args'][2][0])
    assert set(result.tables['protein_phosphosite_components']['component'])=={'protein','phosphosite'}


def test_row_and_time_column_alignment(workbook_file):
    sheets=pd.read_excel(workbook_file[0],sheet_name=None)
    sheets['Estimated']=sheets['Estimated'].iloc[::-1][list(reversed(sheets['Estimated'].columns))]
    workbook=load_workbook(sheets,TIMES)
    np.testing.assert_allclose(workbook.observed,workbook.estimated,atol=1e-12)
    columns,times=time_grid(pd.DataFrame(columns=['mRNA','x3','x1','x2']),[1.,3.,11.])
    assert columns==['x1','x2','x3']
    np.testing.assert_array_equal(times,[1,3,11])
    _,times=time_grid(pd.DataFrame(columns=['mRNA','11','1','3']))
    np.testing.assert_array_equal(times,[1,3,11])


@pytest.mark.parametrize('columns,times', [(['mRNA','x1','x3'],[1,2,3]),(['mRNA','x1','x2'],[1]),
                                          (['mRNA','one','two'],None),(['mRNA','1','1.0'],None),
                                          (['mRNA','x1','x2'],[2,1])])
def test_invalid_time_grids(columns,times):
    with pytest.raises(ValueError):time_grid(pd.DataFrame(columns=columns),times)


@pytest.mark.parametrize('change', ['missing_sheet','duplicate_target','duplicate_beta','invalid_alpha','missing_protein_beta','empty_timeseries'])
def test_malformed_workbooks(workbook_file,change):
    sheets=pd.read_excel(workbook_file[0],sheet_name=None)
    if change=='missing_sheet':del sheets['Alpha Values']
    elif change=='duplicate_target':sheets['Observed']=pd.concat([sheets['Observed'],sheets['Observed'].iloc[:1]])
    elif change=='duplicate_beta':sheets['Beta Values']=pd.concat([sheets['Beta Values'],sheets['Beta Values'].iloc[:1]])
    elif change=='invalid_alpha':sheets['Alpha Values'].loc[0,'Value']=np.nan
    elif change=='missing_protein_beta':sheets['Beta Values']=sheets['Beta Values'].drop(index=1)
    else:
        sheets['Observed']=sheets['Observed'].iloc[:0]
        sheets['Estimated']=sheets['Estimated'].iloc[:0]
    with pytest.raises(ValueError):load_workbook(sheets,TIMES)


def test_missing_signals_are_not_silently_zeroed(workbook_file):
    workbook=load_workbook(workbook_file[0],TIMES)
    absent=analyze(workbook)
    assert not absent.effects and absent.warnings
    assert np.isnan(absent.targets['Z9ZZG0']['prediction']).all()
    raw=pd.read_csv(RAW)
    raw=raw[~((raw['GeneID']=='Z9ZZF1')&(raw['Psite']=='S_1'))]
    partial=analyze(workbook,raw)
    assert 'Z9ZZF1' not in partial.effects
    assert np.isnan(partial.targets['Z9ZZG3']['prediction']).all()
    assert np.isfinite(partial.targets['Z9ZZG0']['prediction']).all()
    load=partial.tables['regulatory_load'].set_index('TF')
    assert np.isnan(load.loc['Z9ZZF1','total_load_auc_abs'])
    assert partial.tables['protein_phosphosite_components']['required_missing'].any()
    assert partial.tables['knockout_effects'].query("mRNA == 'Z9ZZG3'")['delta_auc'].isna().all()


def test_legacy_prefix_drop_and_full_rna_fallback(workbook_file):
    # Workbooks without a Beta Source column (written before T6) are read with the legacy loader rules:
    # first S_/T_/Y_ row as protein proxy, five-column drop, RNA fallback. Old toy layout: protein rows as S_protein.
    sheets=pd.read_excel(workbook_file[0],sheet_name=None)
    sheets['Beta Values']=sheets['Beta Values'].drop(columns='Source')
    workbook=load_workbook(sheets,TIMES)
    original=pd.read_csv(RAW)
    original['Psite']=original['Psite'].fillna('S_protein')
    raw=original[['GeneID','Psite']].copy()
    # five earlier times in front: the legacy loader reads the last nine columns by position
    values=np.c_[np.full((len(raw),5),999.), original.drop(columns=['GeneID','Psite']).to_numpy()]
    for t,column in zip([-5,-4,-3,-2,-1,*TIMES],values.T):raw[str(t)]=column
    result=analyze(workbook,raw)
    np.testing.assert_allclose(result.targets['Z9ZZG4']['prediction'],workbook.estimated.loc['Z9ZZG4'])
    # Original loader can use an mRNA row only when that TF has no accepted input1 row.
    raw=original[original['GeneID']!='Z9ZZF0']
    fallback=original[original['GeneID']=='Z9ZZF0'].drop(columns='Psite')
    result=analyze(workbook,raw,fallback)
    assert result.targets['Z9ZZG0']['complete']
    assert 'input3 mRNA fallback' in result.tables['protein_phosphosite_components']['source'].tolist()
    assert legacy_signals(None,workbook.observed,9,fallback)==({}, {})


def test_source_column_selects_signals(workbook_file):
    # T6: a TF-level beta with Source "mrna" uses input3, "protein" the empty-Psite input1 row, never a site.
    sheets=pd.read_excel(workbook_file[0],sheet_name=None)
    workbook=load_workbook(sheets,TIMES)
    original=pd.read_csv(RAW)
    raw=original[original['GeneID']!='Z9ZZF0']
    mrna=original[original['GeneID']=='Z9ZZF0'].drop(columns='Psite')
    beta=sheets['Beta Values'].copy();beta.loc[beta['TF'].eq('Z9ZZF0')&beta['PSite'].isna(),'Source']='mrna'
    sheets['Beta Values']=beta
    result=analyze(load_workbook(sheets,TIMES),raw,mrna)
    assert result.targets['Z9ZZG0']['complete']
    np.testing.assert_allclose(result.targets['Z9ZZG0']['prediction'],workbook.estimated.loc['Z9ZZG0'],atol=1e-12)
    components=result.tables['protein_phosphosite_components'].set_index(['TF','PSite'])
    assert components.loc[('Z9ZZF0',''),'source']=='input3 mRNA fallback'
    assert components.loc[('Z9ZZF1',''),'source']=='input1 protein'
    beta.loc[beta['TF'].eq('Z9ZZF0')&beta['PSite'].isna(),'Source']='bogus'
    sheets['Beta Values']=beta
    with pytest.raises(ValueError):load_workbook(sheets,TIMES)


def test_empty_edges_and_zero_signals(workbook_file):
    sheets=pd.read_excel(workbook_file[0],sheet_name=None)
    sheets['Alpha Values']=sheets['Alpha Values'].iloc[:0]
    sheets['Beta Values']=sheets['Beta Values'].iloc[:0]
    result=analyze(load_workbook(sheets,TIMES))
    assert result.tables['regulatory_load'].empty
    assert not build_network(result.tables['edge_contributions'])
    workbook=load_workbook(workbook_file[0],TIMES)
    raw=pd.read_csv(RAW)
    raw.loc[raw['GeneID']=='Z9ZZF0',raw.columns[2:]]=0.
    result=analyze(workbook,raw)
    g0=result.tables['target_dominant_regulators'].set_index('mRNA').loc['Z9ZZG0']
    assert g0['complete'] and pd.isna(g0['dominant_overall'])
    np.testing.assert_array_equal(result.targets['Z9ZZG0']['prediction'],np.zeros(9))
    assert set(windows(2,3,3)['early']).isdisjoint(windows(2,3,3)['late'])


def test_removal_clips_after_summing_and_optional_renormalization():
    c=np.array([[2.,-1.,0.],[-3.,2.,0.]])
    np.testing.assert_array_equal(remove_regulator(c,[.5,.5],0),[0,2,0])
    np.testing.assert_array_equal(remove_regulator(c,[.5,.5],1),[2,0,0])
    np.testing.assert_array_equal(remove_regulator(c,[.5,.5],0,True),[0,4,0])
    np.testing.assert_array_equal(remove_regulator(c[:1],[1.],0,True),[0,0,0])
    with pytest.raises(ValueError):remove_regulator(c,[1.],0)


def test_negative_effects_and_network_roles(workbook_file):
    sheets=pd.read_excel(workbook_file[0],sheet_name=None)
    beta=sheets['Beta Values'];mask=beta['TF']=='Z9ZZF1'
    beta.loc[mask,'Value']=[-1.,2.]
    raw=pd.read_csv(RAW)
    raw.loc[(raw['GeneID']=='Z9ZZF1')&(raw['Psite'].isna()),raw.columns[2:]]=2.
    raw.loc[(raw['GeneID']=='Z9ZZF1')&(raw['Psite']=='S_1'),raw.columns[2:]]=0.
    result=analyze(load_workbook(sheets,TIMES),raw)
    assert (result.effects['Z9ZZF1']<0).all()
    assert (result.tables['knockout_effects'].query("TF == 'Z9ZZF1' and mRNA == 'Z9ZZG3'")['delta_auc']<0).all()
    graph=build_network(result.tables['edge_contributions'])
    assert graph.nodes['tf::Z9ZZF1']['kind']=='TF' and graph.nodes['target::Z9ZZG3']['kind']=='mRNA'
    assert graph['tf::Z9ZZF1']['target::Z9ZZG3']['sign']==-1
    assert not build_network(result.tables['edge_contributions'],min_alpha=2.)
    unknown=build_network(analyze(load_workbook(sheets,TIMES)).tables['edge_contributions'])
    assert unknown['tf::Z9ZZF1']['target::Z9ZZG3']['sign'] is None


@pytest.mark.parametrize('a,b,distance', [([[0,0],[2,2]],[[0,0],[2,2]],0.),([[0,0],[2,2]],[[0,1],[2,3]],1.),([[0,0]],[[3,4]],5.)])
def test_frechet_known_curves(a,b,distance):
    assert discrete_frechet(a,b)==pytest.approx(distance)
    assert discrete_frechet(b,a)==pytest.approx(distance)


def test_frechet_alignment_irregular_time_and_missing_flags():
    obs=pd.DataFrame({'mRNA':['A','B','C'],'x1':[0.,1.,0.],'x2':[1.,2.,np.nan],'x3':[2.,3.,2.]})
    est=obs.iloc[[1,0]].copy()
    rows,summary=curve_similarity(obs,est,[1,3,11])
    rows=rows.set_index('mRNA')
    assert rows.loc['A','frechet']==rows.loc['B','frechet']==0.
    assert rows.loc['C','missing_estimated'] and not rows.loc['C','valid']
    assert pd.isna(rows.loc['C','frechet_rank'])
    assert summary.set_index('Metric').loc['computed','Value']==2
    with pytest.raises(ValueError):discrete_frechet([],[[0,0]])
    with pytest.raises(ValueError):discrete_frechet([[0,np.nan]],[[0,0]])


def test_bound_pressure_respects_asymmetric_configuration(workbook_file):
    result=analyze(load_workbook(workbook_file[0],TIMES),RAW,lower_bound=-.2,upper_bound=1.2)
    beta=result.tables['beta_bound_pressure'].query("TF == 'Z9ZZF1'")
    assert beta['at_bound'].all()
