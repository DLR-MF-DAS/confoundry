import numpy as np
import pandas as pd
from confoundry.ocean.model_search import AbundanceRegressor, candidate_configurations, inner_splits, search_training


def test_inner_blocks_separate_month_space_and_time():
    frame=pd.DataFrame({'time':np.repeat(pd.date_range('2009-01-01',periods=60,freq='MS'),3),
                        'x':np.tile([5.1,7.2,9.3],60), 'y':np.repeat(np.arange(60)%4+65.1,3)})
    for scheme in ['Held-out months','Held-out locations','Later years']:
        for a,b in inner_splits(frame,scheme):
            assert set(a).isdisjoint(b)
            train,test=frame.iloc[a],frame.iloc[b]
            if scheme=='Later years': assert train.time.max()<test.time.min()
            elif scheme=='Held-out months': assert set(train.time.dt.to_period('M')).isdisjoint(test.time.dt.to_period('M'))
            else: assert set(zip(np.floor(train.x),np.floor(train.y))).isdisjoint(zip(np.floor(test.x),np.floor(test.y)))


def test_target_inversion_and_training_only_eligibility():
    x=pd.DataFrame({'usable':np.linspace(0,1,30),'sparse':[np.nan]*29+[9.]})
    y=np.exp(1+2*x.usable)-1
    model=AbundanceRegressor(dict(family='Ridge',target='log',params={'alpha':.00001})).fit(x,y)
    assert model.columns_==['usable']
    np.testing.assert_allclose(model.predict(x),y,rtol=1e-5)
    # Changing a validation-only column cannot influence the fitted model.
    changed=x.copy();changed['sparse']=1e10
    np.testing.assert_array_equal(model.predict(changed),model.predict(x))


def test_search_uses_cross_fitted_training_predictions():
    frame=pd.DataFrame({'time':pd.date_range('2009-01-01',periods=60,freq='MS'), 'x':np.arange(60), 'y':65.})
    x=pd.DataFrame({'signal':np.linspace(0,1,60)})
    y=2+5*x.signal.to_numpy()
    configs=[dict(id='a',family='Ridge',target='raw',params={'alpha':.0001}),
             dict(id='b',family='Ridge',target='log',params={'alpha':1.})]
    selected,trials,pred=search_training(frame,x,y,'Held-out months',configs,workers=1)
    assert trials.error.isna().all()
    assert all(np.isfinite(p).all() for p in pred.values())
    assert selected['raw']['configs'][0]['id']=='a'
    assert len(candidate_configurations())==83
