"""Small, auditable cards. The example selector has no outcome interface."""
from describe import *
from twins import calibration
from engine.fields import series

LABEL_SETS=[
 ('大跳之后降温','最剧烈的15秒贡献了整小时约一半的方差。最后15分钟的波动已明显回落。'),
 ('成交挤在一段','最忙的5分钟占整小时约四成成交笔数。到最后15分钟，交易速度已经放缓。'),
 ('高波动回落','这一小时的波动常越过风险线，最近15分钟比前45分钟安静。'),
 ('密集成交中的往返','几乎每个15秒格都有交易。许多格内价格变化在合并成分钟后相互抵消。'),
 ('连续成交后放缓','这一小时成交笔数较多，近15分钟的速度降至此前六成左右。'),
 ('间断放量后转静','约一半的15秒格有成交，最忙的5分钟占整小时约三成笔数。'),
 ('持续成交，卖方偏多','交易贯穿整小时，主动卖出额略多于主动买入额。'),
 ('间歇成交，价格往返','部分15秒格没有成交，按分钟观察的波动比细看15秒时更低。'),
 ('间歇大额成交','交易分布在约三分之一的15秒格内，笔均成交额高于基期参照。'),
 ('卖单偏多，净移很小','主动卖出额较多，但一小时净价格变动的中位数接近零。'),
 ('短时放量后放缓','约五分之一的15秒格出现交易，最忙5分钟占整小时约三分之一笔数。'),
 ('成交均匀，买方稍多','多数15秒格都有交易，单个忙碌时段对总笔数影响较小。'),
 ('主动卖出，后段下行','成交接近连续，后半小时净价格变动偏负。'),
 ('小幅往返，少见大跳','最大单步对整小时方差的贡献较低，前后两段的成交速度接近。'),
 ('成交断续，净移不大','约一半的15秒格有成交，一小时累计价格变动相对波动较小。'),
 ('下行加快','后半小时净下行明显，最后15分钟的交易速度接近前45分钟的两倍。'),
 ('零散成交，单笔较大','约五分之一的15秒格有交易，笔均成交额高于基期参照。'),
 ('平稳成交，略向上','交易贯穿整小时，各5分钟的笔数分布较均匀，净变动略偏正。'),
 ('间歇成交中下行加速','多数15秒格没有交易，最后15分钟成交提速，价格偏向下行。'),
 ('少数跳动占比较大','约十分之一的15秒格有成交，最大一步贡献了整小时约四分之一方差。'),
 ('成交成批出现','许多15秒格没有成交，但整小时平均笔数仍高，成交聚集在少数时段。'),
 ('连续成交，后段卖出','交易接近连续，最后15分钟笔数增加，主动卖出额较多。'),
 ('连续成交，温和上行','成交接近连续，后半小时净变动偏正，主动买入额较多。'),
 ('间断成交，略向上','约三成的15秒格有交易，小时价格变动中位数略偏正。'),
 ('低活跃，少量跳动','活跃的15秒格较少，零散价格变化构成了大部分波动。'),
 ('交易稀少，单跳突出','整小时平均笔数低于基期，最大一步贡献了约三成方差。'),
 ('成交提速，价格上行','最后15分钟交易速度提高，整小时净上行幅度接近一倍小时波动。'),
 ('快速上行','后半小时明显上行，最后15分钟成交速度接近此前三倍。'),
 ('短时成交后沉寂','最忙5分钟占整小时约四成笔数，最后5分钟方差占比的中位数接近零。'),
 ('稀疏交易中上行提速','只有约五分之一的15秒格有交易，最后15分钟笔数和价格变动都在增加。'),
 ('稀疏交易，波动偏低','小时波动低于近期六小时水平，最大一步贡献约四分之一方差。'),
 ('极静，偶有跳价','约二十分之一的15秒格出现交易，最近5分钟方差占比的中位数接近零。')]
ROWS=['utc','returnBp','rvBp','trades','quoteUSDT','netBuyShare','word']
def rnd(v,k=5):return round(float(v),k)
def rounded(v):return [rnd(y) for y in v]
def rates(values,n):
    return {'n':int(n),**{k:rnd(p,6) for k,p in zip(EVENTS,values)}}
def support(s,i):
    counts=s['market_count'][:,i]
    j=counts.argmax()
    return dict(markets=int((counts>0).sum()),leader=str(s['market_names'][j]),share=rnd(counts[j]/counts.sum()),n=int(counts.sum()))

@lru_cache(maxsize=3)
def market(stage,asset):
    return inputs('blind','client',asset) if stage=='dec' else series(asset)

def detail(lex,spec,stage,asset,t,cal):
    b,stamp,u=market(stage,asset)
    pos=int(np.searchsorted(stamp,t))
    section=slice(pos-26,pos+14)
    xb,kb,a,c=prepare(b[section],stamp[section],u)
    xs=xb[15:]
    w,_,_=codes(lex,xs)
    r=int(infer(spec['past'],xs)[0][11])
    # All selection is over before reading the realization below.
    q=b[section][15:]
    seq=stamp[section][15:]
    rows=[]
    for h,v,k in zip(seq,q,w):
        rows.append([int(h),rnd(v[0],4),rnd(v[11],4),int(v[4]),rnd(v[5],2),rnd(v[6],4),int(k)])
    assert rows[11][0]==int(t)
    word=int(w[11])
    past=np.linalg.norm(q[:12,11])/u[0]
    after=np.linalg.norm(q[13:,11])/u[0]
    current=dict(asset=asset,t=int(t),stage=stage,r=r,w=word,unit=[rnd(u[0],6),rnd(u[1],3),rnd(u[2],2)],
                 history=rows[:12],buffer=rows[12],future=rows[13:],
                 pastLevel=rnd(past/GATE),futureLevel=rnd(after/GATE),
                 amplification=rnd((after/np.sqrt(12)+.1)/(past/np.sqrt(12)+.1)),
                 ipd=c[26].astype(int).tolist())
    if stage=='dec':
        current.update(baseRisk=rnd(cal['r'][r,word,-1],6),wordRisk=rnd(cal['w'][r,word,-1],6),
                     calibrationN=int(cal['counts'][r,word]))
    return current

def closest(matched,w,focus):
    a=matched[:,1].astype(int);b=matched[:,2].astype(int);j=matched[:,0].astype(int)
    wa=w[a,j];wb=w[b,j]
    allowed=(wa!=wb)&((wa==focus)|(wb==focus))
    if not allowed.any():return None
    k=np.where(allowed)[0]
    pick=k[np.argmin(matched[k,3])]
    aa,bb=(a[pick],b[pick]) if wa[pick]==focus else (b[pick],a[pick])
    m=matched[pick]
    return aa,bb,j[pick],dict(hourRatio=rnd(m[4]),activityRatio=rnd(m[5]),pathRms=rnd(m[6]),endGap=rnd(m[7]),sixHourRatio=rnd(m[8]))

def build_cards():
    summaries,choice=population()
    tr=summaries['sep']
    lex=vocab('blind'); spec=load('blind')
    book=lex.d['profile'][:,[list(lex.d['fields']).index(k) for k in PROFILE]]
    d=load_obs('blind','cal')
    mean,occ=stats(d['codes'][:,:,0].ravel(),d['y'].reshape(-1,len(EVENTS)))
    cal=calibration(d)
    del d
    def operands(stage,rows):
        with np.load(OUT/f'blind-{stage}.npz') as z:
            return z['codes'][:,:,0],rows
    with np.load(OUT/'blind-comparison.npz') as test:
        matches={'dec':operands('test',test['raw']),'nov':operands('last',np.load(OUT/'nov-candidates.npy'))}
    def sample(i,stage):
        st=summaries[stage]
        j,k=divmod(st['selection'][i],len(st['time']))
        record=detail(lex,spec,stage,str(st['market_names'][j]),st['time'][k],cal)
        assert i==record['w']
        return record
    def contrast(i):
        for stage,(w,rows) in matches.items():
            picked=closest(rows,w,i)
            if picked is None:continue
            a,b,j,metrics=picked
            st=summaries[stage]
            get=lambda k:detail(lex,spec,stage,str(st['market_names'][k]),st['time'][j],cal)
            first,other=get(a),get(b)
            assert first['w']==i and other['w']!=i and first['r']==other['r']
            return dict(a=first,b=other,match=metrics)
        return None
    data=[]
    for i,(title,summary) in enumerate(LABEL_SETS):
        tag_probs=tr['tags'][i]
        tags=[]
        for j in np.argsort(-tag_probs):
            if tag_probs[j]<.1 or tag_probs[j]<1.2*tr['tbase'][j]:continue
            key=list(TAG_LABELS)[j]
            tags.append(dict(key=key,label=TAG_LABELS[key],train=rnd(tag_probs[j]),base=rnd(tr['tbase'][j]),
                             dec=rnd(summaries['dec']['tags'][i,j])))
            if len(tags)==3:break
        marks=[]
        held=summaries['dec']['check']
        for j,f in enumerate(choice[i]):
            name=HISTORY_NAMES[f]
            marks.append(dict(key=name,label=LABELS[name],sign=int(np.sign(tr['effect'][i,f])),
                train=rnd(tr['effect'][i,f],3),oct=rnd(summaries['oct']['effect'][i,f],3),
                nov=rnd(summaries['nov']['effect'][i,f],3),dec=rnd(summaries['dec']['effect'][i,f],3),
                assetsSame=int(held['n_same'][i,j]),assetsN=int(held['n_market'][i])))
        medians={name:rnd(tr['median'][i,INDEX[name]]) for name in LABELS}
        observed={k:rates(s['actual'][i],s['n'][i]) for k,s in summaries.items()}
        prob={'book':dict(zip(EVENTS,rounded(book[i]))),'cal':rates(mean[i],occ[i]),**observed}
        seen={k:support(s,i) for k,s in summaries.items()}
        rank={k:int(s['check']['rank'][i]) for k,s in summaries.items() if k!='sep'}
        cautions=[]
        if seen['sep']['share']>.5:cautions.append('训练记录集中在'+seen['sep']['leader'])
        if seen['dec']['share']>.5:cautions.append('12月过半记录来自'+seen['dec']['leader'])
        if marks[0]['assetsN']<3:cautions.append('可按市场复核的样本偏少')
        elif marks[0]['assetsSame']*2<marks[0]['assetsN']:cautions.append('分市场后首项特征常反向')
        if not held['same'][i,0]:cautions.append('12月首项特征方向改变')
        data.append(dict(id=i,title=title,summary=summary,tags=[q['label'] for q in tags],tagRates=tags,
                         medians=medians,signature=marks,prob=prob,support=seen,retrieval=rank,
                         caution='。'.join(cautions),sample=sample(i,'dec'),trainingSample=sample(i,'sep'),
                         contrast=contrast(i)))
    return dict(version='2026-09',labels=LABELS,fields=ROWS,words=data,gate=GATE,events=list(EVENTS),
              stages={'sep':'2026-09 构词','oct':'2026-10 标定','nov':'2026-11 标定','dec':'2026-12 新市场'},
              checks={k:v['check']['stats'] for k,v in summaries.items() if k!='sep'},
              traditional={k:dict(any=rnd(v['hits']),base=dict(zip(TAG_LABELS,rounded(v['tbase'])))) for k,v in summaries.items()})
if __name__=='__main__':
    dictionary=build_cards()
    write(ROOT/'words.json',dictionary)
    print('cards',len(dictionary['words']),'contrasts',sum(a['contrast'] is not None for a in dictionary['words']))
