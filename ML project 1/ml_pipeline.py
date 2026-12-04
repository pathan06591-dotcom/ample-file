import pandas as pd, numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, mean_absolute_error, accuracy_score, silhouette_score
o=pd.read_csv("data/orders.csv",parse_dates=["order_date"])
p=pd.read_csv("data/products.csv"); c=pd.read_csv("data/customers.csv"); rv=pd.read_csv("data/reviews.csv")
d=o.merge(p,on="product_id").merge(c,on="customer_id")

# 1 Segmentation (RFM + KMeans)
end=d.order_date.max()
rfm=d.groupby("customer_id").agg(recency=("order_date",lambda x:(end-x.max()).days),frequency=("order_id","count"),monetary=("amount","sum"))
X=StandardScaler().fit_transform(np.log1p(rfm))
km=KMeans(4,n_init=10,random_state=0).fit(X); rfm["segment"]=km.labels_
print("\n1 SEGMENTS silhouette",round(silhouette_score(X,km.labels_),3))
print(rfm.groupby("segment").mean().round(0).assign(customers=rfm.segment.value_counts()))

# 2 Churn: features before cutoff, label = no order in next 90 days
cut=end-pd.Timedelta(days=90); h=d[d.order_date<=cut]
f=h.groupby("customer_id").agg(rec=("order_date",lambda x:(cut-x.max()).days),freq=("order_id","count"),spend=("amount","sum"),ret=("returned","mean"),dl=("delivery_days","mean"),prime=("prime","first"))
y=(~f.index.isin(d[d.order_date>cut].customer_id)).astype(int)
a,b,ya,yb=train_test_split(f,y,test_size=.25,random_state=0,stratify=y)
m=RandomForestClassifier(300,min_samples_leaf=20,random_state=0).fit(a,ya)
print("\n2 CHURN AUC",round(roc_auc_score(yb,m.predict_proba(b)[:,1]),3),"churn rate",round(y.mean(),3))

# 3 Returns (time-based split)
Z=pd.get_dummies(d[["delivery_days","discount_pct","amount","quantity","payment","category","prime"]])
tr=d.order_date<=cut
lr=LogisticRegression(max_iter=5000).fit(StandardScaler().fit(Z[tr]).transform(Z[tr]),d.returned[tr])
sc=StandardScaler().fit(Z[tr])
print("\n3 RETURNS AUC",round(roc_auc_score(d.returned[~tr],lr.predict_proba(sc.transform(Z[~tr]))[:,1]),3),"return rate",round(d.returned.mean(),3))

# 4 Demand forecast: daily units, vs naive baseline
s=d.groupby("order_date").quantity.sum().asfreq("D",fill_value=0)
F=pd.DataFrame({"y":s,"lag7":s.shift(7),"lag14":s.shift(14),"avg28":s.shift(7).rolling(28).mean(),"dow":s.index.dayofweek,"month":s.index.month}).dropna()
a,b=F[:-60],F[-60:]
rg=RandomForestRegressor(300,min_samples_leaf=5,random_state=0).fit(a.drop(columns="y"),a.y)
print("\n4 FORECAST MAE",round(mean_absolute_error(b.y,rg.predict(b.drop(columns="y"))),2),"naive(lag7) MAE",round(mean_absolute_error(b.y,b.lag7),2),"mean units/day",round(b.y.mean(),1))

# 5 Recommendations: item-item cosine, leave-last-product-out
x=d.sort_values("order_date")
last=x.groupby("customer_id").tail(1)
train=x.drop(last.index)
M=pd.crosstab(train.customer_id,train.product_id).clip(upper=1).reindex(columns=p.product_id,fill_value=0)
A=M.values.astype(float); n=np.linalg.norm(A,axis=0)+1e-9
S=(A.T@A)/np.outer(n,n); np.fill_diagonal(S,0)
pop=A.sum(0); hit=hp=tot=0
for u,i in zip(last.customer_id,last.product_id):
    if u not in M.index: continue
    seen=M.loc[u].values; j=i-1
    if seen[j]: continue
    for kind,score in (("cf",S@seen),("pop",pop.copy())):
        score=np.where(seen>0,-1,score); h_=j in np.argsort(score)[-10:]
        if kind=="cf": hit+=h_
        else: hp+=h_
    tot+=1
print("\n5 RECOMMENDER hit@10",round(hit/tot,3),"popularity baseline",round(hp/tot,3))

# 6 Sentiment
a,b,ya,yb=train_test_split(rv.review_text,(rv.rating>=4).astype(int),test_size=.25,random_state=0)
v=TfidfVectorizer(); l=LogisticRegression().fit(v.fit_transform(a),ya)
print("\n6 SENTIMENT accuracy",round(accuracy_score(yb,l.predict(v.transform(b))),3))

# 7 Anomaly detection
iso=IsolationForest(contamination=.01,random_state=0)
flag=iso.fit_predict(d[["amount","quantity","discount_pct"]])==-1
print("\n7 ANOMALIES flagged",flag.sum(),"avg amount flagged",round(d.amount[flag].mean()),"others",round(d.amount[~flag].mean()))
rfm.to_csv("data/customer_segments.csv")
