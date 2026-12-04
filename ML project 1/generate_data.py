"""Synthetic Amazon-style e-commerce data (not real Amazon data)."""
import numpy as np, pandas as pd, os
r=np.random.default_rng(42); os.makedirs("data",exist_ok=True)
NC,NP,NO=2000,200,20000
cats={"Electronics":4000,"Fashion":900,"Home":1500,"Books":400,"Beauty":600,"Grocery":300}
cat=r.choice(list(cats),NP)
products=pd.DataFrame({"product_id":np.arange(1,NP+1),"category":cat,
 "price":[round(cats[c]*r.lognormal(0,.4),0) for c in cat]})
customers=pd.DataFrame({"customer_id":np.arange(1,NC+1),
 "city":r.choice(["Mumbai","Delhi","Bengaluru","Hyderabad","Pune","Chennai"],NC),
 "prime":r.binomial(1,.35,NC)})
w=r.gamma(.7,1,NC)*(1+customers.prime); w/=w.sum()
fav=r.choice(list(cats),NC)
cid=r.choice(customers.customer_id,NO,p=w)
days=pd.date_range("2025-01-01","2026-06-30")
dw=np.where(days.month.isin([10,11]),1.8,1.0)*np.where(days.dayofweek>=5,1.3,1.0); dw=dw/dw.sum()
by={c:products.product_id[products.category==c].values for c in cats}
pid=[r.choice(by[fav[c-1]]) if r.random()<.6 else r.integers(1,NP+1) for c in cid]
o=pd.DataFrame({"order_id":np.arange(1,NO+1),"customer_id":cid,"product_id":pid,
 "order_date":r.choice(days,NO,p=dw),"quantity":r.choice([1,2,3],NO,p=[.8,.15,.05]),
 "discount_pct":r.choice([0,5,10,20,30],NO),"delivery_days":r.integers(1,10,NO),
 "payment":r.choice(["UPI","Card","COD","NetBanking"],NO,p=[.4,.3,.25,.05])})
o=o.merge(products,on="product_id").sort_values("order_id")
o["amount"]=(o.price*o.quantity*(1-o.discount_pct/100)).round(2)
z=-3.2+.22*o.delivery_days+1.0*(o.payment=="COD")+.9*(o.category=="Fashion")
o["returned"]=r.binomial(1,1/(1+np.exp(-z)))
o=o.drop(columns=["category","price"])
pos=["great product, loved it","good quality and fast delivery","value for money","works perfectly"]
neg=["poor quality, very disappointed","arrived damaged","stopped working, waste of money","size did not fit, returned"]
mix=["okay for the price","average, nothing special"]
s=o.sample(5000,random_state=1)
rating=[int(r.choice([1,2,3],p=[.4,.4,.2])) if x else int(r.choice([3,4,5],p=[.15,.35,.5])) for x in s.returned]
text=[r.choice(neg if k<=2 else pos if k>=4 else mix) for k in rating]
reviews=pd.DataFrame({"order_id":s.order_id,"rating":rating,"review_text":text})
for n,d in [("customers",customers),("products",products),("orders",o),("reviews",reviews)]:
    d.to_csv(f"data/{n}.csv",index=False); print(n,d.shape); print(d.head(5).to_string(index=False))
