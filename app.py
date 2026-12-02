import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linprog

st.set_page_config(page_title="Transshipment Network Optimizer", page_icon="🚚", layout="wide")
st.title("🚚 Transshipment Network Optimizer")
st.caption("Manufacturing plants → warehouses → retail points | Minimum-cost network flow")

def solve_model(supply, demand, capacity, cpw, cwr, shortage, penalty):
    p,w=cpw.shape; _,r=cwr.shape
    n1=p*w; n2=w*r; ns=r if shortage else 0; nv=n1+n2+ns
    obj=np.r_[cpw.ravel(),cwr.ravel(),np.full(ns,penalty)]
    aub=[]; bub=[]; aeq=[]; beq=[]
    for i in range(p):
        row=np.zeros(nv); row[i*w:(i+1)*w]=1; aub.append(row); bub.append(supply[i])
    for j in range(w):
        row=np.zeros(nv)
        for i in range(p): row[i*w+j]=1
        row[n1+j*r:n1+(j+1)*r]-=1
        aeq.append(row); beq.append(0)
        row2=np.zeros(nv)
        for i in range(p): row2[i*w+j]=1
        aub.append(row2); bub.append(capacity[j])
    for k in range(r):
        row=np.zeros(nv)
        for j in range(w): row[n1+j*r+k]=1
        if shortage: row[n1+n2+k]=1
        aeq.append(row); beq.append(demand[k])
    result=linprog(obj,A_ub=np.array(aub),b_ub=np.array(bub),
                   A_eq=np.array(aeq),b_eq=np.array(beq),
                   bounds=[(0,None)]*nv,method="highs")
    if not result.success: return result,None,None,None
    x=result.x
    return result,x[:n1].reshape(p,w),x[n1:n1+n2].reshape(w,r),x[n1+n2:] if shortage else np.zeros(r)

def names(key,count,prefix):
    old=st.session_state.get(key,[])
    vals=[]
    for i in range(count):
        vals.append(st.text_input(f"{prefix} {i+1}",old[i] if i<len(old) else f"{prefix} {i+1}",key=f"{key}_{i}"))
    st.session_state[key]=vals
    return vals

def resize(old,shape,fill):
    a=np.full(shape,fill,dtype=float)
    if old is not None:
        old=np.asarray(old); rr=min(a.shape[0],old.shape[0]); cc=min(a.shape[1],old.shape[1]) if a.ndim==2 else 0
        if a.ndim==1: a[:min(len(a),len(old))]=old[:min(len(a),len(old))]
        else: a[:rr,:cc]=old[:rr,:cc]
    return a

with st.sidebar:
    st.header("Network configuration")
    P=st.number_input("Manufacturing plants",1,12,3)
    W=st.number_input("Warehouses",1,12,3)
    R=st.number_input("Retail points",1,15,4)
    unit=st.selectbox("Cost unit",["₹","$","€","£","None"])
    unit="" if unit=="None" else unit
    shortage=st.checkbox("Allow unmet demand with penalty",False)
    penalty=st.number_input("Penalty per unmet unit",min_value=0.0,value=1000.0,step=10.0,disabled=not shortage)

P,W,R=int(P),int(W),int(R)
shapes={"supply":(P,),"demand":(R,),"capacity":(W,),"cpw":(P,W),"cwr":(W,R)}
fills={"supply":100.0,"demand":60.0,"capacity":150.0,"cpw":6.0,"cwr":7.0}
for k,sh in shapes.items():
    sk="arr_"+k
    if sk not in st.session_state: st.session_state[sk]=np.full(sh,fills[k]) if len(sh)==1 else np.random.default_rng(len(k)).integers(2,16,sh).astype(float)
    elif st.session_state[sk].shape!=sh: st.session_state[sk]=resize(st.session_state[sk],sh,fills[k])

plants=names("plant_labels",P,"Plant")
whs=names("wh_labels",W,"Warehouse")
retail=names("retail_labels",R,"Retail")

st.subheader("1. Supplies, warehouse capacities and retail demand")
c1,c2,c3=st.columns(3)
with c1:
    sdf=st.data_editor(pd.DataFrame({"Plant":plants,"Supply":st.session_state.arr_supply}),hide_index=True,disabled=["Plant"],use_container_width=True,key="supply_table")
with c2:
    hdf=st.data_editor(pd.DataFrame({"Warehouse":whs,"Throughput capacity":st.session_state.arr_capacity}),hide_index=True,disabled=["Warehouse"],use_container_width=True,key="capacity_table")
with c3:
    ddf=st.data_editor(pd.DataFrame({"Retail point":retail,"Demand":st.session_state.arr_demand}),hide_index=True,disabled=["Retail point"],use_container_width=True,key="demand_table")

st.subheader("2. Unit transportation costs")
st.markdown("**Manufacturing plant → warehouse**")
pwdf=st.data_editor(pd.DataFrame(st.session_state.arr_cpw,index=plants,columns=whs),use_container_width=True,key="pw_costs")
st.markdown("**Warehouse → retail point**")
wrdf=st.data_editor(pd.DataFrame(st.session_state.arr_cwr,index=whs,columns=retail),use_container_width=True,key="wr_costs")
try:
    supply=sdf["Supply"].to_numpy(float); cap=hdf["Throughput capacity"].to_numpy(float); demand=ddf["Demand"].to_numpy(float)
    cpw=pwdf.to_numpy(float); cwr=wrdf.to_numpy(float)
except Exception:
    st.error("All input values must be numeric."); st.stop()
if any(not np.isfinite(a).all() or (a<0).any() for a in [supply,cap,demand,cpw,cwr]):
    st.error("Supplies, capacities, demands and costs must be finite and non-negative."); st.stop()
if supply.sum()<=0 or demand.sum()<=0:
    st.error("Total supply and total demand must be positive."); st.stop()

with st.expander("Mathematical model and assumptions"):
    st.latex(r"\min Z=\sum_{p,w}c^{PW}_{pw}x_{pw}+\sum_{w,r}c^{WR}_{wr}y_{wr}+\sum_r q_ru_r")
    st.latex(r"\sum_wx_{pw}\leq S_p,\quad \sum_px_{pw}=\sum_ry_{wr}")
    st.latex(r"\sum_px_{pw}\leq K_w,\quad \sum_wy_{wr}+u_r=D_r")
    st.latex(r"x_{pw},y_{wr},u_r\geq0")
    st.write("Plant supply and warehouse throughput are upper bounds. Warehouse inbound equals outbound. Demand is met exactly unless shortage is enabled. Flows are continuous and divisible; costs are linear. This version models one product and two route stages.")

if st.button("🚀 Optimize distribution network",type="primary",use_container_width=True):
    result,f1,f2,u=solve_model(supply,demand,cap,cpw,cwr,shortage,float(penalty))
    signature=(P,W,R,tuple(supply),tuple(demand),tuple(cap),tuple(cpw.ravel()),tuple(cwr.ravel()),shortage,float(penalty),tuple(plants),tuple(whs),tuple(retail))
    st.session_state.solution={"result":result,"f1":f1,"f2":f2,"u":u,"signature":signature}
signature=(P,W,R,tuple(supply),tuple(demand),tuple(cap),tuple(cpw.ravel()),tuple(cwr.ravel()),shortage,float(penalty),tuple(plants),tuple(whs),tuple(retail))
if "solution" not in st.session_state:
    st.info("Enter the network data and select Optimize distribution network."); st.stop()
S=st.session_state.solution
if S["signature"]!=signature:
    st.warning("Inputs changed. Optimize again to refresh results."); st.stop()
res=S["result"]
if not res.success:
    st.error(f"Optimization failed: {res.message}")
    st.info("Check total supply, total warehouse capacity and route structure. Enable unmet demand if shortages are allowed.")
    st.stop()
f1,f2,u=S["f1"],S["f2"],S["u"]
used=f1.sum(axis=1); inbound=f1.sum(axis=0); outbound=f2.sum(axis=1); received=f2.sum(axis=0)
c1=float((f1*cpw).sum()); c2=float((f2*cwr).sum()); c3=float((u*penalty).sum()); total=float(res.fun)
st.success("Optimal transshipment plan found.")
m=st.columns(5)
for col,label,value in zip(m,["Minimum total cost","Units shipped","Demand fulfilled","Unmet demand","Warehouses used"],
    [f"{unit}{total:,.2f}",f"{f1.sum():,.2f}",f"{received.sum()/demand.sum()*100:.1f}%",f"{u.sum():,.2f}",int((inbound>1e-7).sum())]):
    col.metric(label,value)

tabs=st.tabs(["Plant → warehouse","Warehouse → retail","Network & Sankey","Cost analytics","Capacity & service","Solver details"])
with tabs[0]:
    st.dataframe(pd.DataFrame(f1,index=plants,columns=whs).style.format("{:,.2f}"),use_container_width=True)
    st.plotly_chart(px.imshow(f1,x=whs,y=plants,text_auto=".2f",color_continuous_scale="Blues",title="Plant-to-warehouse flow heatmap"),use_container_width=True)
    rows=[{"Plant":plants[i],"Warehouse":whs[j],"Flow":f1[i,j]} for i in range(P) for j in range(W) if f1[i,j]>1e-7]
    if rows: st.plotly_chart(px.bar(pd.DataFrame(rows),x="Plant",y="Flow",color="Warehouse",barmode="stack",title="Plant dispatch by warehouse"),use_container_width=True)
with tabs[1]:
    st.dataframe(pd.DataFrame(f2,index=whs,columns=retail).style.format("{:,.2f}"),use_container_width=True)
    st.plotly_chart(px.imshow(f2,x=retail,y=whs,text_auto=".2f",color_continuous_scale="Greens",title="Warehouse-to-retail flow heatmap"),use_container_width=True)
    rows=[{"Warehouse":whs[j],"Retail":retail[k],"Flow":f2[j,k]} for j in range(W) for k in range(R) if f2[j,k]>1e-7]
    if rows: st.plotly_chart(px.bar(pd.DataFrame(rows),x="Retail",y="Flow",color="Warehouse",barmode="stack",title="Retail sourcing by warehouse"),use_container_width=True)
with tabs[2]:
    xs=[0.04]*P+[0.5]*W+[0.96]*R
    ys=list(np.linspace(.08,.92,P))+list(np.linspace(.08,.92,W))+list(np.linspace(.08,.92,R))
    fig=go.Figure(); maxf=max(float(f1.max()),float(f2.max()),1)
    for i in range(P):
        for j in range(W):
            if f1[i,j]>1e-7:
                fig.add_trace(go.Scatter(x=[xs[i],xs[P+j]],y=[ys[i],ys[P+j]],mode="lines",line=dict(width=1+8*f1[i,j]/maxf,color="#4C78A8"),hovertemplate=f"{plants[i]} → {whs[j]}: {f1[i,j]:.2f}<extra></extra>",showlegend=False))
    for j in range(W):
        for k in range(R):
            if f2[j,k]>1e-7:
                fig.add_trace(go.Scatter(x=[xs[P+j],xs[P+W+k]],y=[ys[P+j],ys[P+W+k]],mode="lines",line=dict(width=1+8*f2[j,k]/maxf,color="#F58518"),hovertemplate=f"{whs[j]} → {retail[k]}: {f2[j,k]:.2f}<extra></extra>",showlegend=False))
    labels=plants+whs+retail; colors=["#4C78A8"]*P+["#54A24B"]*W+["#E45756"]*R
    fig.add_trace(go.Scatter(x=xs,y=ys,mode="markers+text",marker=dict(size=24,color=colors),text=labels,textposition="middle right",hovertext=labels,hoverinfo="text",showlegend=False))
    fig.update_layout(title="Optimized network map · line width represents flow",height=600,xaxis_visible=False,yaxis_visible=False,plot_bgcolor="white")
    st.plotly_chart(fig,use_container_width=True)
    src=[]; tgt=[]; val=[]
    for i in range(P):
        for j in range(W):
            if f1[i,j]>1e-7: src.append(i);tgt.append(P+j);val.append(float(f1[i,j]))
    for j in range(W):
        for k in range(R):
            if f2[j,k]>1e-7: src.append(P+j);tgt.append(P+W+k);val.append(float(f2[j,k]))
    if val:
        sk=go.Figure(go.Sankey(node=dict(label=labels,pad=18,thickness=18),link=dict(source=src,target=tgt,value=val)))
        sk.update_layout(title="Shipment flow Sankey diagram",height=500);st.plotly_chart(sk,use_container_width=True)
with tabs[3]:
    parts=pd.DataFrame({"Cost component":["Plant → warehouse","Warehouse → retail","Unmet demand penalty"],"Cost":[c1,c2,c3]})
    st.plotly_chart(px.pie(parts,names="Cost component",values="Cost",title="Objective cost composition"),use_container_width=True)
    st.plotly_chart(px.bar(parts,x="Cost component",y="Cost",text_auto=".2f",title="Cost component comparison"),use_container_width=True)
    a,b=st.columns(2)
    with a: st.plotly_chart(px.imshow(f1*cpw,x=whs,y=plants,text_auto=".2f",title="First-leg cost contribution",color_continuous_scale="Oranges"),use_container_width=True)
    with b: st.plotly_chart(px.imshow(f2*cwr,x=retail,y=whs,text_auto=".2f",title="Second-leg cost contribution",color_continuous_scale="Oranges"),use_container_width=True)
with tabs[4]:
    plant_df=pd.DataFrame({"Plant":plants,"Supply":supply,"Dispatched":used,"Unused":supply-used,"Utilization %":np.divide(used,supply,out=np.zeros_like(used),where=supply>0)*100})
    wh_df=pd.DataFrame({"Warehouse":whs,"Inbound":inbound,"Outbound":outbound,"Capacity":cap,"Unused capacity":cap-inbound,"Utilization %":np.divide(inbound,cap,out=np.zeros_like(inbound),where=cap>0)*100})
    retail_df=pd.DataFrame({"Retail":retail,"Demand":demand,"Received":received,"Unmet":u,"Service level %":np.divide(received,demand,out=np.ones_like(received),where=demand>0)*100})
    st.markdown("**Plant utilization**");st.dataframe(plant_df,use_container_width=True,hide_index=True)
    st.plotly_chart(px.bar(plant_df,x="Plant",y=["Supply","Dispatched"],barmode="group",title="Supply vs dispatch"),use_container_width=True)
    st.markdown("**Warehouse throughput**");st.dataframe(wh_df,use_container_width=True,hide_index=True)
    st.plotly_chart(px.bar(wh_df,x="Warehouse",y=["Capacity","Inbound"],barmode="group",title="Capacity vs inbound flow"),use_container_width=True)
    st.plotly_chart(px.bar(retail_df,x="Retail",y=["Demand","Received","Unmet"],barmode="group",title="Demand fulfillment by retail point"),use_container_width=True)
    st.dataframe(retail_df,use_container_width=True,hide_index=True)
with tabs[5]:
    st.write("Solver: SciPy linprog using HiGHS.")
    st.write("Status:",res.message)
    st.write("Decision variables:",P*W+W*R+(R if shortage else 0))
    st.write("Iterations:",getattr(res,"nit","Not reported"))
    st.write("Optimal objective:",f"{unit}{total:,.2f}")
    st.caption("Very small numerical flows below 1e-7 are hidden in network diagrams.")

st.subheader("Detailed route ledger")
ledger=[]
for i in range(P):
    for j in range(W):
        if f1[i,j]>1e-7: ledger.append({"Stage":"Plant → warehouse","From":plants[i],"To":whs[j],"Flow":f1[i,j],"Unit cost":cpw[i,j],"Extended cost":f1[i,j]*cpw[i,j]})
for j in range(W):
    for k in range(R):
        if f2[j,k]>1e-7: ledger.append({"Stage":"Warehouse → retail","From":whs[j],"To":retail[k],"Flow":f2[j,k],"Unit cost":cwr[j,k],"Extended cost":f2[j,k]*cwr[j,k]})
ledger_df=pd.DataFrame(ledger)
st.dataframe(ledger_df,use_container_width=True,hide_index=True)
summary=pd.DataFrame([{"Plants":P,"Warehouses":W,"Retail points":R,"Total supply":supply.sum(),"Total demand":demand.sum(),"Total cost":total,"First-leg cost":c1,"Second-leg cost":c2,"Unmet demand":u.sum(),"Status":res.message}])
buf=io.BytesIO()
with pd.ExcelWriter(buf,engine="openpyxl") as writer:
    summary.to_excel(writer,sheet_name="Summary",index=False)
    ledger_df.to_excel(writer,sheet_name="Route Ledger",index=False)
    pd.DataFrame(f1,index=plants,columns=whs).to_excel(writer,sheet_name="Plant to Warehouse")
    pd.DataFrame(f2,index=whs,columns=retail).to_excel(writer,sheet_name="Warehouse to Retail")
    plant_df.to_excel(writer,sheet_name="Plant Utilization",index=False)
    wh_df.to_excel(writer,sheet_name="Warehouse Utilization",index=False)
    retail_df.to_excel(writer,sheet_name="Retail Service",index=False)
a,b=st.columns(2)
a.download_button("⬇ Download route ledger CSV",ledger_df.to_csv(index=False).encode("utf-8-sig"),"transshipment_routes.csv","text/csv",use_container_width=True)
b.download_button("⬇ Download full Excel workbook",buf.getvalue(),"transshipment_analysis.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
