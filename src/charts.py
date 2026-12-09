"""Twenty traceable chart definitions. All plots use actual sample/model data."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from src.data import FEATURES, NUMERIC, LABELS

TEAL, CORAL, BLUE = "#087F8C", "#DE735D", "#5476AD"
COLORS = {"阴性": TEAL, "阳性": CORAL}
CATALOG = [
    (1, "诊断标签构成", "环形图", "样本总览"), (2, "年龄分布", "直方图", "样本总览"),
    (3, "性别与诊断分布", "分组柱状图", "样本总览"), (4, "字段缺失情况", "条形图", "样本总览"),
    (5, "年龄组阳性占比", "带误差线柱状图", "关联探索"), (6, "胸痛类型与阳性占比", "柱状图", "关联探索"),
    (7, "静息血压分布", "箱线图", "关联探索"), (8, "胆固醇分布", "小提琴图", "关联探索"),
    (9, "年龄与最大心率", "散点图", "关联探索"), (10, "连续变量相关性", "热力图", "关联探索"),
    (11, "运动心绞痛与诊断", "百分比堆积柱状图", "关联探索"), (12, "铊负荷试验与诊断", "分组柱状图", "关联探索"),
    (13, "训练集交叉验证", "带误差线柱状图", "模型评估"), (14, "ROC 曲线", "折线图", "模型评估"),
    (15, "Precision–Recall 曲线", "折线图", "模型评估"), (16, "混淆矩阵", "热力图", "模型评估"),
    (17, "概率校准", "折线图", "模型评估"), (18, "置换特征重要性", "带误差线条形图", "模型评估"),
    (19, "分类阈值敏感性", "多折线图", "模型评估"), (20, "测试集评分分布", "直方图", "模型评估"),
]

def theme(fig, chart_id, height=340):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=20,r=20,t=55,b=35),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, Arial, sans-serif",size=12,color="#284457"),
        colorway=[TEAL,CORAL,BLUE,"#A287BB"], legend=dict(title=None,orientation="h",y=1.05,yanchor="bottom",x=0),
        hoverlabel=dict(bgcolor="white"), meta={"chart_id":chart_id})
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#E6EDF2",zeroline=False)
    return fig

def rate_table(df, col):
    g = df.groupby(col, observed=True).target.agg(["count","sum","mean"]).reset_index()
    n,p = g["count"],g["mean"]
    # Wilson 95% interval for an observed sample proportion.
    center=(p+1.96**2/(2*n))/(1+1.96**2/n)
    half=1.96*np.sqrt(p*(1-p)/n+1.96**2/(4*n*n))/(1+1.96**2/n)
    g["low"],g["high"] = center-half,center+half
    g["err_plus"],g["err_minus"] = g.high-p,p-g.low
    return g

def overview(df):
    counts=df["诊断标签"].value_counts().rename_axis("诊断标签").reset_index(name="人数")
    f1=px.pie(counts,names="诊断标签",values="人数",hole=.68,color="诊断标签",color_discrete_map=COLORS)
    f1.update_traces(textinfo="label+percent",textposition="outside")
    f2=px.histogram(df,x="age",color="诊断标签",nbins=15,barmode="overlay",opacity=.75,color_discrete_map=COLORS,labels={"age":"年龄（岁）","count":"人数"})
    f2.update_yaxes(title="人数")
    g=df.groupby(["性别","诊断标签"],observed=True).size().reset_index(name="人数")
    f3=px.bar(g,x="性别",y="人数",color="诊断标签",barmode="group",color_discrete_map=COLORS,text_auto=True)
    missing=df[FEATURES].isna().sum().rename_axis("字段").reset_index(name="缺失数")
    missing["字段"]=missing["字段"].map(LABELS)
    f4=px.bar(missing,x="缺失数",y="字段",orientation="h",text_auto=True,color_discrete_sequence=[BLUE])
    f4.update_xaxes(dtick=1)
    return {i:theme(f,i) for i,f in enumerate([f1,f2,f3,f4],1)}

def exploration(df):
    a=rate_table(df,"年龄组")
    a["年龄组"]=a["年龄组"].astype(str)
    f5=px.bar(a,x="年龄组",y="mean",error_y="err_plus",error_y_minus="err_minus",hover_data=["count","sum"],labels={"mean":"阳性占比","count":"样本数","sum":"阳性数"},color_discrete_sequence=[TEAL])
    f5.update_yaxes(tickformat=".0%",range=[0,1])
    b=rate_table(df,"胸痛类型")
    f6=px.bar(b,x="胸痛类型",y="mean",hover_data=["count","sum"],labels={"mean":"阳性占比","count":"样本数","sum":"阳性数"},color_discrete_sequence=[CORAL])
    f6.update_yaxes(tickformat=".0%",range=[0,1])
    f7=px.box(df,x="诊断标签",y="trestbps",color="诊断标签",color_discrete_map=COLORS,points="outliers",labels={"trestbps":"静息收缩压（mmHg）"})
    f8=px.violin(df,x="诊断标签",y="chol",color="诊断标签",box=True,points=False,color_discrete_map=COLORS,labels={"chol":"胆固醇（mg/dL）"})
    f9=px.scatter(df,x="age",y="thalach",color="诊断标签",symbol="性别",opacity=.7,hover_data=["record_id","oldpeak"],color_discrete_map=COLORS,labels={"age":"年龄（岁）","thalach":"最大心率（次/分）","record_id":"记录号"})
    cor=df[NUMERIC].corr(method="spearman").rename(index=LABELS,columns=LABELS)
    f10=px.imshow(cor,text_auto=".2f",color_continuous_scale="Tealrose",zmin=-1,zmax=1,aspect="auto")
    g=df.groupby(["运动诱发心绞痛","诊断标签"],observed=True).size().reset_index(name="人数")
    g["组内占比"]=g["人数"]/g.groupby("运动诱发心绞痛")["人数"].transform("sum")
    f11=px.bar(g,x="运动诱发心绞痛",y="组内占比",color="诊断标签",hover_data=["人数"],color_discrete_map=COLORS)
    f11.update_yaxes(tickformat=".0%",range=[0,1])
    h=df.groupby(["铊负荷试验","诊断标签"],observed=True).size().reset_index(name="人数")
    f12=px.bar(h,x="铊负荷试验",y="人数",color="诊断标签",barmode="group",color_discrete_map=COLORS)
    return {i:theme(f,i) for i,f in enumerate([f5,f6,f7,f8,f9,f10,f11,f12],5)}

def evaluation(result,predictions,importance,model_key,threshold=.5):
    models=result["models"]
    cv=pd.DataFrame([{"模型":v["name"],"AUC":v["cv_auc_mean"],"标准差":v["cv_auc_std"]} for v in models.values()])
    f13=px.bar(cv,x="模型",y="AUC",error_y="标准差",color_discrete_sequence=[TEAL])
    f13.update_yaxes(range=[0,1])
    f14,f15=go.Figure(),go.Figure()
    for key,v in models.items():
        c=result["curves"][key]
        f14.add_trace(go.Scatter(x=c["fpr"],y=c["tpr"],name=f'{v["name"]} {v["test"]["roc_auc"]:.3f}',mode="lines"))
        f15.add_trace(go.Scatter(x=c["recall"],y=c["precision"],name=v["name"],mode="lines"))
    f14.add_shape(type="line",x0=0,x1=1,y0=0,y1=1,line=dict(color="#AAA",dash="dash"))
    f14.update_xaxes(title="假阳性率",range=[0,1]); f14.update_yaxes(title="真阳性率",range=[0,1.02])
    f15.add_hline(y=predictions.target.mean(),line_dash="dash",line_color="#AAA")
    f15.update_xaxes(title="召回率",range=[0,1]); f15.update_yaxes(title="精确率",range=[0,1.02])
    y=predictions.target.to_numpy(); p=predictions[model_key].to_numpy()
    cm=confusion_matrix(y,p>=threshold,labels=[0,1])
    f16=px.imshow(cm,x=["预测阴性","预测阳性"],y=["实际阴性","实际阳性"],text_auto=True,color_continuous_scale="Teal",aspect="auto")
    f16.update_layout(coloraxis_showscale=False)
    c=result["curves"][model_key]
    f17=go.Figure(go.Scatter(x=c["calibration_predicted"],y=c["calibration_observed"],mode="lines+markers",name=models[model_key]["name"]))
    f17.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="理想校准",line=dict(dash="dash",color="#AAA")))
    f17.update_xaxes(title="分箱平均预测分数",range=[0,1]); f17.update_yaxes(title="分箱实际阳性占比",range=[0,1])
    imp=importance.sort_values("importance").copy();imp["特征"]=imp.feature.map(LABELS)
    f18=px.bar(imp,x="importance",y="特征",error_x="std",orientation="h",color_discrete_sequence=[BLUE],labels={"importance":"打乱字段后 AUC 的下降"})
    f19=go.Figure()
    ts=np.linspace(.05,.95,37)
    for label,fn in [("精确率",precision_score),("召回率",recall_score),("F1",f1_score)]:
        f19.add_trace(go.Scatter(x=ts,y=[fn(y,p>=t,zero_division=0) for t in ts],name=label,mode="lines"))
    f19.add_vline(x=threshold,line_dash="dash",line_color="#777")
    f19.update_xaxes(title="分类阈值");f19.update_yaxes(title="指标值",range=[0,1.02])
    d=pd.DataFrame({"评分":p,"诊断标签":pd.Series(y).map({0:"阴性",1:"阳性"})})
    f20=px.histogram(d,x="评分",color="诊断标签",nbins=12,barmode="overlay",opacity=.7,color_discrete_map=COLORS)
    f20.update_xaxes(range=[0,1]);f20.update_yaxes(title="人数")
    return {i:theme(f,i,380) for i,f in enumerate([f13,f14,f15,f16,f17,f18,f19,f20],13)}
