"""HeartScope: a reproducible, offline-capable clinical-data course demonstration."""
import json
import hashlib
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src.data import ROOT, FEATURES, NUMERIC, LABELS, CHOICES, BOUNDS, display_data, validate_features
from src.charts import overview, exploration, evaluation, CATALOG
from src.ai_page import render_ai_page

st.set_page_config(page_title="HeartScope · 心血管数据研究", page_icon="🫀", layout="wide")
st.markdown('''<style>
.block-container{padding-top:2rem;padding-bottom:2.5rem;max-width:1480px}
h1,h2,h3{letter-spacing:-.025em} h1{font-size:2.35rem!important}
[data-testid="stMetric"]{background:white;border:1px solid #e4ebef;border-radius:12px;padding:16px 22px}
[data-testid="stMetricLabel"]{color:#667f90}
[data-testid="stMetricValue"]{color:#12384c}
[data-testid="stSidebar"]{border-right:1px solid #e2eaf0}
.hero{background:#102f43;color:#fff;padding:30px 34px;border-radius:16px;margin:0 0 22px}
.hero h1{color:#fff;margin:0 0 8px}.hero p{color:#c5d9e3;margin:0;font-size:15px}
.eyebrow{color:#68d0ca;font-size:12px;letter-spacing:3px;margin-bottom:12px}
.caption{color:#698393;font-size:13px}
</style>''',unsafe_allow_html=True)

@st.cache_data
def load_data():
    df=pd.read_csv(ROOT/"data/processed/heart_clean.csv")
    result=json.loads((ROOT/"reports/results.json").read_text(encoding="utf-8"))
    return display_data(df),result,pd.read_csv(ROOT/"reports/test_predictions.csv"),pd.read_csv(ROOT/"reports/feature_importance.csv")

@st.cache_resource
def load_model():
    path=ROOT/"models/selected_model.joblib"
    expected=json.loads((ROOT/"reports/results.json").read_text(encoding="utf-8"))["model_sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("模型文件校验失败，请重新运行 scripts/train.py。")
    return joblib.load(path)

if not (ROOT/"reports/results.json").exists():
    st.error("尚未生成训练结果。请先运行 python scripts/train.py，再启动系统。")
    st.stop()
df,result,predictions,importance=load_data()
selected=result["selected_model"]
selected_name=result["models"][selected]["name"]

with st.sidebar:
    st.markdown("## 🫀 HeartScope")
    st.caption("心血管疾病风险分析与预测")
    page=st.radio("研究工作台",["样本总览","关联探索","模型评估","预测实验","AI 分析助手","项目说明"],label_visibility="collapsed")
    st.divider()
    st.markdown("**探索范围**")
    ages=st.slider("年龄（岁）",int(df.age.min()),int(df.age.max()),(int(df.age.min()),int(df.age.max())))
    sexes=st.multiselect("性别",["女性","男性"],default=["女性","男性"])
    st.caption("筛选仅作用于样本总览与关联探索。模型评估始终使用固定测试集。")
    st.divider()
    st.caption("UCI Heart Disease · Cleveland\n\n303 条历史记录 · 13 个特征\n\n课程研究演示，不用于临床诊断。")

filtered=df[df.age.between(*ages)&df["性别"].isin(sexes)].copy()
st.markdown('''<div class="hero"><div class="eyebrow">HEARTSCOPE / CLINICAL DATA EXPLORER</div><h1>让数据呈现心脏健康的线索</h1><p>探索样本差异，比较分类模型，并观察阈值如何影响预测结果。</p></div>''',unsafe_allow_html=True)

def show_charts(charts,notes=None):
    entries=list(charts.items())
    for offset in range(0,len(entries),2):
        cols=st.columns(2,gap="large")
        for col,(i,fig) in zip(cols,entries[offset:offset+2]):
            with col:
                st.markdown(f"#### {i:02d}　{CATALOG[i-1][1]}")
                st.plotly_chart(fig,width="stretch",key=f"chart_{i}",config={"displaylogo":False,"toImageButtonOptions":{"format":"png","filename":f"heartscope_{i:02d}","scale":2}})
                if notes and i in notes:st.caption(notes[i])

if page in ("样本总览","关联探索"):
    if filtered.empty:
        st.warning("当前筛选没有记录，请选择至少一种性别或扩大年龄范围。")
        st.stop()
    c=st.columns(4)
    c[0].metric("当前样本数",f"{len(filtered):,}")
    c[1].metric("样本阳性占比",f"{filtered.target.mean():.1%}")
    c[2].metric("年龄中位数",f"{filtered.age.median():.0f} 岁")
    c[3].metric("含缺失值的记录",int(filtered[FEATURES].isna().any(axis=1).sum()))
    st.caption("阳性指原始 num > 0。样本来自就诊人群，阳性占比不能代表一般人群患病率。")
    if page=="样本总览":
        show_charts(overview(filtered),{4:"保留原始缺失值供质量审查。模型填补器仅在训练数据上拟合。"})
        with st.expander("查看与导出当前样本"):
            st.dataframe(filtered[["record_id"]+FEATURES+["num","target"]],hide_index=True,width="stretch")
            st.download_button("下载筛选结果 CSV",filtered[["record_id"]+FEATURES+["num","target"]].to_csv(index=False).encode("utf-8-sig"),"filtered_heart.csv","text/csv")
    else:
        st.markdown("### 特征与诊断标签的关联")
        show_charts(exploration(filtered),{5:"误差线为 Wilson 95% 区间，悬停可见各组样本量。小样本组的不确定性更大。",6:"组间差异是观察性关联，不能推出胸痛类型导致疾病。",10:"Spearman 相关系数仅比较连续变量。类别编码不被当作连续数值。",12:"“缺失”单独展示，避免遗漏两条铊试验记录。"})

elif page=="模型评估":
    st.markdown("### 独立测试集上的模型表现")
    st.caption(f"训练集 {result['train_n']} 条 · 测试集 {result['test_n']} 条 · 随机种子 42 · 分层拆分 · 训练集 5 折交叉验证")
    a,b=st.columns([2,3])
    key=a.selectbox("查看模型",list(result["models"]),index=list(result["models"]).index(selected),format_func=lambda k:result["models"][k]["name"])
    threshold=b.slider("演示分类阈值",.05,.95,.50,.05)
    y=predictions.target;p=predictions[key];label=p>=threshold
    m=st.columns(4)
    m[0].metric("ROC-AUC",f"{result['models'][key]['test']['roc_auc']:.3f}")
    m[1].metric("精确率",f"{precision_score(y,label,zero_division=0):.1%}")
    m[2].metric("召回率",f"{recall_score(y,label):.1%}")
    m[3].metric("F1",f"{f1_score(y,label):.3f}")
    ci=result["models"][key]["test_auc_ci95"]
    st.caption(f"AUC 的 bootstrap 95% 区间：{ci[0]:.3f}–{ci[1]:.3f}。系统部署模型为{selected_name}，依据训练集 CV AUC 选择。阈值调整仅演示取舍，不改变已保存的模型或报告基准。")
    show_charts(evaluation(result,predictions,importance,key,threshold),{13:"误差线为 5 折 AUC 的样本标准差。先验基线帮助判断模型是否学到了有效信号。",15:"虚线为测试集阳性占比。图例中的模型使用相同测试记录。",16:f"当前模型：{result['models'][key]['name']}；当前阈值：{threshold:.2f}。",17:"采用 5 个等频分箱。少量测试样本只能提供初步校准诊断。",18:f"固定展示最终选定的{selected_name}。30 次置换的均值与标准差，仅用于事后解释，不参与特征筛选。",19:"曲线来自测试集，只用于教学观察。正式阈值若要优化，应另用验证集。"})
    with st.expander("完整评估表（固定阈值 0.50）"):
        table=pd.DataFrame([{ "模型":v["name"],"CV AUC":v["cv_auc_mean"],**{k:v["test"][k] for k in ["roc_auc","accuracy","precision","recall","f1","brier"]}} for v in result["models"].values()])
        st.dataframe(table,hide_index=True)
        st.download_button("下载评估表 CSV",table.to_csv(index=False).encode("utf-8-sig"),"evaluation.csv","text/csv")

elif page=="预测实验":
    st.markdown("### 输入特征，观察模型评分")
    st.info("评分表示模型对“已有诊断标签为阳性”的估计，不是未来发病概率。此历史小样本模型仅用于课程实验。")
    st.caption(f"使用 {selected_name}，默认分类阈值 0.50。部分特征来自专门检查，不能作为日常自测工具。")
    tab1,tab2=st.tabs(["单条记录","批量 CSV"])
    with tab1:
        with st.form("prediction_form"):
            columns=st.columns(3)
            inputs={}
            units={"age":"岁","trestbps":"mmHg","chol":"mg/dL","thalach":"次/分","oldpeak":"原始数值"}
            for i,c in enumerate(FEATURES):
                with columns[i%3]:
                    if c in NUMERIC:
                        lo,hi=BOUNDS[c]
                        inputs[c]=st.number_input(f"{LABELS[c]}（{units[c]}）",float(lo),float(hi),float(df[c].median()),step=.1 if c=="oldpeak" else 1.0)
                    else:
                        options=list(CHOICES[c])
                        inputs[c]=st.selectbox(LABELS[c],options,index=options.index(int(df[c].mode().iloc[0])),format_func=lambda v,c=c:f"{CHOICES[c][v]}（{v}）")
            submit=st.form_submit_button("计算模型评分",type="primary",width="stretch")
        if submit:
            x=validate_features(pd.DataFrame([inputs]))
            score=float(load_model().predict_proba(x)[0,1])
            st.metric("阳性类别评分",f"{score:.1%}")
            st.write(f"按 0.50 阈值分类：**{'阳性' if score>=.5 else '阴性'}**。此结果仅说明模型的分类输出。")
            outside=[LABELS[c] for c in NUMERIC if inputs[c]<df[c].min() or inputs[c]>df[c].max()]
            if outside:st.warning("以下字段超出训练样本范围，结果可能不可靠："+"、".join(outside))
            output=x.assign(positive_score=score,predicted_label=int(score>=.5))
            st.download_button("下载本次实验结果",output.to_csv(index=False).encode("utf-8-sig"),"single_prediction.csv","text/csv")
    with tab2:
        st.write("CSV 应包含全部 13 个特征列。ca、thal 可留空，其余字段需填写有效数值。文件仅在本地进程中处理。")
        st.download_button("下载 5 条示例模板",(ROOT/"data/prediction_template.csv").read_bytes(),"prediction_template.csv","text/csv")
        upload=st.file_uploader("上传待预测 CSV",type="csv")
        if upload is not None:
            try:
                batch=pd.read_csv(upload,na_values=["?",""])
                if len(batch)>10000:raise ValueError("单次最多处理 10000 行。")
                x=validate_features(batch)
                extra=set(batch.columns)-set(FEATURES)
                if extra:st.caption("以下额外字段不参与预测："+", ".join(sorted(extra)))
                scores=load_model().predict_proba(x)[:,1]
                output=x.assign(positive_score=scores,predicted_label=(scores>=.5).astype(int))
                st.success(f"已完成 {len(output)} 条记录的预测。")
                outside=pd.Series(False,index=x.index)
                for c in NUMERIC:outside|=~x[c].between(df[c].min(),df[c].max())
                if outside.any():st.warning(f"{int(outside.sum())} 条记录含超出训练范围的数值，请谨慎解释评分。")
                st.dataframe(output,hide_index=True)
                st.download_button("下载批量预测结果",output.to_csv(index=False).encode("utf-8-sig"),"batch_predictions.csv","text/csv")
            except (ValueError,pd.errors.ParserError,UnicodeDecodeError) as e:
                st.error(f"无法预测：{e}")

elif page=="AI 分析助手":
    render_ai_page(result,importance)

else:
    st.markdown("### 关于数据与项目")
    st.markdown("本项目属于《数据可视化技术》医疗健康方向。采用 UCI Heart Disease 的 Cleveland 子集，构建数据探索、模型比较和预测实验系统。原始数据采集于历史就诊人群，目标为已有心脏病诊断状态。")
    st.link_button("UCI 官方数据页面","https://archive.ics.uci.edu/dataset/45/heart+disease")
    st.markdown("**数据署名**：Andras Janosi、William Steinbrunn、Matthias Pfisterer、Robert Detrano。数据许可：CC BY 4.0。DOI：10.24432/C52P4X。")
    st.markdown("**分析边界**：单中心、小样本、历史数据；没有随访时间；没有外部验证；评分尚未进行独立概率校准。图表关联不构成因果结论。")
    st.markdown("**复现设计**：原始数据 SHA-256 校验、分层固定拆分、训练折内填补及编码、训练集选模、独立测试评估。数据分析与预测支持离线演示；可选学校大模型助手通过校园网/VPN 调用 DeepSeek、GLM 或 Qwen API，用汇总证据生成解释。")
    st.markdown("#### 20 张图表目录")
    st.dataframe(pd.DataFrame(CATALOG,columns=["编号","图表","形式","页面"]),hide_index=True,width="stretch")
    st.markdown("#### 字段编码")
    st.dataframe(pd.DataFrame([{"字段":c,"含义":LABELS[c],"编码说明":"；".join(f"{k}={v}" for k,v in CHOICES[c].items()) if c in CHOICES else "连续数值"} for c in FEATURES]),hide_index=True,width="stretch")
    for filename in ["项目报告.md","数据来源说明.md"]:
        path=ROOT/"docs"/filename
        if path.exists():st.download_button(f"下载{filename}",path.read_bytes(),filename,"text/markdown")
