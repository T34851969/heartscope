"""Generate the written report and supporting figures from saved run outputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import mannwhitneyu
import markdown
from src.data import ROOT,FEATURES,NUMERIC,LABELS,CHOICES,display_data
from src.charts import CATALOG,rate_table

DOCS=ROOT/"docs"
FIG=ROOT/"reports/figures"

def mdtable(headers,rows):
    return "| "+" | ".join(headers)+" |\n|"+"|".join(["---"]*len(headers))+"|\n"+"\n".join("| "+" | ".join(map(str,row))+" |" for row in rows)

def figures(df,r,imp):
    font_path=Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font_path)).get_name()
    else:plt.rcParams["font.sans-serif"]=["Noto Sans CJK SC","DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.titleweight":"bold","axes.labelcolor":"#284457","text.color":"#142D42"})
    teal,coral="#087F8C","#DE735D"
    def save(fig,name):
        fig.tight_layout(pad=2)
        fig.savefig(FIG/f"{name}.png",dpi=170,bbox_inches="tight")
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6))
    for target,label,color in [(0,"阴性",teal),(1,"阳性",coral)]:
        ax.hist(df.loc[df.target==target,"age"],bins=np.arange(25,85,5),alpha=.7,label=label,color=color)
    ax.set(xlabel="年龄（岁）",ylabel="样本数",title="年龄与诊断标签分布");ax.legend();save(fig,"age_distribution")
    g=rate_table(df,"胸痛类型")
    fig,ax=plt.subplots(figsize=(9,4.6));ax.bar(g["胸痛类型"],g["mean"]*100,color=teal)
    for i,row in g.iterrows():ax.text(i,row["mean"]*100+2,f"n={row['count']}",ha="center")
    ax.set(ylim=(0,100),ylabel="阳性占比（%）",title="胸痛类型与样本阳性占比");save(fig,"chest_pain")
    fig,ax=plt.subplots(figsize=(9,4.6))
    names=[v["name"] for v in r["models"].values()]
    ax.bar(names,[v["cv_auc_mean"] for v in r["models"].values()],yerr=[v["cv_auc_std"] for v in r["models"].values()],color=["#ACBAC4",teal,"#5476AD",coral],capsize=5)
    ax.set(ylim=(0,1),ylabel="ROC-AUC",title="训练集 5 折交叉验证（均值 ± 标准差）");save(fig,"cv_comparison")
    fig,ax=plt.subplots(figsize=(9,4.8))
    for key,v in r["models"].items():
        c=r["curves"][key];ax.plot(c["fpr"],c["tpr"],label=f"{v['name']}  AUC={v['test']['roc_auc']:.3f}")
    ax.plot([0,1],[0,1],"--",color="#999");ax.legend(loc="lower right")
    ax.set(xlabel="假阳性率",ylabel="真阳性率",title="独立测试集 ROC 曲线",xlim=(0,1),ylim=(0,1.02));save(fig,"roc")
    key=r["selected_model"];m=r["models"][key];cm=np.array(m["test"]["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(6,4.6));ax.imshow(cm,cmap="GnBu")
    for (i,j),value in np.ndenumerate(cm):ax.text(j,i,str(value),ha="center",va="center",fontsize=26,color="#102F43")
    ax.set(xticks=[0,1],xticklabels=["预测阴性","预测阳性"],yticks=[0,1],yticklabels=["实际阴性","实际阳性"],title="极端随机树混淆矩阵（阈值 0.50）");save(fig,"confusion_matrix")
    fig,ax=plt.subplots(figsize=(9,5.5));i=imp.sort_values("importance")
    ax.barh(i.feature.map(LABELS),i.importance,xerr=i["std"],color=teal,error_kw={"ecolor":"#8CA5B1","capsize":2})
    ax.axvline(0,color="#AAA",linewidth=.8);ax.set(xlabel="打乱特征后 ROC-AUC 的下降",title="测试集置换重要性（30 次重复）");save(fig,"importance")
    fig,ax=plt.subplots(figsize=(9,4.8))
    for key,v in r["models"].items():
        c=r["curves"][key];ax.plot(c["recall"],c["precision"],label=v["name"])
    ax.axhline(r["test_positive"]/r["test_n"],color="#AAA",linestyle="--");ax.legend()
    ax.set(xlabel="召回率",ylabel="精确率",title="独立测试集 Precision–Recall 曲线",xlim=(0,1),ylim=(0,1.02));save(fig,"pr")
    key=r["selected_model"];c=r["curves"][key]
    fig,ax=plt.subplots(figsize=(7,4.8));ax.plot(c["calibration_predicted"],c["calibration_observed"],"o-",color=teal,label="极端随机树")
    ax.plot([0,1],[0,1],"--",color="#AAA",label="理想校准");ax.legend()
    ax.set(xlabel="分箱平均预测分数",ylabel="分箱实际阳性占比",title="校准诊断（5 个等频分箱）",xlim=(0,1),ylim=(0,1));save(fig,"calibration")

def main():
    DOCS.mkdir(exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    r=json.loads((ROOT/"reports/results.json").read_text(encoding="utf-8"))
    source=json.loads((ROOT/"data/source_manifest.json").read_text(encoding="utf-8"))
    df=display_data(pd.read_csv(ROOT/"data/processed/heart_clean.csv"))
    imp=pd.read_csv(ROOT/"reports/feature_importance.csv")
    figures(df,r,imp)
    selected=r["models"][r["selected_model"]];m=selected["test"];ci=selected["test_auc_ci95"]
    stats=[]
    for c in NUMERIC:
        a=df.loc[df.target==0,c];b=df.loc[df.target==1,c]
        _,p=mannwhitneyu(a,b,alternative="two-sided")
        stats.append({"feature":c,"negative_median":float(a.median()),"positive_median":float(b.median()),"p":float(p)})
    order=np.argsort([s["p"] for s in stats]);last=0
    for rank,idx in enumerate(order):
        last=max(last,min(1,(len(stats)-rank)*stats[idx]["p"]))
        stats[idx]["p_holm"]=last
    pd.DataFrame(stats).to_csv(ROOT/"reports/association_tests.csv",index=False)
    chart_table=mdtable(["编号","图表","形式","所属页面"],CATALOG)
    model_table=mdtable(["模型","训练 CV AUC ± SD","测试 AUC","准确率","精确率","召回率","F1","Brier"],[
        [v["name"],f"{v['cv_auc_mean']:.3f} ± {v['cv_auc_std']:.3f}",f"{v['test']['roc_auc']:.3f}",f"{v['test']['accuracy']:.3f}",f"{v['test']['precision']:.3f}",f"{v['test']['recall']:.3f}",f"{v['test']['f1']:.3f}",f"{v['test']['brier']:.3f}"] for v in r["models"].values()])
    fields=mdtable(["字段","含义与单位","编码 / 处理"],[
        [c,LABELS[c]+{"age":"（岁）","trestbps":"（mmHg）","chol":"（mg/dL）","thalach":"（次/分）","oldpeak":"（原数据数值）"}.get(c,""),"；".join(f"{k}：{v}" for k,v in CHOICES[c].items()) if c in CHOICES else "连续变量，中位数填补、标准化"] for c in FEATURES])
    source_doc=f'''# 数据来源说明

## 1. 数据集与获取方式

项目：HeartScope 心血管疾病风险分析与预测可视化系统。

- 数据集：UCI Heart Disease，选择 processed Cleveland 子集。
- 官方页面：{source['landing_page']}
- 官方原始压缩包：{source['download_url']}
- DOI：{source['doi']}
- 本项目获取记录：{source['accessed_at']}。
- 授权：CC BY 4.0，许可链接 {source['license_url']}。已核对 UCI 当前页面许可说明。
- 数据署名：Andras Janosi、William Steinbrunn、Matthias Pfisterer、Robert Detrano。Cleveland 数据对应 Robert Detrano。按原始说明保留全部贡献者署名。
- 标准引用：Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.

数据由官方 ZIP 下载获得，未伪造记录，未使用合成数据，也未以本地生成数据冒充爬取结果。压缩包包含四个中心，本项目只使用 Cleveland 的 303 条记录，其余中心没有参与训练与评价。数据集是历史研究资料，获取日期不是患者采集日期。

课程 PDF 第 1 页允许网络爬取或选用公开数据集。PDF 第 2 页给出的天池心血管疾病数据集是参考来源，本项目实际使用 UCI，二者没有混用。

## 2. 原始文件与校验

{mdtable(['文件','字节数','SHA-256'],[[name,meta['bytes'],meta['sha256']] for name,meta in source['files'].items()])}

完整来源清单位于 `data/source_manifest.json`。运行 `python scripts/download_data.py` 可从现有原始 ZIP 重新提取选定数据与说明；删除本项目原始 ZIP 后再次运行可重新下载官方版本。

## 3. 字段与标签

原始数据无表头，14 列，其中 13 个特征与 1 个诊断标签。问号 `?` 表示缺失。`num=0` 作为阴性，`num=1/2/3/4` 合并为阳性。预测目标是数据记录中的诊断状态，没有随访时间，不能解释为未来十年心血管事件风险。

{fields}

附加字段 `record_id` 是原始文件行号，不是患者身份信息；`target` 是二分类标签；展示用年龄组及中文标签不进入模型。保留 `num` 只用于溯源，既不作为输入也不作为特征工程材料。

## 4. 清洗记录

303 条记录，无完全重复行。共 6 个缺失单元格，涉及 6 条记录：ca 缺失 4 个、thal 缺失 2 个。保留所有记录，清洗后 CSV 仍保留缺失值。训练管线在各自训练折上学习填补值，分类字段以众数填补，连续字段以中位数填补。极端观测值通过范围校验后保留，不根据是否符合预期结论删除记录。

## 5. 使用边界

原始样本是历史就诊人群，且只有单一中心。阳性占比不能估计普通人群患病率。性别、年龄及检查方式会影响样本组成。ca、thal 等特征涉及专门检查，模型定位为教学演示，不能替代医生判断或面向大众自测。
'''
    (DOCS/"数据来源说明.md").write_text(source_doc,encoding="utf-8")
    report=f'''# HeartScope：心血管疾病风险分析与预测可视化系统

《数据可视化技术》课程项目报告 · 2026 年 11 月

## 摘要

本项目选择医疗健康数据分析与应用方向，面向课程学习者构建可解释、可复现的心脏病诊断状态分析系统。使用 UCI Heart Disease 的 Cleveland 子集，包含 303 条记录、13 个预测特征。项目完成需求分析、产品设计、真实数据获取、清洗与编码、分类模型比较、20 张交互图表以及单条和批量预测实验。

以固定随机种子分层划分 227 条训练数据与 76 条测试数据，只用训练集五折交叉验证选择模型。最终选定极端随机树，其训练集 CV AUC 为 {selected['cv_auc_mean']:.3f}，独立测试 AUC 为 {m['roc_auc']:.3f}，准确率 {m['accuracy']:.1%}，召回率 {m['recall']:.1%}。模型识别的是已有诊断标签，评分不代表未来发病概率，结论仅适用于本次历史样本分析。

关键词：数据可视化；心脏病分类；Streamlit；极端随机树；可复现分析

## 1. 需求分析

### 1.1 问题与用户

原始医疗表格包含不同量纲和类别编码，直接阅读难以看出样本构成、特征关联及模型误判。课程学习者需要同时理解数据质量、统计差异和分类算法的工作结果；评阅者需要核对图表、程序、数据来源及报告是否相互一致。

系统围绕四个问题展开：样本由哪些群体构成；哪些特征与诊断标签有关联；不同模型在未参与训练的数据上表现如何；调整输入或分类阈值时，输出会怎样变化。系统不提供诊疗建议，不将预测标签描述为医学诊断。

### 1.2 功能需求与验收

{mdtable(['功能','实现','验收方式'],[
['数据浏览','样本数、阳性占比、年龄、缺失记录及明细','与清洗 CSV 逐项核对'],
['条件探索','年龄区间与性别筛选，图表联动，空结果提示','筛选后样本与导出 CSV 一致'],
['关联分析','分组占比、分布、散点与相关热力图','至少 10 张有意义的图表，本项目 20 张'],
['模型比较','基线、逻辑回归、随机森林与极端随机树','固定训练/测试拆分，保存评分明细'],
['模型评价','ROC、PR、混淆矩阵、校准和阈值曲线','由同一测试集重新计算指标'],
['预测实验','13 个特征的单条表单、批量 CSV 与结果下载','校验字段、类别、缺失和数值范围'],
['复现与提交','来源说明、代码、模型、报告及 PPT','按 README 启动和重新训练']])}

### 1.3 非功能需求

优先保证数据和指标可追溯、核心演示不依赖互联网、无外部 API 密钥要求、输入异常能够给出中文提示。依赖版本在 requirements-lock.txt 中固定，模型文件保存 SHA-256。运行环境为 Python 3.12。项目接入可选学校大模型分析助手。数据分析与预测继续支持离线运行，学校 AI 解读需校园网/VPN 及学校 API Key。

## 2. 产品设计与系统架构

采用六页工作台：样本总览、关联探索、模型评估、预测实验、AI 分析助手、项目说明。左侧为页面导航与探索筛选，主区域展示图表、解释及结果。样本筛选只影响前两页，模型评估始终使用固定测试集，以避免随意筛选造成评价口径变化。

技术方案为 Python + Pandas + scikit-learn + Plotly + Streamlit。获取脚本保留原始 ZIP 和说明，数据模块负责字段契约，训练脚本保存拆分、模型和指标，图表模块统一图形构造，前端读取离线产物完成交互。报告脚本读取相同结果生成图文材料，避免人工抄写指标。

数据流：官方原始文件 → 字段校验与标签映射 → 固定分层拆分 → 训练折内预处理与模型比较 → 独立测试 → 保存模型与指标 → 可视化与预测实验。

程序职责包括 `src/data.py` 数据契约、`src/charts.py` 图表、`scripts/train.py` 训练、`app.py` 系统入口。原始文件、处理后 CSV、模型和报告产物分目录保存。离线系统可直接使用随项目提供的产物，不必联网下载或重新训练。

## 3. 数据采集与处理

### 3.1 真实数据来源

数据来自 [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)，DOI 为 [10.24432/C52P4X](https://doi.org/10.24432/C52P4X)，许可为 CC BY 4.0。贡献者为 Andras Janosi、William Steinbrunn、Matthias Pfisterer 与 Robert Detrano。选取官方 ZIP 中的 processed.cleveland.data，不混入其他中心。详细链接、哈希和字段编码见《数据来源说明》。

### 3.2 数据质量与清洗

原始及最终记录数均为 303，无完全重复行。阳性 139 条、阴性 164 条，阳性占比 {df.target.mean():.1%}。年龄为 29–77 岁。6 个缺失单元格分布于 ca（4 个）与 thal（2 个），共涉及 6 条记录。

将问号转换为缺失值，所有特征进行数值和类别范围校验。对没有证据说明错误的极端值予以保留，例如较高胆固醇观测，不因其偏离均值直接删除。数据没有患者时间顺序，不生成虚构时间趋势。

保留缺失值到拆分之后，填补步骤装入 Pipeline。每次交叉验证仅使用对应训练折学习填补参数，最终模型在 227 条训练数据上拟合。连续变量中位数填补后标准化，类别变量众数填补后独热编码。类别集合来自公开字段定义，不由测试标签决定。最终预测输入严格限制为 13 个特征。

### 3.3 指标构造

将原始诊断 `num>0` 映射为 target=1，其余为 0。探索阶段构造年龄分组 <40、40–49、50–59、60–69、≥70，并计算各组样本量、阳性数和阳性占比。年龄组占比采用 Wilson 95% 区间表达小样本不确定性。分组和中文展示列只用于图表，未作为模型输入。

## 4. 探索性分析

![年龄分布](../reports/figures/age_distribution.png)

图 1：全样本年龄分布。不同诊断组的年龄分布存在重叠，单个年龄值不足以确定诊断。该图展示历史就诊样本，不能外推到普通人群。

![胸痛类型](../reports/figures/chest_pain.png)

图 2：胸痛类型与样本阳性占比，标注各组样本量。类别含义沿用数据原始定义，“无症状”对应 cp=4。分组差异只说明观察性关联，不能推断原因。

对 5 个连续变量进行双侧 Mann–Whitney U 检验，比较阴性和阳性组分布，并使用 Holm 法校正这 5 次检验的 p 值。检验只作全样本描述性探索，不参与特征筛选、模型选择或超参数调整。

{mdtable(['变量','阴性组中位数','阳性组中位数','原始 p','Holm 校正 p'],[[LABELS[s['feature']],f"{s['negative_median']:.1f}",f"{s['positive_median']:.1f}",f"{s['p']:.4g}",f"{s['p_holm']:.4g}"] for s in stats])}

显著性检验没有调整年龄、性别或其他混杂因素。小 p 值不代表因果作用或预测价值大；未显著也不说明该指标在医学上不重要。连续特征相关性采用 Spearman 系数，避免把类别编码误当连续量。

## 5. 模型构建与评价设计

### 5.1 训练与测试划分

采用 random_state=42、test_size=0.25 的分层随机拆分。训练集 227 条，其中阳性 104 条；测试集 76 条，其中阳性 35 条。原始记录号及拆分结果存入 data/processed/split.csv，两个集合不重叠。预处理与建模封装为 Pipeline，防止先填补、标准化全体数据再拆分造成信息泄漏。

### 5.2 候选模型

- 先验基线：只输出训练集阳性先验，作为无特征预测的参照。
- 逻辑回归：C=1.0，max_iter=2000。提供线性分类基准。
- 随机森林：300 棵树，max_depth=5，min_samples_leaf=3。
- 极端随机树：300 棵树，max_depth=6，min_samples_leaf=3。

以上参数在本次实验中固定，不在测试集上进行搜索。训练集采用 StratifiedKFold，5 折、shuffle=True、random_state=42。按训练集平均 ROC-AUC 最高者选择最终模型。虽然不同模型的测试 AUC 排序可能不同，仍遵守预先确定的选择规则。

逻辑回归将编码后的线性组合经 sigmoid 映射为阳性类别评分；树集成对多棵树的分类概率进行平均。类别编码采用独热表示，避免把胸痛类型等类别编号解释成线性递增关系。

### 5.3 指标定义

ROC-AUC 衡量排序区分能力，不依赖单一分类阈值。精确率=TP/(TP+FP)，召回率=TP/(TP+FN)，F1 为精确率和召回率的调和平均，准确率=(TP+TN)/N。AP 汇总精确率–召回率表现。Brier 为预测分数与真实二元标签的均方误差，越低越好。基准分类阈值固定 0.50。

## 6. 实验结果与解释

{model_table}

![交叉验证](../reports/figures/cv_comparison.png)

图 3：训练集交叉验证均值和折间标准差。极端随机树的 CV AUC 为 {selected['cv_auc_mean']:.3f} ± {selected['cv_auc_std']:.3f}，据此选为演示模型。候选模型差距较小，不能声称存在稳定统计优势。

![ROC 曲线](../reports/figures/roc.png)

图 4：所有模型使用相同独立测试集。最终模型 AUC 为 {m['roc_auc']:.3f}，对测试记录进行 1000 次有放回 bootstrap 得到的百分位 95% 区间为 [{ci[0]:.3f}, {ci[1]:.3f}]。区间以已训练模型为条件，不包含重新训练或中心间差异带来的全部不确定性。

![PR 曲线](../reports/figures/pr.png)

图 5：PR 曲线及测试集阳性占比参照线。极端随机树 AP 为 {m['average_precision']:.3f}。

![混淆矩阵](../reports/figures/confusion_matrix.png)

图 6：固定阈值 0.50 时，TN=34、FP=7、FN=2、TP=33。76 条记录中正确分类 67 条，准确率 {m['accuracy']:.1%}，精确率 {m['precision']:.1%}，召回率 {m['recall']:.1%}。提高召回率通常会付出更多假阳性的代价，因此系统提供阈值交互。测试集阈值曲线只用于教学演示，不据其重新选定“最优”阈值。

![校准诊断](../reports/figures/calibration.png)

图 7：5 个等频分箱的校准诊断，Brier={m['brier']:.3f}。模型没有另行训练概率校准器，小规模校准图也不足以验证个体风险概率的可靠性。

![特征重要性](../reports/figures/importance.png)

图 8：最终模型的测试集置换重要性，30 次重复。ca、cp、thal 的平均 AUC 下降较大，表明显影血管数、胸痛类型、铊负荷试验对该模型的排序贡献较多。负的重要性可以来自抽样波动。该分析是事后解释，未据其删除字段或重新选模；特征重要性不能作为临床因果证据。

## 7. 可视化系统与交互实现

系统实际提供以下 20 张图表，覆盖总体构成、分布、关联和模型评价。数量指有数据支撑的图表实例，不包含顶部统计卡片。

{chart_table}

Plotly 支持悬停查询、图例开关、缩放与 PNG 导出。年龄和性别筛选联动样本图表及 CSV 导出。模型页支持切换模型和调整阈值，混淆矩阵、精确率、召回率及 F1 随之更新。ROC、PR 与 CV 比较始终展示同一组候选模型，置换重要性固定展示最终模型，并在页面上明确标注。

预测页提供全部 13 个特征的表单，展示阳性类别评分与阈值分类结果，支持下载。批量 CSV 最多 10000 行，检查列名、类型、编码、范围及缺失约束，仅 ca、thal 允许缺失。额外列不会进入模型。缺少字段、非法类别、无穷值、空表或错误格式会显示提示；超出训练观测范围但仍在演示允许范围的输入会显示外推提示。

![系统总览](../reports/screenshots/overview.png)

图 9：系统运行截图，显示课程项目工作台与首屏图表。

![模型评价页面](../reports/screenshots/evaluation.png)

图 10：模型评价页面截图。截图取自本项目实际运行的本地系统。

## 7.1 学校大模型 API 分析助手

系统新增可选 AI 页面，支持数据解读、模型结果解释、答辩问答和自定义问题。依据学校 API 文档适配 DeepSeek-V4-Pro（默认）、GLM-5.1 和 Qwen3-32B。前两者使用学校 /v1/chat/completions 路径，Qwen 使用文档指定的 /v1/models/qwen3-32b 路径，分别处理模型专用参数。密钥通过本机文件引用、环境变量或页面密码框提供，不包含在源码与提交包中。公网 DeepSeek 作为独立选项保留，学校密钥不会自动用于公网请求。切换服务或模型会清空历史对话。

助手从 results.json 与特征重要性表构造来源、质量、模型指标、系统能力和局限等汇总证据，使用 D1、D2、M1、I1、S1、L1 编号引导可核查回答。自动发送内容不包含逐条病例或预测上传文件，每次附带最近 4 轮问答。页面支持连接测试、证据预览、连续追问、清空会话及 Markdown 导出。该功能属于固定证据上下文增强，不声称完成向量检索 RAG。

程序处理无密钥、认证失败、余额不足、限流、超时和不兼容返回等情况。API 失败不影响本地分类模型。大模型输出是辅助解释，真实数值仍以本地计算结果为准。学校服务需校园网/VPN，接入、接口依据与验证步骤见 学校大模型接入说明.md。

## 8. 测试与复现

自动化测试涵盖原始文件哈希、标签映射、训练/测试互斥、填补参数仅由训练集决定、保存模型预测与报告指标一致、错误输入拒绝以及 20 张图表完整构建。Streamlit 页面检查覆盖六个页面、阈值变更、单条预测及空筛选。API 模块使用模拟响应验证三种学校模型的接口格式、错误处理、凭证隔离与问答流程。2026-11-25 已尝试真实学校 API，但本机域名解析失败，请求未到达鉴权阶段；用户确认需校园网/VPN，真实回答效果待连接后验证。实际测试记录保存在 reports/validation.txt，浏览器截图位于 reports/screenshots。

建议使用 Python 3.12，按 README 安装锁定依赖。原始数据和训练产物均已随项目提供。重新运行 `python scripts/train.py` 可生成模型与结果，`python scripts/build_report.py` 可重新生成报告与静态分析图，`streamlit run app.py` 启动交互系统。模型为本项目本地生成的 joblib 文件，应用校验其哈希后读取。

## 9. 局限与改进

第一，303 条单中心历史记录无法覆盖当前不同地区与人群，测试集也只有 76 条，性能可能受拆分影响。第二，数据没有时间维度和随访信息，无法估计未来发病率。第三，部分特征需要专门检查，不能直接推广到大众筛查。第四，观察性分析存在混杂，统计关联不能解释因果。第五，没有外部验证与独立校准，分类得分不具备临床决策资格。

后续可在确认数据许可及字段兼容后开展跨中心外部验证，增加重复交叉验证和亚组误差评估，使用独立验证集设定阈值与校准模型。已接入的学校大模型助手用于解释指标和准备答辩，使用带证据编号的项目汇总数据。后续可增加经过验证的知识检索，不让语言模型替代实际预测计算。

## 10. 结论

本项目完成从需求、数据来源、清洗、建模到交互展示与文档的可复现流程。20 张图表解释了样本组成、特征关联和模型表现。极端随机树在本次训练 CV 选择规则下被选中，并在独立测试集获得 AUC {m['roc_auc']:.3f}。项目的主要价值是以一致的数据与评价口径支持课程分析和演示，其结论限于本次研究样本。

## 参考资料

1. 《数据可视化技术》课程项目作业内容和要求，用户提供的 4 页 PDF，特别是第 1 页研究内容与第 4 页提交要求。
2. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.
3. UCI 原始字段说明，data/raw/heart-disease.names，包含作者、标签及字段编码。
4. scikit-learn 文档，https://scikit-learn.org/stable/ ，用于 Pipeline、分层交叉验证和模型评估实现。
5. Streamlit 文档，https://docs.streamlit.io/ ，用于界面与交互开发。
6. Plotly Python 文档，https://plotly.com/python/ ，用于交互图表开发。

PDF 中的作品案例用于了解选题和呈现方向，本项目未复制案例代码，也未将未访问的案例内容作为实证依据。
'''
    (DOCS/"项目报告.md").write_text(report,encoding="utf-8")
    css='''body{font-family:"Microsoft YaHei",sans-serif;color:#203b4e;background:#eef3f6;margin:0;line-height:1.85}main{max-width:1000px;margin:40px auto;padding:56px 66px;background:white;box-shadow:0 10px 45px #19374b0c}h1{font-size:32px;color:#102f43;line-height:1.5;border-bottom:4px solid #087f8c;padding-bottom:24px}h2{margin-top:42px;color:#087f8c}h3{color:#284457}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0;display:block;overflow:auto}th{background:#e9f2f4}th,td{padding:9px 12px;border:1px solid #dce7ed;text-align:left}img{max-width:100%;display:block;margin:22px auto}a{color:#087f8c}code{background:#eef3f6;padding:2px 5px;overflow-wrap:anywhere}p,li{overflow-wrap:anywhere}@media print{body{background:white}main{margin:0;padding:0;box-shadow:none}h2,h3{break-after:avoid}img,tr{break-inside:avoid}}'''
    for name in ["项目报告","数据来源说明"]:
        raw=(DOCS/f"{name}.md").read_text(encoding="utf-8")
        rendered=markdown.markdown(raw,extensions=["tables","fenced_code"])
        (DOCS/f"{name}.html").write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{name} · HeartScope</title><style>{css}</style><main>{rendered}</main></html>',encoding="utf-8")
    # Small data payload for editable presentation charts, all computed from this run.
    a=rate_table(df,"年龄组");b=rate_table(df,"胸痛类型")
    presentation={"results":r,"age_groups":a.assign(年龄组=a["年龄组"].astype(str)).to_dict(orient="records"),"chest_pain":b.to_dict(orient="records"),"importance":imp.assign(label=imp.feature.map(LABELS)).to_dict(orient="records"),"statistics":stats}
    (ROOT/"reports/presentation_data.json").write_text(json.dumps(presentation,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Report, HTML, eight figures, association tests and presentation data generated.")

if __name__=="__main__":main()
