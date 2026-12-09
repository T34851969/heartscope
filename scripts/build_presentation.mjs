// Rebuild within the Codex presentation runtime. Sources remain fully editable.
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const runtime=process.env.HEARTSCOPE_NODE_MODULES || 'C:/Users/Alex/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const skill=process.env.HEARTSCOPE_PRESENTATION_SKILL || 'C:/Users/Alex/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations';
const python=process.env.HEARTSCOPE_RUNTIME_PYTHON || 'C:/Users/Alex/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
process.env.RUNTIME_NODE_MODULES=runtime;
const requireRuntime=createRequire(path.join(runtime,'package.json'));
const {Presentation,PresentationFile}=await import(pathToFileURL(requireRuntime.resolve('@oai/artifact-tool')).href);
const {applyPresentationChartFont,finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const data=JSON.parse(await fs.readFile(path.join(root,'reports/presentation_data.json'),'utf8'));
const r=data.results, best=r.models[r.selected_model], metric=best.test;
const build=path.join(root,'tmp/presentation');
await fs.mkdir(build,{recursive:true});await fs.mkdir(path.join(root,'output'),{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
const FONT='Microsoft YaHei';
const C={ink:'#14354A',teal:'#087F8C',coral:'#DE735D',muted:'#637F91',blue:'#5476AD',bg:'#F5F8FA'};
const fontPolicy={basis:'design',families:[FONT]};
function text(slide,value,x,y,w,h,size=26,color=C.ink,bold=false){
 const s=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 s.text=value;s.text.style={typeface:FONT,fontSize:size,color,bold,autoFit:'none'};return s;
}
function slide(title,subtitle=''){
 const s=p.slides.add();s.background.fill=C.bg;
 text(s,title,65,42,1150,72,42,C.ink,true);
 if(subtitle)text(s,subtitle,68,122,1140,48,22,C.muted);
 text(s,String(p.slides.items.length).padStart(2,'0'),1170,670,50,26,16,C.muted);
 return s;
}
function notes(s,value){s.speakerNotes.textFrame.setText(value+'\n数据来源：UCI Heart Disease，https://doi.org/10.24432/C52P4X。实际计算结果：reports/results.json、reports/presentation_data.json。');}
function body(s,lines,x=70,y=200,w=1130,gap=88){lines.forEach((v,i)=>text(s,v,x,y+i*gap,w,72,28));}
function chart(s,type,config){
 // Six decimals retain more than the displayed precision and fit Excel's numeric format.
 config.series=config.series.map(series=>({...series,values:series.values.map(v=>Number(v.toFixed(6)))}));
 const c=s.charts.add(type,{position:{left:70,top:190,width:1120,height:420},chartFill:'none',plotAreaFill:'none',...config,xAxis:{...config.xAxis,textStyle:{typeface:FONT,fontSize:19,fill:C.muted}},yAxis:{...config.yAxis,textStyle:{typeface:FONT,fontSize:19,fill:C.muted}}});applyPresentationChartFont(c,{fontFamily:FONT});return c;
}
function table(s,values,opts={}){
 const rows=values.length,columns=values[0].length;
 const t=s.tables.add({rows,columns,left:70,top:200,width:1140,height:rows*66,values,...opts});
 t.borders.assign({fill:'#D5E2E9',width:1,style:'solid'});
 for(let i=0;i<rows;i++)for(let j=0;j<columns;j++){
  const c=t.getCell(i,j);c.fill=i===0?C.ink:(i%2?'#FFFFFF':'#EAF1F5');
  c.text.style={typeface:FONT,fontSize:22,color:i===0?'#FFFFFF':C.ink,bold:i===0};
 }
 return t;
}
function footer(s,value){text(s,value,70,625,1110,40,19,C.muted);}
let s=p.slides.add();s.background.fill='#102F43';
text(s,'HeartScope',75,130,1100,85,66,'#6AD0C9',true);
text(s,'心血管疾病风险分析与预测',75,262,1120,85,50,'#FFFFFF',true);
text(s,'数据可视化系统课程项目',79,366,1090,56,30,'#D5E5ED');
text(s,'UCI Cleveland 数据研究   2026 年 11 月',79,580,1090,40,23,'#AECBD9');
notes(s,'开场说明：项目完成真实数据采集、处理、建模、20 张图表及交互预测。这里的风险评分指已有诊断标签的模型估计，不是未来患病概率。');

s=slide('项目问题与使用场景','面向课程学习者和项目评阅者');
body(s,['样本探索：查看人群组成、缺失值及不同特征的分布。','模型比较：在独立测试数据上检查区分能力与误判。','交互实验：改变输入或分类阈值，观察预测结果变化。','研究边界：识别历史诊断标签，服务教学演示。'],70,190,1120,95);
notes(s,'需求来自课程 PDF 第 1 页：需求分析、产品设计、数据采集处理、模型构建、至少 10 张图表和报告。第 4 页明确汇报 PPT 必交，大模型和演示视频可选。');

s=slide('数据来源与诊断标签','公开原始文件、许可说明和 SHA-256 校验均随项目提交');
text(s,'303',76,195,400,100,78,C.teal,true);text(s,'条 Cleveland 历史记录',80,309,470,50,28);
text(s,'13',740,195,400,100,78,C.teal,true);text(s,'个原始预测特征',746,309,450,50,28);
body(s,['UCI Heart Disease，官方 processed.cleveland.data','num = 0 为阴性，num > 0 合并为阳性','阳性 139 条，阴性 164 条，无随访时间字段'],80,408,1120,68);
footer(s,'CC BY 4.0；Janosi、Steinbrunn、Pfisterer、Detrano；DOI: 10.24432/C52P4X');
notes(s,'数据直接从 UCI 官方 ZIP 下载，不采用合成数据。只使用 Cleveland 子集，没有混入其他三个中心。数据页面许可已核对，详见 docs/项目报告.html 附录 A。');

s=slide('数据清洗与特征处理','缺失值保留到拆分之后，预处理只在训练数据上拟合');
table(s,[['处理环节','具体规则'],['质量检查','303 条，无完全重复行，6 个缺失单元格'],['缺失处理','ca 缺失 4 条，thal 缺失 2 条，训练折内众数填补'],['连续特征','年龄、血压、胆固醇、心率、ST 压低标准化'],['类别特征','按 UCI 字段定义进行独热编码'],['防止泄漏','num、target、记录号和中文展示字段不进入模型']],{columnWidths:[260,880],height:390});
notes(s,'数据校验包括数值类型、类别合法性、范围和空标签。极端但合法的观测值保留。Pipeline 中数值填补为中位数，类别填补为众数。所有填补和标准化参数都不使用独立测试数据。');

s=slide('不同年龄组的样本阳性占比','组间差异只表示观察性关联，不能估计普通人群患病率');
chart(s,'bar',{categories:data.age_groups.map(x=>x['年龄组']),series:[{name:'阳性占比',values:data.age_groups.map(x=>x.mean),fill:C.teal,valuesFormatCode:'0.0%'}],hasLegend:false,barOptions:{direction:'column'},yAxis:{min:0,max:1,numberFormatCode:'0%',title:'阳性占比'},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:20}}});
footer(s,'各组样本量：'+data.age_groups.map(x=>`${x['年龄组']} 岁 ${x.count} 条`).join('，'));
notes(s,'分组按 <40、40–49、50–59、60–69、≥70。系统交互图包含 Wilson 95% 区间，悬停显示样本量。本页用于介绍分组构成，高龄组样本较少，不宜过度解释。');

s=slide('训练与评价设计','训练集负责选模，测试集只用于最终评价');
text(s,'227 条训练记录',75,210,620,70,42,C.teal,true);text(s,'76 条测试记录',740,210,470,70,42,C.coral,true);
body(s,['分层随机拆分，随机种子 42，记录号保存以便复现。','训练集进行 5 折分层交叉验证，按平均 ROC-AUC 选模。','预设固定参数，默认分类阈值 0.50。','测试集报告 ROC、PR、混淆矩阵及校准诊断。'],78,330,1120,76);
notes(s,'训练集阳性 104 条，测试集阳性 35 条。训练与测试记录互斥。候选模型的超参数固定，没有在测试集调参。模型选择以后保留训练集拟合版本，不再用全样本重训。');

s=slide('极端随机树的训练 CV AUC 最高','模型选择遵守训练集规则，不根据测试集成绩更换模型');
chart(s,'bar',{categories:Object.values(r.models).map(x=>x.name),series:[{name:'训练 CV AUC',values:Object.values(r.models).map(x=>x.cv_auc_mean),fill:C.teal,valuesFormatCode:'0.000'}],hasLegend:false,barOptions:{direction:'column'},yAxis:{min:0,max:1,title:'ROC-AUC'},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:20}}});
footer(s,`极端随机树 CV AUC = ${best.cv_auc_mean.toFixed(3)}，折间标准差 ${best.cv_auc_std.toFixed(3)}；候选模型差距较小。`);
notes(s,'四个候选包括先验基线、逻辑回归、随机森林、极端随机树。两种树模型都为 300 棵树，最大深度分别 5 和 6，叶节点最小样本数 3。系统与报告提供标准差误差线。');

s=slide('独立测试集上的模型比较','同一组 76 条记录，固定阈值 0.50');
table(s,[['模型','ROC-AUC','准确率','精确率','召回率','F1'],...Object.values(r.models).map(v=>[v.name,v.test.roc_auc.toFixed(3),(v.test.accuracy*100).toFixed(1)+'%',(v.test.precision*100).toFixed(1)+'%',(v.test.recall*100).toFixed(1)+'%',v.test.f1.toFixed(3)])],{columnWidths:[280,172,172,172,172,172],height:340});
footer(s,`选定模型的 AUC bootstrap 95% 区间：${best.test_auc_ci95.map(x=>x.toFixed(3)).join(' 至 ')}。`);
notes(s,'随机森林的测试 AUC 高于极端随机树，但最终模型依然使用训练 CV 选出的极端随机树。bootstrap 重复 1000 次，区间以当前训练完成的模型为条件，不包含全流程重训的不确定性。');

s=slide('测试集误判与阈值取舍','极端随机树在默认阈值下正确分类 67 / 76 条记录');
table(s,[['实际 / 预测','预测阴性','预测阳性'],['实际阴性','34','7'],['实际阳性','2','33']],{left:70,top:215,width:660,height:255,columnWidths:[260,200,200]});
text(s,'94.3%',800,210,390,100,65,C.teal,true);text(s,'召回率',806,320,350,48,30);
text(s,'7 个假阳性\n2 个假阴性',806,407,350,112,29);
footer(s,'降低阈值通常增加召回率，也可能增加假阳性；系统支持交互观察。');
notes(s,'TN=34、FP=7、FN=2、TP=33。准确率 88.2%，精确率 82.5%，召回率 94.3%，F1=0.880。测试阈值曲线仅用于教学，不用其选定新的正式阈值。');

s=slide('哪些字段影响模型排序','对选定模型进行 30 次测试集置换，按 ROC-AUC 的平均下降排序');
const top=data.importance.slice(0,6);
chart(s,'bar',{categories:top.map(x=>x.label),series:[{name:'AUC 平均下降',values:top.map(x=>x.importance),fill:C.blue,valuesFormatCode:'0.000'}],hasLegend:false,barOptions:{direction:'bar'},xAxis:{title:'打乱字段后的 AUC 下降'},dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:20}}});
footer(s,'显影血管数、胸痛类型、铊负荷试验贡献较多；重要性不代表因果作用。');
notes(s,'重要性是事后解释，没有用于模型选择或删减特征。全部 13 个特征和置换标准差见 reports/feature_importance.csv 及系统。部分特征需专门检查，因此不适用于大众自行填表诊断。');

s=slide('交互系统与 20 张图表','样本总览 4 张，关联探索 8 张，模型评估 8 张');
const reportHtml=await fs.readFile(path.join(root,'docs/项目报告.html'),'utf8');
const embedded=reportHtml.match(/<img alt="系统总览" src="data:image\/png;base64,([^"]+)"/);
if(!embedded)throw new Error('项目报告中未找到内嵌的系统总览截图');
const screenshot=Buffer.from(embedded[1],'base64');
s.images.add({blob:screenshot,contentType:'image/png',alt:'HeartScope 实际运行截图',fit:'contain',position:{left:65,top:185,width:760,height:470}});
text(s,'年龄与性别筛选\n\n悬停、缩放和 PNG 导出\n\n样本与指标 CSV 下载\n\n固定测试集口径',855,225,350,380,27);
notes(s,'截图来自本项目实际运行的 Streamlit 系统。图表由 Plotly 构建，统计卡片不计入 20 张图表。模型评价不受侧栏人群筛选影响。现场可演示筛选后图表联动。');

s=slide('预测实验与输入校验','单条表单及批量 CSV 共用同一训练管线');
body(s,['输入全部 13 个特征，ca 与 thal 允许缺失。','校验列名、类别编码、数值范围、空表和非法值。','显示阳性类别评分、默认阈值标签，并可导出结果。','超出训练样本范围时提示外推风险。'],70,190,1120,91);
footer(s,'评分估计当前诊断类别，不是未来发病概率；模型仅用于课程实验。');
notes(s,'批量 CSV 最多 10000 条，在本地处理，不发送到外部服务。提供 5 条示例模板。错误类别或非数值输入被拒绝。预测所用模型与报告选定模型相同，加载前验证模型哈希。');

s=slide('学校大模型 API 分析助手','默认 DeepSeek-V4-Pro，可切换 GLM-5.1 或 Qwen3-32B');
body(s,['读取本机学校密钥，连接校园网/VPN 后测试接口。','数据解读、模型解释、答辩问答及连续追问。','汇总证据带来源编号，问答支持 Markdown 下载。','学校与公网凭证隔离，切换模型时清空对话。'],70,190,1120,92);
footer(s,'接口适配与模拟测试已完成，真实连通待校园网/VPN 环境验证。');
notes(s,'接口依据学校 DeepSeek-V4-Pro_API接口文档_v1.0.pdf 第 4–6 页、GLM-5.1-FP8_API接口文档v1.1.pdf 第 4–6 页、Qwen3-32B接口说明文档v1(1).pdf 第 1–2 页及学生使用包。DeepSeek 与 GLM 使用 https://apiai.sztu.edu.cn/v1/chat/completions，Qwen 使用 /v1/models/qwen3-32b。2026-11-25 实际请求受阻于 DNS 解析，尚未验证鉴权与回答。用户确认需校园网/VPN。密钥通过本机文件引用、环境变量或会话提供，未加入源码和提交包。不自动上传逐条病例或预测输入。实际预测由本地分类模型完成，AI 使用固定证据上下文，不是向量检索 RAG。');

s=slide('验证、复现与提交材料','原始数据、程序、作品报告及汇报 PPT 完整保留');
body(s,['数据与模型测试：哈希、拆分、填补参数、指标、输入。','6 个页面与 API 模拟检查：模型路由、错误和凭证隔离。','固定依赖版本与随机种子，保存模型和测试集预测明细。','Windows 可双击 start.bat，核心演示无需联网。'],70,190,1120,92);
notes(s,'自动化测试详见 tests/test_project.py、scripts/check_app.py 和 reports/validation.txt。浏览器检查实际图表与表单。重新训练运行 scripts/train.py，生成报告运行 scripts/build_report.py。PPT 源码使用 Codex Artifact Tool，普通电脑直接使用已生成 PPT 即可。');

s=slide('研究局限与后续方向','当前结果支持课程分析，尚不支持临床使用');
body(s,['样本较小且来自单一历史中心，缺少外部验证。','没有随访时间，不能估计未来心血管事件风险。','分组差异可能受到混杂因素影响，模型分数尚未独立校准。','后续可做跨中心验证、亚组误差评估及独立阈值选择。'],70,190,1120,94);
notes(s,'结尾强调完成数据来源、清洗、建模、可视化、交互和文档的全过程。模型并非临床产品。参考数据遵循 UCI CC BY 4.0 署名要求，大模型接口属于可选内容，学校助手需要 API 及校园网/VPN，本地分析与预测仍可离线。');

const candidate=path.join(build,'candidate.pptx');
await(await PresentationFile.exportPptx(p)).save(candidate);
for(let i=0;i<p.slides.items.length;i++){
 const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
 const layout=await p.slides.items[i].export({format:'layout'});
 await fs.writeFile(path.join(build,`slide-${i+1}.layout.json`),await layout.text());
}
const finalPath=process.env.HEARTSCOPE_PPTX_PATH || path.join(root,'output/HeartScope_项目汇报.pptx');
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath,pythonExecutable:python,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',...[4,8,9].flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:15,requiredNativeChartOwnerSlides:[5,7,10],requiredNativeTableOwnerSlides:[4,8,9],
 materializeLiteralChartWorkbooks:true,fontPolicy,verifyArtifactToolImport:true,
 receiptPath:path.join(build,`final-${Date.now()}.validation.json`)});
console.log(JSON.stringify(result,null,2));
// Reimport the finalized file to render its exact final content.
const {FileBlob}=await import(pathToFileURL(requireRuntime.resolve('@oai/artifact-tool')).href);
const final=await PresentationFile.importPptx(await FileBlob.load(finalPath));
for(let i=0;i<final.slides.items.length;i++){
 const blob=await final.export({slide:final.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(build,`final-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
console.log(`Exported ${p.slides.items.length} editable slides.`);
