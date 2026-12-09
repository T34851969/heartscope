# HeartScope 心血管疾病风险分析与预测可视化系统

> **完整项目报告：[docs/项目报告.html](docs/项目报告.html)** —— 单文件自包含，直接用浏览器打开即可查看全部图表与分析。

《数据可视化技术》课程项目。UCI 真实数据、303 条记录、13 个特征、20 张交互图表、4 种候选模型、单条与批量预测。

本项目分析已有心脏病诊断状态，预测分数不是未来发病概率，仅用于课程研究演示，不构成医学诊断或健康建议。

## 文档

仓库只保留两份说明文档：

- `README.md`（本文件）：快速查看、运行复现、AI 配置与发布说明。
- `docs/项目报告.html`：完整项目报告，单文件自包含，图片已内嵌，可直接用浏览器打开，无需任何外部资源文件。报告附录涵盖数据来源与字段编码、演示与答辩指南、课程要求对照、AI 接入细节及术语表。

## 最快查看

- 作品报告：`docs/项目报告.html`，双击打开即可。
- 汇报 PPT：`output/HeartScope_项目汇报.pptx`。
- 系统运行：当前电脑双击 `start.bat`，浏览器访问 http://localhost:8501 。
- 每次源码构建的可下载产物：GitHub Actions 发布的 Release，版本号形如 `v1.0.<构建序号>`。

## 在另一台电脑运行

推荐 Python 3.12（本次使用 3.12.14）。Windows 安装 Python 3.12 并启用 Python Launcher 后双击 `setup.bat`，依赖安装完成后双击 `start.bat`。安装依赖需要联网，之后本地系统可离线运行。不要复制本机 `.venv` 到其他电脑。

跨平台命令：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/train.py
streamlit run app.py
```

完整锁文件记录全部运行和测试依赖，`requirements.txt` 记录直接依赖。若采用其他 Python 或 scikit-learn 版本，应重新训练模型；joblib 不保证跨版本兼容。

## 数据与训练复现

```bash
python scripts/download_data.py
python scripts/train.py
python scripts/build_report.py
python -m pytest tests -q
python scripts/check_app.py
```

原始官方 ZIP、字段说明、已训练模型及评价结果已包含在项目中。下载脚本默认复用本地 ZIP。训练使用固定分层拆分与随机种子 42，仅按训练集 5 折 CV ROC-AUC 选模。模型保持只在训练集拟合，不在报告后重新用全样本训练。

当前选定极端随机树，测试 AUC 0.938，准确率 88.2%，召回率 94.3%。测试集为 76 条，结果不能视为临床验证。

## 项目结构

```text
app.py                        Streamlit 系统入口
README.md                     快速说明与运行指南
docs/项目报告.html            完整报告（自包含单文件）
src/                          Python 模块：数据、图表、AI、页面与凭证
scripts/                      数据、训练、检查与打包脚本
tests/                        数据、模型、图表与输入测试
data/raw/                     官方原始文件
data/processed/               清洗数据及拆分清单
data/source_manifest.json     来源、许可、时间及 SHA-256
data/prediction_template.csv   批量预测样例
models/selected_model.joblib   最终训练管线
reports/                      指标、预测明细、验证记录与提交清单
output/                       最终 PPT 与提交压缩包
.github/workflows/            构建与发布工作流
```

报告插图已内嵌在 HTML 中，不再依赖外部图片文件。训练与构建过程中生成的图表仅作为构建产物发布。PPT 可直接编辑、演示；重建 PPT 的脚本需要 Codex 提供的 `@oai/artifact-tool` 及演示文稿技能环境，普通电脑运行系统、训练和查看报告不需要此工具。

## 交互说明

1. 样本总览与关联探索支持年龄、性别筛选，并可导出筛选记录。
2. 模型评估使用固定测试集，侧栏筛选不改变评价样本；调整阈值只影响当前展示，不重训模型。
3. 预测实验支持单条记录及 CSV 批量预测。CSV 需包含 13 个特征，ca、thal 可留空，类别使用原始 UCI 编码。
4. 图表右上角工具栏可下载 PNG，悬停显示数据，图例可开关系列。
5. 可选“AI 分析助手”按 DeepSeek 官方 API 配置，用于解释指标与准备答辩。本地分析与预测在离线环境完成。

## 可选 AI 分析助手配置

助手按 DeepSeek 官方 API 规范调用，接口地址默认 `https://api.deepseek.com`，模型名称按账户可用情况填写。在页面输入 DeepSeek API Key，或启动前设置 `DEEPSEEK_API_KEY`；页面输入优先于环境变量。切换服务、地址或模型会清空对话。

请求内容为项目汇总证据、当前问题和最近 4 轮对话，原始病例、批量预测 CSV 与表单数据留在本地。密钥保存在页面会话或进程环境中，提交包不包含密钥文件。AI 回答为辅助解释，数值以本地计算结果为准。真实调用效果由账户余额、模型权限和服务状态决定。接口参数与计费以 https://api-docs.deepseek.com/ 为准。

## 数据来源与署名

数据集：UCI Heart Disease，processed Cleveland 子集，303 条记录。官方页面 https://archive.ics.uci.edu/dataset/45/heart+disease ，DOI https://doi.org/10.24432/C52P4X ，许可 CC BY 4.0。

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository.

## 自动化构建与发布

- `.github/workflows/build-visualizations.yml`：仅在源代码相关文件发生变化时触发，重建可视化结果并上传构建产物 `heartscope-visualizations`。
- `.github/workflows/release-visualizations.yml`：构建成功后自动创建 Release，版本号为 `v1.0.<构建序号>`，并附带该次构建产物压缩包，便于区分不同代际的构建结果。
