# HeartScope 心血管疾病风险分析与预测可视化系统

《数据可视化技术》课程项目。UCI 真实数据，303 条记录，13 个特征，20 张交互图表，4 种候选模型，单条与批量预测。

本项目分析已有心脏病诊断状态，预测分数不是未来发病概率。仅用于课程研究演示。

## 最快查看

- 作品报告：`docs/项目报告.html`，可双击打开；Markdown 版本为 `docs/项目报告.md`。
- 数据来源：`docs/数据来源说明.md`。
- 汇报 PPT：`output/HeartScope_项目汇报.pptx`。
- 系统运行：当前电脑双击 `start.bat`，浏览器访问 http://localhost:8501 。
- 演示步骤与答辩提示：`docs/演示与答辩指南.md`。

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

完整锁文件记录本次全部运行和测试依赖，`requirements.txt` 记录直接依赖。若采用其他 Python 或 scikit-learn 版本，应重新训练模型；joblib 不保证跨版本兼容。

## 数据与训练复现

```bash
python scripts/download_data.py
python scripts/train.py
python scripts/build_report.py
python -m pytest tests -q
python scripts/check_app.py
```

原始官方 ZIP、字段说明、已训练模型及评价结果已包含在项目中。下载脚本默认复用本地 ZIP。训练使用固定分层拆分与随机种子 42，仅按训练集 5 折 CV ROC-AUC 选模。模型保持只在训练集拟合，不在报告后偷偷用全样本重训。

当前选定极端随机树，测试 AUC 0.938，准确率 88.2%，召回率 94.3%。测试集为 76 条，结果不能视为临床验证。

## 项目结构

```text
app.py                        Streamlit 系统入口
src/data.py                   字段契约、校验、清洗、展示字段
src/charts.py                 20 张图表定义
src/ai.py                     学校/公网模型请求、汇总证据与错误处理
src/ai_page.py                API 配置和交互问答页面
src/credentials.py            本机学校密钥读取（不包含密钥）
scripts/check_school_api.py   学校域名诊断与显式连接测试
scripts/download_data.py      官方数据下载与来源清单
scripts/train.py              训练、选模、评估与保存
scripts/build_report.py       基于实际结果生成报告和分析图
scripts/check_app.py          六个页面及核心交互检查
scripts/build_presentation.mjs PPT 构建源码（使用 Codex Artifact Tool）
tests/test_project.py          数据、模型、图表与输入测试
data/raw/                     官方原始文件
data/processed/               清洗数据及拆分清单
data/source_manifest.json     来源、许可、时间及 SHA-256
data/prediction_template.csv   批量预测样例
models/selected_model.joblib   最终训练管线
reports/                      指标、预测明细、分析图、截图与验证记录
docs/                         报告、来源说明、要求对照与答辩指南
output/                       最终 PPT 与提交压缩包
```

## 交互说明

1. 样本总览与关联探索支持年龄、性别筛选，并可导出筛选记录。
2. 模型评估使用固定测试集，侧栏筛选不改变评价样本；调整阈值只影响当前展示，不重训模型。
3. 预测实验支持单条记录及 CSV 批量预测。CSV 需包含 13 个特征，ca、thal 可留空，类别使用原始 UCI 编码。
4. 图表右上角工具栏可下载 PNG，悬停显示数据，图例可开关系列。
5. 可选“AI 分析助手”默认接入学校模型，支持 DeepSeek-V4-Pro、GLM-5.1、Qwen3-32B，可进行数据解读、模型解释及答辩问答，见 `docs/学校大模型接入说明.md`。学校接口需要校园网/VPN；当前电脑已配置本地密钥文件引用，提交包不含密钥或本机配置。公网 DeepSeek 入口仍可单独使用。本地分析与预测无需外部 API。

PPT 可直接编辑、演示。重建 PPT 的脚本需要 Codex 提供的 `@oai/artifact-tool` 及演示文稿技能环境；普通电脑运行系统、训练和生成报告不需要此工具。

## 数据署名

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. CC BY 4.0。
