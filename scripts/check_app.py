"""Exercise each Streamlit page plus filtering and single-row prediction."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest

def main():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=45).run()
    assert not app.exception,[e.message for e in app.exception]
    for page in ["关联探索","模型评估","预测实验","AI 分析助手","项目说明"]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception,(page,[e.message for e in app.exception])
        if page=="模型评估":
            app.slider[-1].set_value(.3).run()
            assert not app.exception
        if page=="预测实验":
            app.button[0].click().run()
            assert not app.exception
            assert any(m.label=="阳性类别评分" for m in app.metric)
    app.sidebar.radio[0].set_value("样本总览").run()
    app.sidebar.multiselect[0].set_value([]).run()
    assert not app.exception and len(app.warning)>0
    print("All six pages, threshold adjustment, prediction and empty-filter handling passed.")

if __name__=="__main__":main()
