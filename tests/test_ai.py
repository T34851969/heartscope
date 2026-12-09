"""Offline API-contract tests. No actual credential or provider request is used."""
import json
from unittest.mock import Mock, patch
import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest
from src.ai import APIError, SCHOOL_MODELS, complete, endpoint, messages_for, project_context
from src.credentials import read_key_file, school_credential
from src.data import ROOT
from scripts.package_project import safe_to_package

def context():
    r=json.loads((ROOT/"reports/results.json").read_text(encoding="utf-8"))
    return project_context(r,pd.read_csv(ROOT/"reports/feature_importance.csv"))

def response(code=200,body=None):
    r=Mock(status_code=code)
    r.json.return_value=body or {"choices":[{"message":{"content":"选模依据为训练交叉验证 [M1]。"},"finish_reason":"stop"}],"usage":{"total_tokens":20}}
    return r

def test_aggregate_evidence_and_bounded_history():
    ctx=context()
    assert ctx["D1"]["样本数"]==303
    assert ctx["M1"]["训练样本"]==227
    assert ctx["M1"]["选定模型"]=="极端随机树"
    encoded=json.dumps(ctx,ensure_ascii=False)
    assert "record_id" not in encoded and "api_key" not in encoded
    history=[{"role":"user","content":str(i)} for i in range(20)]
    msgs=messages_for("解释召回率",ctx,history)
    assert len(msgs)==10 and msgs[1]["content"]=="12"
    assert msgs[-1]["content"]=="解释召回率"
    with pytest.raises(APIError):messages_for(" ",ctx)

@pytest.mark.parametrize("url",["http://api.deepseek.com","https://user:password@example.com","https://example.com?key=private","not a url"])
def test_bad_endpoints_rejected(url):
    with pytest.raises(APIError):endpoint(url)

def test_chat_contract():
    with patch("src.ai.requests.post",return_value=response()) as post:
        answer=complete("test-secret", "deepseek-flash", messages_for("解释模型",context()))
    assert answer["usage"]["total_tokens"]==20
    args=post.call_args
    assert args.args[0]=="https://api.deepseek.com/chat/completions"
    assert args.kwargs["allow_redirects"] is False
    assert args.kwargs["json"]["thinking"]=={"type":"disabled"}
    assert "test-secret" not in json.dumps(args.kwargs["json"])

@pytest.mark.parametrize("status",[401,402,404,429,500,302])
def test_http_errors_never_echo_remote_secrets(status):
    r=response(status,{"error":{"message":"provider echoed test-secret"}})
    with patch("src.ai.requests.post",return_value=r):
        with pytest.raises(APIError) as error:complete("test-secret","deepseek-flash",[])
    assert "test-secret" not in str(error.value)
    r.close.assert_called_once()

def test_timeout_malformed_and_truncated_responses():
    with patch("src.ai.requests.post",side_effect=requests.Timeout("test-secret")):
        with pytest.raises(APIError,match="超时"):complete("test-secret","deepseek-flash",[])
    with patch("src.ai.requests.post",return_value=response(body={"choices":[]})):
        with pytest.raises(APIError,match="格式"):complete("test-secret","deepseek-flash",[])
    with patch("src.ai.requests.post",return_value=response(body={"choices":[{"message":{"content":"部分回答"},"finish_reason":"length"}]})):
        assert complete("test-secret","deepseek-flash",[])["truncated"]

def test_no_key_never_calls_network():
    with patch("src.ai.requests.post") as post:
        with pytest.raises(APIError):complete("","deepseek-flash",[])
        post.assert_not_called()

def test_secret_files_excluded_from_submission(tmp_path):
    for name in ["secrets.toml",".env",".env.local","secret.key","secret.pem"]:
        p=tmp_path/name;p.write_text("fake")
        assert not safe_to_package(p)
    p=tmp_path/"config.toml";p.write_text("[theme]")
    assert safe_to_package(p)

def test_ai_page_without_key_and_mocked_conversation(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY",raising=False)
    with patch("src.ai.requests.post",return_value=response()) as post, patch("src.ai_page.school_credential", return_value=("", "未配置")):
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        app.sidebar.radio[0].set_value("AI 分析助手").run()
        assert not app.exception
        assert next(b for b in app.button if b.label=="发送问题").disabled
        post.assert_not_called()
        app.text_input(key="ai_school_key").set_value("test-secret").run()
        next(b for b in app.button if b.label=="测试连接").click().run()
        assert any("连接成功" in s.value for s in app.success)
        next(b for b in app.button if b.label=="发送问题").click().run()
        assert not app.exception
        assert any("[M1]" in t.value for t in app.text)
        assert len(app.session_state["ai_history"])==2
        next(b for b in app.button if b.label=="清除页面密钥与对话").click().run()
        assert not app.exception
        assert app.text_input(key="ai_school_key").value==""
        assert app.session_state["ai_history"]==[]

@pytest.mark.parametrize("model", list(SCHOOL_MODELS))
def test_school_documented_routes_and_parameters(model):
    profile = SCHOOL_MODELS[model]
    with patch("src.ai.requests.post", return_value=response()) as post:
        complete("fake-school-key", model, [{"role":"user", "content":"测试"}], profile["url"])
    assert post.call_args.args[0] == profile["url"]
    args = post.call_args.kwargs
    assert args["timeout"] == (60, 600)
    assert args["headers"]["Authorization"] == "Bearer fake-school-key"
    assert args["json"]["model"] == model
    assert "thinking" not in args["json"]
    assert args["json"].get("chat_template_kwargs") == profile["extra"].get("chat_template_kwargs")

def test_school_route_mismatch_rejected_before_request():
    with patch("src.ai.requests.post") as post:
        with pytest.raises(APIError, match="不匹配"):
            complete("fake-key", "qwen3-32b", [], SCHOOL_MODELS["deepseek-v4-pro"]["url"])
        post.assert_not_called()

@pytest.mark.parametrize("text", ["fake-token", "API key：fake-token", "API_KEY = fake-token", "密钥: fake-token"])
@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "gb18030"])
def test_key_file_formats(tmp_path, text, encoding):
    path = tmp_path / "credential.txt"
    path.write_text(text, encoding=encoding)
    assert read_key_file(path) == "fake-token"

def test_key_configuration_and_sanitized_failure(monkeypatch, tmp_path):
    monkeypatch.delenv("SCHOOL_API_KEY", raising=False)
    path = tmp_path / "fake-private-path.txt"
    path.write_text("API key: fake-token", encoding="utf-8")
    monkeypatch.setenv("SCHOOL_API_KEY_FILE", str(path))
    assert school_credential() == ("fake-token", "本地学校密钥文件")
    path.write_text("invalid token", encoding="utf-8")
    key, label = school_credential()
    assert not key and str(path) not in label and "invalid" not in label
    monkeypatch.setenv("SCHOOL_API_KEY", "fake-environment-key")
    assert school_credential()[0] == "fake-environment-key"

def test_network_error_and_empty_reasoning_response_sanitized():
    with patch("src.ai.requests.post", side_effect=requests.ConnectionError("fake-secret")):
        with pytest.raises(APIError, match="连接失败") as err:
            complete("fake-secret", "deepseek-v4-pro", [], SCHOOL_MODELS["deepseek-v4-pro"]["url"])
        assert "fake-secret" not in str(err.value)
    body = {"choices":[{"message":{"content":"", "reasoning_content":"private-reasoning"},"finish_reason":"length"}]}
    with patch("src.ai.requests.post", return_value=response(body=body)):
        with pytest.raises(APIError, match="未返回正文"):
            complete("fake-secret", "qwen3-32b", [], SCHOOL_MODELS["qwen3-32b"]["url"])

def test_school_credentials_never_forwarded_to_public_provider(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with patch("src.ai_page.school_credential", return_value=("fake-local-school-key", "本地学校密钥文件")), patch("src.ai.requests.post", return_value=response()) as post:
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=45).run()
        app.sidebar.radio[0].set_value("AI 分析助手").run()
        assert not app.exception
        post.assert_not_called()
        assert app.text_input(key="ai_school_key").value == ""
        next(b for b in app.button if b.label=="发送问题").click().run()
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer fake-local-school-key"
        app.selectbox(key="ai_provider").set_value("公网 DeepSeek / 兼容服务").run()
        assert not app.exception
        assert app.session_state["ai_history"] == []
        assert next(b for b in app.button if b.label=="发送问题").disabled
        assert app.text_input(key="ai_public_key").value == ""
        app.text_input(key="ai_public_key").set_value("fake-public-key").run()
        next(b for b in app.button if b.label=="测试连接").click().run()
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer fake-public-key"
        assert post.call_args.args[0] == "https://api.deepseek.com/chat/completions"
