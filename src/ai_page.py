"""Streamlit UI for explicit, optional API requests."""
import json
import os
import streamlit as st
from src.ai import DEFAULT_BASE_URL, DEFAULT_MODEL, SCHOOL_MODELS, APIError, complete, messages_for, project_context
from src.credentials import school_credential

PROMPTS = {
    "数据解读": "请根据项目数据概括样本组成、缺失处理和解释时需要注意的局限，并标注证据来源。",
    "模型结果解释": "为什么选择极端随机树，而随机森林的测试 AUC 更高？请结合具体指标解释选择规则与误判。",
    "答辩问答": "请准备 5 个老师可能问的答辩问题与简短答案，覆盖数据来源、防止泄漏、模型评价和研究局限。",
    "自定义问题": "",
}


def render_ai_page(result, importance):
    st.markdown("### 大模型分析助手")
    st.caption("基于项目汇总证据解读数据、解释模型结果和准备答辩。全项目口径，不受侧栏人群筛选影响。")
    st.info("点击发送后，将向所配置的 API 提交项目汇总指标、你的问题及最近 4 轮对话。不会自动提交逐条病例、批量上传文件或单条预测输入。调用消耗服务商账户额度。")
    with st.expander("API 连接设置", expanded=True):
        provider = st.selectbox("模型服务", ["学校模型服务（SZTU）", "公网 DeepSeek / 兼容服务"], key="ai_provider")
        school = provider == "学校模型服务（SZTU）"
        key_widget = "ai_school_key" if school else "ai_public_key"
        if school:
            model = st.selectbox("学校模型", list(SCHOOL_MODELS), format_func=lambda m: SCHOOL_MODELS[m]["label"], key="ai_school_model")
            base = SCHOOL_MODELS[model]["url"]
            st.caption("接口地址：" + base)
            local_key, source = school_credential()
            use_local = st.checkbox("使用本机配置的学校密钥", value=True, key="ai_use_local")
            st.caption("本机配置状态：" + source)
            supplied = st.text_input("学校 API Key（可覆盖本机配置）", type="password", key=key_widget)
            api_key = supplied.strip() or (local_key if use_local else "")
            st.caption("学校密钥仅用于上述固定学校接口。请先连接校园网/VPN；学校服务可能需要排队，读取超时上限为 600 秒，无自动重试。")
        else:
            a, b = st.columns(2)
            base = a.text_input("API 地址", value=os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL), key="ai_base")
            model = b.text_input("模型名称", value=os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL), key="ai_model")
            supplied = st.text_input("公网服务 API Key", type="password", key=key_widget)
            api_key = supplied.strip() or os.getenv("DEEPSEEK_API_KEY", "").strip()
            st.caption("使用此处填写的密钥或 DEEPSEEK_API_KEY 环境变量，不会读取学校密钥。密钥将发送到上方地址，请确认服务地址。")
            st.link_button("DeepSeek 官方 API 文档", "https://api-docs.deepseek.com/")
        # Never forward a conversation to a different provider/model without a fresh start.
        identity = (provider, base, model)
        if st.session_state.get("ai_identity") != identity:
            st.session_state["ai_identity"] = identity
            st.session_state["ai_history"] = []
        st.caption("页面填写的密钥仅存于会话内存。切换服务或模型会清空对话。")
        a, b = st.columns(2)
        if a.button("测试连接", disabled=not api_key):
            with st.spinner("正在发送一条简短连接测试…"):
                try:
                    complete(api_key, model, [{"role": "user", "content": "请只回复：连接成功。"}], base, max_tokens=1024 if model == "qwen3-32b" else 64)
                    st.success("连接成功，接口返回了有效文本。")
                except APIError as e:
                    st.error(str(e))
        def clear_key():
            st.session_state["ai_school_key"] = ""
            st.session_state["ai_public_key"] = ""
            st.session_state["ai_use_local"] = False
            st.session_state["ai_history"] = []
        b.button("清除页面密钥与对话", on_click=clear_key)
        if not school and not supplied and os.getenv("DEEPSEEK_API_KEY"):
            st.caption("当前使用环境变量密钥；页面清除按钮不会删除进程环境变量。")
    context = project_context(result, importance)
    with st.expander("查看将发送的项目汇总证据"):
        st.json(context)
        st.caption("D1/D2：来源与质量；M1：模型评价；I1：置换重要性；S1：系统；L1：局限。")
    history = st.session_state.setdefault("ai_history", [])
    topic = st.selectbox("提问场景", list(PROMPTS), key="ai_topic")
    with st.form("ai_question_form"):
        question = st.text_area("你的问题", value=PROMPTS[topic], key="ai_question_" + topic, max_chars=2000, height=115)
        send = st.form_submit_button("发送问题", type="primary", disabled=not api_key)
    if not api_key:
        st.caption("填写 API Key 后可测试连接与发送问题。其他页面无需密钥。")
    if send:
        try:
            messages = messages_for(question, context, history)
            with st.spinner("模型正在分析项目证据…"):
                reply = complete(api_key, model, messages, base)
            history.extend([{"role": "user", "content": question.strip()}, {"role": "assistant", "content": reply["content"],
                "model": model, "usage": reply["usage"], "truncated": reply["truncated"]}])
            st.session_state["ai_history"] = history[-40:]
            history = st.session_state["ai_history"]
        except APIError as e:
            st.error(str(e))
    for item in history:
        with st.chat_message(item["role"]):
            # Render model output as plain text: no remote images, HTML or executable content.
            st.text(item["content"])
            if item["role"] == "assistant":
                st.caption(f"模型：{item.get('model', '')} · Token：{item.get('usage', {}).get('total_tokens', '服务未返回')} · AI 解读，请对照上方证据核查。")
                if item.get("truncated"):
                    st.warning("回答达到长度上限，可以将问题拆分后继续询问。")
    if history:
        export = "# HeartScope AI 解读记录\n\nAI 生成，仅供课程讨论。数值以项目原始结果为准。\n\n"
        for item in history:
            export += f"## {'用户' if item['role']=='user' else item.get('model', 'AI')}\n\n{item['content']}\n\n"
        export += "## 本次项目证据\n\n```json\n" + json.dumps(context, ensure_ascii=False, indent=2) + "\n```\n"
        st.download_button("下载问答记录 Markdown", export.encode("utf-8"), "HeartScope_AI解读.md", "text/markdown")
        st.button("清空对话", on_click=lambda: st.session_state.update(ai_history=[]))
