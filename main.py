import subprocess
import os
from pathlib import Path
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama, OllamaEmbeddings
import chromadb
from typing import TypedDict, List, Optional
import requests
import json

from tools.weather.weather_tool import WeatherTool

# ===================== LLM =====================
llm = ChatOllama(model="llama3.2:1b", temperature=0.1)

ollama_embeddings = OllamaEmbeddings(
    model="nomic-embed-text",  # 向量模型名称
    base_url="http://127.0.0.1:11434"  # Ollama服务地址（默认就是这个，可省略）
)

# ===================== 记忆库 =====================
chroma_client = chromadb.PersistentClient(path="./agent_memory")
memory_collection = chroma_client.get_or_create_collection(
    name="agent_long_term_memory"
)

# ===================== Ollama Embedding =====================
def get_ollama_embedding(text: str) -> list[float]:
    """改用LangChain的OllamaEmbeddings生成向量，替代裸requests调用"""
    try:
        # 动态切换模型（如果需要），默认用初始化的nomic-embed-text
        # if model != "nomic-embed-text":
        #     ollama_embeddings.model = model
        
        # 生成向量：embed_query 专门处理单条文本的Embedding
        embedding = ollama_embeddings.embed_query(text)
        return embedding
    except Exception as e:
        raise Exception(f"Embedding 失败：{e}")

# ===================== 状态定义（极简干净） =====================
class AgentState(TypedDict):
    user_input: str
    city: str
    execution_result: str
    retrieved_memory: Optional[str]
    decision: Optional[str]



# ===================== 天气工具 =====================
weather_tool = WeatherTool()

# ===================== 记忆逻辑 =====================
MEMORY_KEYWORDS = ["记住", "保存", "记一下", "记录"]

def need_memory(user_input: str) -> bool:
    return any(k in user_input for k in MEMORY_KEYWORDS)

# def clean_input(s: str) -> str:
#     for k in MEMORY_KEYWORDS + ["执行", "读取", "查看", "天气", "气温", "温度", "weather"]:
#         s = s.replace(k, "")
#     return s.strip()

def store_memory(query: str, result: str):
    # q = clean_input(query)
    embedding = get_ollama_embedding(query)
    memory_collection.upsert(
        ids=[f"mem_{hash(query)}"],
        embeddings=[embedding],
        metadatas=[{"query": query, "result": result}]
    )

def retrieve_memory(query: str, threshold=0.75) -> Optional[str]:
    
    embedding = get_ollama_embedding(query)
    res = memory_collection.query(query_embeddings=[embedding], n_results=1)
    print("执行向量的值")
    if not res["metadatas"][0]:
        return None
    sim = 1 - res["distances"][0][0]
    return res["metadatas"][0][0]["result"] if sim >= threshold else None

# ===================== 工具 =====================
def run_command(cmd: str) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
        return f"命令结果：\n{r.stdout}" if r.returncode == 0 else f"失败：{r.stderr}"
    except Exception as e:
        return f"执行出错：{str(e)}"

def read_file(path_str: str) -> str:
    try:
        p = Path(path_str).resolve()
        if not p.is_relative_to(Path.cwd()):
            return "禁止访问上级目录"
        with open(p, "r", encoding="utf-8") as f:
            return f"文件内容：\n{f.read()[:1500]}"
    except Exception as e:
        return f"读取失败：{e}"

# ===================== 规则分类（替代大模型调用） =====================
# decision
def classify_input(state: AgentState) -> AgentState:
    user_input = state["user_input"]
    """基于大模型智能判断用户输入类型，返回：chat/command/file/weather"""
    # 1. 构造精准的提示词（核心：引导模型输出标准化结果）
    prompt = f"""
# 任务要求（必须100%遵守）
你需要仅返回一个JSON字符串，格式固定为：{{"category":"分类值","city":"城市名"}}，无任何其他内容。

# 分类规则
1. category 可选值：weather/command/file/chat（仅这4个，无其他）；
2. weather：所有天气相关请求，city提取用户输入中的城市名（无则为空字符串）；
3. command：执行系统命令的请求，city固定为空字符串；
4. file：读取/查看文件的请求，city固定为空字符串；
5. chat：其他所有内容，city固定为空字符串；
6. 不确定分类时，category默认值为chat，city为空字符串。

# 禁止项
- 禁止返回嵌套JSON、多余字段（如weather/command/file/chat子对象）；
- 禁止返回代码块、解释文字、换行、空格；
- 禁止修改JSON字段名（必须是category和city）。

# 用户输入
{user_input}

# 输出结果（仅JSON字符串，无其他）：
"""
    
    # 2. 调用Ollama大模型获取分类结果
    try:
        # ✅ 直接用你定义好的 ChatOllama
        res = llm.invoke(prompt)
        result = res.text.strip().lower()
        print(result)
        if result.startswith("```"):
            result = result.replace("```json", "").replace("```", "").strip()
        result_json = json.loads(result)
        state["decision"] = result_json["category"]
        state["city"] = result_json["city"]
        return state
    except Exception as e:
        print("分类失败:", e)
        return "chat"

    return END

# ===================== 节点 =====================
def memory_node(state: AgentState) -> AgentState:

    res = retrieve_memory(state["user_input"])
    if res:
        state["execution_result"] = f"【记忆】{res}"
    # else:
        # 直接使用规则分类，不再调用大模型
        # state = classify_input(state)
    return state

def chat_node(state: AgentState) -> AgentState:
    user = state["user_input"]
    prompt = f"你是智能助手，自然回答：{user}"
    try:
        # ✅ 直接用你定义好的 ChatOllama
        res = llm.invoke(prompt)
        result = res.content.strip().lower()
        print("------------", result)
        ans = result.json()["response"].strip()
        if need_memory(user):
            store_memory(user, ans)
        state["execution_result"] += "\n\n【已记住这条回答】"
        return state
    except Exception as e:
        print("分类失败:", e)
        return "chat"
    
    # 校验
    # if result not in ["weather", "command", "file", "chat"]:
    #     return "chat"

    # return result
    # print("开始分析")
    # r = requests.post("http://127.0.0.1:11434/api/generate", json={
    #     "model": "qwen3.5:0.8b",
    #     "prompt": f"你是智能助手，自然回答：{user}",
    #     "stream": False,
    #     "temperature": 0.7
    # })
    # ans = r.json()["response"].strip()
    # state["execution_result"] = ans
    # print(ans, "----------------------------")
    # if need_memory(user):
    #     print("need memory")
    #     store_memory(user, ans)
    #     state["execution_result"] += "\n\n【已记住这条回答】"
    # return state

def command_node(state: AgentState) -> AgentState:
    # cmd = clean_input(state["user_input"])
    res = run_command(state["user_input"])
    state["execution_result"] = res
    return state

def file_node(state: AgentState) -> AgentState:
    # path = clean_input(state["user_input"])
    res = read_file(state["user_input"])
    state["execution_result"] = res
    return state

def weather_node(state: AgentState) -> AgentState:
    res = weather_tool.get_weather(state["city"])
    state["execution_result"] = res
    return state

# ===================== 路由 =====================
def router_after_memory(state: AgentState) -> str:
    d = state["decision"]
    # if d == "memory": return END
    if d == "chat": return "chat"
    if d == "command": return "command"
    if d == "file": return "file"
    if d == "weather": return "weather"
    return "chat"  # 默认回退到聊天

# ===================== 构建图 =====================
def build():
    g = StateGraph(AgentState)
    # g.add_node("memory", memory_node)
    g.add_node("classify_input", classify_input)
    g.add_node("chat", chat_node)
    g.add_node("command", command_node)
    g.add_node("file", file_node)
    g.add_node("weather", weather_node)

    g.set_entry_point("classify_input")
    g.add_conditional_edges("classify_input", router_after_memory, {
        "chat": "chat",
        "command": "command",
        "file": "file",
        "weather": "weather",
        END: END
    })
    g.add_edge("chat", END)
    g.add_edge("command", END)
    g.add_edge("file", END)
    g.add_edge("weather", END)
    return g.compile()

# ===================== 运行 =====================
if __name__ == "__main__":
    agent = build()
    print("=== 智能AI助手（聊天+命令+文件+天气+记忆）===")
    print("可以聊天、问问题、执行命令、读取文件、查询天气")
    print("想让我记住：开头加「记住」「保存」即可")
    print("输入 exit 退出，clear memory 清空记忆\n")

    while True:
        i = input("你：").strip()
        if i.lower() == "exit": break
        if i.lower() == "clear memory":
            ids = memory_collection.get()["ids"]
            if ids: memory_collection.delete(ids=ids)
            print("✅ 记忆已清空\n")
            continue

        res = agent.invoke({
            "user_input": i,
            "execution_result": "",
            "retrieved_memory": None,
            "decision": None
        })
        print("AI：" + res["execution_result"] + "\n")