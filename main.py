import subprocess
import os
from pathlib import Path
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
import chromadb
from typing import TypedDict, List, Optional
import requests

# ===================== 记忆库 =====================
chroma_client = chromadb.PersistentClient(path="./agent_memory")
memory_collection = chroma_client.get_or_create_collection(
    name="agent_long_term_memory"
)

# ===================== Ollama Embedding =====================
def get_ollama_embedding(text: str, model="nomic-embed-text") -> list[float]:
    url = "http://localhost:11434/api/embeddings"
    try:
        r = requests.post(url, json={"model": model, "prompt": text})
        r.raise_for_status()
        return r.json()["embedding"]
    except Exception as e:
        raise Exception(f"Embedding 失败：{e}")

# ===================== 状态定义（极简干净） =====================
class AgentState(TypedDict):
    user_input: str
    execution_result: str
    retrieved_memory: Optional[str]
    decision: Optional[str]

# ===================== LLM =====================
llm = ChatOllama(model="qwen3.5:0.8b", temperature=0.1)

# ===================== 记忆逻辑 =====================
MEMORY_KEYWORDS = ["记住", "保存", "记一下", "记录"]

def need_memory(user_input: str) -> bool:
    return any(k in user_input for k in MEMORY_KEYWORDS)

def clean_input(s: str) -> str:
    for k in MEMORY_KEYWORDS + ["执行", "读取", "查看"]:
        s = s.replace(k, "")
    return s.strip()

def store_memory(query: str, result: str):
    q = clean_input(query)
    embedding = get_ollama_embedding(q)
    memory_collection.upsert(
        ids=[f"mem_{hash(q)}"],
        embeddings=[embedding],
        metadatas=[{"query": q, "result": result}]
    )

def retrieve_memory(query: str, threshold=0.75) -> Optional[str]:
    q = clean_input(query)
    
    embedding = get_ollama_embedding(q)
    print("打印向量的值", embedding)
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

# ===================== 节点 =====================
def memory_node(state: AgentState) -> AgentState:
    res = retrieve_memory(state["user_input"])
    if res:
        state["execution_result"] = f"【记忆】{res}"
        state["decision"] = "memory"
    else:
        state["decision"] = "think"
    return state

def llm_think_node(state: AgentState) -> AgentState:
    user = state["user_input"]
    prompt = f"""
你是一个智能助手，能聊天、回答问题、执行命令、读取文件。
请判断用户输入属于哪一类：

- chat：聊天、提问、解释、建议、知识问答
- command：执行系统命令，例如 dir、ls、ipconfig、ping、echo 等
- file：读取文件内容，例如 读 main.py、查看 test.txt
- unknown：无法处理

用户输入：{user}
只输出一个词：chat / command / file / unknown
"""
    print("开始计算用户输入")
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "qwen3.5:0.8b",
        "prompt": prompt,
        "temperature": 0,
        "stream": False
    })
    
    decision = r.json()["response"].strip().lower()
    print("计算完成", decision)
    state["decision"] = decision if decision in ["chat","command","file","unknown"] else "unknown"
    return state

# 聊天回答（真正AI能力）
def chat_node(state: AgentState) -> AgentState:
    user = state["user_input"]
    print(user)
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "qwen3.5:0.8b",
        "prompt": f"你是智能助手，自然回答：{user}",
        "stream": False,
        "temperature": 0.7
    })
    ans = r.json()["response"].strip()
    print(ans)
    state["execution_result"] = ans

    if need_memory(user):
        print("need memory")
        store_memory(user, ans)
        state["execution_result"] += "\n\n【已记住这条回答】"
    return state

def command_node(state: AgentState) -> AgentState:
    cmd = clean_input(state["user_input"])
    res = run_command(cmd)
    state["execution_result"] = res
    if need_memory(state["user_input"]):
        store_memory(cmd, res)
        state["execution_result"] += "\n【已记住命令结果】"
    return state

def file_node(state: AgentState) -> AgentState:
    path = clean_input(state["user_input"])
    res = read_file(path)
    state["execution_result"] = res
    if need_memory(state["user_input"]):
        store_memory(path, res)
        state["execution_result"] += "\n【已记住文件内容】"
    return state

def unknown_node(state: AgentState) -> AgentState:
    state["execution_result"] = "我暂时不太明白你的意思，可以问我其他问题~"
    return state

# ===================== 路由 =====================
def router_after_memory(state: AgentState) -> str:
    return END if state["decision"] == "memory" else "llm_think"

def router_after_think(state: AgentState) -> str:
    d = state["decision"]
    print(d)
    if d == "chat": return "chat"
    if d == "command": return "command"
    if d == "file": return "file"
    return "unknown"

# ===================== 构建图 =====================
def build():
    g = StateGraph(AgentState)
    g.add_node("memory", memory_node)
    g.add_node("llm_think", llm_think_node)
    g.add_node("chat", chat_node)
    g.add_node("command", command_node)
    g.add_node("file", file_node)
    g.add_node("unknown", unknown_node)

    g.set_entry_point("memory")
    g.add_conditional_edges("memory", router_after_memory, {
        "llm_think": "llm_think",
        END: END
    })
    g.add_conditional_edges("llm_think", router_after_think, {
        "chat": "chat",
        "command": "command",
        "file": "file",
        "unknown": "unknown"
    })
    g.add_edge("chat", END)
    g.add_edge("command", END)
    g.add_edge("file", END)
    g.add_edge("unknown", END)
    return g.compile()

# ===================== 运行 =====================
if __name__ == "__main__":
    agent = build()
    print("=== 智能AI助手（聊天+命令+文件+记忆）===")
    print("可以聊天、问问题、执行命令、读取文件")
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