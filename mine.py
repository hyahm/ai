import subprocess
import os
import json
from pathlib import Path
from datetime import datetime
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb
from typing import TypedDict, List, Optional, Dict
from main import get_ollama_embedding
# ===================== 1. 初始化核心组件 =====================
# 1.1 本地LLM（决策+画像分析）
llm = ChatOllama(
    model="qwen3.5:0.8b",
    temperature=0.1,
)

# 1.2 Embedding模型（向量化文本）
# embeddings = HuggingFaceEmbeddings(
#     model_name="all-MiniLM-L6-v2",
#     model_kwargs={"device": "cpu"},
#     encode_kwargs={"normalize_embeddings": True}
# )

# 1.3 ChromaDB（持久化存储：用户画像+指令记忆）
chroma_client = chromadb.PersistentClient(path="./enhanced_agent_memory")
# 用户画像集合（存储偏好/习惯）
profile_collection = chroma_client.get_or_create_collection("user_profile")
# 指令记忆集合（原功能）
command_collection = chroma_client.get_or_create_collection("command_memory")

# 1.4 短期对话记忆（内存存储，最近5轮）
short_term_memory: List[Dict[str, str]] = []

# ===================== 2. 定义增强版状态 =====================
class EnhancedAgentState(TypedDict):
    user_input: str                  # 用户当前输入
    short_term_memory: List[Dict]    # 短期对话记忆
    user_profile: Optional[str]      # 长期用户画像
    retrieved_command: Optional[str] # 指令记忆召回结果
    execution_result: str            # 工具执行结果
    personalized_advice: str         # 个性化建议
    history: List[str]               # 完整交互历史

# ===================== 3. 核心记忆函数（增强版） =====================
# 3.1 短期记忆管理（最近5轮）
def update_short_term_memory(user_msg: str, agent_msg: str):
    """更新短期对话记忆，只保留最近5轮"""
    short_term_memory.append({
        "role": "user",
        "content": user_msg,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    short_term_memory.append({
        "role": "agent",
        "content": agent_msg,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    # 只保留最近5轮（10条记录：5轮×2）
    if len(short_term_memory) > 10:
        short_term_memory[:] = short_term_memory[-10:]

# 3.2 用户画像：提取+更新（核心增强点）
def extract_and_update_profile(user_input: str, current_profile: str) -> str:
    """从用户输入中提取特征，更新用户画像"""
    # 构造提示词：让LLM分析用户输入，提取有用特征
    prompt = f"""
    你是用户画像分析师，需要从用户输入中提取以下信息（只提取确定的，不确定的不写）：
    1. 技术偏好：常用编程语言、工具、框架（比如Python、LangGraph、Ollama）
    2. 操作习惯：常执行的命令、文件操作（比如列出目录、读取txt文件）
    3. 需求特征：常做的任务类型（比如自动化脚本、数据处理、Agent开发）
    4. 潜在需求：未明确说但能推断的需求（比如想减少LLM计算、需要本地运行）

    当前用户画像：
    {current_profile if current_profile else "暂无"}

    用户最新输入：{user_input}

    请用简洁的中文更新用户画像，格式为JSON（只输出JSON，不要额外内容）：
    {{
        "技术偏好": "...",
        "操作习惯": "...",
        "需求特征": "...",
        "潜在需求": "..."
    }}
    """
    # 调用LLM提取特征
    response = llm.invoke(prompt).content.strip()
    try:
        # 解析LLM输出的JSON
        new_profile = json.loads(response)
        # 合并新旧画像（去重+补充）
        if current_profile:
            old_profile = json.loads(current_profile)
            for key in new_profile:
                if new_profile[key] and new_profile[key] != "暂无":
                    # 去重合并（用逗号分隔）
                    if old_profile[key]:
                        old_items = set(old_profile[key].split("，"))
                        new_items = set(new_profile[key].split("，"))
                        old_profile[key] = "，".join(old_items | new_items)
                    else:
                        old_profile[key] = new_profile[key]
            updated_profile = json.dumps(old_profile, ensure_ascii=False, indent=2)
        else:
            updated_profile = json.dumps(new_profile, ensure_ascii=False, indent=2)
        
        # 存储更新后的画像（持久化）
        profile_collection.upsert(
            ids=["user_profile_001"],  # 单用户固定ID，多用户可改
            embeddings=[get_ollama_embedding(updated_profile)],
            documents=[updated_profile],
            metadatas=[{"updated_at": datetime.now().isoformat()}]
        )
        return updated_profile
    except Exception as e:
        # 解析失败则用原画像
        return current_profile if current_profile else json.dumps({
            "技术偏好": "暂无",
            "操作习惯": "暂无",
            "需求特征": "暂无",
            "潜在需求": "暂无"
        }, ensure_ascii=False, indent=2)

# 3.3 用户画像：读取（长期记忆核心）
def get_user_profile() -> str:
    """读取长期存储的用户画像"""
    results = profile_collection.query(
        query_embeddings=[get_ollama_embedding("用户画像")],
        n_results=1
    )
    if results["documents"][0]:
        return results["documents"][0][0]
    # 初始空画像
    return json.dumps({
        "技术偏好": "暂无",
        "操作习惯": "暂无",
        "需求特征": "暂无",
        "潜在需求": "暂无"
    }, ensure_ascii=False, indent=2)

# 3.4 个性化建议生成（核心增强点）
def generate_personalized_advice(user_input: str, profile: str) -> str:
    """基于用户画像生成个性化建议"""
    prompt = f"""
    你是贴心的AI助手，基于用户画像给个性化建议（简洁、实用、贴合用户习惯）：

    用户画像：
    {profile}

    用户当前需求：{user_input}

    建议要求：
    1. 基于用户的技术偏好/习惯给出建议（比如他常用Python就推荐Python方案）
    2. 结合他的潜在需求（比如想减少计算就推荐记忆功能）
    3. 建议不超过2句话，口语化，不要生硬
    4. 没有相关信息就说“暂无个性化建议”

    只输出建议内容，不要额外文字！
    """
    advice = llm.invoke(prompt).content.strip()
    return advice if advice != "暂无个性化建议" else f"💡 基于你的使用习惯，建议：{advice}"

# 3.5 指令记忆：召回+存储（保留原功能）
def retrieve_command_memory(query: str, threshold: float = 0.7) -> Optional[str]:
    results = command_collection.query(
        query_embeddings=[get_ollama_embedding(query)],
        n_results=1
    )
    if not results["documents"][0]:
        return None
    similarity = 1 - results["distances"][0][0]
    if similarity >= threshold:
        return results["metadatas"][0][0]["result"]
    return None

def store_command_memory(query: str, result: str):
    memory_text = f"指令：{query}\n结果：{result}"
    command_collection.upsert(
        ids=[f"cmd_{hash(query)}"],
        embeddings=[get_ollama_embedding(memory_text)],
        documents=[memory_text],
        metadatas=[{"query": query, "result": result, "created_at": datetime.now().isoformat()}]
    )

# ===================== 4. 工具函数（无修改） =====================
def execute_command(command: str) -> str:
    try:
        shell = True if os.name == "nt" else "/bin/bash"
        result = subprocess.run(
            command,
            shell=shell,
            capture_output=True,
            text=True,
            timeout=30
        )
        if result.returncode == 0:
            return f"命令执行成功：\n{result.stdout}"
        else:
            return f"命令执行失败：\n{result.stderr}"
    except Exception as e:
        return f"执行出错：{str(e)}"

def read_file(file_path: str) -> str:
    try:
        path = Path(file_path).resolve()
        if not path.is_relative_to(Path.cwd()):
            return "错误：仅允许读取当前目录下的文件！"
        with open(path, "r", encoding="utf-8") as f:
            return f"文件内容：\n{f.read()[:1000]}"
    except Exception as e:
        return f"读取文件失败：{str(e)}"

# ===================== 5. LangGraph 节点（增强版） =====================
def memory_init_node(state: EnhancedAgentState) -> EnhancedAgentState:
    """初始化记忆：加载短期+长期记忆"""
    # 加载长期用户画像
    state["user_profile"] = get_user_profile()
    # 加载短期对话记忆
    state["short_term_memory"] = short_term_memory.copy()
    # 召回指令记忆
    state["retrieved_command"] = retrieve_command_memory(state["user_input"])
    return state

def profile_update_node(state: EnhancedAgentState) -> EnhancedAgentState:
    """更新用户画像（核心增强节点）"""
    # 提取用户特征，更新长期画像
    state["user_profile"] = extract_and_update_profile(
        state["user_input"],
        state["user_profile"]
    )
    # 生成个性化建议
    state["personalized_advice"] = generate_personalized_advice(
        state["user_input"],
        state["user_profile"]
    )
    return state

def llm_decision_node(state: EnhancedAgentState) -> EnhancedAgentState:
    """LLM决策：仅当无指令记忆时执行"""
    if state["retrieved_command"]:
        # 复用指令记忆
        state["execution_result"] = f"【复用历史结果】{state['retrieved_command']}"
        return state
    
    user_input = state["user_input"]
    # 构造提示词（整合短期记忆）
    short_term_context = "\n".join([
        f"{item['role']}: {item['content']}" 
        for item in state["short_term_memory"]
    ])
    prompt = f"""
    你是本地AI Agent，整合用户短期对话记忆后执行操作：
    短期记忆：{short_term_context}
    
    仅支持：
    1. 执行命令：格式为 cmd|命令内容
    2. 读取文件：格式为 read|文件路径
    3. 无法执行：格式为 error|原因

    用户当前输入：{user_input}
    仅输出标准化指令！
    """
    response = llm.invoke(prompt).content.strip()
    if response.startswith("cmd|"):
        command = response.split("|", 1)[1]
        result = execute_command(command)
    elif response.startswith("read|"):
        file_path = response.split("|", 1)[1]
        result = read_file(file_path)
    else:
        result = f"无法解析指令：{response}"
    
    # 存储指令记忆（仅成功时）
    if not result.startswith("无法解析") and not result.startswith("执行出错"):
        store_command_memory(user_input, result)
    
    state["execution_result"] = result
    return state

def final_output_node(state: EnhancedAgentState) -> EnhancedAgentState:
    """最终输出：整合结果+建议，更新短期记忆"""
    # 整合最终回复
    final_response = f"{state['execution_result']}\n\n{state['personalized_advice']}"
    state["execution_result"] = final_response
    # 更新短期对话记忆
    update_short_term_memory(state["user_input"], final_response)
    # 更新历史记录
    state["history"].append(f"用户：{state['user_input']}")
    state["history"].append(f"Agent：{final_response}")
    return state

# ===================== 6. 构建增强版工作流 =====================
def build_enhanced_agent():
    graph = StateGraph(EnhancedAgentState)
    
    # 添加节点
    graph.add_node("memory_init", memory_init_node)
    graph.add_node("profile_update", profile_update_node)
    graph.add_node("llm_decision", llm_decision_node)
    graph.add_node("final_output", final_output_node)
    
    # 流程：初始化记忆 → 更新画像 → LLM决策 → 最终输出 → 结束
    graph.set_entry_point("memory_init")
    graph.add_edge("memory_init", "profile_update")
    graph.add_edge("profile_update", "llm_decision")
    graph.add_edge("llm_decision", "final_output")
    graph.add_edge("final_output", END)
    
    return graph.compile()

# ===================== 7. 交互入口（增强版） =====================
if __name__ == "__main__":
    agent = build_enhanced_agent()
    
    print("=== 增强记忆版 OpenClaw（越聊越了解你） ===")
    print("支持：执行命令、读取文件、记忆你的习惯、给出个性化建议")
    print("指令：exit=退出 | show profile=查看你的画像 | clear memory=清空所有记忆\n")
    
    while True:
        user_input = input("你：").strip()
        if user_input.lower() == "exit":
            print("Agent：再见！你的记忆已保存，下次见～")
            break
        if user_input.lower() == "show profile":
            # 查看当前用户画像
            profile = get_user_profile()
            print(f"\n🔍 你的专属画像：\n{profile}\n")
            continue
        if user_input.lower() == "clear memory":
            # 清空所有记忆
            profile_collection.delete(ids=profile_collection.get()["ids"])
            command_collection.delete(ids=command_collection.get()["ids"])
            short_term_memory.clear()
            print("🧹 已清空所有记忆（短期+长期）！\n")
            continue
        if not user_input:
            print("Agent：请输入有效指令～\n")
            continue
        
        # 运行增强版Agent
        initial_state = {
            "user_input": user_input,
            "short_term_memory": [],
            "user_profile": "",
            "retrieved_command": None,
            "execution_result": "",
            "personalized_advice": "",
            "history": []
        }
        result = agent.invoke(initial_state)
        
        # 输出结果
        print(f"Agent：{result['execution_result']}\n")