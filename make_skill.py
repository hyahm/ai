import json
import os
from pathlib import Path
from langchain_ollama import ChatOllama

# 你的本地LLM
llm = ChatOllama(model="llama3.2:1b", temperature=0.1)

def generate_skill(prompt: str):
    skill_name = input("输入技能名称（英文，如 weather）：").strip()
    folder = Path(f"skills/{skill_name}")
    folder.mkdir(parents=True, exist_ok=True)

    system_prompt = f"""
你是一个专业的Skill生成专家。
根据用户需求，生成标准GitHub Skill：
1. skill.py （包含execute函数）
2. manifest.json
3. README.md

用户需求：{prompt}

输出格式：
---SKILL.PY---
代码
---MANIFEST.JSON---
JSON
---README.MD---
文档
"""

    try:
        resp = llm.invoke(system_prompt)
        content = resp.content
        print(content)
        skill_py = content.split("---SKILL.PY---")[1].split("---MANIFEST.JSON---")[0].strip()
        manifest = content.split("---MANIFEST.JSON---")[1].split("---README.MD---")[0].strip()
        readme = content.split("---README.MD---")[1].strip()

        (folder / "skill.py").write_text(skill_py, encoding="utf-8")
        (folder / "manifest.json").write_text(manifest, encoding="utf-8")
        (folder / "README.md").write_text(readme, encoding="utf-8")

        print(f"✅ Skill 生成完成：{folder}")

    except Exception as e:
        print("失败：", e)

if __name__ == "__main__":
    user_req = input("输入你的技能需求：")
    generate_skill(user_req)