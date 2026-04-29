import os
from typing import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# ==========================================
# 0. 配置与状态定义 (State)
# ==========================================
# 替换为你自己的 API Key
os.environ["OPENAI_API_KEY"] = "your-api-key-here"

# 初始化大模型 (可以替换为其他支持的 LLM)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 定义贯穿所有 Agent 的全局状态
class AgentState(TypedDict):
    question: str          # 用户原始问题
    context: str           # 检索到的背景知识
    draft_answer: str      # 生成的草稿答案
    score: int             # 裁判 Agent 打分 (0-100)
    feedback: str          # 裁判 Agent 的修改建议
    iterations: int        # 当前重试次数
    max_iterations: int    # 最大重试次数

# ==========================================
# 1. 定义具体 Agent 节点 (Nodes)
# ==========================================

def retrieve_node(state: AgentState):
    """
    模拟混合检索 Agent (RAG)
    实际业务中，这里应替换为连接 Milvus / Pinecone 等向量数据库的代码
    """
    print("🔍 [检索 Agent] 正在从知识库获取相关信息...")
    question = state["question"]
    
    # 模拟检索结果
    mock_context = f"关于【{question}】的知识库记录：我们公司的退款政策是 7 天无理由退款，但需保证商品包装完好。"
    
    return {"context": mock_context, "iterations": state.get("iterations", 0)}

def generate_node(state: AgentState):
    """
    内容生成 Agent：根据检索内容和修改建议生成回答
    """
    print("✍️ [生成 Agent] 正在撰写/修改回答...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个专业的客服助手。请根据以下背景知识回答用户问题。\n背景知识：{context}"),
        ("user", "用户问题：{question}\n\n历史修改建议（如果有）：{feedback}\n\n请给出专业、友好的回答。")
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "context": state["context"],
        "question": state["question"],
        "feedback": state.get("feedback", "无")
    })
    
    return {"draft_answer": response.content}

def reflect_node(state: AgentState):
    """
    裁判 Agent (Self-Reflection)：负责评估草稿质量，发现幻觉
    """
    print("⚖️ [裁判 Agent] 正在对草稿进行审查与打分...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个严格的质检员。你需要评估客服助手的回答是否准确、不包含虚假信息，并且完全基于给定的背景知识。"),
        ("user", """
        背景知识：{context}
        用户问题：{question}
        客服回答：{draft_answer}
        
        请严格打分（0-100）。如果回答包含未在背景中提及的编造信息（幻觉），请打低分（<80），并给出修改建议。
        返回格式必须精确如下：
        分数：[数字]
        建议：[具体建议]
        """)
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "context": state["context"],
        "question": state["question"],
        "draft_answer": state["draft_answer"]
    })
    
    # 解析打分和建议 (简单解析逻辑)
    result = response.content
    try:
        score_str = result.split("分数：")[1].split("\n")[0].strip()
        score = int(score_str)
        feedback = result.split("建议：")[1].strip()
    except Exception:
        score = 50 # 解析失败默认低分
        feedback = "未能正确解析审查结果，请重新审视回答的准确性。"
        
    print(f"   -> 裁判打分: {score}/100")
    print(f"   -> 裁判反馈: {feedback}")
    
    return {
        "score": score, 
        "feedback": feedback,
        "iterations": state["iterations"] + 1
    }

def knowledge_extraction_node(state: AgentState):
    """
    知识沉淀 Agent：处理长尾和无法回答的问题
    """
    print("🚨 [知识沉淀 Agent] 触发！当前知识库无法完美解答该问题，已将其记入待补充知识库。")
    # 实际业务中，这里会写入数据库，或者触发联网搜索
    final_answer = "抱歉，您的问题涉及非常规业务，我已经将问题记录，稍后会有高级专员为您解答。"
    return {"draft_answer": final_answer}

# ==========================================
# 2. 定义工作流图 (Graph Routing)
# ==========================================

def route_evaluation(state: AgentState):
    """
    条件路由逻辑：决定下一步去哪里
    """
    if state["score"] >= 80:
        print("✅ 审核通过！输出最终结果。\n")
        return "end"
    elif state["iterations"] >= state["max_iterations"]:
        print("❌ 达到最大重试次数，转交知识沉淀 Agent。\n")
        return "escalate"
    else:
        print("🔄 审核未通过，返回重新生成...\n")
        return "rewrite"

# 初始化状态图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("Retrieve", retrieve_node)
workflow.add_node("Generate", generate_node)
workflow.add_node("Reflect", reflect_node)
workflow.add_node("Knowledge_Escalation", knowledge_extraction_node)

# 定义边（执行顺序）
workflow.set_entry_point("Retrieve")
workflow.add_edge("Retrieve", "Generate")
workflow.add_edge("Generate", "Reflect")

# 添加条件路由
workflow.add_conditional_edges(
    "Reflect",
    route_evaluation,
    {
        "end": END,
        "rewrite": "Generate", # 如果不合格，带上反馈回到生成节点重写
        "escalate": "Knowledge_Escalation"
    }
)
workflow.add_edge("Knowledge_Escalation", END)

# 编译成可执行的 Agent 链
app = workflow.compile()

# ==========================================
# 3. 运行测试
# ==========================================
if __name__ == "__main__":
    print("========================================")
    print("测试一：正常可回答的问题 (预期：一次通过或经过修改后通过)")
    inputs = {
        "question": "你们的退款政策是什么？",
        "iterations": 0,
        "max_iterations": 3
    }
    result = app.invoke(inputs)
    print(f"\n【最终输出给用户的答案】:\n{result['draft_answer']}")
    
    print("\n========================================")
    print("测试二：知识库未包含的刁钻问题 (预期：触发知识沉淀 Agent)")
    inputs_2 = {
        "question": "如果退款的时候快递丢件了，你们赔偿多少钱？", # 知识库里没有丢件赔偿信息
        "iterations": 0,
        "max_iterations": 2 # 降低重试次数加速演示
    }
    result_2 = app.invoke(inputs_2)
    print(f"\n【最终输出给用户的答案】:\n{result_2['draft_answer']}")