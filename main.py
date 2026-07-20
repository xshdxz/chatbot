"""
main.py — 多轮对话命令行机器人
===============================
三种运行模式，覆盖 LLM API 开发的核心技能：

用法：
  python main.py              → 默认：多轮对话模式
  python main.py chat         → 多轮对话模式（同默认）
  python main.py func         → Function Calling 工具调用演示
  python main.py lab          → Prompt Engineering 四组对比实验

核心概念：
  - OpenAI 兼容 SDK：改 base_url 就能切换模型厂商
  - messages 列表：LLM 的"记忆"，每轮对话都往里追加
  - Streaming：逐字输出，用户体验更好
  - Function Calling：LLM 主动要求调用外部工具
  - Prompt Engineering：同样的模型，不同的 prompt，输出天差地别
"""

import os
import sys
import json
from openai import OpenAI                                # OpenAI 官方 SDK
from dotenv import load_dotenv                           # 从 .env 文件读取环境变量
from fastapi import FastAPI
from pydantic import BaseModel,Field


# ===== 初始化 =====
load_dotenv()                                            # 加载 .env 文件，把 DEEPSEEK_API_KEY 读到环境变量

# 创建 OpenAI 客户端（指向 DeepSeek 的服务器）
# DeepSeek API 完全兼容 OpenAI SDK 接口格式，只需改 base_url 和 model
client = OpenAI(
    api_key = os.getenv("DEEPSEEK_API_KEY"),                # 从 .env 读取密钥，绝不硬编码
    base_url = "https://api.deepseek.com"                   # ← 关键！指向 DeepSeek 而不是OpenAI
)

# ======= 实例化FastAPI ========
app = FastAPI()

# ===== 解决无状态问题：定义全局内存字典存储对话历史 =====
# 键是 conversation_id，值是该对话的 messages 历史列表
conversations:dict[str,list[dict]] = {}

# ===========定义请求与响应的pydantic模型===============
class ChatRequest(BaseModel):
    message:str = Field(...,min_length=1,max_length=4096)           # 对应项目一的长度约束
    conversation_id:str = Field(default="default_room")             # 用于区分不同的聊天链路

# ========重构后的POST/chat接口==========
@app.post("/chat")
async def chat_endpoint(req:ChatRequest):
    conv_id = req.conversation_id
    # 如果当前对话 ID 是第一次聊天，初始化它的 System Prompt（沿用原项目二设定）
    if conv_id not in conversations:
        conversations[conv_id] = [
            {
                "role":"system",
                "content":"你是一个友好的 Python 编程助手。用中文回答，简洁明了。"
             }
        ]
    # 获取该会话的完整历史记录
    messages = conversations[conv_id]
    # 把本次用户发送的消息，追加到历史记录中
    messages.append({
        "role":"user",
        "content":req.message
    })
    # 调用大模型（关闭 stream 模式，直接获取完整文本返回）
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,                      # 传入带记忆的完整历史
        temperature=0.7,                        # 保持原项目二的创造力参数
        stream=False,                           # 变更为常规响应模式
    )
    # 提取完整回复内容
    reply = response.choices[0].message.content
    # 把助手的回复追加到历史中，为下一轮对话埋下“记忆基础”
    messages.append(
        {
            "role": "assistant",
            "content": reply
        }
    )
    # 返回规范的 JSON 响应
    return {
        "status":"success",
        "conversation_id":conv_id,
        "reply":reply,
        "history_length":len(messages)              # 反馈当前记忆池的消息总数
    }

# 此时 client 的行为和连 OpenAI 完全一样，所有方法名都不变：
#   client.chat.completions.create(...)

# ================================================================
# 共享工具：流式输出
# ================================================================
def stream_print(response) -> str:
    """
    流式打印 LLM 的响应并返回完整内容

    LLM 生成回复是逐 token 的（一个字一个字往外蹦），
    streaming 模式让用户立刻看到第一个字，不用等全部生成完。

    工作原理：
    response 是个迭代器，每次迭代拿到一个 chunk（一块新生成的文字），
    print(end="", flush=True) 立即显示到屏幕，不换行不缓冲。

    参数:
        response: OpenAI SDK streaming 模式的响应对象（可迭代）
    返回:
        完整的回复内容（拼接所有 chunk）
    """
    full = ""
    for chunk in response:                                      # 逐块接收
        delta = chunk.choices[0].delta                          # delta 是"增量"——新生成的那一小段
        if delta.content:                                       # 有时 delta 是空的（如首尾包）
            print(delta.content,end="",flush=True)              # 立即输出，不换行
            full += delta.content                               # 拼起来，等下要存进 messages
    print()                                                     # 输出结束后换行
    return full

# ================================================================
# 模式 1：多轮对话（默认）
# ================================================================
def model_chat() -> None:
    """
    多轮对话模式

    LLM 本身是无状态的——每次调用都是"全新"的。
    要实现"记住上文"，必须把整个对话历史放在 messages 列表里，
    每次请求都原封不动地把历史带上。
    """
    print("🤖 多轮对话模式（输入 quit 退出）")
    print("-" * 40)

    # messages 列表 = LLM 的"记忆"
    # system 消息设定 AI 的行为规则（角色、语气、知识范围）
    messages = [
        {"role":"system","content":"你是一个友好的 Python 编程助手。用中文回答，简洁明了。"}
    ]
    while True:
        # 获取用户输入
        user_input = input("\n🧑 你:").strip()
        if user_input.lower() in ["quit","exit","q"]:
            print("👋 再见！")
            break
        if not user_input:                      # 空输入跳过
            continue

        # Step 1: 把用户消息追加到历史
        messages.append({"role":"user","content":user_input})

        # Step 2: 调用 LLM（带上完整历史）
        print("🤖 助手: ", end="")
        response = client.chat.completions.create(
            model="deepseek-chat",                              # DeepSeek 的对话模型
            messages=messages,                                  # 传入完整对话历史
            temperature=0.7,                                    # 0=严谨 1=创意 1.5=放飞
            stream=True                                         # 开启流式输出
        )
        replay = stream_print(response)

        # Step 3: 把助手回复也追加到历史（下一轮对话会带上它）
        messages.append({"role":"assistant","content":replay})
        print(f"📊 当前对话共 {len(messages)} 条消息")


# ================================================================
# 模式 2：Function Calling 工具调用
# ================================================================
# Function Calling 的核心流程：
#   用户提问 → LLM 决定"我需要调工具" → 返回 tool_calls
#   → 你的代码执行工具 → 把结果发回 LLM → LLM 基于结果生成最终回答
def get_weather(city:str) -> str:
    """
    获取城市天气（模拟版）

    参数:
        city: 城市名称，如 "北京"
    返回:
        天气描述字符串

    注意：这是模拟数据，实际项目中会调用天气 API
    """
    weather_data = {
        "北京": "晴，25°C，湿度 40%",
        "上海": "多云，28°C，湿度 65%",
        "深圳": "阵雨，30°C，湿度 80%",
        "杭州": "阴，22°C，湿度 55%",
    }
    return weather_data.get(city,f"暂无{city}天气情况")

def calculate(expression:str) -> str:
    """
    安全计算数学表达式

    参数:
        expression: 数学表达式字符串，如 "(3+5)*2"
    返回:
        计算结果或错误信息

    安全措施：只允许数字和基本运算符，防止代码注入
    """
    try:
        allowed = set("0123456789+-*/().% ")
        if not all(c in allowed for c in expression):
            return "错误：表达式包含非法字符"
        return f"计算结果：{eval(expression)}"
    except Exception as e:
        return f"计算出错：{e}"

# ----- 工具的 JSON Schema -----
# 每个工具都需要按 OpenAI 格式声明自己的"接口文档"
# LLM 根据这些描述决定"这个问题该调哪个工具、传什么参数"
TOOLS = [
    {
        "type": "function",                                                     # 固定值：这是一个函数工具
        "function" :{
            "name": "get_weather",                                                  # 工具名（要和 Python 函数名一致）
            "description": "获取指定城市天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如北京、上海",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function" : {
            "name": "calculate",
            "description": "计算数学表达式，支持加减乘除和括号",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '(3+5)*2'",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]
# 工具名 → 函数对象的映射（收到 LLM 的 tool_call 后，O(1) 找到对应函数）
TOOL_MAP = {"get_weather":get_weather,"calculate":calculate}

def run_with_tools(user_query:str) -> None:
    """
    执行一次带 Function Calling 的对话

    完整流程（两次 API 调用）：
    第一次 API 调用：把用户问题和可用工具列表发给 LLM
        ↓
    LLM 返回 tool_calls（告诉你"我想调哪个工具、传什么参数"）
    或直接返回回答（不需要工具时）
        ↓
    执行工具函数，把结果发回 LLM
        ↓
    第二次 API 调用：LLM 结合工具结果生成最终回答

    参数:
        user_query: 用户的问题
    """
    # 第一次 API 调用：LLM 决定是否需要调工具
    messages = [{"role":"user","content":user_query}]
    response = client.chat.completions.create(
        model="deepseek-chat",                              # DeepSeek 的对话模型
        messages=messages,                                  # 传入完整对话历史
        tools=TOOLS,                                        # 告诉 LLM："你有这些工具可以用"
        tool_choice = "auto"                                 # "auto" = LLM 自己决定要不要调
    )
    msg = response.choices[0].message

    # 判断 LLM 是否想调工具
    if msg.tool_calls:                              # tool_calls 非空 = LLM 需要帮助
        messages.append(msg)                        # 把 LLM 的 tool_calls 请求加入历史

        # 逐个执行 LLM 请求的工具
        for tc in msg.tool_calls:
            name = tc.function.name                         # 工具名（如 "get_weather"）
            args = json.loads(tc.function.arguments)         # 参数（JSON 字符串 → dict）
            print(f"🔧 调用工具: {name}({args})")

            # 执行工具函数，**args 把 dict 展开成关键字参数
            result = TOOL_MAP[name](**args)
            print(f"📦 工具返回: {result}")

            # 把工具结果加入历史
            # role="tool" 是 Function Calling 专属角色
            # tool_call_id 让 LLM 知道这条结果对应哪个工具调用
            messages.append(
                {
                    "role":"tool",
                    "tool_call_id":tc.id,
                    "content":result,
                }
            )
        # 第二次 API 调用：LLM 基于工具结果生成最终回答
        print("🤖 最终回答: ", end="")
        final = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,                              # 现在包含了：用户问题 + tool_calls + 工具结果
            stream=True,
        )
        stream_print(final)
    else:
        # LLM 觉得不需要工具，直接回答
        print(f"🤖 直接回答: {msg.content}")

def model_func() -> None:
    """
    Function Calling 演示模式

    用三个问题演示三种场景：
    1. 需要查天气 → LLM 调 get_weather
    2. 需要算数 → LLM 调 calculate
    3. 简单问题 → LLM 不调工具，直接回答
    """
    print("🔧 Function Calling 演示\n")
    queries = [
        "北京今天天气怎么样？",                                # 触发 get_weather
        "帮我算一下 (158 + 237) * 3.14",                     # 触发 calculate
        "Python 是什么？",                                  # 无需工具，直接回答
    ]
    for q in queries:
        print(f"\n🧑 你: {q}")
        run_with_tools(q)
        print("\n" + "-" * 40)



# ================================================================
# 模式 3：Prompt Engineering 对比实验
# ================================================================
def test_prompt(system_prompt:str,user_query:str,label:str) ->None:
    """
   测试一组 prompt 的效果

   参数:
       system_prompt: 系统指令（设定 AI 的角色和行为）
       user_query: 用户问题
       label: 实验标签（用于输出区分）
   """
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role":"system","content":system_prompt},
            {"role":"user","content":user_query},
        ],
        temperature=0.7,
    )
    print(f"\n📝 {label}")
    print(f"   回答: {response.choices[0].message.content}")


def mode_lab() -> None:
    """
    Prompt Engineering 四组对比实验

    实验 1：Temperature（控制随机性）
      0.0 → 每次都一样（适合数学/代码）
      0.7 → 有一定变化（适合对话）
      1.5 → 放飞自我（适合创意写作）

    实验 2：Few-shot vs Zero-shot
      Zero-shot = 不给例子，让 AI 自己理解任务
      Few-shot = 给 3 个例子，AI 模仿格式

    实验 3：Chain-of-Thought（思维链）
      无 CoT = 直接给答案
      有 CoT = 分步推理 → 答案更准确

    实验 4：角色设定
      同一个问题 "什么是 API？"
      小学老师 → 比喻和简单词汇
      架构师 → 专业术语和严谨表述
    """
    print("🔬 Prompt Engineering 对比实验\n")

    # --- 实验 1：Temperature 对比 ---
    # Temperature 控制 LLM 输出的"随机性"
    # 0.0 = 确定性最高（每次问同一个问题，答案几乎一样）
    # 1.5 = 随机性很高（每次答案都可能不同）
    print("=" * 50)
    print("实验 1：Temperature 对比（同一问题，不同温度）")
    for temp in [0.0, 0.7, 1.5]:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "用一句话介绍 Python"}],
            temperature=temp,                            # ← 唯一变化的参数
        )
        print(f"  T={temp}: {response.choices[0].message.content}")

    # --- 实验 2：Few-shot vs Zero-shot ---
    # Few-shot learning = 在 prompt 里给例子，让 LLM 模仿
    # 不需要微调模型，只需要写好 prompt
    print("\n" + "=" * 50)
    print("实验 2：Few-shot vs Zero-shot（翻译任务）")
    test_prompt("你是一个翻译助手。", "机器学习",
                "Zero-shot（不给例子）")
    test_prompt(
        "你是一个翻译助手。请按以下格式翻译：\n"
        "输入：人工智能 → 输出：Artificial Intelligence\n"
        "输入：深度学习 → 输出：Deep Learning\n"
        "输入：自然语言处理 → 输出：Natural Language Processing",
        "机器学习",
        "Few-shot（给了3个例子）"
    )

    # --- 实验 3：Chain-of-Thought（思维链）---
    # CoT = 让 LLM 分步推理，而非一步跳到答案
    # 这是提升 LLM 数学/逻辑能力的核心技巧
    print("\n" + "=" * 50)
    print("实验 3：Chain-of-Thought 思维链（数学题）")
    test_prompt("你是一个数学助手。直接给出答案。",
                "一个班级有 45 人，男生比女生多 7 人，问男生有多少人？",
                "无 CoT（直接回答）")
    test_prompt(
        "你是一个数学助手。请按以下步骤思考：\n"
        "1. 理解问题，列出已知条件\n2. 设未知数，列出方程\n"
        "3. 逐步求解\n4. 验证答案\n5. 给出最终答案",
        "一个班级有 45 人，男生比女生多 7 人，问男生有多少人？",
        "有 CoT（分步思考）"
    )

    # --- 实验 4：角色设定 ---
    # 同一个问题，不同的 system prompt → 完全不同的回答风格
    print("\n" + "=" * 50)
    print("实验 4：角色设定对输出的影响")
    test_prompt("解释什么是 API。", "什么是 API？", "无角色")
    test_prompt("你是一个教小学生编程的老师，用最简单的话解释，多用比喻。",
                "什么是 API？", "角色：小学老师")
    test_prompt("你是一个资深后端架构师，用专业术语解释，要严谨准确。",
                "什么是 API？", "角色：架构师")



# ================================================================
# 主入口：根据命令行参数选择模式
# ================================================================
if __name__ == "__main__":
    # sys.argv[0] = 脚本名（main.py）
    # sys.argv[1] = 第一个参数（如 "func"）
    # 没有参数时默认为 "chat"
    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"

    if mode == "func":
        model_func()
    elif mode == "lab":
        mode_lab()
    else:                                       # "chat" 或任何不认识的值 → 对话模式
        model_chat()