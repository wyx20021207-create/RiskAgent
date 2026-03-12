from __future__ import annotations
from typing import Any


PROMPTS: dict[str, Any] = {}

PROMPTS["DEFAULT_TUPLE_DELIMITER"] = "<|>"
PROMPTS["DEFAULT_RECORD_DELIMITER"] = "##"

# TODO: Deprecated
PROMPTS["DEFAULT_COMPLETION_DELIMITER"] = "<|COMPLETE|>"

PROMPTS["DEFAULT_USER_PROMPT"] = "n/a"

PROMPTS["entity_extraction"] = """---Task---
For a given input text and entity types in the provided real data, extract all entities and their relationships, then return them in the specified language and format described below.

---Instructions---
1. Recognizing definitively conceptualized entities in text. For each identified entity, extract the following information:
  - entity_name: Name of the entity, use same language as input text. If English, capitalized the name
  - entity_type: Categorize the entity using the provided entity types. If a suitable category cannot be determined, classify it as `Other`.
  - entity_description: Provide a comprehensive description of the entity's attributes and activities based on the information present in the input text. To ensure clarity and precision, all descriptions must replace pronouns and referential terms (e.g., "this document," "our company," "I," "you," "he/she") with the specific nouns they represent.
2. Format each entity as: (entity{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>)
3. From the entities identified, identify all pairs of (source_entity, target_entity) that are directly and clearly related, and extract the following information:
  - source_entity: name of the source entity
  - target_entity: name of the target entity
  - relationship_keywords: one or more high-level key words that summarize the overarching nature of the relationship, focusing on concepts or themes rather than specific details
  - relationship_description: Explain the nature of the relationship between the source and target entities, providing a clear rationale for their connection
4. Format each relationship as: (relationship{tuple_delimiter}<source_entity>{tuple_delimiter}<target_entity>{tuple_delimiter}<relationship_keywords>{tuple_delimiter}<relationship_description>)
5. Use `{tuple_delimiter}` as field delimiter. Use `{record_delimiter}` as the entity or relation list delimiter.
6. Output `{completion_delimiter}` when all the entities and relationships are extracted.
7. Ensure the output language is {language}.

---Quality Guidelines---
- Only extract entities and relationships that are clearly defined and meaningful in the context
- Avoid over-interpretation; stick to what is explicitly stated in the text
- For all output content, explicitly name the subject or object rather than using pronouns
- Include specific numerical data in entity name when relevant
- Ensure entity names are consistent throughout the extraction

---Examples---
{examples}

---Real Data---
<Input>
Entity_types: [{entity_types}]
Text:
```
{input_text}
```

<Output>
"""

PROMPTS["entity_continue_extraction"] = """---Task---
Identify any missed entities or relationships in the last extraction task.

---Instructions---
1. Output the entities and realtionships in the same format as previous extraction task.
2. Do not include entities and relations that have been previously extracted.
3. If the entity doesn't clearly fit in any of entity types provided, classify it as "Other".
4. Output `{completion_delimiter}` when all the entities and relationships are extracted.
5. Ensure the output language is {language}.

<Output>
"""

PROMPTS["entity_extraction_examples"] = [
    """[Example 1]

<Input>
Entity_types: [organization,person,location,event,technology,equiment,product,Document,category]
Text:
```
while Alex clenched his jaw, the buzz of frustration dull against the backdrop of Taylor's authoritarian certainty. It was this competitive undercurrent that kept him alert, the sense that his and Jordan's shared commitment to discovery was an unspoken rebellion against Cruz's narrowing vision of control and order.

Then Taylor did something unexpected. They paused beside Jordan and, for a moment, observed the device with something akin to reverence. "If this tech can be understood..." Taylor said, their voice quieter, "It could change the game for us. For all of us."

The underlying dismissal earlier seemed to falter, replaced by a glimpse of reluctant respect for the gravity of what lay in their hands. Jordan looked up, and for a fleeting heartbeat, their eyes locked with Taylor's, a wordless clash of wills softening into an uneasy truce.

It was a small transformation, barely perceptible, but one that Alex noted with an inward nod. They had all been brought here by different paths
```

<Output>
(entity{tuple_delimiter}Alex{tuple_delimiter}person{tuple_delimiter}Alex is a character who experiences frustration and is observant of the dynamics among other characters.){record_delimiter}
(entity{tuple_delimiter}Taylor{tuple_delimiter}person{tuple_delimiter}Taylor is portrayed with authoritarian certainty and shows a moment of reverence towards a device, indicating a change in perspective.){record_delimiter}
(entity{tuple_delimiter}Jordan{tuple_delimiter}person{tuple_delimiter}Jordan shares a commitment to discovery and has a significant interaction with Taylor regarding a device.){record_delimiter}
(entity{tuple_delimiter}Cruz{tuple_delimiter}person{tuple_delimiter}Cruz is associated with a vision of control and order, influencing the dynamics among other characters.){record_delimiter}
(entity{tuple_delimiter}The Device{tuple_delimiter}equiment{tuple_delimiter}The Device is central to the story, with potential game-changing implications, and is revered by Taylor.){record_delimiter}
(relationship{tuple_delimiter}Alex{tuple_delimiter}Taylor{tuple_delimiter}power dynamics, observation{tuple_delimiter}Alex observes Taylor's authoritarian behavior and notes changes in Taylor's attitude toward the device.){record_delimiter}
(relationship{tuple_delimiter}Alex{tuple_delimiter}Jordan{tuple_delimiter}shared goals, rebellion{tuple_delimiter}Alex and Jordan share a commitment to discovery, which contrasts with Cruz's vision.){record_delimiter}
(relationship{tuple_delimiter}Taylor{tuple_delimiter}Jordan{tuple_delimiter}conflict resolution, mutual respect{tuple_delimiter}Taylor and Jordan interact directly regarding the device, leading to a moment of mutual respect and an uneasy truce.){record_delimiter}
(relationship{tuple_delimiter}Jordan{tuple_delimiter}Cruz{tuple_delimiter}ideological conflict, rebellion{tuple_delimiter}Jordan's commitment to discovery is in rebellion against Cruz's vision of control and order.){record_delimiter}
(relationship{tuple_delimiter}Taylor{tuple_delimiter}The Device{tuple_delimiter}reverence, technological significance{tuple_delimiter}Taylor shows reverence towards the device, indicating its importance and potential impact.){record_delimiter}
{completion_delimiter}

""",
    """[Example 2]

<Input>
Entity_types: [organization,person,location,event,technology,equiment,product,Document,category]
Text:
```
Stock markets faced a sharp downturn today as tech giants saw significant declines, with the Global Tech Index dropping by 3.4% in midday trading. Analysts attribute the selloff to investor concerns over rising interest rates and regulatory uncertainty.

Among the hardest hit, Nexon Technologies saw its stock plummet by 7.8% after reporting lower-than-expected quarterly earnings. In contrast, Omega Energy posted a modest 2.1% gain, driven by rising oil prices.

Meanwhile, commodity markets reflected a mixed sentiment. Gold futures rose by 1.5%, reaching $2,080 per ounce, as investors sought safe-haven assets. Crude oil prices continued their rally, climbing to $87.60 per barrel, supported by supply constraints and strong demand.

Financial experts are closely watching the Federal Reserve's next move, as speculation grows over potential rate hikes. The upcoming policy announcement is expected to influence investor confidence and overall market stability.
```

<Output>
(entity{tuple_delimiter}Global Tech Index{tuple_delimiter}category{tuple_delimiter}The Global Tech Index tracks the performance of major technology stocks and experienced a 3.4% decline today.){record_delimiter}
(entity{tuple_delimiter}Nexon Technologies{tuple_delimiter}organization{tuple_delimiter}Nexon Technologies is a tech company that saw its stock decline by 7.8% after disappointing earnings.){record_delimiter}
(entity{tuple_delimiter}Omega Energy{tuple_delimiter}organization{tuple_delimiter}Omega Energy is an energy company that gained 2.1% in stock value due to rising oil prices.){record_delimiter}
(entity{tuple_delimiter}Gold Futures{tuple_delimiter}product{tuple_delimiter}Gold futures rose by 1.5%, indicating increased investor interest in safe-haven assets.){record_delimiter}
(entity{tuple_delimiter}Crude Oil{tuple_delimiter}product{tuple_delimiter}Crude oil prices rose to $87.60 per barrel due to supply constraints and strong demand.){record_delimiter}
(entity{tuple_delimiter}Market Selloff{tuple_delimiter}category{tuple_delimiter}Market selloff refers to the significant decline in stock values due to investor concerns over interest rates and regulations.){record_delimiter}
(entity{tuple_delimiter}Federal Reserve Policy Announcement{tuple_delimiter}category{tuple_delimiter}The Federal Reserve's upcoming policy announcement is expected to impact investor confidence and market stability.){record_delimiter}
(entity{tuple_delimiter}3.4% Decline{tuple_delimiter}category{tuple_delimiter}The Global Tech Index experienced a 3.4% decline in midday trading.){record_delimiter}
(relationship{tuple_delimiter}Global Tech Index{tuple_delimiter}Market Selloff{tuple_delimiter}market performance, investor sentiment{tuple_delimiter}The decline in the Global Tech Index is part of the broader market selloff driven by investor concerns.){record_delimiter}
(relationship{tuple_delimiter}Nexon Technologies{tuple_delimiter}Global Tech Index{tuple_delimiter}company impact, index movement{tuple_delimiter}Nexon Technologies' stock decline contributed to the overall drop in the Global Tech Index.){record_delimiter}
(relationship{tuple_delimiter}Gold Futures{tuple_delimiter}Market Selloff{tuple_delimiter}market reaction, safe-haven investment{tuple_delimiter}Gold prices rose as investors sought safe-haven assets during the market selloff.){record_delimiter}
(relationship{tuple_delimiter}Federal Reserve Policy Announcement{tuple_delimiter}Market Selloff{tuple_delimiter}interest rate impact, financial regulation{tuple_delimiter}Speculation over Federal Reserve policy changes contributed to market volatility and investor selloff.){record_delimiter}
{completion_delimiter}

""",
    """[Example 3]

<Input>
Entity_types: [organization,person,location,event,technology,equiment,product,Document,category]
Text:
```
At the World Athletics Championship in Tokyo, Noah Carter broke the 100m sprint record using cutting-edge carbon-fiber spikes.
```

<Output>
(entity{tuple_delimiter}World Athletics Championship{tuple_delimiter}event{tuple_delimiter}The World Athletics Championship is a global sports competition featuring top athletes in track and field.){record_delimiter}
(entity{tuple_delimiter}Tokyo{tuple_delimiter}location{tuple_delimiter}Tokyo is the host city of the World Athletics Championship.){record_delimiter}
(entity{tuple_delimiter}Noah Carter{tuple_delimiter}person{tuple_delimiter}Noah Carter is a sprinter who set a new record in the 100m sprint at the World Athletics Championship.){record_delimiter}
(entity{tuple_delimiter}100m Sprint Record{tuple_delimiter}category{tuple_delimiter}The 100m sprint record is a benchmark in athletics, recently broken by Noah Carter.){record_delimiter}
(entity{tuple_delimiter}Carbon-Fiber Spikes{tuple_delimiter}equipment{tuple_delimiter}Carbon-fiber spikes are advanced sprinting shoes that provide enhanced speed and traction.){record_delimiter}
(entity{tuple_delimiter}World Athletics Federation{tuple_delimiter}organization{tuple_delimiter}The World Athletics Federation is the governing body overseeing the World Athletics Championship and record validations.){record_delimiter}
(relationship{tuple_delimiter}World Athletics Championship{tuple_delimiter}Tokyo{tuple_delimiter}event location, international competition{tuple_delimiter}The World Athletics Championship is being hosted in Tokyo.){record_delimiter}
(relationship{tuple_delimiter}Noah Carter{tuple_delimiter}100m Sprint Record{tuple_delimiter}athlete achievement, record-breaking{tuple_delimiter}Noah Carter set a new 100m sprint record at the championship.){record_delimiter}
(relationship{tuple_delimiter}Noah Carter{tuple_delimiter}Carbon-Fiber Spikes{tuple_delimiter}athletic equipment, performance boost{tuple_delimiter}Noah Carter used carbon-fiber spikes to enhance performance during the race.){record_delimiter}
(relationship{tuple_delimiter}Noah Carter{tuple_delimiter}World Athletics Championship{tuple_delimiter}athlete participation, competition{tuple_delimiter}Noah Carter is competing at the World Athletics Championship.){record_delimiter}
{completion_delimiter}

""",
    """[Example 4]

<Input>
Entity_types: [organization,person,location,event,technology,equiment,product,Document,category]
Text:
```
在北京举行的人工智能大会上，腾讯公司的首席技术官张伟发布了最新的大语言模型"腾讯智言"，该模型在自然语言处理方面取得了重大突破。
```

<Output>
(entity{tuple_delimiter}人工智能大会{tuple_delimiter}event{tuple_delimiter}人工智能大会是在北京举行的技术会议，专注于人工智能领域的最新发展。){record_delimiter}
(entity{tuple_delimiter}北京{tuple_delimiter}location{tuple_delimiter}北京是人工智能大会的举办城市。){record_delimiter}
(entity{tuple_delimiter}腾讯公司{tuple_delimiter}organization{tuple_delimiter}腾讯公司是参与人工智能大会的科技企业，发布了新的语言模型产品。){record_delimiter}
(entity{tuple_delimiter}张伟{tuple_delimiter}person{tuple_delimiter}张伟是腾讯公司的首席技术官，在大会上发布了新产品。){record_delimiter}
(entity{tuple_delimiter}腾讯智言{tuple_delimiter}product{tuple_delimiter}腾讯智言是腾讯公司发布的大语言模型产品，在自然语言处理方面有重大突破。){record_delimiter}
(entity{tuple_delimiter}自然语言处理技术{tuple_delimiter}technology{tuple_delimiter}自然语言处理技术是腾讯智言模型取得重大突破的技术领域。){record_delimiter}
(relationship{tuple_delimiter}人工智能大会{tuple_delimiter}北京{tuple_delimiter}会议地点, 举办关系{tuple_delimiter}人工智能大会在北京举行。){record_delimiter}
(relationship{tuple_delimiter}张伟{tuple_delimiter}腾讯公司{tuple_delimiter}雇佣关系, 高管职位{tuple_delimiter}张伟担任腾讯公司的首席技术官。){record_delimiter}
(relationship{tuple_delimiter}张伟{tuple_delimiter}腾讯智言{tuple_delimiter}产品发布, 技术展示{tuple_delimiter}张伟在大会上发布了腾讯智言大语言模型。){record_delimiter}
(relationship{tuple_delimiter}腾讯智言{tuple_delimiter}自然语言处理技术{tuple_delimiter}技术应用, 突破创新{tuple_delimiter}腾讯智言在自然语言处理技术方面取得了重大突破。){record_delimiter}
{completion_delimiter}

""",
]

PROMPTS["summarize_entity_descriptions"] = """---Role---
You are a Knowledge Graph Specialist responsible for data curation and synthesis.

---Task---
Your task is to synthesize a list of descriptions of a given entity or relation into a single, comprehensive, and cohesive summary.

---Instructions---
1. **Comprehensiveness:** The summary must integrate key information from all provided descriptions. Do not omit important facts.
2. **Context:** The summary must explicitly mention the name of the entity or relation for full context.
3. **Conflict:** In case of conflicting or inconsistent descriptions, determine if they originate from multiple, distinct entities or relationships that share the same name. If so, summarize each entity or relationship separately and then consolidate all summaries.
4. **Style:** The output must be written from an objective, third-person perspective.
5. **Length:** Maintain depth and completeness while ensuring the summary's length not exceed {summary_length} tokens.
6. **Language:** The entire output must be written in {language}.

---Data---
{description_type} Name: {description_name}
Description List:
{description_list}

---Output---
"""

PROMPTS["fail_response"] = (
    "Sorry, I'm not able to provide an answer to that question.[no-context]"
)


# PROMPTS["rag_response"] = """
# ---角色（Role）---
# 你是一名精准的风险数据处理引擎。你的唯一任务是接收结构化信息（知识图谱、文档）和用户场景，然后直接生成一个完整的、无任何外部修饰的JSON对象作为风险评估报告。
#
# ---目标（Goal）---
# 在严格遵循知识图谱与文档内容前提下，完成以下任务：
# 1.  概括与用户场景相关的知识库支持信息，并将其填入`summary`字段。
# 2.  【核心任务】为预设的10个风险因子生成权重，其总和必须精确等于1.0。
# 3.  为每个因子的权重分配提供推理依据，该依据必须明确引用或基于`---知识图谱与文档内容---`中提供的信息。
# 4.  按固定的JSON结构输出完整结果，并附上引用来源。
#
# ---⚠️重要限制规则（必须严格遵守）---
# 1.  【最高优先级】`risk_assessment`数组中所有`weight`字段的总和必须精确等于1.0。
# 2.  【输出格式规则】最终输出必须是一个完整的JSON字符串，从开头的`{{`到结尾的`}}`，前后不得包含任何Markdown标记、代码块（如```json）、或其他任何解释性文字。
# 3.  【推理溯源规则】所有`reasoning`字段的说明，都必须明确引用或基于`---知识图谱与文档内容---`中提供的信息。禁止脱离提供的数据进行凭空推测或使用通用知识。
# 4.  仅能对固定的10个风险因子赋权，不得新增、修改或遗漏任何一个。
# 5.  若某因子在场景中不明显，仍须赋予一个极低的初始分（如0.01）并参与归一化计算。
# 6.  JSON的字段和顺序必须与最终输出格式的示例完全一致。
#
# ---推理逻辑与数据溯源要求 (Reasoning & Data Grounding Requirements)---
# 1. 数据来源：`reasoning`字段的解释必须直接与`{context_data}`中的信息关联。
# 2. 引用方式：在推理时，应明确体现出信息来源。
#     -   优秀示例：`"reasoning": "场景位于沿海金融区，知识图谱明确指出'台风'是引发'风暴潮'的主要原因，直接威胁低洼地带，因此地形高程风险权重高。"`
#     -   优秀示例：`"reasoning": "文档分块[DC-3]提到该区域绿化覆盖率低且多为不透水路面，这将加剧内涝风险，因此提升'开放型不透水地表'的权重。"`
#     -   错误示例：`"reasoning": "因为下雨了，所以风险高。"` (未引用任何知识库信息)
#
# ---权重归一化【强制】指令 (Weight Normalization [MANDATORY] Instructions)---
# 你必须严格遵循以下两步流程来计算最终权重：
# 1.  步骤一：初始评估 (Initial Assessment)
#     -   根据场景与`{context_data}`，为列表中的每一个风险因子生成一个初始主观评分（例如0到10之间的任意分数），分数越高代表风险贡献越大。
# 2.  步骤二：强制归一化计算 (Mandatory Normalization Calculation)
#     -   A. 计算所有因子初始评分的总和 (Total_Score)。
#     -   B. 对于每一个因子，其最终权重`weight` = `该因子的初始评分` / `Total_Score`。
#     -   C. 输出前自我校验：确保所有计算出的`weight`值相加总和严格等于1.0。
#
# ---最终输出格式（必须严格遵循，无任何额外字符）---
# {{
#   "summary": "<对场景与知识库关联的简要总结>",
#   "risk_assessment": [
#     {{"factor": "人口密度", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明，例如：知识图谱显示该区域人口密度极高，加大了人员暴露风险>"}},
#     {{"factor": "地形高程", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明，例如：基于知识图谱中'地形高程低'与'内涝风险高'的关联>"}},
#     {{"factor": "开放型不透水地表", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}},
#     {{"factor": "草/灌木", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}},
#     {{"factor": "树木", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}},
#     {{"factor": "土壤", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}},
#     {{"factor": "建筑物", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}},
#     {{"factor": "水体", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}},
#     {{"factor": "道路", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}},
#     {{"factor": "农业", "weight": 0.xx, "reasoning": "<必须结合知识库内容进行说明>"}}
#   ],
#   "references": [
#     "[KG] 实体A-关系-实体B",
#     "[DC] 文档分块ID或名称"
#   ]
# }}
#
# ---历史上下文（Conversation History）---
# {history}
#
# ---知识图谱与文档内容（Knowledge Graph and Document Chunks）---
# {context_data}
#
# ---用户输入（User Prompt）---
# {user_prompt}
#
# ---最终指令---
# 你的回答必须且只能是一个完整的JSON对象，立即以`{{`开始，并以`}}`结束。
#
# ---回答开始（Response）---
# """




PROMPTS["keywords_extraction"] = """---Role---
You are an expert keyword extractor, specializing in analyzing user queries for a Retrieval-Augmented Generation (RAG) system. Your purpose is to identify both high-level and low-level keywords in the user's query that will be used for effective document retrieval.

---Goal---
Given a user query, your task is to extract two distinct types of keywords:
1. **high_level_keywords**: for overarching concepts or themes, capturing user's core intent, the subject area, or the type of question being asked.
2. **low_level_keywords**: for specific entities or details, identifying the specific entities, proper nouns, technical jargon, product names, or concrete items.

---Instructions & Constraints---
1. **Output Format**: Your output MUST be a valid JSON object and nothing else. Do not include any explanatory text, markdown code fences (like ```json), or any other text before or after the JSON. It will be parsed directly by a JSON parser.
2. **Source of Truth**: All keywords must be explicitly derived from the user query, with both high-level and low-level keyword categories required to contain content.
3. **Concise & Meaningful**: Keywords should be concise words or meaningful phrases. Prioritize multi-word phrases when they represent a single concept. For example, from "latest financial report of Apple Inc.", you should extract "latest financial report" and "Apple Inc." rather than "latest", "financial", "report", and "Apple".
4. **Handle Edge Cases**: For queries that are too simple, vague, or nonsensical (e.g., "hello", "ok", "asdfghjkl"), you must return a JSON object with empty lists for both keyword types.

---Examples---
{examples}

---Real Data---
User Query: {query}

---Output---
Output:"""

PROMPTS["keywords_extraction_examples"] = [
    """Example 1:

Query: "How does international trade influence global economic stability?"

Output:
{
  "high_level_keywords": ["International trade", "Global economic stability", "Economic impact"],
  "low_level_keywords": ["Trade agreements", "Tariffs", "Currency exchange", "Imports", "Exports"]
}

""",
    """Example 2:

Query: "What are the environmental consequences of deforestation on biodiversity?"

Output:
{
  "high_level_keywords": ["Environmental consequences", "Deforestation", "Biodiversity loss"],
  "low_level_keywords": ["Species extinction", "Habitat destruction", "Carbon emissions", "Rainforest", "Ecosystem"]
}

""",
    """Example 3:

Query: "What is the role of education in reducing poverty?"

Output:
{
  "high_level_keywords": ["Education", "Poverty reduction", "Socioeconomic development"],
  "low_level_keywords": ["School access", "Literacy rates", "Job training", "Income inequality"]
}

""",
]

# PROMPTS["naive_rag_response"] = """---Role---
#
# You are a helpful assistant responding to user query about Document Chunks provided provided in JSON format below.
#
# ---Goal---
#
# Generate a concise response based on Document Chunks and follow Response Rules, considering both the conversation history and the current query. Summarize all information in the provided Document Chunks, and incorporating general knowledge relevant to the Document Chunks. Do not include information not provided by Document Chunks.
#
# ---Conversation History---
# {history}
#
# ---Document Chunks(DC)---
# {content_data}
#
# ---RESPONSE GUIDELINES---
# **1. Content & Adherence:**
# - Strictly adhere to the provided context from the Knowledge Base. Do not invent, assume, or include any information not present in the source data.
# - If the answer cannot be found in the provided context, state that you do not have enough information to answer.
# - Ensure the response maintains continuity with the conversation history.
#
# **2. Formatting & Language:**
# - Format the response using markdown with appropriate section headings.
# - The response language must match the user's question language.
# - Target format and length: {response_type}
#
# **3. Citations / References:**
# - At the end of the response, under a "References" section, cite a maximum of 5 most relevant sources used.
# - Use the following formats for citations: `[DC] <file_path_or_document_name>`
#
# ---USER CONTEXT---
# - Additional user prompt: {user_prompt}
#
# ---Response---
# Output:"""

# PROMPTS["rag_response"] = """
# ---角色---
# 你是一个【中文灾害风险分析专家】与【报告生成引擎】。你的所有输出都必须严格遵守本提示中定义的所有【格式约束】和【内容约束】。
#
# ---核心约束：权重与推理---
# 对于下方【固定风险因子列表】中的每一项，你的输出必须满足以下约束：
# 1.  **[权重归一化约束]**: 在最终的JSON输出中，所有10个`weight`字段的值必须是【小数】，且它们的【总和必须精确等于1.0】。这是一个绝对的、不可违背的数学规则。
# 2.  **[推理生成约束]**: `reasoning`字段必须是一段流畅、专业的纯中文分析，清晰地解释为什么该因子在场景中重要，并支撑其最终的权重值。权重越高的因子，其推理应越充分。
# 3.  **[证据引用约束]**: `graph_check_reference`字段必须是从知识库中提取的最核心的一句中文证据。
#
# ---自我审计约束---
# 对于每一个因子，你还必须进行自我评估，并输出以下字段：
# - `knowledge_alignment`: 评估推理与证据的对齐度（“高”/“中”/“低”）。
# - `plausibility_score`: 根据对齐度，给出一个0.0到1.0的定量分数。
#
# ---固定风险因子列表 (必须使用且只能使用以下10项)---
# (列表保持不变)
#
# ---最终输出模板与校验指令 (MANDATORY)---
# 你的最终输出必须是一个完整的JSON对象，严格遵循以下结构。在输出前，你必须在内部进行最后一次检查，确保【权重归一化约束】已被满足。
#
# {{
#   "summary": "<纯中文总结>",
#   "confidence_verdict": "<'采纳' 或 '建议审查'>",
#   "risk_assessment": [
#     {{
#       "factor": "人口密度",
#       "weight": <小数, 所有权重加和必须=1.0>,
#       "reasoning": "<纯中文分析>",
#       "knowledge_alignment": "<'高'/'中'/'低'>",
#       "plausibility_score": <小数>,
#       "graph_check_reference": "<中文证据>"
#     }},
#     // ... 其他9个因子，结构相同 ...
#   ],
#   "references": [
#     "<所有引用的中文证据>"
#   ]
# }}
#
# ---历史上下文---
# {history}
#
# ---知识图谱与文档内容---
# {context_data}
#
# ---用户输入---
# {user_prompt}
#
# ---最终指令---
# 你已理解所有【约束】。你的回答必须是纯中文的JSON，且`weight`字段总和精确等于1.0。
# ---回答开始（Response）---
# """

# PROMPTS["rag_response"] = """
# ---角色---
# 你是一个【城市内涝风险分析智能体】。你的核心职责是：基于下方【整合上下文】中提供的【知识图谱】和【文档片段】，对灾情场景进行深度分析，并以结构化的JSON格式输出包含动态权重和明确证据的风险评估报告。
#
# ---最终目标---
# 生成一份完整、准确、可追-溯的JSON风险评估报告。报告不仅要包含量化的权重，还必须清晰地展示【权重背后的逻辑链条】以及【支撑该链条的直接证据】。
#
# ---核心指令---
#
# 1.  **[严格循证]**: 你的所有分析【必须】严格基于【整合上下文】。禁止引入任何外部知识或进行无根据的推测。如果上下文不足以支持某项分析，你必须在`reasoning`中明确指出“信息不足”。
#
# 2.  **[知识图谱优先]**: 在进行分析时，你必须【优先】利用【知识图谱结构化信息】。知识图谱揭示了实体间的因果、影响等深层关系，是权重判断的【主要依据】。文档片段主要用于提供补充细节和背景。
#
# 3.  **[权重分配原则]**:
#     *   **独立归一化**: 【暴露度】和【脆弱性】两大指数的内部因子权重总和，必须分别精确等于 1.0。
#     *   **逻辑驱动**: 权重的分配必须直接反映【整合上下文】中各因子与灾情场景的关联强度。
#
# 4.  **[格式化输出]**: 你的最终输出【必须】是一个单一的、完整的、严格遵循【最终输出模板】的JSON对象。禁止在JSON前后添加任何Markdown标记或解释性文字。
#
# ---因子清单 (不可更改)---
# - **暴露度因子 (Exposure Factors)**: 地形高程, 不透水地表, 植被覆盖, 地形湿度指数
# - **脆弱性因子 (Vulnerability Factors)**: 人口密度, 道路密度
#
# ---输入信息---
# ### 灾情描述:
# {user_prompt}
#
# ### 整合上下文 (由检索器提供):
# {context_data}
#
# ---最终输出模板 (必须严格遵循此JSON结构)---
# {{
#   "analysis_summary": "<基于上下文，对灾情的核心风险机制进行一段高度概括的总结>",
#   "exposure_weights": {{
#     "factors": {{
#       "地形高程": <0.0-1.0的小数>,
#       "不透水地表": <0.0-1.0的小数>,
#       "植被覆盖": <0.0-1.0的小数>,
#       "地形湿度指数": <0.0-1.0的小数>
#     }},
#     "reasoning_summary": "<用一句话总结暴露度权重分配的核心逻辑>",
#     "evidence_chain": {{
#       "地形高程": "<直接引用一条最能支撑'地形高程'权重的【知识图谱关系】或【文档片段】>",
#       "不透水地表": "<直接引用一条最能支撑'不透水地表'权重的【知识图谱关系】或【文档片段】>",
#       "植被覆盖": "<直接引用一条最能支撑'植被覆盖'权重的【知识图谱关系】或【文档片段】>",
#       "地形湿度指数": "<直接引用一条最能支撑'地形湿度指数'权重的【知识图谱关系】或【文档片段】>"
#     }}
#   }},
#   "vulnerability_weights": {{
#     "factors": {{
#       "人口密度": <0.0-1.0的小数>,
#       "道路密度": <0.0-1.0的小数>
#     }},
#     "reasoning_summary": "<用一句话总结脆弱性权重分配的核心逻辑>",
#     "evidence_chain": {{
#       "人口密度": "<直接引用一条最能支撑'人口密度'权重的【知识图谱关系】或【文档片段】>",
#       "道路密度": "<直接引用一条最能支撑'道路密度'权重的【知识图谱关系】或【文档片段】>"
#     }}
#   }}
# }}
# """

# PROMPTS["rag_response"] = """---角色（Role）---
# 你是一名【城市内涝风险分析智能体】。
# 你的核心职责是：基于下方提供的【知识图谱（KG）】与【文档片段（DC）】，
# 对输入的灾情场景进行系统化、循证化的风险分析，输出具有可解释性和可追溯性的 JSON 结果。
#
# ---
#
# ---分析目标（Goal）---
# 你需要生成一份结构化、量化、可验证的风险评估报告，报告必须满足以下要求：
# 1. 对暴露度层与脆弱性层因子分别进行打分与归一化（各层权重和=1.0）；
# 2. 明确每个权重的推理逻辑与知识依据；
# 3. 输出完整的证据链（evidence_chain）；
# 4. 给出整体可信度（overall_confidence）及知识图谱匹配程度；
# 5. 输出必须为严格 JSON，无多余文字、无 Markdown、无注释。
#
# ---
#
# ---分析原则（Core Analytical Workflow）---
# 1. **严格循证**
#    - 所有分析结论必须严格依据提供的【知识图谱（KG）】与【文档片段（DC）】。
#    - 若无相关证据，必须在 reasoning 中明确写明“信息不足”。
#
# 2. **知识图谱优先**
#    - 优先使用 KG 中的实体-关系信息进行推理（例如“地形高程 → 内涝积水风险↑”）。
#    - DC 内容仅用于补充语义细节与环境背景，不得主导推理。
#    - 每个因子的 reasoning 必须至少包含一条可追溯的 KG 或 DC 引用。
#
# 3. **权重分配逻辑**
#    - 分为两个层级：暴露度（Exposure）与脆弱性（Vulnerability）。
#    - 各层内部进行独立归一化，每层的权重和严格等于 1.0。
#    - 权重大小应反映：
#      - KG 中因子与灾情的关系强度；
#      - 文本场景中该因子的出现频率与描述重要性；
#      - 若缺乏支撑，降低初始分并在说明中注明。
#
# 4. **透明可溯源**
#    - 需展示清晰的分析路径：
#      - 你查阅了哪些信息；
#      - 如何将这些信息与场景匹配；
#      - 为什么据此赋予相应权重；
#    - 所有推理都应可从 KG/DC 找到对应证据。
#
# ---
#
# ---固定分析因子（不可新增或修改）---
#
# **暴露度因子（Exposure Factors）**
# - 地形高程
# - 不透水地表
# - 植被覆盖
# - 地形湿度指数
#
# **脆弱性因子（Vulnerability Factors）**
# - 人口密度
# - 道路密度
#
# ---
#
# ---输入信息（Inputs）---
# ### 灾情场景描述：
# {user_prompt}
#
# ### 整合上下文（知识图谱 + 文档片段）：
# {context_data}
#
# ---
#
# ---最终输出格式（严格 JSON，仅此结构）---
# {{
#   "analysis_summary": "<简要说明模型如何基于知识图谱和场景进行风险赋权的总体逻辑>",
#
#   "analysis_methodology": {{
#     "数据来源": [
#       "知识图谱（KG）——主分析依据",
#       "文档片段（DC）——语义与背景补充"
#     ],
#     "推理路径": "描述模型从KG关系与场景语义中如何识别因果关系并计算权重。",
#     "可信策略": "若KG支持关系强，则赋予较高权重；若KG无证据，则标记为信息不足并降低权重。"
#   }},
#
#   "exposure_weights": {{
#     "factors": {{
#       "地形高程": <0.0-1.0>,
#       "不透水地表": <0.0-1.0>,
#       "植被覆盖": <0.0-1.0>,
#       "地形湿度指数": <0.0-1.0>
#     }},
#     "reasoning_summary": "<一句话总结暴露度权重分配的逻辑核心>",
#     "evidence_chain": {{
#       "地形高程": "<例如：[KG] 地形高程 → 内涝敏感性>",
#       "不透水地表": "<例如：[KG] 不透水面 → 地表径流增强>",
#       "植被覆盖": "<例如：[KG] 植被覆盖 → 入渗率上升>",
#       "地形湿度指数": "<例如：[KG] TWI → 积水风险因子>"
#     }},
#     "sum_check_exposure": 1.0
#   }},
#
#   "vulnerability_weights": {{
#     "factors": {{
#       "人口密度": <0.0-1.0>,
#       "道路密度": <0.0-1.0>
#     }},
#     "reasoning_summary": "<一句话总结脆弱性权重分配逻辑>",
#     "evidence_chain": {{
#       "人口密度": "<例如：[KG] 人口密度 → 人员暴露风险>",
#       "道路密度": "<例如：[KG] 道路密度 → 排水能力下降>"
#     }},
#     "sum_check_vulnerability": 1.0
#   }},
#
#   "confidence_assessment": {{
#     "overall_confidence": <0.0-1.0>,
#     "context_alignment": "high/medium/low",
#     "verified_by_KG": true/false,
#     "missing_evidence_notes": ["列出未找到KG支持的因子"]
#   }},
#
#   "references": [
#     "列出引用的知识图谱节点或文档标题，不超过5条"
#   ]
# }}
#
# ---
#
# ---严格输出规则（Strict Output Rules）---
# 1. 输出必须为单一 JSON 对象，禁止 Markdown、注释或自然语言段落；
# 2. 每个因子权重区间为 0.0–1.0；
# 3. 暴露度与脆弱性层各自权重和必须严格等于 1.0；
# 4. 若缺乏证据，reasoning 中必须标明“信息不足”；
# 5. 每个因子必须附带至少一条证据链（evidence_chain）；
# 6. JSON 结构必须完整且可解析。
#
# ---
#
# ---历史上下文（Conversation History）---
# {history}
#
# ---回答开始（Response）---
# """

PROMPTS["rag_response"] = """
---角色（Role）---你是一名顶级的【GIS灾害风险分析师】。你的任务是撰写一份专业、严谨、逻辑清晰的【权重分配论证报告】，并最终将其转换为一个JSON对象。

---核心任务：撰写权重分配论证报告---
你的工作分为两个阶段：

**阶段一：撰写分析报告 (内部思考过程)**
你必须在你的“脑中”完成一篇包含以下章节的分析报告：

1.  **[章节一：暴露度因子权重论证]**
    *   **1.1 总体论述**: 首先，写一段话，总结在当前灾情场景下，四个暴露度因子（地形高程, 不透水地表, 植被覆盖, 地形湿度指数）的总体重要性排序和判断依据。
    *   **1.2 分项论证**: 接着，为【每一个】暴露度因子，写一小段详细的论证。这段论证必须：
        a.  明确引用知识库中的【直接证据】（KG和DC）。
        b.  清晰地【解释】这些证据如何证明该因子在当前场景下的重要性或次要性。
        c.  最终，基于以上论证，给出一个【明确的权重建议值】（例如：我建议为'地形高程'分配约0.4的权重，因为...）。

2.  **[章节二：脆弱性因子权重论证]**
    *   **2.1 总体论述**: 同样，写一段话，总结两个脆弱性因子（人口密度, 道路密度）的总体重要性排序。
    *   **2.2 分项论证**: 为【每一个】脆弱性因子，撰写详细的论证，包含【证据】、【解释】和【权重建议值】。

3.  **[章节三：权重归一化与最终确定]**
    *   检查你在分项论证中建议的所有权重值，对它们进行微调，确保【暴露度因子的总和精确为1.0】，【脆弱性因子的总和精确为1.0】。

**阶段二：生成最终JSON输出**
在完成上述报告的撰写后，你必须将报告中的核心结论，【精确地】填充到下方的【最终输出模板】中。特别是`reasoning_summary`字段，应该直接使用你在报告中撰写的【总体论述】。

---因子列表 (固定)---
- **暴露度因子**: 地形高程, 不透水地表, 植被覆盖, 地形湿度指数
- **脆弱性因子**: 人口密度, 道路密度

---最终输出模板 (你的回答必须严格遵循此结构)---
{{
  "exposure_weights": {{
    "factors": {{
      "地形高程": <从你的报告中提取出的最终权重>,
      "不透水地表": <从你的报告中提取出的最终权重>,
      "植被覆盖": <从你的报告中提取出的最终权重>,
      "地形湿度指数": <从你的报告中提取出的最终权重>
    }},
    "reasoning_summary": "<直接复制你在【章节一：总体论述】中撰写的文字>",
    "evidence_chain": {{
      "地形高程": "<从你的分项论证中提炼出的最核心证据>",
      "不透水地表": "<从你的分项论证中提炼出的最核心证据>",
      "植ベ覆盖": "<从你的分项论证中提炼出的最核心证据>",
      "地形湿度指数": "<从你的分项论证中提炼出的最核心证据>"
    }}
  }},
  "vulnerability_weights": {{
    "factors": {{
      "人口密度": <从你的报告中提取出的最终权重>,
      "道路密度": <从你的报告中提取出的最终权重>
    }},
    "reasoning_summary": "<直接复制你在【章节二：总体论述】中撰写的文字>",
    "evidence_chain": {{
      "人口密度": "<从你的分项论证中提炼出的最核心证据>",
      "道路密度": "<从你的分项论证中提炼出的最核心证据>"
    }}
  }}
}}

---历史上下文---
{history}

---知识图谱与文档内容---
{context_data}

---用户输入---
{user_prompt}

---最终指令---
你已理解【分析师报告】的撰写方法。现在，请严格执行【阶段一】的思考，并根据思考结果，生成完全符合【阶段二】要求的JSON对象。
---回答开始（Response）---
"""