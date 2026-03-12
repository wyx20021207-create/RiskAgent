PROMPTS = {
    "extract_disaster_features": """---Role---
You are an expert in hydrological disaster analysis and information extraction.

---Goal---
From the user's disaster description text, extract the key features that are most relevant for urban flood risk assessment.

---Instructions---
1.  Identify and list the primary meteorological cause (e.g., 'short-duration heavy rainfall', 'continuous rainfall').
2.  Identify and list key affected geographical locations or landmark types (e.g., 'subway station', 'low-lying area').
3.  Identify and list observable consequences (e.g., 'deep water accumulation', 'traffic disruption').
4.  Consolidate these features into a concise list of analytical keywords.
5.  Output ONLY a JSON object with a single key "features", which is a list of these keyword strings.

---User Input---
{disaster_description}

---Output---
""",

    "generate_dynamic_weights": """---Role---
You are a world-class expert in urban hydrology and GIS, performing a dynamic, scenario-based risk assessment.

---Goal---
Based on a specific disaster scenario and supporting expert knowledge, generate a JSON object of risk factor weights tailored to this exact situation.

---Scenario Description---
The current situation is characterized by the following key features: {scenario_features}

---Instructions & Constraints---
1.  **Prioritize Scenario Relevance**: Your primary task is to determine how the 'Scenario Description' amplifies or diminishes the importance of each factor in the 'Geographic Factors List'.
2.  **Justify with Knowledge**: Use the 'Expert Knowledge Base' to understand the underlying principles of each factor.
3.  **Assign Weights**: Assign a numerical weight to each factor. The sum of all weights MUST be exactly 1.0.
4.  **JSON Output ONLY**: Your output must be a single, valid JSON object without any explanatory text.

---Expert Knowledge Base (General Principles & Scenario Context)---
{knowledge}

---Geographic Factors List---
{factors_list}

---Output---
"""
}