# GenAI-Powered CPG Decision Support Agent

## Overview

A production-ready **Agentic AI System** for Consumer Packaged Goods (CPG) business intelligence that combines structured analytics, scenario simulation, and LLM-powered strategic reasoning. The system enables data-driven decision-making through multi-tool orchestration and conversational AI.

**Key Achievement:** Integrated analytics pipeline + LangChain agent + Databricks LLM = autonomous business strategist

---

##  Objectives

- Ingest and analyze multi-store, multi-SKU sales data (5,000 transaction records)
- Extract trends, seasonality, and anomalies from time-series sales data
- Simulate business scenarios (promotions, price hikes, supply shocks)
- Generate executive-level strategic recommendations using GenAI
- Implement agentic tool orchestration with LangChain 1.x
- Provide conversational interface with memory and multi-turn reasoning
- Validate system reliability with layered test suite

---

##  Architecture

```
Synthetic Sales Data (5K rows, 2022-2024)
        ↓
Delta Lake Table (cpg_sales)
        ↓
┌─────────────────────────────────────────┐
│      EDA & Analytics Tools (PySpark)    │
│  • Trend analysis                       │
│  • Seasonality detection                │
│  • Anomaly detection (z-score)          │
└─────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────┐
│    Business Simulation Tools (PySpark)  │
│  • Promotion impact (elasticity-based)  │
│  • Price hike simulation                │
│  • Supply shortage impact               │
└─────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────┐
│      LangChain Tool Layer (@tool)       │
│  • 6 registered tools                   │
│  • Structured JSON outputs              │
└─────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────┐
│   Databricks Foundation Model (LLM)     │
│  • Model: databricks-gpt-oss-120b       │
│  • Temperature: 0.2 (deterministic)     │
└─────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────┐
│    LangChain Agent (Tool Calling)       │
│  • Multi-step reasoning                 │
│  • Conversation memory (chat history)   │
│  • Dynamic tool selection               │
└─────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────┐
│        CLI Conversational Interface      │
│  • Interactive Q&A                      │
│  • Multi-turn context                   │
│  • Executive memo generation            │
└─────────────────────────────────────────┘
```

---

##  Project Structure

```
cpg-agent/
│
├── 01_Data_Ingestion_and_EDA.ipynb          # Data generation & exploration
├── 02_Analytics_Tools.ipynb                 # Trend, seasonality, anomaly tools
├── 03_Simulation_Tools.ipynb                # Promotion, price, supply simulations
├── 04_LLM_Interface.ipynb                   # LLM setup & prompt templates
├── 05_LangChain_Agent_Core.ipynb            # Agent construction & reasoning
├── 06_CLI_Interface.ipynb                   # User-facing conversational loop
│
├── tests/
│   ├── test_data.ipynb                      # Data schema & row count validation
│   ├── test_tools.ipynb                     # Tool output structure validation
│   └── test_agent.ipynb                     # Agent reasoning & multi-turn tests
│
├── Readme.md                                # This file
└── Output images/                           # Visualization outputs

```

---

##  Data Layer

### Dataset Characteristics
- **Size:** 5,000 transaction records
- **Date Range:** 2022-01-01 → 2024-12-31
- **Stores:** 10 locations across 3 regions (North, South, East)
- **SKUs:** 50 product codes
- **Categories:** 5 (Beverages, Snacks, Dairy, Household, Personal Care)

### Schema
| Column | Type | Description |
|--------|------|-------------|
| date | timestamp | Transaction date |
| store_id | long | Store identifier (1-10) |
| store_region | string | Geographic region |
| sku_id | long | Product code (101-150) |
| category | string | Product category |
| units_sold | long | Quantity purchased |
| revenue | double | Sales amount (price × units) |
| promo_flag | long | Promotion active (0/1) |
| promo_type | string | Promotion method |
| price | double | Unit price |
| inventory_level | long | Stock on hand |
| store_size | string | Store format (Small/Medium/Large) |
| holiday_flag | long | Weekend/holiday indicator |

---

##  EDA Findings

| Metric | Value | Insight |
|--------|-------|---------|
| **Total Revenue** | ~$351,391 (quarterly avg) | Stable baseline |
| **Avg Monthly Growth** | +1.2% | Modest but consistent |
| **Peak Seasonality** | November (month 11) | Q4 demand surge |
| **Anomaly Days** | 9 occurrences | 3σ z-score outliers |
| **Region Performance** | North leads (~$117.8K) | Balanced across regions |
| **Category Top** | Dairy (~$71.6K) | Strong category driver |
| **Promotion Lift** | +78% avg revenue | 20% promo penetration |

---

##  Tool Layer

### Analytics Tools (Deterministic)

**1. Trend Analysis Tool**
```python
def trend_analysis_tool() → {
    "metric": "trend_analysis",
    "average_monthly_growth_percent": float,
    "latest_month_revenue": float
}
```
- Monthly revenue aggregation
- YoY growth calculation
- Latest month snapshot

**2. Seasonality Tool**
```python
def seasonality_tool() → {
    "metric": "seasonality",
    "peak_month": int  # 1-12
}
```
- Monthly average revenue
- Peak identification
- Helps time promotions

**3. Anomaly Detection Tool**
```python
def anomaly_detection_tool() → {
    "metric": "anomaly_detection",
    "anomaly_days_count": int
}
```
- Z-score based (threshold: 3σ)
- Daily revenue analysis
- Outlier identification

### Simulation Tools (Scenario Modeling)

**4. Promotion Simulation**
```python
def promotion_simulation_tool(
    discount_percent=10,
    demand_increase_percent=30
) → {
    "metric": "promotion_simulation",
    "discount_percent": float,
    "demand_increase_percent": float,
    "old_revenue": float,
    "new_revenue": float,
    "revenue_lift_percent": float
}
```
- Default: 10% discount → 30% demand lift
- Elasticity: -3.0 (price-sensitive category)
- Result: **+17% revenue** ($351K → $411K)

**5. Price Hike Simulation**
```python
def price_hike_simulation_tool(
    price_increase_percent=10,
    elasticity=0.5
) → {
    "metric": "price_hike_simulation",
    "price_increase_percent": float,
    "elasticity": float,
    "old_revenue": float,
    "new_revenue": float,
    "revenue_change_percent": float
}
```
- Default: 10% price increase, elasticity 0.5
- Demand impact: -5% units
- Result: **+4.5% revenue** ($351K → $367K)

**6. Supply Shortage Simulation**
```python
def supply_shortage_simulation_tool(
    shortage_percent=20
) → {
    "metric": "supply_shortage_simulation",
    "shortage_percent": float,
    "old_revenue": float,
    "new_revenue": float,
    "revenue_impact_percent": float
}
```
- Default: 20% supply reduction
- Linear impact on sellable units
- Result: **-20% revenue** ($351K → $281K)

---

## GenAI & Agent Layer

### LLM Configuration
- **Model:** `databricks-gpt-oss-120b`
- **Platform:** Databricks Foundation Models
- **Temperature:** 0.2 (deterministic, low hallucination)
- **Integration:** LangChain 1.x `ChatOpenAI` wrapper

### Agent Architecture
Built with **LangChain 1.x** `create_agent()`:

```python
agent = create_agent(
    model=llm,
    tools=[
        trend_analysis,          # LangChain @tool wrapper
        seasonality_analysis,
        anomaly_detection,
        promotion_simulation,
        price_hike_simulation,
        supply_shortage_simulation
    ],
    agent_executor_kwargs={"max_iterations": 10}
)
```

### Key Capabilities
- **Multi-step Reasoning:** Agent chains multiple tools to answer complex queries
- **Tool Calling:** Autonomous selection of relevant tools based on user question
- **Conversation Memory:** `chat_history` list maintains multi-turn context
- **Prompt Engineering:** Strategic templates for executive memo generation

### Example Agent Invocation
```python
chat_history = [
    {"role": "user", "content": "Should we run a promotion next quarter?"}
]
response = agent.invoke({"messages": chat_history})
answer = response["messages"][-1].content
# → Multi-paragraph strategic recommendation with data support
```

---

##  Conversational Interface

### CLI Loop
Located in [06_CLI_Interface.ipynb](06_CLI_Interface.ipynb):

```python
while True:
    user_input = input("Ask business question (type 'exit' to stop): ")
    
    if user_input.lower() == "exit":
        break
    
    chat_history.append({"role": "user", "content": user_input})
    response = agent.invoke({"messages": chat_history})
    answer = response["messages"][-1].content
    
    print("\nAgent Response:\n")
    print(answer)
    
    chat_history.append({"role": "assistant", "content": answer})
```

### Example Business Questions
| Question | Tools Called | Output Type |
|----------|--------------|------------|
| "What is the current sales trend?" | trend_analysis | Trend insight + forecast |
| "Should we run a promotion next quarter?" | trend + seasonality + promotion_sim | Strategic recommendation |
| "Compare promotion vs. price hike strategies." | promotion_sim + price_hike_sim | Side-by-side analysis |
| "What happens if supply drops 20%?" | supply_shortage_sim | Risk assessment |
| "Generate a strategic memo for Q1." | All tools | Executive summary |

---

##  Testing Strategy

### 1. **test_data.ipynb** — Data Validation
```python
# Row count
assert df.count() == 5000, "Row count mismatch"

# Schema integrity
expected_columns = ['date', 'store_id', 'store_region', ...]
for col in expected_columns:
    assert col in df.columns, f"Missing column: {col}"
```
**Result:**  Data tests passed

### 2. **test_tools.ipynb** — Tool Output Validation
```python
# Trend analysis
trend = trend_analysis_tool()
assert "average_monthly_growth_percent" in trend
assert isinstance(trend["average_monthly_growth_percent"], float)

# Promotion simulation
promo = promotion_simulation_tool()
assert promo["revenue_lift_percent"] > 0

# All simulations
price = price_hike_simulation_tool()
supply = supply_shortage_simulation_tool()
```
**Result:**  Tool tests passed

### 3. **test_agent.ipynb** — Agent Reasoning Validation
```python
# Single-tool question
chat_history.append({"role": "user", "content": "What is the sales trend?"})
response = agent.invoke({"messages": chat_history})
answer = response["messages"][-1].content
assert len(answer) > 20

# Multi-tool question
chat_history.append({"role": "user", "content": "Compare promotion and price hike."})
response = agent.invoke({"messages": chat_history})
answer = response["messages"][-1].content
assert "promotion" in answer.lower()
```
**Result:**  Agent tests passed

---

##  Getting Started

### Prerequisites
- **Environment:** Azure Databricks
- **Languages:** Python 3.12
- **Libraries:** See stack below

### Installation & Execution Order
```
1. 01_Data_Ingestion_and_EDA.ipynb
   └─ Creates Delta table (cpg_sales)

2. 02_Analytics_Tools.ipynb
   └─ Defines trend, seasonality, anomaly tools

3. 03_Simulation_Tools.ipynb
   └─ Defines promotion, price, supply tools

4. 04_LLM_Interface.ipynb
   └─ Configures Databricks LLM + prompt templates

5. 05_LangChain_Agent_Core.ipynb
   └─ Builds agent + tool wrappers

6. 06_CLI_Interface.ipynb
   └─ Launches interactive conversational loop

tests/ (Run after each notebook)
   ├─ test_data.ipynb
   ├─ test_tools.ipynb
   └─ test_agent.ipynb
```

### Quick Start Example
```python
# After running all notebooks:
%run ./05_LangChain_Agent_Core

chat_history = [
    {"role": "user", "content": "What is the current sales trend?"}
]
response = agent.invoke({"messages": chat_history})
print(response["messages"][-1].content)
```

**Output:**
```
**Current Sales Trend**

- **Latest month's revenue:** ≈ $11,233
- **Average monthly growth:** +1.2%

The data shows a modest, positive upward trajectory—sales are increasing 
by about 1% each month. This indicates a stable, slowly‑growing sales 
environment rather than a sharp rise or decline.
```

---

##  Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Data Processing** | PySpark | 3.x |
| **Data Storage** | Delta Lake | 2.x |
| **Analytics** | Pandas | 1.x |
| **Statistical** | NumPy | 1.x |
| **AI Framework** | LangChain | 1.2.10 |
| **LLM Integration** | langchain-openai | 1.1.9 |
| **Agent Orchestration** | LangGraph | 1.0.8 |
| **Validation** | Pydantic | 2.10.6 |
| **Python** | Python | 3.12 |
| **Platform** | Azure Databricks | Latest |
| **LLM Model** | databricks-gpt-oss-120b | Foundation Model |

---

## 🎯 Key Capabilities

 **End-to-End Analytics Pipeline**
- Data ingestion, cleaning, exploratory analysis
- Time-series trend extraction
- Seasonal pattern detection
- Statistical anomaly identification

 **Business Scenario Modeling**
- Promotion elasticity simulation
- Price sensitivity analysis
- Supply-demand impact modeling
- Revenue impact quantification

 **GenAI-Powered Decision Intelligence**
- LLM-driven strategic reasoning
- Executive memo generation
- Multi-tool orchestration
- Context-aware recommendations

 **Agentic AI Loop**
- Tool calling with autonomous selection
- Multi-turn conversation memory
- Chain-of-thought reasoning
- Graceful error handling

 **Production Readiness**
- Layered validation (data → tools → agent)
- Structured output formats (JSON schemas)
- Conversation history tracking
- Deterministic LLM configuration

 **User Experience**
- Interactive CLI interface
- Natural language queries
- Real-time response generation
- Multi-domain question support

---

## Sample Insights

### Trend Analysis Result
```json
{
  "metric": "trend_analysis",
  "average_monthly_growth_percent": 1.2,
  "latest_month_revenue": 11233.11
}
```
→ **Interpretation:** Steady growth at 1.2% MoM, indicating healthy but slow sales momentum

### Promotion Simulation Result
```json
{
  "metric": "promotion_simulation",
  "discount_percent": 10,
  "demand_increase_percent": 30,
  "old_revenue": 351390.87,
  "new_revenue": 411127.31,
  "revenue_lift_percent": 17.0
}
```
→ **Interpretation:** A 10% discount drives 30% demand lift → **+17% revenue** ($59.7K incremental)





##  Limitations & Future Work

### Current Limitations
1. **In-Memory Chat History:** Resets on notebook restart; use vector DB for persistence
2. **Hardcoded Elasticity:** Promotion elasticity = -3.0 is fixed; should be dynamic
3. **Single LLM:** No fallback or multi-model comparison
4. **Synthetic Data:** Real transaction data would improve recommendations
5. **No Confidence Intervals:** Simulations provide point estimates only

### Future Enhancements
- [ ] Integration with vector database (Azure Cosmos DB) for chat history
- [ ] Dynamic elasticity estimation from historical promotion data
- [ ] A/B test framework for simulation validation
- [ ] Real-time data pipeline (Kafka → Delta Live Tables)
- [ ] Model versioning and experiment tracking (MLflow)
- [ ] Web UI (Streamlit or Gradio) for non-technical stakeholders
- [ ] Multi-language support for global teams
- [ ] Confidence intervals & Bayesian uncertainty quantification

---



##  Learning Outcomes

By studying this project, you'll understand:
-  End-to-end analytics pipeline design
-  PySpark for distributed data processing
-  LangChain agent construction & tool calling
-  Prompt engineering for business reasoning
-  Scenario simulation in Python
-  Conversational AI with memory
-  Testing strategies for AI systems
-  Production ML/AI best practices

