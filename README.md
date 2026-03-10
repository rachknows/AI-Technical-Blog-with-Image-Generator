# **🧠 Multi-Agent Blog Generation System**
### **Production-Grade LLM Orchestration with LangGraph**
An autonomous technical content engine that coordinates specialized AI agents to plan, research, write, and illustrate high-quality technical articles. This system leverages **LangGraph** for stateful multi-agent orchestration, ensuring evidence-based generation and scalable parallel execution.
## **🚀 Strategic Overview**
This project demonstrates advanced **LLM Engineering** patterns by moving beyond simple prompting into a sophisticated agentic workflow. It addresses the core challenges of long-form content generation: **hallucination prevention, structural coherence, and multimodal integration.**
## Demo
### Application Interface
![UI](UI.png)
### **Key Engineering Highlights:**
- **Stateful Orchestration:** Uses LangGraph to manage complex cycles and shared state between 6+ specialized agents.
- **Evidence Grounding:** Implements a "Research-First" architecture using the Tavily API to ensure all claims are backed by real-world data.
- **Parallel Execution:** Orchestrates multiple "Worker Agents" simultaneously to generate blog sections, significantly reducing total latency.
- **Structured Output:** Enforces strict data schemas using **Pydantic** for planning and routing, ensuring system reliability.
- **Multimodal Synthesis:** Integrates diffusion models (FLUX) to automatically generate and inject technical diagrams into the final Markdown output.
## **🏗 System Architecture**
The pipeline is designed as a directed acyclic graph (DAG) with conditional routing logic.

User Topic Input\
`       `│\
`       `▼\
┌───────────────┐\
│ Router Agent  │───► [Closed Book Mode: Conceptual/Evergreen]\
└───────────────┘\
`       `│\
`       `▼ [Research Mode: News/Tools/Technical]\
┌───────────────┐\
│ Research Agent│───► Query Synthesis & Evidence Extraction (Tavily)\
└───────────────┘\
`       `│\
`       `▼\
┌───────────────┐\
│ Planner Agent │───► Generates Structured Section Schemas (Pydantic)\
└───────────────┘\
`       `│\
`       `▼\
┌───────────────────────────────────────────┐\
│       Parallel Worker Agents (Fan-Out)    │\
│  [Section 1]   [Section 2]   [Section 3]  │\
└───────────────────────────────────────────┘\
`       `│\
`       `▼\
┌───────────────┐\
│ Reducer/Merge │───► Contextual Smoothing & Markdown Assembly\
└───────────────┘\
`       `│\
`       `▼\
┌──────────────────────┐\
│ Multimodal Pipeline  │───► Image Planning -> FLUX Image Generation\
└──────────────────────┘\
`       `│\
`       `▼\
`   `Final Blog Bundle (.md + Assets)
## **🤖 Agent Roles & Responsibilities**

|**Agent**|**Responsibility**|**Technology**|
| :- | :- | :- |
|**Router**|Analyzes topic intent to determine if web research is mandatory.|GPT-4o / Logic|
|**Researcher**|Performs multi-step search, filters by recency, and extracts evidence.|Tavily Search API|
|**Planner**|Defines the "skeleton" of the blog: goals, word counts, and key points.|Pydantic / GPT-4o|
|**Worker**|Writes specific sections using provided research and section constraints.|GPT-4o|
|**Image Planner**|Identifies optimal locations for visual aids and generates prompts.|GPT-4o|
|**Image Gen**|Synthesizes high-fidelity technical diagrams and illustrations.|FLUX / HF API|
## **🛠 Tech Stack**
- **Orchestration:** LangGraph (Stateful Graphs), LangChain
- **LLMs:** OpenAI GPT-4o / GPT-4.5
- **Search Engine:** Tavily AI (Optimized for LLM retrieval)
- **Image Generation:** FLUX.1 [schnell] via HuggingFace Inference API
- **UI/UX:** Streamlit (Real-time pipeline monitoring)
- **Data Validation:** Pydantic
- **Environment:** Python 3.10+
## **📂 Project Structure**
.\
├── backend.py          # Core LangGraph workflow and agent definitions\
├── frontend.py         # Streamlit interactive dashboard\
├── utils/              # Helper functions for markdown and image processing\
├── images/             # Local storage for generated multimodal assets\
├── output/             # Generated blog archives (.zip / .md)\
└── requirements.txt    # Production dependencies
## **⚙️ Installation & Setup**
1. **Clone the Repository**\
   git clone [https://github.com/yourusername/multi-agent-blog-writer.git](https://github.com/yourusername/multi-agent-blog-writer.git)\
   cd multi-agent-blog-writer
1. **Install Dependencies**\
   pip install -r requirements.txt
1. **Configure Environment Variables**\
   Create a .env file in the root directory:\
   OPENAI\_API\_KEY=your\_openai\_key\
   TAVILY\_API\_KEY=your\_tavily\_key\
   HF\_TOKEN=your\_huggingface\_token
1. **Launch the System**\
   streamlit run frontend.py
## **📊 Example Workflow: "The Rise of Agentic RAG"**
1. **Routing:** Router identifies this as a "Hybrid" topic requiring recent benchmarks.
1. **Research:** Agent finds 2024 papers on "Corrective RAG" and "Self-RAG."
1. **Planning:** Planner creates a 5-section outline including an Architecture overview.
1. **Writing:** Workers generate sections in parallel, citing the discovered papers.
1. **Imaging:** Image Planner requests a "sequence diagram of the RAG feedback loop."
1. **Output:** A complete .md file is generated with embedded diagrams.
## **🔮 Future Roadmap**
- **Human-in-the-Loop (HITL):** Allow users to approve/edit the blog plan before writing begins.
- **SEO Optimization Agent:** A post-processing agent to optimize meta-tags and keyword density.
- **RAG Integration:** Allow users to upload their own PDFs/Docs as primary evidence sources.
- **Multi-Platform Export:** One-click publishing to Medium, Dev.to, and Ghost via APIs.
## **📜 License**
Distributed under the MIT License. See LICENSE for more information.
## **👨‍💻 Author**
**Rachit Singh**

AI Engineering | LLM Systems | Machine Learning

- **LinkedIn:** [linkedin.com/in/rachit-singh-986831202/](https://www.linkedin.com/in/rachit-singh-986831202/)


