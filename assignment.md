### **Day 1: LangChain Fundamentals**
**Focus:** Core components, Prompts, and Basic Chains.

*   **Concepts to Learn:**
    *   What is LangChain and when to use it?
    *   LangChain core components.
    *   LLM Wrappers (OpenAI / Azure / Hugging Face).
    *   PromptTemplate, variables, and formatting.
    *   LLMChain basics.

*   **🛠️ Practical Problems:**
    1.  **Template Design:** Create a prompt template that accepts dynamic variables for: `topic`, `audience`, and `tone`.
    2.  **Basic Chain:** Build an LLMChain that explains a specific concept using the prompt template created above.
    3.  **Prompt Engineering:** Modify the prompt to force the output into **bullet points** and enforce a **minimum word count**.
    4.  **Determinism:** Configure the model to make the output deterministic (temperature setting) and compare the results against previous runs.

---

### **Day 2: Chains and Memory**
**Focus:** Sequencing logic and conversational context.

*   **Concepts to Learn:**
    *   Sequential chains.
    *   Multi-step reasoning.
    *   Order of execution in chains.
    *   Conversation memory types.
    *   Memory limitations and token usage.

*   **🛠️ Practical Problems:**
    1.  **Sequential Chain:** Build a two-step chain:
        *   *Step 1:* Generate an outline for a topic.
        *   *Step 2:* Expand on that outline to write a full passage.
    2.  **Chat Assistant:** Create a conversational assistant equipped with **buffer memory**.
    3.  **Memory Experiment:** Remove the memory component and observe how the conversation behavior changes (lack of context).
    4.  **Debugging Context:** Fix incorrect responses caused by "stale memory" (context window overflow or outdated facts).

---

### **Day 3: Data and RAG (Retrieval Augmented Generation)**
**Focus:** Working with external documents and vector stores.

*   **Concepts to Learn:**
    *   Document loaders.
    *   Text splitting strategies and overlapping chunks.
    *   Embeddings concepts.
    *   Vector stores and Similarity search.
    *   The RAG workflow.

*   **🛠️ Practical Problems:**
    1.  **Data Ingestion:** Load a PDF or text document using a LangChain document loader.
    2.  **Chunking:** Experiment with different text chunk sizes and overlaps to see how it affects retrieval.
    3.  **RAG System:** Build a document-based Q&A system (Retrieval Augmented Generation).
    4.  **Guardrails:** Restrict the LLM's answers to **only** the retrieved context (prevent outside knowledge).
    5.  **Hallucination Check:** Identify and fix instances where the model hallucinates information not present in the source text.

---

### **Day 4: Agents and Tools**
**Focus:** Autonomous decision-making and external function calling.

*   **Concepts to Learn:**
    *   Tools in LangChain & Function calling.
    *   Tool design principles.
    *   AgentExecutor.
    *   Agent vs. Chain decision making.
    *   Agent risks and limitations.

*   **🛠️ Practical Problems:**
    1.  **Math Tool:** Create a custom calculator tool.
    2.  **Logic Tool:** Create a custom text processing tool.
    3.  **Agent Building:** Build an agent that can autonomously choose between the calculator and text tool based on the user's query.
    4.  **Security Test:** Restrict tool access permissions and observe how the agent behaves when denied access.
    5.  **Comparison:** Convert a dynamic Agent use-case into a hard-coded Chain and compare the results/flexibility.

---

### **Day 5: Production and Optimization**
**Focus:** Security, Reliability, and Cost Management.

*   **Concepts to Learn:**
    *   Prompt injection risks.
    *   Guardrails and constraints.
    *   Output consistency techniques.
    *   Token usage optimization & Cost-aware design.
    *   Runnable interface basics.
    *   Error handling and retries.

*   **🛠️ Practical Problems:**
    1.  **Security Hardening:** Harden a prompt against "Prompt Injection" attempts.
    2.  **Structured Data:** Enforce structured output (JSON), validate it, and parse it programmatically.
    3.  **Optimization:** Refactor a chain to reduce token usage without losing output quality.
    4.  **Resilience:** Add fallback handling logic for failed LLM calls (e.g., API timeouts).
    5.  **Capstone Project:** Build a "Mini Assistant" that combines:
        *   RAG (Knowledge retrieval).
        *   Memory (Conversation history).
        *   Tools (Action capabilities).
