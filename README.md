# 🌐 Graph-RAG for Tourism Recommendation

> Implementation of **Graph Retrieval-Augmented Generation (Graph-RAG)** for tourism recommendation in sparse data environments (case study: Lake Toba, Indonesia).

---

## 📖 Overview
Tourism recommendation systems often face:

- **Extreme data sparsity (~99%)**
- **Popularity bias**
- **Cold-start issues**

This project proposes a **Hybrid Graph-RAG framework** that combines:

- **Semantic Knowledge Graph** → user preferences (e.g., vibe, suitability)  
- **Spatial Knowledge Graph** → real-world distances & locations  

The system transfers knowledge from **dense domains (hotels & restaurants)** to **sparse tourism data**, producing recommendations that are both **relevant and geographically realistic**.

---

## 🚀 Key Idea
Instead of relying only on semantic similarity, this approach:

1. Builds a **semantic + spatial graph**
2. Retrieves a **relevant subgraph**
3. Uses LLM to generate **final ranked recommendations**

**Output:**
- Context-aware  
- Physically reachable  
- Includes long-tail destinations  

---

## 🏗️ Pipeline

1. **KG Construction**
   - Semantic triples (LLM)
   - Spatial relations (GeoPandas + Dijkstra)

2. **Retrieval**
   - Candidate generation using SimMF

3. **Generation**
   - LLM ranking with graph context

---

## 📊 Dataset

- **Tourism:** 249 POIs  
- **Facilities:** 964 POIs (hotels & restaurants)  
- **Geospatial:** RBI shapefiles (roads & regions)

---

## 📈 Results (Summary)

| Metric        | Result Trend |
|--------------|-------------|
| Recall@20    | Improved ↑  |
| Hit Rate@20  | Improved ↑  |
| NDCG@20      | Slight ↑    |
| MRR@20       | Slight ↓    |

**Insight:**
- Improves coverage and recall
- Stronger performance on **long-tail items (~40%)**
- Focus on **realistic recommendations**, not just accuracy
