# 🐶🐱 Chatbot 4UPet — Assistente Inteligente Veterinário com RAG & Gemini API

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Gemini API](https://img.shields.io/badge/Gemini%20API-3.6%20Flash-4285F4?logo=google)
![LangChain](https://img.shields.io/badge/LangChain-Framework-121212?logo=chainlink)
![Supabase](https://img.shields.io/badge/Supabase-pgvector-3ECF8E?logo=supabase)
![Gradio](https://img.shields.io/badge/Gradio-Interface-FF5500?logo=gradio)
![License](https://img.shields.io/badge/License-MIT-green)

O **4UPet** é um assistente conversacional inteligente focado na área de saúde e cuidados com animais de estimação. O projeto foi desenvolvido aplicando a arquitetura **RAG (Retrieval-Augmented Generation)** para garantir que as respostas fornecidas sejam estritamente embasadas em diretrizes veterinárias oficiais e documentos científicos, mitigando alucinações de modelos de linguagem (LLMs).

---

## 📌 Principais Recursos

- **Respostas Fundamentadas (RAG):** Consulta uma base vetorial pré-carregada contendo manuais e diretrizes veterinárias antes de gerar cada resposta.
- **Rastreabilidade de Fontes:** As respostas indicam explicitamente a origem da informação recuperada (ex: WSAVA, AAHA, Merck Veterinary Manual).
- **Mecanismo Anti-Alucinação (Guardrails):**
  - **Limiar Vetorial:** Se a similaridade semântica da busca for menor que **0,70**, o Gemini nem sequer é acionado, retornando uma mensagem padronizada.
  - **Validação de Contexto:** O modelo avalia a flag `contexto_suficiente`. Se a informação for insuficiente ou fora do escopo, o sistema recusa a resposta de forma transparente.
- **Ingestão Resiliente:** Armazenamento determinístico via hashes SHA-256 (`chunk_id`) no Supabase, evitando duplicação e permitindo retomar uploads interrompidos via *upsert*.

---

## 🛠️ Tecnologias e Ferramentas

| Tecnologia | Função no Projeto |
| :--- | :--- |
| **Python** | Linguagem principal de desenvolvimento |
| **Google GenAI SDK** | Integração com `gemini-3.6-flash` e modelo de embedding |
| **LangChain** | Carregamento (`PyPDFLoader`, `WebBaseLoader`) e fragmentação de texto |
| **Gemini Embedding** | Vetorização de texto em 768 dimensões (`gemini-embedding-2`) |
| **Supabase (pgvector)** | Banco de dados vetorial em PostgreSQL para busca por similaridade semântica |
| **Gradio** | Interface gráfica web para interação com o assistente (`gr.ChatInterface`) |
| **Google Colab** | Ambiente de desenvolvimento e execução na nuvem |

---

## 🔄 Arquitetura do Sistema

O fluxo do chatbot segue 8 etapas bem definidas desde a ingestão até a entrega final ao usuário:

```text
[Usuário] ──> 1. Pergunta na Interface (Gradio)
                     │
                     ▼
              2. Geração do Embedding da Consulta (768d)
                     │
                     ▼
              3. Busca por Similaridade no Supabase (pgvector)
                     │ (Limiar >= 0,70 | Máx 5 chunks)
                     ├─── [ Similaridade < 0,70 ] ──> Retorna aviso de ausência na base
                     ▼
              4. Recuperação dos Chunks + Metadados (Fontes)
                     │
                     ▼
              5. Construção do Contexto
                     │
                     ▼
              6. Envio ao Gemini 3.6 Flash (System Prompt Restritivo)
                     │
                     ▼
              7. Validação Interna (`contexto_suficiente` == True?)
                     │
                     ▼
              8. Resposta Formatada com Fontes ──> [Usuário]
```
## 👥 Autores
Trabalho desenvolvido para a disciplina de Inteligência Artificial e Aprendizado de Máquina da FATEC Carapicuíba (2026).

- Augusto Lothar Barros Coutinho

- Gustavo Pereira dos Santos

- Julio Lima da Silva

- Luana Ketlyn Sampaio Nascimento da Fonseca

- Rodrigo Marques de Córdova

Orientação: Profª. Magali Andreia Rossi
