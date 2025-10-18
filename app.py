import streamlit as st
import pdfplumber
from openai import OpenAI
import time
import chromadb
import sys
import os

from utils import (
    get_chroma_collection,
    embed_text,
    retrieve_chunks,
    build_context,
    check_moderation_in,
    check_moderation_out,
    normalize_text
)

# Define o caminho base para o PyInstaller
if getattr(sys, 'frozen', False):
    base_path = os.path.dirname(sys.executable)
else:
    base_path = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(base_path, "chroma_db")

st.set_page_config(page_title="Chatbot Desafio UniSoma", layout="wide")

# Sidebar de navegação
# Adicionada a nova aba "Diagnóstico"
menu = st.sidebar.radio("Navegue pelas opções:", [
    "Perguntar",
    "Adicionar Arquivos",
    "Configuração",
    "Monitoramento",
    "Diagnóstico"  # <-- NOVA ABA
])

# Configuração do ChromaDB na sessão
if "collection" not in st.session_state:
    st.session_state["collection"] = get_chroma_collection(persist_dir=DB_PATH, name="palestras")

# ---- Função auxiliar: extrair texto de arquivos ----
def extract_text(file):
    if file.name.endswith(".txt"):
        return file.read().decode("utf-8")
    elif file.name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return "\n".join([page.extract_text() for page in pdf.pages if page.extract_text() is not None])
    return ""

# ---- ABA: Configuração ----
if menu == "Configuração":
    st.header("Configuração")
    api_token = st.text_input("Token da API OpenAI", type="password", value=st.session_state.get("api_token", ""))
    
    if st.button("Validar Token"):
        if not api_token.strip():
            st.error("Por favor, insira um token válido.")
        else:
            try:
                with st.spinner("Validando..."):
                    test_client = OpenAI(api_key=api_token)
                    test_client.moderations.create(input="teste de validação") 
                
                st.session_state["api_token"] = api_token
                st.session_state["token_validated"] = True
                st.success("Token validado com sucesso!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Erro ao validar token: {str(e)}")
                st.session_state["token_validated"] = False
    
    if st.session_state.get("token_validated"):
        st.success("Token configurado e validado.")
    else:
        st.warning("Token não configurado ou não validado.")


# ---- ABA: Adicionar Arquivos ----
elif menu == "Adicionar Arquivos":
    st.header("Adicionar Arquivos")
    st.write("Faça upload de arquivos .txt ou .pdf das palestras.")
    
    if not st.session_state.get("token_validated"):
        st.warning("Configure e valide o token da API OpenAI na aba Configuração antes de adicionar arquivos.")
    else:
        uploaded_files = st.file_uploader(
            "1. Selecione os arquivos para processar", 
            accept_multiple_files=True, 
            type=['txt', 'pdf']
        )
        
        st.markdown("---")
        
        if st.button("2. Processar e Salvar Arquivos", disabled=(not uploaded_files)):
            client = OpenAI(api_key=st.session_state["api_token"])
            collection = st.session_state["collection"]
            
            with st.spinner("Processando arquivos... Isso pode levar alguns minutos. Por favor, aguarde."):
                files_success = []
                files_failed = []

                for file in uploaded_files:
                    try:
                        st.write(f"Processando: {file.name}...")
                        raw_text = extract_text(file)
                        raw_text = normalize_text(raw_text)
                        
                        if not raw_text.strip():
                            files_failed.append(f"{file.name} (Sem texto)")
                            continue
                        
                        resumo_prompt = (
                            "Resuma o texto abaixo em tópicos, ideias principais e exemplos práticos para consulta futura. "
                            "Responda no formato estruturado:\n\nTópicos:\n- ...\nIdeias:\n- ...\nExemplos:\n- ..."
                        )
                        completion = client.chat.completions.create(
                            model="gpt-3.5-turbo",
                            messages=[
                                {"role": "system", "content": resumo_prompt},
                                {"role": "user", "content": raw_text[:8000]}
                            ],
                            max_tokens=900
                        )
                        resumo = completion.choices[0].message.content
                        
                        embedding = embed_text(client, model="text-embedding-3-small", text=resumo)
                        
                        doc_id = f"{file.name}_{len(collection.get()['ids'])}"
                        collection.add(
                            documents=[resumo],
                            embeddings=[embedding],
                            metadatas=[{"filename": file.name, "source": "upload"}],
                            ids=[doc_id]
                        )
                        files_success.append(file.name)
                    except Exception as e:
                        st.error(f"Falha ao processar {file.name}: {str(e)}")
                        files_failed.append(f"{file.name} ({str(e)})")

            st.success("Processamento concluído!")
            if files_success:
                st.markdown(f"**Arquivos processados com sucesso ({len(files_success)}):**")
                st.json(files_success)
            if files_failed:
                st.markdown(f"**Arquivos que falharam ({len(files_failed)}):**")
                st.json(files_failed)
        elif uploaded_files:
            st.info(f"{len(uploaded_files)} arquivo(s) pronto(s) para processar. Clique no botão acima para iniciar.")

# ---- ABA: Perguntar ----
elif menu == "Perguntar":
    st.header("Perguntar ao Chatbot")
    
    if not st.session_state.get("token_validated"):
        st.warning("Configure e valide o token da API OpenAI na aba Configuração antes de fazer perguntas.")
    else:
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Digite sua pergunta e pressione Enter:")
        
        if question:
            client = OpenAI(api_key=st.session_state["api_token"])
            collection = st.session_state["collection"]
            question = normalize_text(question)
            
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            mod_in = check_moderation_in(client, question)
            if not mod_in["allowed"]:
                resposta = "Sua pergunta foi bloqueada pela política de moderação."
                st.error(resposta)
            else:
                with st.chat_message("assistant"):
                    with st.spinner("Pensando..."):
                        query_vec = embed_text(client, model="text-embedding-3-small", text=question)
                        hits = retrieve_chunks(collection, query_vec, k=5)
                        
                        if not hits or not hits[0]["document"]:
                            resposta = "Não sei. Não encontrei informação relevante sobre essa pergunta nos arquivos processados."
                            st.warning(resposta)
                        else:
                            context, used = build_context(hits, max_chars=7000)
                            system_prompt = (
                                "Você é um assistente que responde perguntas com base apenas no contexto fornecido. "
                                "Se a informação não estiver no contexto, responda: 'Não sei'."
                            )
                            completion = client.chat.completions.create(
                                model="gpt-3.5-turbo",
                                messages=[
                                    {"role": "system", "content": system_prompt},
                                    {"role": "user", "content": f"Contexto:\n{context}\n\nPergunta: {question}"}
                                ],
                                max_tokens=600
                            )
                            resposta = completion.choices[0].message.content
                            
                            mod_out = check_moderation_out(client, resposta)
                            if not mod_out["allowed"]:
                                resposta = "A resposta gerada foi bloqueada pela política de moderação."
                                st.error(resposta)
                            else:
                                st.markdown(resposta)
            st.session_state.messages.append({"role": "assistant", "content": resposta})

# ---- ABA: Monitoramento ----
elif menu == "Monitoramento":
    st.header("Monitoramento")
    collection = st.session_state["collection"]
    num_docs = len(collection.get()["ids"])
    st.write(f"Total de resumos armazenados no banco: {num_docs}")
    if num_docs > 0:
        st.info("Banco vetorizado operacional.")
        st.markdown("---")
        st.subheader("Gerenciamento do Banco de Dados")
        if st.button("Limpar Banco de Dados Vetorial"):
            try:
                client = chromadb.PersistentClient(path=DB_PATH)
                client.delete_collection(name="palestras")
                st.session_state["collection"] = client.get_or_create_collection(name="palestras")
                st.success("Banco de dados 'palestras' foi limpo e recriado.")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Erro ao tentar limpar o banco de dados: {e}")

# ---- NOVA ABA: Diagnóstico ----
elif menu == "Diagnóstico":
    st.header("Diagnóstico de Dependências")
    st.warning("Use esta aba dentro do .exe para encontrar a biblioteca que está causando o crash.")
    st.markdown("---")

    st.subheader("Teste de Bibliotecas de Processamento")
    st.write("Clique nos botões abaixo para tentar importar e usar cada biblioteca. Se o app fechar, a biblioteca testada é a culpada.")

    if st.button("Testar `numpy`"):
        try:
            with st.spinner("Importando e testando numpy..."):
                import numpy as np
                a = np.array([1, 2, 3])
                st.success(f"Numpy importado e testado com sucesso! Versão: {np.__version__}. Array de teste: {a}")
        except Exception as e:
            st.error(f"Falha ao importar/usar numpy: {e}", icon="🚨")

    if st.button("Testar `pandas`"):
        try:
            with st.spinner("Importando e testando pandas..."):
                import pandas as pd
                df = pd.DataFrame({'col1': [1, 2], 'col2': [3, 4]})
                st.success(f"Pandas importado e testado com sucesso! Versão: {pd.__version__}.")
                st.write("DataFrame de teste:")
                st.dataframe(df)
        except Exception as e:
            st.error(f"Falha ao importar/usar pandas: {e}", icon="🚨")
            
    if st.button("Testar `pdfplumber` e dependências"):
        try:
            with st.spinner("Importando e testando pdfplumber..."):
                # pdfplumber importa pdfminer.six, lxml, etc.
                import pdfplumber
                st.success(f"Pdfplumber importado com sucesso! Versão: {pdfplumber.__version__}")
        except Exception as e:
            st.error(f"Falha ao importar/usar pdfplumber: {e}", icon="🚨")

    st.markdown("---")
    st.subheader("Teste de Bibliotecas de Rede")

    if st.button("Testar `openai` e `httpx`"):
        try:
            with st.spinner("Importando e testando openai..."):
                from openai import OpenAI
                # Uma importação bem-sucedida já testa o httpx implicitamente
                st.success(f"Biblioteca `openai` importada com sucesso!")
        except Exception as e:
            st.error(f"Falha ao importar/usar openai: {e}", icon="🚨")
