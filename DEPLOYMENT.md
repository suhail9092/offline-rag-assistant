# Master-Slave Deployment Guide

This guide explains how to deploy the Offline RAG Assistant in a Master-Slave architecture. This setup allows you to host the system publicly for employees (e.g., via your company VPN or reverse proxy) while keeping the data secure and processing the heavy AI workloads on separate machines.

## Architecture Overview
1. **Master Node**: Runs the Streamlit UI, handles user sessions, text chunking, embedding, and vector database (FAISS) retrieval. It does **not** generate the final AI text.
2. **Slave Node(s)**: Dedicated workers that receive prompt requests from the Master, load the GGUF model, and return the generated text.

---

## 1. Setting up the Slave Node(s)

Choose a machine with a good CPU (or GPU) to act as the Slave.

1. Ensure Python and all requirements are installed:
   ```bash
   pip install -r requirements.txt
   ```
2. Download your preferred LLM model into `models/llm/` as usual.
3. Start the Worker (Slave) API:
   ```bash
   uvicorn app.api.worker:app --host 0.0.0.0 --port 8001
   ```
4. Note the IP address of this machine (e.g., `192.168.1.100`).

---

## 2. Configuring the Master Node

On the machine that will host the main UI:

1. Open `config/config.yaml`.
2. Update the `app` configuration block:
   ```yaml
   app:
     name: "Offline RAG Assistant"
     version: "2.0.0"
     offline: true
     worker_mode: "master"
     slave_urls: 
       - "http://192.168.1.100:8001/generate"
       # Add more worker URLs here if you have multiple slaves
   ```
3. Make sure the embedding models and FAISS index are generated on this Master Node.

---

## 3. Running the Master Node

The Master Node consists of two parts: the FastAPI routing logic and the Streamlit UI. 

Run the Master API (Exposing to all network interfaces):
```bash
uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

Run the Streamlit UI (Exposing to all network interfaces):
```bash
streamlit run app/ui/streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

---

## 4. Deployment with Docker (Recommended)

To run everything on a single powerful machine using Docker:

1. Build and start all services:
   ```bash
   docker-compose up --build -d
   ```
2. The UI will be available at `http://localhost:8501`.
3. The Master API will be at `http://localhost:8000`.
4. The Slave Node will be at `http://localhost:8001`.

---

## 5. Public/Employee Access

Since you want employees to use this from home safely:
1. **VPN**: The safest method is to require employees to connect to the corporate VPN, and then access the Streamlit UI via the Master Node's internal IP (e.g., `http://192.168.1.50:8501`).
2. **Reverse Proxy (Nginx / Cloudflare Tunnel)**: If you cannot use a VPN, you can set up Nginx with SSL or a Cloudflare Zero Trust Tunnel pointing to `localhost:8501`. 
   * A Cloudflare tunnel will expose your app via a secure URL (`https://ai.yourcompany.com`) without opening any inbound firewall ports, maintaining data security.

**Data Privacy**: In this architecture, no data is sent to external APIs (like OpenAI). All documents and queries stay entirely within your Master node and Slave nodes.
