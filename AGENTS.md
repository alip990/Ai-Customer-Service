# AI Agent Instructions for RAG Chatbot Project

This is a fullstack RAG (Retrieval-Augmented Generation) application using Haystack, React, OpenSearch, and OpenAI. The architecture consists of microservices orchestrated via Docker Compose with an nginx proxy.

## Quick Start
- Copy `.env.example` to `.env` and configure OpenAI API key and OpenSearch password
- Run `docker-compose up` to start all services
- Access the UI at `http://localhost:8080`

## Architecture Overview
- **Frontend**: React app served via nginx (port 3000 internally)
- **Backend**: Two FastAPI services (indexing on 8001, query on 8002) using Haystack pipelines
- **Search**: OpenSearch (port 9200) for document storage and retrieval
- **Proxy**: Nginx (port 8080) routes `/api/*` to backend services and `/` to frontend

## Proxy Configuration
The nginx proxy is critical for routing:
- `/api/files*` → indexing_service:8001
- `/api/search*` → query_service:8002
- `/api/health` → static OK response
- `/` → frontend:3000 (with SPA fallback to index.html)

Frontend makes API calls to `/api` (configured via `REACT_APP_HAYSTACK_API_URL`), which nginx redirects to the proxy port.

## Development Workflow
- Services depend on OpenSearch health checks
- Backend services have health endpoints for readiness
- File uploads go to indexing service, stored in shared volume
- Pipelines defined in YAML files under `backend/src/pipelines/`

## Common Issues
- Ensure OpenSearch password meets complexity requirements
- Wait for all health checks to pass before accessing the app
- Check container logs if services fail to start
- API calls timeout after 10 minutes (proxy_read_timeout)

## Key Files
- [README.md](README.md) - Full setup and usage instructions
- `nginx/nginx-proxy.conf` - Main proxy routing rules
- `docker-compose.yml` - Service definitions and dependencies
- `backend/src/pipelines/` - Haystack pipeline configurations
- `frontend/src/services/apiCalls.js` - Frontend API integration

## Environment Variables
See `.env.example` for required configuration. Key variables:
- `OPENSEARCH_PASSWORD` - Must be complex and match OpenSearch requirements
- `OPENAI_API_KEY` - Required for generation
- `HAYSTACK_API_URL` - Frontend API base URL (defaults to `/api`)</content>
<parameter name="filePath">/home/alireza/codes/smartech/fullstack-demo-chatbot/AGENTS.md