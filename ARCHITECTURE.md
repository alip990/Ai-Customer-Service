# RAG Chatbot Architecture - Detailed Brief

This document provides a comprehensive overview of the **Retrieval-Augmented Generation (RAG) Application** architecture, built with Haystack, React, OpenSearch, and OpenAI.

---

## System Architecture Overview

```
User Browser (http://localhost:8080)
        ↓
    ┌─────────────────────┐
    │   NGINX Proxy       │ (Port 8080)
    │  (Reverse Router)   │
    └────┬────────────┬───┘
         ↓            ↓
    ┌──────────┐  ┌──────────────────┐
    │ Frontend │  │ Backend Services │
    │ (React)  │  │  (FastAPI)       │
    │Port 3000 │  │                  │
    └──────────┘  ├──────────────┬───┤
                  │ Indexing     │Query
                  │ Service      │Service
                  │(Port 8001)   |(Port 8002)
                  └──────┬───────┴────┘
                         ↓
                  ┌──────────────┐
                  │ OpenSearch   │
                  │(Port 9200)   │
                  │Document Store│
                  └──────────────┘
```

---

## Core Components

### 1. NGINX Proxy (Entry Point)

**Role**: Reverse proxy & request router  
**Port**: `8080` (exposed to user)  

**Request Routing**:
- `/` → Frontend (React UI on port 3000)
- `/api/files*` → Indexing Service (port 8001)
- `/api/search*` → Query Service (port 8002)
- `/api/health` → Static OK response

**Features**:
- Load balancing capability
- SSL/TLS termination ready
- Health check dependency management
- Waits for all backend services to be healthy before starting

---

### 2. Frontend (React + Bootstrap)

**Port**: `3000` (internal, accessed via NGINX)  
**Build Tool**: React SPA (Single Page Application)  
**Styling**: Bootstrap CSS Framework

**Key Features**:
- File upload interface for documents
- Search query form with dynamic input
- Response display component
- File list manager
- Document type support: PDF, TXT, Markdown
- Upload size limits: 110MB per batch

**Components**:
- `FileList.js` - Displays uploaded documents
- `SearchForm.js` - Query input interface
- `ResponseTextBox.js` - Shows RAG results
- `apiCalls.js` - Handles API communication

**API Integration**:
- Base URL: `/api` (proxied by NGINX)
- Calls indexing service for file uploads
- Calls query service for searches
- Error handling and loading states included

---

### 3. Indexing Service (FastAPI)

**Port**: `8001`  
**Container**: Built from `Dockerfile.indexing`  
**Framework**: FastAPI with Python

**Primary Responsibilities**:
- Receives file uploads via `POST /files`
- Processes documents through Haystack pipeline
- Stores indexed documents in OpenSearch
- Manages file storage in shared volume

**Haystack Index Pipeline** (`backend/src/pipelines/index.yml`):

```
Input Document
    ↓
[DocumentCleaner]
  • Removes extra whitespaces
  • Normalizes unicode characters
  • Removes empty lines
  • Maintains document IDs
    ↓
[DocumentSplitter]
  • Chunks documents by word boundaries
  • Configurable chunk size
    ↓
[SentenceTransformersDocumentEmbedder]
  • Model: intfloat/multilingual-e5-base
  • Output: 768-dimensional vectors
  • Batch processing (32 documents per batch)
  • Device: CPU (configurable)
    ↓
[OpenSearchDocumentWriter]
  • Stores embeddings + metadata
  • Creates/updates indices
    ↓
OpenSearch Vector Database
```

**Features**:
- Auto-indexing on startup (configurable via `INDEX_ON_STARTUP`)
- Shared Docker volume: `/app/files` for persistence
- Healthcheck endpoint: `GET /health`
- Retry policy: 18 attempts, 30s start period
- Logging: INFO level for main app, configurable for Haystack

**API Endpoints**:
- `POST /files` - Upload and index files
- `GET /files` - List indexed files
- `GET /health` - Health check

---

### 4. Query Service (FastAPI)

**Port**: `8002`  
**Container**: Built from `Dockerfile.query`  
**Framework**: FastAPI with Python

**Primary Responsibilities**:
- Processes search queries via `POST /search`
- Retrieves relevant documents from OpenSearch
- Generates AI-powered answers using OpenAI API
- Returns results with source references

**Haystack Query Pipeline** (`backend/src/pipelines/query.yml`):

```
User Query
    ↓
[OpenSearchBM25Retriever]
  • BM25 keyword-based search
  • Top-K retrieval: 10 documents
  • Custom query support
  • Fuzziness: AUTO
    ↓
[DocumentJoiner]
  • Concatenates retrieved documents
  • Sorts by relevance score
    ↓
[OpenAIGenerator]
  • Model: GPT (from OPENAI_API_KEY)
  • Generates context-aware answer
  • Uses retrieved documents as context
    ↓
[AnswerBuilder]
  • Formats response
  • Includes source references
  • Patterns for answer/reference extraction
    ↓
Final Response with Answer + References
```

**Retrieval Strategy**:
- **Hybrid Approach**: BM25 keyword search combined with semantic ranking
- **Top-K**: Returns top 10 most relevant documents
- **Scoring**: Combined score from lexical and semantic relevance

**Features**:
- Healthcheck endpoint: `GET /health`
- Retry policy: 18 attempts, 30s start period
- Response serialization: Custom serializer for Haystack objects
- Logging: INFO level for main app, configurable for Haystack

**API Endpoints**:
- `POST /search` - Execute RAG search query
- `GET /health` - Health check

---

### 5. OpenSearch (Vector Database)

**Port**: `9200`  
**Version**: 2.18.0  
**Image**: `opensearchproject/opensearch:2.18.0`

**Purpose**:
- Vector/semantic search with KNN (K-Nearest Neighbors)
- Keyword-based search with BM25
- Document storage and retrieval
- Hybrid search capabilities

**Configuration**:

**Index Settings**:
- KNN vector search: Enabled (`index.knn: true`)
- Embedding dimension: 768 (SentenceTransformers output)
- Vector method: HNSW (Hierarchical Navigable Small World)

**Field Mappings**:
```
- content: text (analyzed for keyword search)
- embedding: knn_vector (768-dimensional)
- metadata: keyword (dynamically mapped)
```

**Security**:
- Authentication: Admin credentials from `.env`
- SSL/TLS: Configured (certificate verification disabled for dev)
- Network: Only accessible from backend services (no external exposure)

**Data Persistence**:
- Docker volume: `opensearch-data`
- Survives container restarts

---

## Data Flow Diagrams

### Document Upload & Indexing Flow

```
┌─ User selects PDF/TXT files ─┐
│                               ↓
│  Frontend validates:          
│  • File type (PDF, TXT, MD)   
│  • Total size (< 110MB)       
│                               ↓
└─→ POST /api/files             
    (multipart/form-data)       
         ↓                       
    NGINX routes to             
    Indexing Service (8001)     
         ↓                       
    IndexingService processes:  
    1. Receives file upload     
    2. Saves to shared volume   
    3. Loads via FileManager    
         ↓                       
    Haystack Index Pipeline:    
    1. DocumentCleaner          
    2. DocumentSplitter         
    3. SentenceTransformers     
       Embedder (768-dim)       
    4. OpenSearchDocumentWriter 
         ↓                       
    ✓ Stored in OpenSearch      
    ✓ File metadata indexed     
         ↓                       
    Response: FilesUploadResponse
    (filename, status, size)    
         ↓                       
    Frontend updates file list  
```

### Search Query & RAG Response Flow

```
┌─ User enters search query ─┐
│                             ↓
│  Frontend displays          
│  loading spinner            
│                             ↓
└─→ POST /api/search          
    {                         
      "query": "...",         
      "filters": {...}        
    }                         
         ↓                     
    NGINX routes to           
    Query Service (8002)      
         ↓                     
    QueryService processes:   
         ↓                     
    [1] OpenSearchBM25Retriever
        • Searches index      
        • Returns top-10 docs 
        ↓                     
    [2] DocumentJoiner        
        • Combines docs       
        • Sorts by score      
        ↓                     
    [3] OpenAIGenerator       
        • Sends context+query 
        • to OpenAI API       
        • Receives answer     
        ↓                     
    [4] AnswerBuilder         
        • Formats response    
        • Extracts references 
        ↓                     
    Response: QueryResultsResponse
    {                         
      "answer": "...",        
      "documents": [...],     
      "query": "..."          
    }                         
        ↓                     
    Frontend displays answer  
    and source documents      
```

---

## Technologies & Stack

| Layer | Component | Technology | Version |
|-------|-----------|-----------|---------|
| **Frontend** | Web UI | React + Bootstrap | Latest |
| **Frontend Proxy** | Static Serving | NGINX | Alpine |
| **Backend** | API Framework | FastAPI | Latest |
| **Backend** | Language | Python | 3.x |
| **Backend** | RAG Framework | Haystack | 2.x |
| **Search** | Vector DB | OpenSearch | 2.18.0 |
| **Search** | Embeddings | SentenceTransformers | multilingual-e5-base |
| **AI** | LLM | OpenAI API | GPT (3.5/4) |
| **Orchestration** | Containers | Docker | Latest |
| **Orchestration** | Compose | Docker Compose | Latest |

---

## Configuration Management

### Environment Variables (`.env`)

```env
# OpenSearch Configuration
OPENSEARCH_PASSWORD=<complex-password-required>
OPENSEARCH_HOST=opensearch
OPENSEARCH_PORT=9200
OPENSEARCH_INDEX=default

# OpenAI Configuration
OPENAI_API_KEY=<your-api-key>

# Frontend Configuration
REACT_APP_HAYSTACK_API_URL=/api

# Service Configuration
INDEX_ON_STARTUP=true
LOG_LEVEL=INFO
HAYSTACK_LOG_LEVEL=INFO
```

### Key Configuration Requirements

- **OpenSearch Password**: Must meet OpenSearch complexity requirements
- **OpenAI API Key**: Required for LLM generation functionality
- **API URL**: Frontend discovers backend via `/api` (proxied by NGINX)

---

## Service Dependencies & Health Checks

### Startup Sequence

```
1. OpenSearch starts
   └─ Waits for health check: GET /_cluster/health
   
2. Indexing Service starts (depends on OpenSearch)
   └─ Waits for health: GET /health
   └─ Auto-indexes files if INDEX_ON_STARTUP=true
   
3. Query Service starts (depends on OpenSearch)
   └─ Waits for health: GET /health
   
4. Frontend starts
   └─ Builds React app with REACT_APP_HAYSTACK_API_URL
   
5. NGINX starts (depends on all above)
   └─ Routes requests after dependencies healthy
   └─ Ready at http://localhost:8080
```

### Health Check Configuration

All services include health checks:

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:<port>/health"]
  interval: 10s        # Check every 10 seconds
  timeout: 5s          # Wait 5 seconds for response
  retries: 18          # Retry 18 times before failing
  start_period: 30s    # Grace period before first check
```

---

## Shared Resources

### Docker Volumes

```
file-storage/          # Persists uploaded documents
  ├─ backend/files/    # From indexing & query services
  └─ Mounted on startup

Pipelines Mount        # Hot-reload Haystack configs
  ├─ backend/src/pipelines/index.yml
  └─ backend/src/pipelines/query.yml
```

### Network

- All services communicate over internal Docker network
- Only NGINX exposed to host machine (port 8080)
- Backend services not directly accessible externally

---

## Key Features & Capabilities

✅ **Microservices Architecture**
- Independent indexing and query services
- Loose coupling, easy to scale individually
- Separate concerns: ingestion vs. retrieval

✅ **Hybrid Search**
- BM25 keyword-based retrieval
- Semantic search with embeddings
- Top-K relevance ranking

✅ **Multi-Language Support**
- SentenceTransformers multilingual model
- 768-dimensional embeddings
- Works with 100+ languages

✅ **Scalability**
- Stateless services (horizontal scaling ready)
- Docker-based deployment
- Load balancing ready (NGINX)
- Vector database auto-scaling capable

✅ **Developer Experience**
- Hot-reloadable pipeline configs (YAML)
- Health checks for debugging
- Comprehensive logging
- Docker Compose for local dev
- Kubernetes-ready (Helm charts included)

✅ **Security**
- NGINX reverse proxy (single entry point)
- SSL/TLS support
- API isolated from direct external access
- Shared volume prevents code execution in storage

✅ **Flexible File Support**
- PDF documents
- Plain text files
- Markdown files
- Extensible via Haystack components

---

## API Specifications

### Indexing Service Endpoints

#### `POST /files` - Upload & Index Files

```json
Request:
{
  "files": [File, File, ...]  // multipart/form-data
}

Response:
[
  {
    "filename": "document.pdf",
    "status": "success",
    "message": "File indexed successfully",
    "size": 1024000
  }
]
```

#### `GET /files` - List Indexed Files

```json
Response:
{
  "files": [
    {
      "filename": "document.pdf",
      "indexed_at": "2024-10-24T13:30:00",
      "size": 1024000
    }
  ],
  "count": 1
}
```

#### `GET /health` - Health Check

```json
Response:
{
  "status": "ok",
  "version": "1.0.0"
}
```

### Query Service Endpoints

#### `POST /search` - RAG Search Query

```json
Request:
{
  "query": "What is this document about?",
  "filters": {}
}

Response:
{
  "query": "What is this document about?",
  "answer": "Generated answer based on context...",
  "documents": [
    {
      "content": "Relevant excerpt...",
      "score": 0.95,
      "metadata": {
        "source": "document.pdf",
        "page": 1
      }
    }
  ],
  "execution_time": 2.5
}
```

#### `GET /health` - Health Check

```json
Response:
{
  "status": "ok",
  "version": "1.0.0"
}
```

---

## Deployment Considerations

### Local Development
- Use `docker-compose up` for quick setup
- Mount source code for hot-reloading
- Set `INDEX_ON_STARTUP=true` for development

### Production Deployment
- Use Kubernetes with provided Helm charts (`charts/` directory)
- Configure strong OpenSearch password
- Enable SSL/TLS for NGINX
- Use managed vector database (e.g., Pinecone, Weaviate)
- Implement API rate limiting
- Add authentication/authorization layer
- Monitor logs and metrics

### Scaling Strategies

**Horizontal Scaling**:
- Add multiple query service replicas
- Add multiple indexing service replicas
- NGINX load balances across replicas

**Vertical Scaling**:
- Increase resources per container
- Optimize Haystack batch sizes
- Increase OpenSearch node resources

---

## Troubleshooting

### Services fail to start
- Check OpenSearch password complexity
- Verify all `.env` variables are set
- Review container logs: `docker compose logs <service>`

### Slow searches
- Monitor OpenSearch cluster health
- Increase `top_k` parameter in retriever
- Optimize document chunk size in splitter
- Check OpenAI API rate limits

### File upload failures
- Verify file types (PDF, TXT, MD only)
- Check total upload size < 110MB
- Ensure `file-storage` volume has free space
- Review indexing service logs

### Empty search results
- Verify files were uploaded successfully
- Check OpenSearch indices exist
- Review query syntax
- Increase `top_k` retrieval limit

---

## Architecture Diagram (Detailed)

```
┌─────────────────────────────────────────────────────────┐
│                    User's Browser                        │
│              http://localhost:8080                       │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────▼─────────────┐
        │    NGINX Proxy           │
        │   (Entry Point 8080)     │
        │  - Request Routing       │
        │  - SSL Termination       │
        │  - Load Balancing        │
        └────────┬──────────┬──────┘
                 │          │
    ┌────────────▼─┐  ┌─────▼──────────────┐
    │   Frontend   │  │  Backend Services  │
    │   (React)    │  │                    │
    │   Port 3000  │  │  ┌──────────────┐  │
    │              │  │  │  Indexing    │  │
    │ • FileList   │  │  │  Service     │  │
    │ • SearchForm │  │  │  Port 8001   │  │
    │ • Response   │  │  │              │  │
    │              │  │  │ • Upload     │  │
    │              │  │  │ • Validate   │  │
    │              │  │  │ • Index      │  │
    │              │  │  └──────┬───────┘  │
    │              │  │         │          │
    │              │  │  ┌──────▼───────┐  │
    │              │  │  │  Query       │  │
    │              │  │  │  Service     │  │
    │              │  │  │  Port 8002   │  │
    │              │  │  │              │  │
    │              │  │  │ • Retrieve   │  │
    │              │  │  │ • Generate   │  │
    │              │  │  │ • Format     │  │
    │              │  │  └──────┬───────┘  │
    └──────────────┘  └─────────┼──────────┘
                                │
                    ┌───────────▼──────────┐
                    │   OpenSearch        │
                    │   Port 9200         │
                    │                     │
                    │ • Vector Index      │
                    │ • Document Store    │
                    │ • BM25 Search       │
                    │ • KNN Search        │
                    │                     │
                    │ [file-storage vol]  │
                    └─────────────────────┘
```

---

## Summary

This RAG chatbot architecture provides:
- **Scalable**: Microservices-based with containerization
- **Intelligent**: Combines keyword and semantic search with LLM generation
- **Robust**: Health checks, retry logic, error handling
- **Flexible**: Multiple deployment options (Docker Compose, Kubernetes)
- **Modern**: Latest frameworks and AI technologies
- **User-Friendly**: Clean React interface with Bootstrap styling

The architecture is production-ready and can be extended with additional features like caching, advanced authentication, metrics collection, and more sophisticated retrieval strategies.
