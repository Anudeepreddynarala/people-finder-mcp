# People Finder MCP

A standalone Model Context Protocol (MCP) tool for finding relevant contacts at target companies via LinkedIn search and email enrichment.

## Features

- **LinkedIn Search**: Find people at specific companies using Google Custom Search API
- **Email Enrichment**: Get email addresses using Hunter.io API
- **Domain Prediction**: Automatically predict company domains using AI (OpenAI/Gemini)
- **Flexible Modes**: Run as HTTP server or MCP stdio tool
- **Role-based Search**: Find recruiters, hiring managers, and team members

## Installation

```bash
git clone https://github.com/Anudeepreddynarala/people-finder-mcp.git
cd people-finder-mcp
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file with the following variables:

```env
# Required
GOOGLE_API_KEY=your_google_api_key
SEARCH_ENGINE_ID=your_cse_cx
HUNTER_API_KEY=your_hunter_api_key

# Optional - for domain prediction
OPENAI_API_KEY=optional_openai_key
GEMINIAPI_KEY=optional_gemini_key

# Mode: 'http' for Flask server, 'stdio' for MCP
PEOPLE_FINDER_MODE=http
```

## Usage

### HTTP Server Mode

```bash
export PEOPLE_FINDER_MODE=http
python3 people_finder_mcp.py
# Server listens on http://localhost:8081
```

**Example Request:**
```bash
curl -s -X POST http://localhost:8081/find-people \
  -H 'Content-Type: application/json' \
  -d '{
        "job_title": "Software Engineer",
        "company": "Google",
        "location": "New York",
        "roles": ["Recruiter", "Engineering Manager", "Software Engineer"],
        "max_results": 20
      }' | jq .
```

### MCP Stdio Mode

```bash
export PEOPLE_FINDER_MODE=stdio
python3 people_finder_mcp.py
```

## API Endpoints

### POST /find-people

Find people at a company with email enrichment.

**Request Body:**
```json
{
  "job_title": "Software Engineer",
  "company": "Google",
  "location": "New York",
  "roles": ["Recruiter", "Hiring Manager", "Software Engineer"],
  "max_results": 20
}
```

**Response:**
```json
{
  "status": "success",
  "people": [
    {
      "name": "John Doe",
      "title": "Senior Software Engineer",
      "company": "Google",
      "location": "New York, NY",
      "email": "john.doe@google.com",
      "confidence": "high",
      "source": "hunter"
    }
  ],
  "total_found": 15,
  "company_domain": "google.com"
}
```

## MCP Tool

When running in stdio mode, exposes the `find_people` tool:

```json
{
  "name": "find_people",
  "description": "Find people at a company with email enrichment",
  "inputSchema": {
    "type": "object",
    "properties": {
      "job_title": {"type": "string"},
      "company": {"type": "string"},
      "location": {"type": "string"},
      "roles": {"type": "array", "items": {"type": "string"}},
      "max_results": {"type": "integer", "default": 20}
    }
  }
}
```

## Setup Requirements

### Google Custom Search API
1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Enable the Custom Search API
3. Create an API key
4. Create a Custom Search Engine at [cse.google.com](https://cse.google.com/)
5. Get your Search Engine ID (CX)

### Hunter.io API
1. Sign up at [hunter.io](https://hunter.io/)
2. Get your API key from the dashboard

### Optional: AI APIs for Domain Prediction
- **OpenAI**: Get API key from [platform.openai.com](https://platform.openai.com/)
- **Gemini**: Get API key from [makersuite.google.com](https://makersuite.google.com/)

## License

MIT License
