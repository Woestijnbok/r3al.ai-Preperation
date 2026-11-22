#!/usr/bin/env bash
# One non-streaming and one streaming request against the local server.
set -euo pipefail
URL="http://127.0.0.1:8000"
echo "== /v1/models"; curl -s "$URL/v1/models"; echo
echo "== non-streaming"
curl -s "$URL/v1/chat/completions" -H "Content-Type: application/json" -d '{
  "model": "qwen2.5-1.5b",
  "messages": [{"role": "user", "content": "Explain the KV cache in one sentence."}],
  "max_tokens": 60, "temperature": 0
}'; echo
echo "== streaming (each data: line is one chunk = roughly one token)"
curl -sN "$URL/v1/chat/completions" -H "Content-Type: application/json" -d '{
  "model": "qwen2.5-1.5b",
  "messages": [{"role": "user", "content": "Count from 1 to 5."}],
  "max_tokens": 30, "temperature": 0, "stream": true,
  "stream_options": {"include_usage": true}
}'
