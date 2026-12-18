#!/usr/bin/env bash
# End-to-end check of the running docker-compose stack (used by CI). Fails on the first problem.
set -euo pipefail
API=${API:-http://localhost:8000}
for i in $(seq 1 60); do curl -fs "$API/health" >/dev/null && break; sleep 3; done
H=$(curl -fs "$API/health"); echo "health: $H"
echo "$H" | grep -q '"vector_store":"qdrant"' || { echo "FAIL: API is not using Qdrant"; exit 1; }
echo "$H" | grep -q '"cache_backend":"RedisSemanticCache"' || { echo "FAIL: API is not using Redis"; exit 1; }
ASIN=$(curl -fs "$API/products?limit=1" | python3 -c "import sys,json; print(json.load(sys.stdin)[0]['asin'])")
Q="{\"question\": \"How is the price?\", \"asin\": \"$ASIN\"}"
A1=$(curl -fs -X POST "$API/ask" -H 'content-type: application/json' -d "$Q")
A2=$(curl -fs -X POST "$API/ask" -H 'content-type: application/json' -d "$Q")
echo "$A1" | python3 -c "import sys,json; a=json.load(sys.stdin); assert a['grounded'], a; print('answer ok:', a['text'][:80])"
echo "$A2" | python3 -c "import sys,json; a=json.load(sys.stdin); assert a['cache_hit'], 'second ask was not a Redis cache hit'; print('cache hit ok')"
D=$(curl -fs -X POST "$API/decide" -H 'content-type: application/json' -d "{\"needs\": \"good price and easy installation\", \"asin\": \"$ASIN\"}")
echo "$D" | python3 -c "import sys,json; d=json.load(sys.stdin); c=d.get('check') or {}; assert d['text'], d; assert not c.get('final_problems') and not c.get('facts_failed'), c; print('decide ok:', d['text'][:80])"
curl -fs "$API/metrics/prometheus" | grep -q 'reviewqa_requests_total' || { echo "FAIL: no prometheus metrics"; exit 1; }
curl -fs "http://localhost:9090/-/ready" >/dev/null || { echo "FAIL: prometheus not ready"; exit 1; }
echo "SMOKE TEST PASSED"
