# Aether Edge Gateway Architecture

The Aether Edge Gateway terminates external client traffic on TCP port 8443 and forwards internal service requests over gRPC secured with TLS 1.3.

Each tenant is governed by a distributed token-bucket rate limiter enforcing 1200 requests per minute. Requests exceeding this quota receive HTTP 429 with a Retry-After header.

For resilience, the upstream circuit breaker opens after 5 consecutive HTTP 502 responses and remains open for 30 seconds before entering a half-open probe state.

Platform load balancers poll the `/internal/healthz` endpoint every 10 seconds to verify listener readiness and upstream pool connectivity.
