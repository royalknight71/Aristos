# Aether Kubernetes Deployment Runbook

Production workloads for Aether are deployed across two Kubernetes clusters located in `ap-south-1` and `eu-central-1`.

The gateway container image is built on a minimal `distroless/python3` base image with a non-root runtime user and read-only root filesystem.

Rollouts use a Kubernetes RollingUpdate strategy configured with `maxSurge=2` and `maxUnavailable=0` to guarantee zero-downtime deployments. The readiness probe specifies an `initialDelaySeconds` of 15 seconds before routing traffic to new pods.

If post-deploy error budgets degrade, operators revert to the previous revision using `helm rollback aether-gateway`.
