# Shared settings for the cluster helper scripts (sourced, not run).
CLUSTER_HOST=${CLUSTER_HOST:-aes-cluster}
CLUSTER_DIR=${CLUSTER_DIR:-projects/value-self-steering}   # relative to the cluster home dir
# Project tag for GPU cost attribution (2026 retreat hackathon, per #announcements 2026-12-07).
CLUSTER_WCKEY=${CLUSTER_WCKEY:-retreat-2026}
