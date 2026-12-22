#!/bin/sh
set -eu
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname postgres \
  -v app_password="$SERVICE_POSTGRES_PASSWORD" <<'SQL'
CREATE ROLE rag_service LOGIN PASSWORD :'app_password' NOSUPERUSER NOCREATEDB NOCREATEROLE;
CREATE DATABASE rag_service OWNER rag_service;
SQL
