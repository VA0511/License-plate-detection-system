-- One-time setup: creates the login role "alpr", the database "alpr_traffic" owned
-- by it, and the tables. Run it as the postgres superuser from the project folder:
--
--   & "D:\PostgreSQL\bin\psql.exe" -h localhost -U postgres -d postgres -f src/database/create_database.sql
--
-- psql first asks for the postgres password, then for a NEW password for "alpr".
-- Nothing is stored in this file or in Git.

\set ON_ERROR_STOP on
\prompt 'New password for database user alpr: ' alpr_password

SELECT format('CREATE ROLE alpr LOGIN PASSWORD %L', :'alpr_password')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'alpr') \gexec

SELECT 'CREATE DATABASE alpr_traffic OWNER alpr ENCODING ''UTF8'''
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'alpr_traffic') \gexec

\connect alpr_traffic
-- Create the tables as "alpr" so the application user owns them.
SET ROLE alpr;
\ir schema.sql
RESET ROLE;

\echo 'Done. Database alpr_traffic is ready for user alpr.'
