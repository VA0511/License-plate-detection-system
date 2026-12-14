-- One-time setup on a new machine: creates the login role "restorer", the database
-- "photo_restoration" owned by it, and the history table. Run it as the postgres
-- superuser from the project folder:
--
--   & "<PostgreSQL folder>\bin\psql.exe" -h localhost -U postgres -d postgres -f src/restoration/create_database.sql
--
-- psql first asks for the postgres password, then for a NEW password for "restorer".
-- Nothing is stored in this file or in Git. Then set ALPR_DATABASE_URL to
--   postgresql://restorer:<password>@localhost:5432/photo_restoration
-- An existing database works too: the table is created automatically on first connect.

\set ON_ERROR_STOP on
\prompt 'New password for database user restorer: ' restorer_password

SELECT format('CREATE ROLE restorer LOGIN PASSWORD %L', :'restorer_password')
WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'restorer') \gexec

SELECT 'CREATE DATABASE photo_restoration OWNER restorer ENCODING ''UTF8'''
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'photo_restoration') \gexec

\connect photo_restoration
SET ROLE restorer;
\ir schema.sql
RESET ROLE;

\echo 'Done. Database photo_restoration is ready for user restorer.'
