# Database

supabase_schema.sql contains the actual public table structure obtained by a read-only database metadata query. It documents users, user_state, session_ratings, workout_feedback and recommendation_relevance, including primary/foreign keys, defaults, checks and enabled RLS. It includes no data, passwords, PIN hash values, API keys, access policies or grants.

This is a reference schema for submission, not a complete deployment script. Do not execute it against the live project. It intentionally excludes access configuration; review and configure database permissions and policies separately if creating a new project.
