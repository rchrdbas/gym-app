-- FitRecommend | DSC2309167 | Supabase public schema (structure only)
-- Source: read-only catalog inspection of the connected project, December 30, 2026.
-- Includes all five public tables, their actual columns, defaults, constraints,
-- and RLS-enabled status. No user records, credential values, secrets,
-- access policies, or grants are included. This is a schema reference for FYP
-- submission, not a complete deployment migration. Do not run it on the
-- existing live database. New deployments need separately reviewed grants,
-- RLS policies, application access configuration, and compatibility checks.

BEGIN;

CREATE TABLE public."users" (
    "id" bigint GENERATED ALWAYS AS IDENTITY NOT NULL,
    "nickname" text NOT NULL,
    "pin_salt" text NOT NULL,
    "pin_hash" text NOT NULL,
    "consent_at" timestamp with time zone NOT NULL,
    "created_at" timestamp with time zone DEFAULT now(),
    CONSTRAINT "users_pkey" PRIMARY KEY (id),
    CONSTRAINT "users_nickname_key" UNIQUE (nickname)
);
ALTER TABLE public."users" ENABLE ROW LEVEL SECURITY;

CREATE TABLE public."user_state" (
    "user_id" bigint NOT NULL,
    "state_json" jsonb NOT NULL,
    "updated_at" timestamp with time zone,
    CONSTRAINT "user_state_user_id_fkey" FOREIGN KEY (user_id) REFERENCES public.users(id) ON DELETE CASCADE,
    CONSTRAINT "user_state_pkey" PRIMARY KEY (user_id)
);
ALTER TABLE public."user_state" ENABLE ROW LEVEL SECURITY;

CREATE TABLE public."session_ratings" (
    "user_id" bigint NOT NULL,
    "week" integer NOT NULL,
    "day" text NOT NULL,
    "difficulty" text,
    "rating" integer,
    "notes" text,
    CONSTRAINT "session_ratings_user_id_fkey" FOREIGN KEY (user_id) REFERENCES public.users(id) ON DELETE CASCADE,
    CONSTRAINT "session_ratings_pkey" PRIMARY KEY (user_id, week, day)
);
ALTER TABLE public."session_ratings" ENABLE ROW LEVEL SECURITY;

CREATE TABLE public."workout_feedback" (
    "id" bigint GENERATED ALWAYS AS IDENTITY NOT NULL,
    "created_at" timestamp with time zone DEFAULT now() NOT NULL,
    "user_id" bigint,
    "username" text,
    "week" integer,
    "day" text,
    "rating" integer,
    "difficulty" text,
    "notes" text,
    CONSTRAINT "workout_feedback_user_id_fkey" FOREIGN KEY (user_id) REFERENCES public.users(id) ON DELETE CASCADE,
    CONSTRAINT "workout_feedback_pkey" PRIMARY KEY (id)
);
ALTER TABLE public."workout_feedback" ENABLE ROW LEVEL SECURITY;

CREATE TABLE public."recommendation_relevance" (
    "user_id" bigint NOT NULL,
    "protocol" text DEFAULT 'layer-b-v1'::text NOT NULL,
    "seed" bigint NOT NULL,
    "profile" jsonb NOT NULL,
    "items" jsonb NOT NULL,
    "answers" jsonb,
    "import_source" text,
    "imported_at" timestamp with time zone,
    CONSTRAINT "recommendation_relevance_items_check" CHECK (jsonb_typeof(items) = 'array'::text AND jsonb_array_length(items) = 18),
    CONSTRAINT "recommendation_relevance_user_id_fkey" FOREIGN KEY (user_id) REFERENCES public.users(id),
    CONSTRAINT "recommendation_relevance_pkey" PRIMARY KEY (user_id, protocol)
);
ALTER TABLE public."recommendation_relevance" ENABLE ROW LEVEL SECURITY;

COMMIT;
