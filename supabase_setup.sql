-- supabase_setup.sql
-- Creates everything the team features need in Supabase. Run it once, in the Supabase dashboard:
-- SQL Editor -> New query -> paste this file -> Run. Running it again is harmless (it skips what already exists).
--
-- Only the app's server talks to Supabase, using the secret key. Row Level Security is switched on with no policies,
-- and the public roles lose all access, so the publishable (public) key can't read or change anything.

-- Teams: a named group. The owner is the person who created it and the only one who can add or remove members.
create table if not exists teams (
    id          uuid primary key default gen_random_uuid(),
    name        text not null check (length(trim(name)) between 1 and 60),
    owner_email text not null,
    created_at  timestamptz not null default now()
);

-- Who belongs to which team. One row per person per team; emails are stored in lower case.
create table if not exists team_members (
    team_id   uuid not null references teams(id) on delete cascade,
    email     text not null check (email = lower(email)),
    role      text not null check (role in ('owner', 'member')),
    added_by  text not null,
    added_at  timestamptz not null default now(),
    primary key (team_id, email)
);
create index if not exists team_members_email on team_members(email);

-- Saved projects (the same .zip as "Save Project": data + recorded steps, no code). The file itself is in Storage.
-- version goes up by one on every save, so a save based on an older version can be detected and refused.
create table if not exists projects (
    id          uuid primary key default gen_random_uuid(),
    team_id     uuid not null references teams(id) on delete cascade,
    name        text not null check (length(trim(name)) between 1 and 80),
    file_path   text not null,
    size_bytes  bigint not null,
    version     integer not null default 1,
    created_by  text not null,
    created_at  timestamptz not null default now(),
    updated_by  text not null,
    updated_at  timestamptz not null default now(),
    unique (team_id, name)
);

-- Trained models (the same .pkl as "Download Model"). Only the server writes these files, never a user upload.
create table if not exists models (
    id           uuid primary key default gen_random_uuid(),
    team_id      uuid not null references teams(id) on delete cascade,
    project_name text,
    name         text not null check (length(trim(name)) between 1 and 80),
    problem_type text not null,
    target       text not null,
    metric       text,
    score        double precision,
    file_path    text not null,
    size_bytes   bigint not null,
    trained_by   text not null,
    trained_at   timestamptz not null default now()
);

-- Creating a team and making its creator the owner happen together or not at all,
-- so there is never a team without an owner (two separate requests could fail half-way).
create or replace function create_team(team_name text, owner text)
returns teams
language plpgsql
as $$
declare
    new_team teams;
begin
    insert into teams (name, owner_email) values (trim(team_name), lower(owner)) returning * into new_team;
    insert into team_members (team_id, email, role, added_by) values (new_team.id, lower(owner), 'owner', lower(owner));
    return new_team;
end;
$$;

-- Lock the public roles out: RLS on with no policies, and no table rights for anon/authenticated.
-- The secret key (service_role) bypasses RLS, so only the app's server has access.
alter table teams        enable row level security;
alter table team_members enable row level security;
alter table projects     enable row level security;
alter table models       enable row level security;
revoke all on teams, team_members, projects, models from anon, authenticated;
revoke execute on function create_team(text, text) from public, anon, authenticated;
grant all on teams, team_members, projects, models to service_role;
grant execute on function create_team(text, text) to service_role;

-- A private bucket for the project and model files (private = no public links; only the secret key can reach it)
insert into storage.buckets (id, name, public)
values ('team-files', 'team-files', false)
on conflict (id) do nothing;
