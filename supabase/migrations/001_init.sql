create table papers (
  id uuid primary key default gen_random_uuid(),
  arxiv_id text unique not null,
  title text not null,
  authors text[],
  pdf_url text,
  created_at timestamptz default now()
);

create table jobs (
  id uuid primary key default gen_random_uuid(),
  paper_id uuid references papers(id),
  status text not null default 'pending',
  stage text,
  stage_detail text,
  error text,
  created_at timestamptz default now(),
  updated_at timestamptz default now()
);

create table concepts (
  id uuid primary key default gen_random_uuid(),
  name text unique not null,
  summary text,
  embedding vector(1536)
);

create table concept_edges (
  prerequisite uuid references concepts(id),
  dependent uuid references concepts(id),
  paper_id uuid references papers(id),
  rationale text,
  primary key (prerequisite, dependent, paper_id)
);

create table artifacts (
  id uuid primary key default gen_random_uuid(),
  paper_id uuid references papers(id) not null,
  kind text not null,
  version int not null default 1,
  payload jsonb,
  storage_path text,
  created_at timestamptz default now()
);
