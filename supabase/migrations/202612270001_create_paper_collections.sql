CREATE TABLE IF NOT EXISTS public.paper_collections (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL
        REFERENCES auth.users(id) ON DELETE CASCADE,
    name TEXT NOT NULL
        CHECK (length(btrim(name)) > 0),
    description TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_paper_collections_user_name
    ON public.paper_collections (user_id, lower(btrim(name)));

CREATE INDEX IF NOT EXISTS idx_paper_collections_user_updated
    ON public.paper_collections (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS public.collection_papers (
    collection_id UUID NOT NULL
        REFERENCES public.paper_collections(id) ON DELETE CASCADE,
    paper_id UUID NOT NULL
        REFERENCES public.papers(id) ON DELETE CASCADE,
    added_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (collection_id, paper_id)
);

CREATE INDEX IF NOT EXISTS idx_collection_papers_paper_id
    ON public.collection_papers (paper_id);
