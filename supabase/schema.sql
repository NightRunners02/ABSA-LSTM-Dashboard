-- ============================================================================
-- PeduliLindungi ABSA-LSTM Dashboard — Full Non-Destructive Supabase Migration
-- Preserves existing absa_datasets, absa_dataset_rows, absa_training_runs
-- Adds normalized schema: datasets, dataset_files, dataset_versions,
-- training_configurations, training_sessions, trained_models, model_metrics
-- Configures RLS, Role Grants, Unique Constraints & Supabase Storage Policies
-- ============================================================================

GRANT USAGE ON SCHEMA public TO anon, authenticated;

-- ============================================================================
-- BAGIAN A: TABEL EKSISTING (DIPERTAHANKAN UTUH TANPA MENGHAPUS DATA LAMA)
-- ============================================================================

CREATE TABLE IF NOT EXISTS public.absa_datasets (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  file_name text NOT NULL,
  file_size_bytes bigint NOT NULL DEFAULT 0,
  detected_delimiter text NOT NULL DEFAULT ',',
  total_rows integer NOT NULL DEFAULT 0,
  valid_rows integer NOT NULL DEFAULT 0,
  duplicate_row_count integer NOT NULL DEFAULT 0,
  missing_row_count integer NOT NULL DEFAULT 0,
  columns jsonb NOT NULL DEFAULT '[]'::jsonb,
  unique_sentiments jsonb NOT NULL DEFAULT '[]'::jsonb,
  unique_aspects jsonb NOT NULL DEFAULT '[]'::jsonb,
  sentiment_distribution jsonb NOT NULL DEFAULT '{}'::jsonb,
  aspect_distribution jsonb NOT NULL DEFAULT '{}'::jsonb,
  overview_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  preprocessing_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  preview_rows jsonb NOT NULL DEFAULT '[]'::jsonb,
  rows_synced integer NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.absa_datasets
  ADD COLUMN IF NOT EXISTS preview_rows jsonb NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE public.absa_datasets ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'absa_datasets' AND policyname = 'absa_datasets_anon_all'
  ) THEN
    CREATE POLICY absa_datasets_anon_all
      ON public.absa_datasets FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_absa_datasets_created_at
  ON public.absa_datasets (created_at DESC);

CREATE TABLE IF NOT EXISTS public.absa_dataset_rows (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  dataset_id uuid NOT NULL,
  dataset_version integer NOT NULL DEFAULT 1,
  row_number integer NOT NULL DEFAULT 1,
  comment text NOT NULL DEFAULT '',
  preprocess text NOT NULL DEFAULT '',
  sentiment text NOT NULL DEFAULT '',
  aspect text NOT NULL DEFAULT '',
  is_duplicate boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

-- Selaraskan kolom aktual tanpa duplikasi kolom: ubah row_index -> row_number jika masih ada
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_schema = 'public' AND table_name = 'absa_dataset_rows' AND column_name = 'row_index'
  ) THEN
    IF NOT EXISTS (
      SELECT 1 FROM information_schema.columns
      WHERE table_schema = 'public' AND table_name = 'absa_dataset_rows' AND column_name = 'row_number'
    ) THEN
      ALTER TABLE public.absa_dataset_rows RENAME COLUMN row_index TO row_number;
    ELSE
      UPDATE public.absa_dataset_rows
      SET row_number = COALESCE(NULLIF(row_number, 0), row_index)
      WHERE row_number IS NULL OR row_number = 0;
      ALTER TABLE public.absa_dataset_rows DROP COLUMN row_index;
    END IF;
  END IF;
END $$;

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS dataset_version integer NOT NULL DEFAULT 1;

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS row_number integer NOT NULL DEFAULT 1;

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS comment text NOT NULL DEFAULT '';

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS preprocess text NOT NULL DEFAULT '';

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS sentiment text NOT NULL DEFAULT '';

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS aspect text NOT NULL DEFAULT '';

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS is_duplicate boolean NOT NULL DEFAULT false;

ALTER TABLE public.absa_dataset_rows
  ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now();

ALTER TABLE public.absa_dataset_rows ENABLE ROW LEVEL SECURITY;

-- Kebijakan RLS terperinci (SELECT, INSERT, UPDATE, DELETE) agar pembacaan penuh 197k+ baris, upsert batch, dan pembersihan aman
DROP POLICY IF EXISTS absa_dataset_rows_anon_all ON public.absa_dataset_rows;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'absa_dataset_rows' AND policyname = 'absa_dataset_rows_select_policy'
  ) THEN
    CREATE POLICY absa_dataset_rows_select_policy
      ON public.absa_dataset_rows FOR SELECT TO anon, authenticated
      USING (true);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'absa_dataset_rows' AND policyname = 'absa_dataset_rows_insert_policy'
  ) THEN
    CREATE POLICY absa_dataset_rows_insert_policy
      ON public.absa_dataset_rows FOR INSERT TO anon, authenticated
      WITH CHECK (true);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'absa_dataset_rows' AND policyname = 'absa_dataset_rows_update_policy'
  ) THEN
    CREATE POLICY absa_dataset_rows_update_policy
      ON public.absa_dataset_rows FOR UPDATE TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'absa_dataset_rows' AND policyname = 'absa_dataset_rows_delete_policy'
  ) THEN
    CREATE POLICY absa_dataset_rows_delete_policy
      ON public.absa_dataset_rows FOR DELETE TO anon, authenticated
      USING (true);
  END IF;
END $$;

DROP INDEX IF EXISTS public.idx_absa_dataset_rows_dataset_idx;
CREATE INDEX IF NOT EXISTS idx_absa_dataset_rows_keyset_id
  ON public.absa_dataset_rows (dataset_id, dataset_version, id);
CREATE INDEX IF NOT EXISTS idx_absa_dataset_rows_ds_ver_row
  ON public.absa_dataset_rows (dataset_id, dataset_version, row_number);
CREATE INDEX IF NOT EXISTS idx_absa_dataset_rows_sentiment
  ON public.absa_dataset_rows (dataset_id, dataset_version, sentiment);
CREATE INDEX IF NOT EXISTS idx_absa_dataset_rows_aspect
  ON public.absa_dataset_rows (dataset_id, dataset_version, aspect);

CREATE TABLE IF NOT EXISTS public.absa_training_runs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id uuid REFERENCES public.absa_datasets(id) ON DELETE CASCADE,
  dataset_name text NOT NULL DEFAULT '',
  model_name text NOT NULL DEFAULT 'ABSA-LSTM',
  aspect_conditioning text NOT NULL DEFAULT 'dual_embedding',
  config jsonb NOT NULL DEFAULT '{}'::jsonb,
  preprocessing_config jsonb NOT NULL DEFAULT '{}'::jsonb,
  labels jsonb NOT NULL DEFAULT '[]'::jsonb,
  aspects jsonb NOT NULL DEFAULT '[]'::jsonb,
  train_size integer NOT NULL DEFAULT 0,
  val_size integer NOT NULL DEFAULT 0,
  test_size integer NOT NULL DEFAULT 0,
  vocab_size integer NOT NULL DEFAULT 0,
  training_duration_ms double precision NOT NULL DEFAULT 0,
  accuracy double precision NOT NULL DEFAULT 0,
  macro_f1 double precision NOT NULL DEFAULT 0,
  weighted_f1 double precision NOT NULL DEFAULT 0,
  best_epoch integer,
  early_stopped_epoch integer,
  history jsonb NOT NULL DEFAULT '[]'::jsonb,
  evaluation jsonb NOT NULL DEFAULT '{}'::jsonb,
  trained_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.absa_training_runs ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'absa_training_runs' AND policyname = 'absa_training_runs_anon_all'
  ) THEN
    CREATE POLICY absa_training_runs_anon_all
      ON public.absa_training_runs FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_absa_training_runs_trained_at
  ON public.absa_training_runs (trained_at DESC);

-- ============================================================================
-- BAGIAN B: SKEMA NORMALISASI BARU (DATASETS, VERSIONS, FILES, TRAINING, MODELS)
-- ============================================================================

-- 1. datasets: Metadata dataset CSV dengan constraint unik anti-duplikasi nama file
CREATE TABLE IF NOT EXISTS public.datasets (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  file_name text NOT NULL,
  normalized_file_name text GENERATED ALWAYS AS (lower(btrim(file_name))) STORED,
  file_size_bytes bigint NOT NULL DEFAULT 0,
  detected_delimiter text NOT NULL DEFAULT ',',
  total_rows integer NOT NULL DEFAULT 0,
  valid_rows integer NOT NULL DEFAULT 0,
  duplicate_row_count integer NOT NULL DEFAULT 0,
  missing_row_count integer NOT NULL DEFAULT 0,
  columns jsonb NOT NULL DEFAULT '[]'::jsonb,
  column_mapping jsonb NOT NULL DEFAULT '{}'::jsonb,
  unique_sentiments jsonb NOT NULL DEFAULT '[]'::jsonb,
  unique_aspects jsonb NOT NULL DEFAULT '[]'::jsonb,
  sentiment_distribution jsonb NOT NULL DEFAULT '{}'::jsonb,
  aspect_distribution jsonb NOT NULL DEFAULT '{}'::jsonb,
  overview_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  preprocessing_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  preview_rows jsonb NOT NULL DEFAULT '[]'::jsonb,
  rows_synced integer NOT NULL DEFAULT 0,
  current_version integer NOT NULL DEFAULT 1,
  legacy_absa_dataset_id uuid REFERENCES public.absa_datasets(id) ON DELETE SET NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT uq_datasets_normalized_file_name UNIQUE (normalized_file_name)
);

ALTER TABLE public.datasets ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'datasets' AND policyname = 'datasets_anon_all'
  ) THEN
    CREATE POLICY datasets_anon_all
      ON public.datasets FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_datasets_created_at ON public.datasets (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_datasets_updated_at ON public.datasets (updated_at DESC);

-- 2. dataset_files: Referensi file CSV UTF-8 asli di Supabase Storage
CREATE TABLE IF NOT EXISTS public.dataset_files (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id uuid NOT NULL REFERENCES public.datasets(id) ON DELETE CASCADE,
  version_number integer NOT NULL DEFAULT 1,
  storage_bucket text NOT NULL DEFAULT 'absa-datasets',
  storage_path text NOT NULL,
  file_name text NOT NULL,
  file_size_bytes bigint NOT NULL DEFAULT 0,
  mime_type text NOT NULL DEFAULT 'text/csv',
  encoding text NOT NULL DEFAULT 'UTF-8',
  checksum_sha256 text,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT uq_dataset_files_storage UNIQUE (storage_bucket, storage_path)
);

ALTER TABLE public.dataset_files ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'dataset_files' AND policyname = 'dataset_files_anon_all'
  ) THEN
    CREATE POLICY dataset_files_anon_all
      ON public.dataset_files FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_dataset_files_dataset_ver
  ON public.dataset_files (dataset_id, version_number DESC);

-- 3. dataset_versions: Riwayat pembaruan dataset tanpa menghapus model atau training lama
CREATE TABLE IF NOT EXISTS public.dataset_versions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id uuid NOT NULL REFERENCES public.datasets(id) ON DELETE CASCADE,
  version_number integer NOT NULL,
  file_name text NOT NULL,
  file_size_bytes bigint NOT NULL DEFAULT 0,
  total_rows integer NOT NULL DEFAULT 0,
  valid_rows integer NOT NULL DEFAULT 0,
  change_note text NOT NULL DEFAULT 'Unggahan awal CSV',
  columns jsonb NOT NULL DEFAULT '[]'::jsonb,
  column_mapping jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT uq_dataset_versions_num UNIQUE (dataset_id, version_number)
);

ALTER TABLE public.dataset_versions ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'dataset_versions' AND policyname = 'dataset_versions_anon_all'
  ) THEN
    CREATE POLICY dataset_versions_anon_all
      ON public.dataset_versions FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

-- 4. training_configurations: Konfigurasi hyperparameter LSTM & text preprocessing
CREATE TABLE IF NOT EXISTS public.training_configurations (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id uuid REFERENCES public.datasets(id) ON DELETE CASCADE,
  dataset_version integer NOT NULL DEFAULT 1,
  name text NOT NULL DEFAULT '',
  aspect_conditioning text NOT NULL DEFAULT 'dual_embedding',
  lstm_config jsonb NOT NULL DEFAULT '{}'::jsonb,
  preprocessing_config jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.training_configurations ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'training_configurations' AND policyname = 'training_configurations_anon_all'
  ) THEN
    CREATE POLICY training_configurations_anon_all
      ON public.training_configurations FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_training_configs_dataset
  ON public.training_configurations (dataset_id, created_at DESC);

-- 5. training_sessions: Riwayat proses training yang tertaut ke dataset & versi dataset
CREATE TABLE IF NOT EXISTS public.training_sessions (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id uuid REFERENCES public.datasets(id) ON DELETE CASCADE,
  dataset_version integer NOT NULL DEFAULT 1,
  dataset_name text NOT NULL DEFAULT '',
  configuration_id uuid REFERENCES public.training_configurations(id) ON DELETE SET NULL,
  status text NOT NULL DEFAULT 'completed',
  train_size integer NOT NULL DEFAULT 0,
  val_size integer NOT NULL DEFAULT 0,
  test_size integer NOT NULL DEFAULT 0,
  vocab_size integer NOT NULL DEFAULT 0,
  epochs_planned integer NOT NULL DEFAULT 0,
  epochs_completed integer NOT NULL DEFAULT 0,
  best_epoch integer,
  early_stopped_epoch integer,
  training_duration_ms double precision NOT NULL DEFAULT 0,
  history jsonb NOT NULL DEFAULT '[]'::jsonb,
  started_at timestamptz NOT NULL DEFAULT now(),
  completed_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.training_sessions ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'training_sessions' AND policyname = 'training_sessions_anon_all'
  ) THEN
    CREATE POLICY training_sessions_anon_all
      ON public.training_sessions FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_training_sessions_dataset
  ON public.training_sessions (dataset_id, completed_at DESC);

-- 6. trained_models: Metadata model LSTM, tokenizer, vocabulary, label encoder & bobot model
CREATE TABLE IF NOT EXISTS public.trained_models (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id uuid REFERENCES public.training_sessions(id) ON DELETE CASCADE,
  dataset_id uuid REFERENCES public.datasets(id) ON DELETE CASCADE,
  dataset_version integer NOT NULL DEFAULT 1,
  dataset_name text NOT NULL DEFAULT '',
  model_name text NOT NULL,
  aspect_conditioning text NOT NULL DEFAULT 'dual_embedding',
  config jsonb NOT NULL DEFAULT '{}'::jsonb,
  preprocessing_config jsonb NOT NULL DEFAULT '{}'::jsonb,
  vocabulary jsonb NOT NULL DEFAULT '{}'::jsonb,
  aspect_vocab jsonb NOT NULL DEFAULT '{}'::jsonb,
  labels jsonb NOT NULL DEFAULT '[]'::jsonb,
  aspects jsonb NOT NULL DEFAULT '[]'::jsonb,
  vocab_size integer NOT NULL DEFAULT 0,
  train_size integer NOT NULL DEFAULT 0,
  val_size integer NOT NULL DEFAULT 0,
  test_size integer NOT NULL DEFAULT 0,
  training_duration_ms double precision NOT NULL DEFAULT 0,
  best_epoch integer,
  early_stopped_epoch integer,
  history jsonb NOT NULL DEFAULT '[]'::jsonb,
  model_topology jsonb,
  weights_manifest jsonb,
  model_weights_storage_path text,
  weights_base64 text,
  is_active boolean NOT NULL DEFAULT true,
  created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.trained_models ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'trained_models' AND policyname = 'trained_models_anon_all'
  ) THEN
    CREATE POLICY trained_models_anon_all
      ON public.trained_models FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_trained_models_dataset
  ON public.trained_models (dataset_id, created_at DESC);

-- 7. model_metrics: Hasil evaluasi lengkap (accuracy, macro/weighted F1, confusion matrix, aspect evals)
CREATE TABLE IF NOT EXISTS public.model_metrics (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  model_id uuid NOT NULL REFERENCES public.trained_models(id) ON DELETE CASCADE,
  session_id uuid REFERENCES public.training_sessions(id) ON DELETE CASCADE,
  dataset_id uuid REFERENCES public.datasets(id) ON DELETE CASCADE,
  accuracy double precision NOT NULL DEFAULT 0,
  macro_precision double precision NOT NULL DEFAULT 0,
  macro_recall double precision NOT NULL DEFAULT 0,
  macro_f1 double precision NOT NULL DEFAULT 0,
  weighted_precision double precision NOT NULL DEFAULT 0,
  weighted_recall double precision NOT NULL DEFAULT 0,
  weighted_f1 double precision NOT NULL DEFAULT 0,
  total_samples integer NOT NULL DEFAULT 0,
  correct_count integer NOT NULL DEFAULT 0,
  incorrect_count integer NOT NULL DEFAULT 0,
  per_class jsonb NOT NULL DEFAULT '[]'::jsonb,
  confusion_matrix jsonb NOT NULL DEFAULT '[]'::jsonb,
  aspect_evaluations jsonb NOT NULL DEFAULT '[]'::jsonb,
  evaluation_payload jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.model_metrics ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'model_metrics' AND policyname = 'model_metrics_anon_all'
  ) THEN
    CREATE POLICY model_metrics_anon_all
      ON public.model_metrics FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_model_metrics_model_id
  ON public.model_metrics (model_id);

-- ============================================================================
-- BAGIAN C: MIGRASI AMAN DATA EKSISTING KE SKEMA BARU (NON-DESTRUCTIVE)
-- ============================================================================

INSERT INTO public.datasets (
  id,
  file_name,
  file_size_bytes,
  detected_delimiter,
  total_rows,
  valid_rows,
  duplicate_row_count,
  missing_row_count,
  columns,
  unique_sentiments,
  unique_aspects,
  sentiment_distribution,
  aspect_distribution,
  overview_summary,
  preprocessing_summary,
  preview_rows,
  rows_synced,
  current_version,
  legacy_absa_dataset_id,
  created_at,
  updated_at
)
SELECT
  a.id,
  a.file_name,
  a.file_size_bytes,
  a.detected_delimiter,
  a.total_rows,
  a.valid_rows,
  a.duplicate_row_count,
  a.missing_row_count,
  a.columns,
  a.unique_sentiments,
  a.unique_aspects,
  a.sentiment_distribution,
  a.aspect_distribution,
  a.overview_summary,
  a.preprocessing_summary,
  a.preview_rows,
  a.rows_synced,
  1,
  a.id,
  a.created_at,
  a.created_at
FROM public.absa_datasets a
ON CONFLICT (normalized_file_name) DO NOTHING;

INSERT INTO public.dataset_versions (
  dataset_id,
  version_number,
  file_name,
  file_size_bytes,
  total_rows,
  valid_rows,
  change_note,
  columns,
  created_at
)
SELECT
  d.id,
  1,
  d.file_name,
  d.file_size_bytes,
  d.total_rows,
  d.valid_rows,
  'Migrasi awal dari absa_datasets',
  d.columns,
  d.created_at
FROM public.datasets d
ON CONFLICT (dataset_id, version_number) DO NOTHING;

INSERT INTO public.training_sessions (
  id,
  dataset_id,
  dataset_version,
  dataset_name,
  status,
  train_size,
  val_size,
  test_size,
  vocab_size,
  epochs_planned,
  epochs_completed,
  best_epoch,
  early_stopped_epoch,
  training_duration_ms,
  history,
  started_at,
  completed_at
)
SELECT
  r.id,
  d.id,
  1,
  r.dataset_name,
  'completed',
  r.train_size,
  r.val_size,
  r.test_size,
  r.vocab_size,
  COALESCE((r.config->>'epochs')::integer, jsonb_array_length(r.history)),
  jsonb_array_length(r.history),
  r.best_epoch,
  r.early_stopped_epoch,
  r.training_duration_ms,
  r.history,
  r.trained_at,
  r.trained_at
FROM public.absa_training_runs r
LEFT JOIN public.datasets d
  ON d.id = r.dataset_id OR d.legacy_absa_dataset_id = r.dataset_id
WHERE NOT EXISTS (
  SELECT 1 FROM public.training_sessions ts WHERE ts.id = r.id
);

INSERT INTO public.trained_models (
  id,
  session_id,
  dataset_id,
  dataset_version,
  dataset_name,
  model_name,
  aspect_conditioning,
  config,
  preprocessing_config,
  labels,
  aspects,
  vocab_size,
  train_size,
  val_size,
  test_size,
  training_duration_ms,
  best_epoch,
  early_stopped_epoch,
  history,
  created_at
)
SELECT
  r.id,
  r.id,
  d.id,
  1,
  r.dataset_name,
  COALESCE(NULLIF(r.model_name, ''), 'ABSA-LSTM'),
  r.aspect_conditioning,
  r.config,
  r.preprocessing_config,
  r.labels,
  r.aspects,
  r.vocab_size,
  r.train_size,
  r.val_size,
  r.test_size,
  r.training_duration_ms,
  r.best_epoch,
  r.early_stopped_epoch,
  r.history,
  r.trained_at
FROM public.absa_training_runs r
LEFT JOIN public.datasets d
  ON d.id = r.dataset_id OR d.legacy_absa_dataset_id = r.dataset_id
WHERE NOT EXISTS (
  SELECT 1 FROM public.trained_models tm WHERE tm.id = r.id
);

INSERT INTO public.model_metrics (
  model_id,
  session_id,
  dataset_id,
  accuracy,
  macro_precision,
  macro_recall,
  macro_f1,
  weighted_precision,
  weighted_recall,
  weighted_f1,
  total_samples,
  correct_count,
  incorrect_count,
  per_class,
  confusion_matrix,
  aspect_evaluations,
  evaluation_payload,
  created_at
)
SELECT
  r.id,
  r.id,
  d.id,
  r.accuracy,
  COALESCE((r.evaluation->'macroAvg'->>'precision')::double precision, 0),
  COALESCE((r.evaluation->'macroAvg'->>'recall')::double precision, 0),
  r.macro_f1,
  COALESCE((r.evaluation->'weightedAvg'->>'precision')::double precision, 0),
  COALESCE((r.evaluation->'weightedAvg'->>'recall')::double precision, 0),
  r.weighted_f1,
  COALESCE((r.evaluation->>'totalSamples')::integer, r.test_size),
  COALESCE((r.evaluation->>'correctCount')::integer, 0),
  COALESCE((r.evaluation->>'incorrectCount')::integer, 0),
  COALESCE(r.evaluation->'perClass', '[]'::jsonb),
  COALESCE(r.evaluation->'confusionMatrix', '[]'::jsonb),
  COALESCE(r.evaluation->'aspectEvaluations', '[]'::jsonb),
  r.evaluation,
  r.trained_at
FROM public.absa_training_runs r
LEFT JOIN public.datasets d
  ON d.id = r.dataset_id OR d.legacy_absa_dataset_id = r.dataset_id
WHERE NOT EXISTS (
  SELECT 1 FROM public.model_metrics mm WHERE mm.model_id = r.id
);

-- ============================================================================
-- BAGIAN D: PENYESUAIAN KOLOM RELASI & INDEKS TAMBAHAN (AMAN / IDEMPOTENT)
-- ============================================================================

ALTER TABLE public.training_sessions
  ADD COLUMN IF NOT EXISTS dataset_deleted_at timestamptz;

ALTER TABLE public.trained_models
  ADD COLUMN IF NOT EXISTS dataset_deleted_at timestamptz;

ALTER TABLE public.absa_training_runs
  ADD COLUMN IF NOT EXISTS dataset_deleted_at timestamptz;

-- Kolom baru untuk integritas upload file CSV besar (TUS Resumable), checksum, dan status upload
ALTER TABLE public.datasets
  ADD COLUMN IF NOT EXISTS encoding text NOT NULL DEFAULT 'UTF-8';

ALTER TABLE public.datasets
  ADD COLUMN IF NOT EXISTS checksum_sha256 text;

ALTER TABLE public.datasets
  ADD COLUMN IF NOT EXISTS upload_status text NOT NULL DEFAULT 'completed';

ALTER TABLE public.dataset_files
  ADD COLUMN IF NOT EXISTS upload_status text NOT NULL DEFAULT 'completed';

ALTER TABLE public.dataset_files
  ADD COLUMN IF NOT EXISTS upload_offset bigint NOT NULL DEFAULT 0;

ALTER TABLE public.dataset_files
  ADD COLUMN IF NOT EXISTS chunk_size_bytes integer NOT NULL DEFAULT 6291456;

-- Kolom baru untuk Mode Kecepatan Training (super_fast / faster / standard) & Stop Val / Manual Stop
ALTER TABLE public.training_configurations
  ADD COLUMN IF NOT EXISTS speed_preset text NOT NULL DEFAULT 'faster';

ALTER TABLE public.training_configurations
  ADD COLUMN IF NOT EXISTS early_stopping_config jsonb NOT NULL DEFAULT '{}'::jsonb;

ALTER TABLE public.training_sessions
  ADD COLUMN IF NOT EXISTS speed_preset text NOT NULL DEFAULT 'faster';

ALTER TABLE public.training_sessions
  ADD COLUMN IF NOT EXISTS stop_reason text NOT NULL DEFAULT 'completed';

ALTER TABLE public.training_sessions
  ADD COLUMN IF NOT EXISTS stop_reason_message text NOT NULL DEFAULT '';

ALTER TABLE public.training_sessions
  ADD COLUMN IF NOT EXISTS early_stopping_config jsonb NOT NULL DEFAULT '{}'::jsonb;

ALTER TABLE public.trained_models
  ADD COLUMN IF NOT EXISTS speed_preset text NOT NULL DEFAULT 'faster';

ALTER TABLE public.trained_models
  ADD COLUMN IF NOT EXISTS stop_reason text NOT NULL DEFAULT 'completed';

ALTER TABLE public.trained_models
  ADD COLUMN IF NOT EXISTS stop_reason_message text NOT NULL DEFAULT '';

ALTER TABLE public.trained_models
  ADD COLUMN IF NOT EXISTS best_val_metric double precision;

CREATE INDEX IF NOT EXISTS idx_datasets_checksum_sha256
  ON public.datasets (checksum_sha256)
  WHERE checksum_sha256 IS NOT NULL AND checksum_sha256 <> '';

CREATE INDEX IF NOT EXISTS idx_datasets_upload_status
  ON public.datasets (upload_status);

CREATE INDEX IF NOT EXISTS idx_training_sessions_dataset_ver
  ON public.training_sessions (dataset_id, dataset_version);

CREATE INDEX IF NOT EXISTS idx_trained_models_dataset_ver
  ON public.trained_models (dataset_id, dataset_version);

CREATE INDEX IF NOT EXISTS idx_absa_training_runs_dataset_id
  ON public.absa_training_runs (dataset_id);

CREATE INDEX IF NOT EXISTS idx_training_sessions_config_id
  ON public.training_sessions (configuration_id);

CREATE INDEX IF NOT EXISTS idx_model_metrics_dataset_id
  ON public.model_metrics (dataset_id);

CREATE INDEX IF NOT EXISTS idx_model_metrics_session_id
  ON public.model_metrics (session_id);

-- Tabel audit & recovery penghapusan terkoordinasi (Storage + Database)
CREATE TABLE IF NOT EXISTS public.dataset_deletion_logs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id uuid NOT NULL,
  file_name text NOT NULL DEFAULT '',
  status text NOT NULL DEFAULT 'started',
  failed_stage text,
  error_message text,
  storage_paths_target jsonb NOT NULL DEFAULT '[]'::jsonb,
  storage_paths_removed integer NOT NULL DEFAULT 0,
  deleted_counts jsonb NOT NULL DEFAULT '{}'::jsonb,
  retry_count integer NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE public.dataset_deletion_logs ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'dataset_deletion_logs' AND policyname = 'dataset_deletion_logs_anon_all'
  ) THEN
    CREATE POLICY dataset_deletion_logs_anon_all
      ON public.dataset_deletion_logs FOR ALL TO anon, authenticated
      USING (true) WITH CHECK (true);
  END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_dataset_deletion_logs_dataset
  ON public.dataset_deletion_logs (dataset_id, created_at DESC);

-- Bersihkan duplikat FK pada kolom yang sama & upgrade FK eksisting agar memakai ON DELETE CASCADE
DO $$
DECLARE
  v_dup RECORD;
  v_fk RECORD;
BEGIN
  -- Hapus constraint FK duplikat jika ada lebih dari 1 FK pada (table_name, column_name, ref_table)
  FOR v_dup IN
    SELECT
      c.conname AS constraint_name,
      n.nspname AS schema_name,
      t.relname AS table_name,
      ROW_NUMBER() OVER (
        PARTITION BY n.nspname, t.relname, a.attname, rt.relname
        ORDER BY c.conname ASC
      ) AS rn
    FROM pg_constraint c
    JOIN pg_class t ON t.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = c.conkey[1]
    JOIN pg_class rt ON rt.oid = c.confrelid
    WHERE c.contype = 'f'
      AND n.nspname = 'public'
      AND array_length(c.conkey, 1) = 1
      AND t.relname IN (
        'datasets', 'dataset_files', 'dataset_versions', 'absa_dataset_rows',
        'training_configurations', 'training_sessions', 'trained_models',
        'model_metrics', 'absa_training_runs'
      )
  LOOP
    IF v_dup.rn > 1 THEN
      EXECUTE format(
        'ALTER TABLE %I.%I DROP CONSTRAINT IF EXISTS %I',
        v_dup.schema_name,
        v_dup.table_name,
        v_dup.constraint_name
      );
    END IF;
  END LOOP;

  -- Pastikan seluruh FK metadata turunan memakai ON DELETE CASCADE
  FOR v_fk IN
    SELECT
      c.conname AS constraint_name,
      n.nspname AS schema_name,
      t.relname AS table_name,
      a.attname AS column_name,
      rn.nspname AS ref_schema,
      rt.relname AS ref_table,
      ra.attname AS ref_column
    FROM pg_constraint c
    JOIN pg_class t ON t.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = c.conkey[1]
    JOIN pg_class rt ON rt.oid = c.confrelid
    JOIN pg_namespace rn ON rn.oid = rt.relnamespace
    JOIN pg_attribute ra ON ra.attrelid = rt.oid AND ra.attnum = c.confkey[1]
    WHERE c.contype = 'f'
      AND n.nspname = 'public'
      AND array_length(c.conkey, 1) = 1
      AND (
        (t.relname = 'dataset_files' AND a.attname = 'dataset_id') OR
        (t.relname = 'dataset_versions' AND a.attname = 'dataset_id') OR
        (t.relname = 'absa_training_runs' AND a.attname = 'dataset_id') OR
        (t.relname = 'training_configurations' AND a.attname = 'dataset_id') OR
        (t.relname = 'training_sessions' AND a.attname IN ('dataset_id', 'configuration_id')) OR
        (t.relname = 'trained_models' AND a.attname IN ('dataset_id', 'session_id')) OR
        (t.relname = 'model_metrics' AND a.attname IN ('dataset_id', 'session_id', 'model_id'))
      )
      AND c.confdeltype <> 'c'
  LOOP
    EXECUTE format(
      'ALTER TABLE %I.%I DROP CONSTRAINT IF EXISTS %I',
      v_fk.schema_name,
      v_fk.table_name,
      v_fk.constraint_name
    );
    EXECUTE format(
      'ALTER TABLE %I.%I ADD CONSTRAINT %I FOREIGN KEY (%I) REFERENCES %I.%I(%I) ON DELETE CASCADE',
      v_fk.schema_name,
      v_fk.table_name,
      v_fk.constraint_name,
      v_fk.column_name,
      v_fk.ref_schema,
      v_fk.ref_table,
      v_fk.ref_column
    );
  END LOOP;
END $$;

-- Selaraskan FK absa_dataset_rows.dataset_id -> public.datasets(id) ON DELETE CASCADE & constraint unik (dataset_id, dataset_version, row_number)
DO $$
DECLARE
  v_fk RECORD;
BEGIN
  -- Pastikan dataset_id legacy pada absa_dataset_rows mengarah ke public.datasets.id
  UPDATE public.absa_dataset_rows r
  SET dataset_id = d.id
  FROM public.datasets d
  WHERE d.legacy_absa_dataset_id = r.dataset_id
    AND r.dataset_id <> d.id
    AND NOT EXISTS (SELECT 1 FROM public.datasets d2 WHERE d2.id = r.dataset_id);

  -- Hapus baris yatim bila induk dataset tidak ada sama sekali
  DELETE FROM public.absa_dataset_rows r
  WHERE NOT EXISTS (SELECT 1 FROM public.datasets d WHERE d.id = r.dataset_id);

  -- Hapus FK lama absa_dataset_rows -> absa_datasets bila ada agar diganti ke public.datasets(id) ON DELETE CASCADE
  FOR v_fk IN
    SELECT c.conname AS constraint_name
    FROM pg_constraint c
    JOIN pg_class t ON t.oid = c.conrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    WHERE c.contype = 'f'
      AND n.nspname = 'public'
      AND t.relname = 'absa_dataset_rows'
  LOOP
    EXECUTE format('ALTER TABLE public.absa_dataset_rows DROP CONSTRAINT IF EXISTS %I', v_fk.constraint_name);
  END LOOP;

  ALTER TABLE public.absa_dataset_rows
    ADD CONSTRAINT fk_absa_dataset_rows_datasets
    FOREIGN KEY (dataset_id) REFERENCES public.datasets(id) ON DELETE CASCADE;

  -- Bersihkan potensi duplikat historis sebelum memasang unique constraint (mempertahankan id terkecil)
  DELETE FROM public.absa_dataset_rows a
  USING public.absa_dataset_rows b
  WHERE a.id > b.id
    AND a.dataset_id = b.dataset_id
    AND a.dataset_version = b.dataset_version
    AND a.row_number = b.row_number;

  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'public.absa_dataset_rows'::regclass
      AND conname = 'uq_absa_dataset_rows_ds_ver_row'
  ) THEN
    ALTER TABLE public.absa_dataset_rows
      ADD CONSTRAINT uq_absa_dataset_rows_ds_ver_row
      UNIQUE (dataset_id, dataset_version, row_number);
  END IF;
END $$;

-- ============================================================================
-- BAGIAN E: SUPABASE STORAGE BUCKETS & STORAGE RLS POLICIES (SELECT/INSERT/UPDATE/DELETE)
-- ============================================================================

INSERT INTO storage.buckets (id, name, public, file_size_limit)
VALUES
  ('absa-datasets', 'absa-datasets', true, 524288000),
  ('absa-models', 'absa-models', true, 104857600)
ON CONFLICT (id) DO UPDATE
SET
  public = EXCLUDED.public,
  file_size_limit = GREATEST(COALESCE(storage.buckets.file_size_limit, 0), EXCLUDED.file_size_limit);

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'storage' AND tablename = 'objects' AND policyname = 'absa_storage_select'
  ) THEN
    CREATE POLICY absa_storage_select
      ON storage.objects FOR SELECT TO anon, authenticated
      USING (bucket_id IN ('absa-datasets', 'absa-models'));
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'storage' AND tablename = 'objects' AND policyname = 'absa_storage_insert'
  ) THEN
    CREATE POLICY absa_storage_insert
      ON storage.objects FOR INSERT TO anon, authenticated
      WITH CHECK (bucket_id IN ('absa-datasets', 'absa-models'));
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'storage' AND tablename = 'objects' AND policyname = 'absa_storage_update'
  ) THEN
    CREATE POLICY absa_storage_update
      ON storage.objects FOR UPDATE TO anon, authenticated
      USING (bucket_id IN ('absa-datasets', 'absa-models'))
      WITH CHECK (bucket_id IN ('absa-datasets', 'absa-models'));
  END IF;

  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'storage' AND tablename = 'objects' AND policyname = 'absa_storage_delete'
  ) THEN
    CREATE POLICY absa_storage_delete
      ON storage.objects FOR DELETE TO anon, authenticated
      USING (bucket_id IN ('absa-datasets', 'absa-models'));
  END IF;
END $$;

-- ============================================================================
-- BAGIAN F: TRIGGERS & RPC KOORDINASI PENGHAPUSAN DATASET YANG AMAN
-- ============================================================================

-- Trigger 1: Otomatis perbarui updated_at pada public.datasets
CREATE OR REPLACE FUNCTION public.tg_set_datasets_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
  NEW.updated_at := now();
  RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_datasets_updated_at ON public.datasets;
CREATE TRIGGER trg_datasets_updated_at
  BEFORE UPDATE ON public.datasets
  FOR EACH ROW
  EXECUTE FUNCTION public.tg_set_datasets_updated_at();

-- Hapus trigger lama yang melepaskan foreign key alih-alih cascade delete
DROP TRIGGER IF EXISTS trg_preserve_models_on_dataset_delete ON public.datasets;
DROP FUNCTION IF EXISTS public.tg_preserve_models_on_dataset_delete();

-- RPC 1: Memeriksa keterkaitan seluruh tabel (10 tabel + Storage) secara mendalam via rantai ID & FK
CREATE OR REPLACE FUNCTION public.inspect_dataset_dependencies(p_dataset_id uuid)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_dataset RECORD;
  v_legacy_id uuid;
  v_dataset_ids uuid[];
  v_config_ids uuid[];
  v_session_ids uuid[];
  v_model_ids uuid[];
  v_run_ids uuid[];
  v_models_count integer := 0;
  v_sessions_count integer := 0;
  v_configs_count integer := 0;
  v_rows_count bigint := 0;
  v_files_count integer := 0;
  v_versions_count integer := 0;
  v_metrics_count integer := 0;
  v_legacy_runs_count integer := 0;
  v_files jsonb := '[]'::jsonb;
  v_model_files jsonb := '[]'::jsonb;
  v_affected_models jsonb := '[]'::jsonb;
BEGIN
  SELECT id, file_name, legacy_absa_dataset_id
  INTO v_dataset
  FROM public.datasets
  WHERE id = p_dataset_id OR legacy_absa_dataset_id = p_dataset_id
  LIMIT 1;

  IF NOT FOUND THEN
    SELECT id, file_name, id AS legacy_absa_dataset_id
    INTO v_dataset
    FROM public.absa_datasets
    WHERE id = p_dataset_id
    LIMIT 1;
  END IF;

  IF NOT FOUND THEN
    RETURN jsonb_build_object(
      'dataset_exists', false,
      'dataset_id', p_dataset_id,
      'file_name', '',
      'models_count', 0,
      'sessions_count', 0,
      'configs_count', 0,
      'rows_count', 0,
      'files_count', 0,
      'versions_count', 0,
      'metrics_count', 0,
      'storage_files', '[]'::jsonb,
      'model_storage_files', '[]'::jsonb,
      'affected_models', '[]'::jsonb
    );
  END IF;

  v_legacy_id := COALESCE(v_dataset.legacy_absa_dataset_id, v_dataset.id);
  SELECT array_agg(DISTINCT x) INTO v_dataset_ids
  FROM unnest(ARRAY[v_dataset.id, v_legacy_id, p_dataset_id]) AS x
  WHERE x IS NOT NULL;

  SELECT array_agg(id) INTO v_config_ids
  FROM public.training_configurations
  WHERE dataset_id = ANY(v_dataset_ids);

  SELECT array_agg(id) INTO v_session_ids
  FROM public.training_sessions
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_config_ids IS NOT NULL AND configuration_id = ANY(v_config_ids));

  SELECT array_agg(id) INTO v_model_ids
  FROM public.trained_models
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_session_ids IS NOT NULL AND session_id = ANY(v_session_ids));

  SELECT array_agg(id) INTO v_run_ids
  FROM public.absa_training_runs
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_model_ids IS NOT NULL AND id = ANY(v_model_ids))
     OR (v_session_ids IS NOT NULL AND id = ANY(v_session_ids));

  SELECT COALESCE(jsonb_agg(jsonb_build_object(
    'bucket', df.storage_bucket,
    'path', df.storage_path,
    'version_number', df.version_number
  )), '[]'::jsonb), COUNT(*)::integer
  INTO v_files, v_files_count
  FROM public.dataset_files df
  WHERE df.dataset_id = ANY(v_dataset_ids);

  SELECT COALESCE(jsonb_agg(jsonb_build_object(
    'bucket', 'absa-models',
    'path', tm.model_weights_storage_path,
    'model_id', tm.id
  )), '[]'::jsonb)
  INTO v_model_files
  FROM public.trained_models tm
  WHERE (tm.dataset_id = ANY(v_dataset_ids) OR (v_model_ids IS NOT NULL AND tm.id = ANY(v_model_ids)))
    AND tm.model_weights_storage_path IS NOT NULL
    AND tm.model_weights_storage_path <> '';

  v_configs_count := COALESCE(array_length(v_config_ids, 1), 0);
  v_sessions_count := COALESCE(array_length(v_session_ids, 1), 0);
  v_models_count := COALESCE(array_length(v_model_ids, 1), 0);

  SELECT COUNT(*)::bigint INTO v_rows_count
  FROM public.absa_dataset_rows
  WHERE dataset_id = ANY(v_dataset_ids);

  SELECT COUNT(*)::integer INTO v_versions_count
  FROM public.dataset_versions
  WHERE dataset_id = ANY(v_dataset_ids);

  SELECT COUNT(*)::integer INTO v_metrics_count
  FROM public.model_metrics
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_model_ids IS NOT NULL AND model_id = ANY(v_model_ids))
     OR (v_session_ids IS NOT NULL AND session_id = ANY(v_session_ids));

  SELECT COUNT(*)::integer
  INTO v_legacy_runs_count
  FROM public.absa_training_runs r
  WHERE (v_run_ids IS NOT NULL AND r.id = ANY(v_run_ids))
    AND NOT EXISTS (SELECT 1 FROM public.trained_models tm WHERE tm.id = r.id);

  SELECT COALESCE(jsonb_agg(sub.item), '[]'::jsonb)
  INTO v_affected_models
  FROM (
    SELECT jsonb_build_object(
      'id', tm.id,
      'model_name', tm.model_name,
      'dataset_version', tm.dataset_version,
      'created_at', tm.created_at
    ) AS item
    FROM public.trained_models tm
    WHERE tm.dataset_id = ANY(v_dataset_ids)
       OR (v_model_ids IS NOT NULL AND tm.id = ANY(v_model_ids))
    UNION ALL
    SELECT jsonb_build_object(
      'id', r.id,
      'model_name', r.model_name,
      'dataset_version', 1,
      'created_at', r.trained_at
    ) AS item
    FROM public.absa_training_runs r
    WHERE (v_run_ids IS NOT NULL AND r.id = ANY(v_run_ids))
      AND NOT EXISTS (SELECT 1 FROM public.trained_models tm WHERE tm.id = r.id)
  ) sub;

  RETURN jsonb_build_object(
    'dataset_exists', true,
    'dataset_id', v_dataset.id,
    'legacy_id', v_legacy_id,
    'file_name', v_dataset.file_name,
    'models_count', v_models_count + v_legacy_runs_count,
    'sessions_count', v_sessions_count,
    'configs_count', v_configs_count,
    'rows_count', v_rows_count,
    'files_count', v_files_count,
    'versions_count', v_versions_count,
    'metrics_count', v_metrics_count,
    'storage_files', v_files,
    'model_storage_files', v_model_files,
    'affected_models', v_affected_models
  );
END;
$$;

-- RPC 2 (TERPUSAT): Menghapus satu dataset beserta SELURUH data terkait di 10 tabel dalam 1 transaksi atomik
CREATE OR REPLACE FUNCTION public.delete_dataset_completely(
  p_dataset_id uuid,
  p_confirm_with_models boolean DEFAULT true
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_dataset RECORD;
  v_legacy_id uuid;
  v_dataset_ids uuid[];
  v_config_ids uuid[];
  v_session_ids uuid[];
  v_model_ids uuid[];
  v_run_ids uuid[];
  v_models_total integer := 0;
  v_sessions_total integer := 0;
  v_configs_total integer := 0;
  v_files jsonb := '[]'::jsonb;
  v_model_files jsonb := '[]'::jsonb;
  v_del_predictions bigint := 0;
  v_del_metrics integer := 0;
  v_del_models integer := 0;
  v_del_sessions integer := 0;
  v_del_configs integer := 0;
  v_del_runs integer := 0;
  v_del_rows bigint := 0;
  v_del_files integer := 0;
  v_del_versions integer := 0;
  v_del_datasets integer := 0;
  v_del_legacy_datasets integer := 0;
BEGIN
  BEGIN
    PERFORM set_config('statement_timeout', '120000', true);
  EXCEPTION WHEN OTHERS THEN NULL;
  END;

  SELECT id, file_name, legacy_absa_dataset_id
  INTO v_dataset
  FROM public.datasets
  WHERE id = p_dataset_id OR legacy_absa_dataset_id = p_dataset_id
  LIMIT 1;

  IF NOT FOUND THEN
    SELECT id, file_name, id AS legacy_absa_dataset_id
    INTO v_dataset
    FROM public.absa_datasets
    WHERE id = p_dataset_id
    LIMIT 1;
  END IF;

  IF NOT FOUND THEN
    RAISE EXCEPTION 'DATASET_NOT_FOUND: Dataset dengan ID % tidak ditemukan di database.', p_dataset_id;
  END IF;

  v_legacy_id := COALESCE(v_dataset.legacy_absa_dataset_id, v_dataset.id);
  SELECT array_agg(DISTINCT x) INTO v_dataset_ids
  FROM unnest(ARRAY[v_dataset.id, v_legacy_id, p_dataset_id]) AS x
  WHERE x IS NOT NULL;

  -- Telusuri seluruh rantai relasi FK: dataset_id -> config_id -> session_id -> model_id -> run_id
  SELECT array_agg(id) INTO v_config_ids
  FROM public.training_configurations
  WHERE dataset_id = ANY(v_dataset_ids);

  SELECT array_agg(id) INTO v_session_ids
  FROM public.training_sessions
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_config_ids IS NOT NULL AND configuration_id = ANY(v_config_ids));

  SELECT array_agg(id) INTO v_model_ids
  FROM public.trained_models
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_session_ids IS NOT NULL AND session_id = ANY(v_session_ids));

  SELECT array_agg(id) INTO v_run_ids
  FROM public.absa_training_runs
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_model_ids IS NOT NULL AND id = ANY(v_model_ids))
     OR (v_session_ids IS NOT NULL AND id = ANY(v_session_ids));

  v_configs_total := COALESCE(array_length(v_config_ids, 1), 0);
  v_sessions_total := COALESCE(array_length(v_session_ids, 1), 0);

  SELECT COUNT(*)::integer INTO v_models_total
  FROM (
    SELECT unnest(COALESCE(v_model_ids, ARRAY[]::uuid[])) AS id
    UNION
    SELECT unnest(COALESCE(v_run_ids, ARRAY[]::uuid[])) AS id
  ) combined;

  IF (v_models_total > 0 OR v_sessions_total > 0 OR v_configs_total > 0) AND NOT p_confirm_with_models THEN
    RAISE EXCEPTION 'DATASET_IN_USE: Dataset "%" memiliki % model dan % sesi training terkait yang ikut terhapus. Konfirmasi khusus diperlukan.',
      v_dataset.file_name, v_models_total, v_sessions_total;
  END IF;

  SELECT COALESCE(jsonb_agg(jsonb_build_object(
    'bucket', df.storage_bucket,
    'path', df.storage_path
  )), '[]'::jsonb)
  INTO v_files
  FROM public.dataset_files df
  WHERE df.dataset_id = ANY(v_dataset_ids);

  SELECT COALESCE(jsonb_agg(jsonb_build_object(
    'bucket', 'absa-models',
    'path', p.path
  )), '[]'::jsonb)
  INTO v_model_files
  FROM (
    SELECT tm.model_weights_storage_path AS path
    FROM public.trained_models tm
    WHERE (tm.dataset_id = ANY(v_dataset_ids) OR (v_model_ids IS NOT NULL AND tm.id = ANY(v_model_ids)))
      AND tm.model_weights_storage_path IS NOT NULL
      AND tm.model_weights_storage_path <> ''
    UNION
    SELECT tm.predictions_storage_path AS path
    FROM public.trained_models tm
    WHERE (tm.dataset_id = ANY(v_dataset_ids) OR (v_model_ids IS NOT NULL AND tm.id = ANY(v_model_ids)))
      AND tm.predictions_storage_path IS NOT NULL
      AND tm.predictions_storage_path <> ''
  ) p;

  -- Penghapusan berantai terurut (anak -> induk) untuk seluruh 11 tabel dalam 1 transaksi atomik
  DELETE FROM public.model_predictions
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_model_ids IS NOT NULL AND model_id = ANY(v_model_ids));
  GET DIAGNOSTICS v_del_predictions = ROW_COUNT;

  DELETE FROM public.model_metrics
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_model_ids IS NOT NULL AND model_id = ANY(v_model_ids))
     OR (v_session_ids IS NOT NULL AND session_id = ANY(v_session_ids));
  GET DIAGNOSTICS v_del_metrics = ROW_COUNT;

  DELETE FROM public.trained_models
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_session_ids IS NOT NULL AND session_id = ANY(v_session_ids))
     OR (v_model_ids IS NOT NULL AND id = ANY(v_model_ids));
  GET DIAGNOSTICS v_del_models = ROW_COUNT;

  DELETE FROM public.training_sessions
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_config_ids IS NOT NULL AND configuration_id = ANY(v_config_ids))
     OR (v_session_ids IS NOT NULL AND id = ANY(v_session_ids));
  GET DIAGNOSTICS v_del_sessions = ROW_COUNT;

  DELETE FROM public.training_configurations
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_config_ids IS NOT NULL AND id = ANY(v_config_ids));
  GET DIAGNOSTICS v_del_configs = ROW_COUNT;

  DELETE FROM public.absa_training_runs
  WHERE dataset_id = ANY(v_dataset_ids)
     OR (v_run_ids IS NOT NULL AND id = ANY(v_run_ids));
  GET DIAGNOSTICS v_del_runs = ROW_COUNT;

  DELETE FROM public.absa_dataset_rows
  WHERE dataset_id = ANY(v_dataset_ids);
  GET DIAGNOSTICS v_del_rows = ROW_COUNT;

  DELETE FROM public.dataset_files
  WHERE dataset_id = ANY(v_dataset_ids);
  GET DIAGNOSTICS v_del_files = ROW_COUNT;

  DELETE FROM public.dataset_versions
  WHERE dataset_id = ANY(v_dataset_ids);
  GET DIAGNOSTICS v_del_versions = ROW_COUNT;

  DELETE FROM public.datasets
  WHERE id = ANY(v_dataset_ids)
     OR legacy_absa_dataset_id = ANY(v_dataset_ids);
  GET DIAGNOSTICS v_del_datasets = ROW_COUNT;

  DELETE FROM public.absa_datasets
  WHERE id = ANY(v_dataset_ids);
  GET DIAGNOSTICS v_del_legacy_datasets = ROW_COUNT;

  RETURN jsonb_build_object(
    'deleted_dataset_id', v_dataset.id,
    'legacy_id', v_legacy_id,
    'file_name', v_dataset.file_name,
    'storage_files', v_files,
    'model_storage_files', v_model_files,
    'deleted_models_count', GREATEST(v_models_total, v_del_models),
    'deleted_sessions_count', GREATEST(v_sessions_total, v_del_sessions),
    'deleted_configs_count', GREATEST(v_configs_total, v_del_configs),
    'deleted_counts', jsonb_build_object(
      'model_predictions', v_del_predictions,
      'model_metrics', v_del_metrics,
      'trained_models', v_del_models,
      'training_sessions', v_del_sessions,
      'training_configurations', v_del_configs,
      'absa_training_runs', v_del_runs,
      'absa_dataset_rows', v_del_rows,
      'dataset_files', v_del_files,
      'dataset_versions', v_del_versions,
      'datasets', v_del_datasets,
      'absa_datasets', v_del_legacy_datasets
    )
  );
END;
$$;

-- RPC 2b (Wrapper kompatibilitas): Memanggil delete_dataset_completely secara langsung
CREATE OR REPLACE FUNCTION public.delete_dataset_safely(
  p_dataset_id uuid,
  p_confirm_with_models boolean DEFAULT false
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
BEGIN
  RETURN public.delete_dataset_completely(p_dataset_id, p_confirm_with_models);
END;
$$;

-- RPC 2c: Verifikasi pasca-penghapusan bahwa tidak ada record yatim tersisa pada 11 tabel
CREATE OR REPLACE FUNCTION public.verify_dataset_completely_deleted(p_dataset_id uuid)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_counts jsonb;
  v_remaining bigint := 0;
BEGIN
  SELECT jsonb_build_object(
    'datasets', (SELECT COUNT(*) FROM public.datasets WHERE id = p_dataset_id OR legacy_absa_dataset_id = p_dataset_id),
    'absa_datasets', (SELECT COUNT(*) FROM public.absa_datasets WHERE id = p_dataset_id),
    'dataset_files', (SELECT COUNT(*) FROM public.dataset_files WHERE dataset_id = p_dataset_id),
    'dataset_versions', (SELECT COUNT(*) FROM public.dataset_versions WHERE dataset_id = p_dataset_id),
    'absa_dataset_rows', (SELECT COUNT(*) FROM public.absa_dataset_rows WHERE dataset_id = p_dataset_id),
    'training_configurations', (SELECT COUNT(*) FROM public.training_configurations WHERE dataset_id = p_dataset_id),
    'training_sessions', (SELECT COUNT(*) FROM public.training_sessions WHERE dataset_id = p_dataset_id),
    'trained_models', (SELECT COUNT(*) FROM public.trained_models WHERE dataset_id = p_dataset_id),
    'model_metrics', (SELECT COUNT(*) FROM public.model_metrics WHERE dataset_id = p_dataset_id),
    'model_predictions', (SELECT COUNT(*) FROM public.model_predictions WHERE dataset_id = p_dataset_id),
    'absa_training_runs', (SELECT COUNT(*) FROM public.absa_training_runs WHERE dataset_id = p_dataset_id)
  ) INTO v_counts;

  SELECT
    (v_counts->>'datasets')::bigint +
    (v_counts->>'absa_datasets')::bigint +
    (v_counts->>'dataset_files')::bigint +
    (v_counts->>'dataset_versions')::bigint +
    (v_counts->>'absa_dataset_rows')::bigint +
    (v_counts->>'training_configurations')::bigint +
    (v_counts->>'training_sessions')::bigint +
    (v_counts->>'trained_models')::bigint +
    (v_counts->>'model_metrics')::bigint +
    (v_counts->>'model_predictions')::bigint +
    (v_counts->>'absa_training_runs')::bigint
  INTO v_remaining;

  RETURN jsonb_build_object(
    'dataset_id', p_dataset_id,
    'remaining_total', v_remaining,
    'is_completely_clean', (v_remaining = 0),
    'remaining_by_table', v_counts
  );
END;
$$;

-- RPC 3: Memeriksa artefak Storage & relasi untuk penghapusan 1 model/riwayat training saja
CREATE OR REPLACE FUNCTION public.inspect_model_dependencies(p_model_id uuid)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_model RECORD;
  v_legacy RECORD;
  v_model_files jsonb := '[]'::jsonb;
BEGIN
  SELECT
    tm.id,
    tm.session_id,
    tm.dataset_id,
    tm.dataset_name,
    tm.model_name,
    tm.model_weights_storage_path,
    tm.predictions_storage_path,
    tm.predictions_count,
    ts.configuration_id
  INTO v_model
  FROM public.trained_models tm
  LEFT JOIN public.training_sessions ts ON ts.id = tm.session_id
  WHERE tm.id = p_model_id
  LIMIT 1;

  IF FOUND THEN
    IF v_model.model_weights_storage_path IS NOT NULL AND v_model.model_weights_storage_path <> '' THEN
      v_model_files := v_model_files || jsonb_build_array(jsonb_build_object(
        'bucket', 'absa-models',
        'path', v_model.model_weights_storage_path
      ));
    END IF;
    IF v_model.predictions_storage_path IS NOT NULL AND v_model.predictions_storage_path <> '' THEN
      v_model_files := v_model_files || jsonb_build_array(jsonb_build_object(
        'bucket', 'absa-models',
        'path', v_model.predictions_storage_path
      ));
    END IF;

    RETURN jsonb_build_object(
      'model_exists', true,
      'model_id', v_model.id,
      'session_id', v_model.session_id,
      'configuration_id', v_model.configuration_id,
      'dataset_id', v_model.dataset_id,
      'dataset_name', v_model.dataset_name,
      'model_name', v_model.model_name,
      'predictions_count', COALESCE(v_model.predictions_count, 0),
      'predictions_storage_path', v_model.predictions_storage_path,
      'model_storage_files', v_model_files
    );
  END IF;

  SELECT id, dataset_id, dataset_name, model_name
  INTO v_legacy
  FROM public.absa_training_runs
  WHERE id = p_model_id
  LIMIT 1;

  IF FOUND THEN
    RETURN jsonb_build_object(
      'model_exists', true,
      'model_id', v_legacy.id,
      'session_id', v_legacy.id,
      'configuration_id', NULL,
      'dataset_id', v_legacy.dataset_id,
      'dataset_name', v_legacy.dataset_name,
      'model_name', v_legacy.model_name,
      'model_storage_files', '[]'::jsonb
    );
  END IF;

  RETURN jsonb_build_object(
    'model_exists', false,
    'model_id', p_model_id,
    'model_storage_files', '[]'::jsonb
  );
END;
$$;

-- RPC 4: Menghapus 1 model & sesi training terkait secara aman TANPA menghapus dataset sumber
CREATE OR REPLACE FUNCTION public.delete_model_safely(p_model_id uuid)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_model RECORD;
  v_session_id uuid;
  v_config_id uuid;
  v_model_name text := '';
  v_deleted_any boolean := false;
  v_other_models_in_session integer := 0;
  v_other_sessions_in_config integer := 0;
BEGIN
  SELECT tm.id, tm.session_id, tm.model_name, ts.configuration_id
  INTO v_model
  FROM public.trained_models tm
  LEFT JOIN public.training_sessions ts ON ts.id = tm.session_id
  WHERE tm.id = p_model_id
  LIMIT 1;

  IF FOUND THEN
    v_deleted_any := true;
    v_session_id := v_model.session_id;
    v_config_id := v_model.configuration_id;
    v_model_name := v_model.model_name;

    DELETE FROM public.model_predictions WHERE model_id = p_model_id;
    DELETE FROM public.model_metrics WHERE model_id = p_model_id;
    DELETE FROM public.trained_models WHERE id = p_model_id;

    IF v_session_id IS NOT NULL THEN
      SELECT COUNT(*)::integer INTO v_other_models_in_session
      FROM public.trained_models
      WHERE session_id = v_session_id;

      IF v_other_models_in_session = 0 THEN
        DELETE FROM public.training_sessions WHERE id = v_session_id;
      END IF;
    END IF;

    IF v_config_id IS NOT NULL THEN
      SELECT COUNT(*)::integer INTO v_other_sessions_in_config
      FROM public.training_sessions
      WHERE configuration_id = v_config_id;

      IF v_other_sessions_in_config = 0 THEN
        DELETE FROM public.training_configurations WHERE id = v_config_id;
      END IF;
    END IF;
  END IF;

  IF EXISTS (SELECT 1 FROM public.absa_training_runs WHERE id = p_model_id) THEN
    IF NOT v_deleted_any THEN
      SELECT model_name INTO v_model_name
      FROM public.absa_training_runs
      WHERE id = p_model_id;
    END IF;
    DELETE FROM public.absa_training_runs WHERE id = p_model_id;
    v_deleted_any := true;
  END IF;

  IF NOT v_deleted_any THEN
    RAISE EXCEPTION 'MODEL_NOT_FOUND: Model atau riwayat training tidak ditemukan di database.';
  END IF;

  RETURN jsonb_build_object(
    'deleted_model_id', p_model_id,
    'model_name', v_model_name
  );
END;
$$;

-- Trigger 2: Sinkronisasi dua arah saat penghapusan langsung dilakukan di datasets atau absa_datasets
CREATE OR REPLACE FUNCTION public.tg_cleanup_legacy_on_dataset_delete()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
  IF pg_trigger_depth() <= 1 THEN
    DELETE FROM public.absa_training_runs
    WHERE dataset_id = OLD.id OR (OLD.legacy_absa_dataset_id IS NOT NULL AND dataset_id = OLD.legacy_absa_dataset_id);
    DELETE FROM public.absa_dataset_rows
    WHERE dataset_id = OLD.id OR (OLD.legacy_absa_dataset_id IS NOT NULL AND dataset_id = OLD.legacy_absa_dataset_id);
    DELETE FROM public.absa_datasets
    WHERE id = OLD.id OR (OLD.legacy_absa_dataset_id IS NOT NULL AND id = OLD.legacy_absa_dataset_id);
  END IF;
  RETURN OLD;
END;
$$;

DROP TRIGGER IF EXISTS trg_cleanup_legacy_on_dataset_delete ON public.datasets;
CREATE TRIGGER trg_cleanup_legacy_on_dataset_delete
  AFTER DELETE ON public.datasets
  FOR EACH ROW
  EXECUTE FUNCTION public.tg_cleanup_legacy_on_dataset_delete();

CREATE OR REPLACE FUNCTION public.tg_cleanup_rows_on_legacy_delete()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
  IF pg_trigger_depth() <= 1 THEN
    DELETE FROM public.absa_training_runs WHERE dataset_id = OLD.id;
    DELETE FROM public.absa_dataset_rows WHERE dataset_id = OLD.id;
    DELETE FROM public.datasets WHERE id = OLD.id OR legacy_absa_dataset_id = OLD.id;
  END IF;
  RETURN OLD;
END;
$$;

DROP TRIGGER IF EXISTS trg_cleanup_rows_on_legacy_delete ON public.absa_datasets;
CREATE TRIGGER trg_cleanup_rows_on_legacy_delete
  AFTER DELETE ON public.absa_datasets
  FOR EACH ROW
  EXECUTE FUNCTION public.tg_cleanup_rows_on_legacy_delete();

-- RPC 5: Statistik & integritas baris absa_dataset_rows per dataset & versi (tanpa full-table payload)
CREATE OR REPLACE FUNCTION public.get_absa_dataset_rows_stats(
  p_dataset_id uuid,
  p_dataset_version integer DEFAULT NULL
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_resolved_id uuid := p_dataset_id;
  v_version integer;
  v_expected integer := 0;
  v_actual bigint := 0;
  v_distinct bigint := 0;
  v_min_id bigint := 0;
  v_max_id bigint := 0;
  v_min_row integer := 0;
  v_max_row integer := 0;
BEGIN
  BEGIN
    PERFORM set_config('statement_timeout', '30000', true);
  EXCEPTION WHEN OTHERS THEN NULL;
  END;

  SELECT
    d.id,
    COALESCE(p_dataset_version, d.current_version, 1),
    COALESCE(dv.total_rows, d.total_rows, 0)
  INTO v_resolved_id, v_version, v_expected
  FROM public.datasets d
  LEFT JOIN public.dataset_versions dv
    ON dv.dataset_id = d.id AND dv.version_number = COALESCE(p_dataset_version, d.current_version, 1)
  WHERE d.id = p_dataset_id OR d.legacy_absa_dataset_id = p_dataset_id
  LIMIT 1;

  v_resolved_id := COALESCE(v_resolved_id, p_dataset_id);
  v_version := COALESCE(v_version, p_dataset_version, 1);

  SELECT
    COUNT(*)::bigint,
    COUNT(DISTINCT row_number)::bigint,
    COALESCE(MIN(id), 0)::bigint,
    COALESCE(MAX(id), 0)::bigint,
    COALESCE(MIN(row_number), 0)::integer,
    COALESCE(MAX(row_number), 0)::integer
  INTO v_actual, v_distinct, v_min_id, v_max_id, v_min_row, v_max_row
  FROM public.absa_dataset_rows
  WHERE dataset_id = v_resolved_id
    AND dataset_version = v_version;

  RETURN jsonb_build_object(
    'dataset_id', v_resolved_id,
    'dataset_version', v_version,
    'expected_total_rows', v_expected,
    'actual_row_count', v_actual,
    'distinct_row_count', v_distinct,
    'min_id', v_min_id,
    'max_id', v_max_id,
    'min_row_number', v_min_row,
    'max_row_number', v_max_row,
    'has_duplicates', (v_actual > v_distinct),
    'has_gaps', (v_actual > 0 AND (v_min_row <> 1 OR v_max_row <> v_actual)),
    'is_complete', (v_actual > 0 AND v_actual >= v_expected AND v_actual = v_distinct AND v_min_row = 1 AND v_max_row = v_actual)
  );
END;
$$;

-- RPC 6: Pembacaan keyset pagination berbasis ID (mengembalikan 1 JSONB agar aman melewati batas 1000-row REST tanpa OFFSET)
CREATE OR REPLACE FUNCTION public.fetch_absa_dataset_rows_json_page(
  p_dataset_id uuid,
  p_dataset_version integer DEFAULT 1,
  p_last_id bigint DEFAULT 0,
  p_max_id bigint DEFAULT NULL,
  p_limit integer DEFAULT 2000
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_limit integer := LEAST(GREATEST(COALESCE(p_limit, 2000), 1), 5000);
  v_rows jsonb := '[]'::jsonb;
  v_count integer := 0;
  v_last_id bigint := p_last_id;
BEGIN
  BEGIN
    PERFORM set_config('statement_timeout', '60000', true);
  EXCEPTION WHEN OTHERS THEN NULL;
  END;

  WITH page AS (
    SELECT
      r.id,
      r.row_number,
      r.comment,
      r.preprocess,
      r.sentiment,
      r.aspect,
      r.is_duplicate
    FROM public.absa_dataset_rows r
    WHERE r.dataset_id = p_dataset_id
      AND r.dataset_version = COALESCE(p_dataset_version, 1)
      AND r.id > COALESCE(p_last_id, 0)
      AND (p_max_id IS NULL OR r.id <= p_max_id)
    ORDER BY r.id ASC
    LIMIT v_limit
  )
  SELECT
    COALESCE(jsonb_agg(
      jsonb_build_object(
        'id', p.id,
        'row_number', p.row_number,
        'comment', p.comment,
        'preprocess', p.preprocess,
        'sentiment', p.sentiment,
        'aspect', p.aspect,
        'is_duplicate', p.is_duplicate
      )
      ORDER BY p.id ASC
    ), '[]'::jsonb),
    COUNT(*)::integer,
    COALESCE(MAX(p.id), p_last_id)
  INTO v_rows, v_count, v_last_id
  FROM page p;

  RETURN jsonb_build_object(
    'rows', v_rows,
    'count', v_count,
    'last_id', v_last_id,
    'has_more', (v_count = v_limit)
  );
END;
$$;

-- RPC 7: Batch upsert aman & idempoten pada absa_dataset_rows berdasarkan (dataset_id, dataset_version, row_number)
CREATE OR REPLACE FUNCTION public.upsert_absa_dataset_rows_batch(
  p_dataset_id uuid,
  p_dataset_version integer DEFAULT 1,
  p_rows jsonb DEFAULT '[]'::jsonb
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_version integer := GREATEST(COALESCE(p_dataset_version, 1), 1);
  v_upserted integer := 0;
  v_max_row integer := 0;
BEGIN
  BEGIN
    PERFORM set_config('statement_timeout', '120000', true);
  EXCEPTION WHEN OTHERS THEN NULL;
  END;

  IF p_rows IS NULL OR jsonb_typeof(p_rows) <> 'array' OR jsonb_array_length(p_rows) = 0 THEN
    RETURN jsonb_build_object('upserted_count', 0, 'max_row_number', 0);
  END IF;

  WITH upserted AS (
    INSERT INTO public.absa_dataset_rows (
      dataset_id,
      dataset_version,
      row_number,
      comment,
      preprocess,
      sentiment,
      aspect,
      is_duplicate
    )
    SELECT DISTINCT ON (src.row_number)
      p_dataset_id,
      v_version,
      src.row_number,
      COALESCE(src.comment, ''),
      COALESCE(src.preprocess, ''),
      COALESCE(src.sentiment, ''),
      COALESCE(src.aspect, ''),
      COALESCE(src.is_duplicate, false)
    FROM jsonb_to_recordset(p_rows) AS src(
      row_number integer,
      comment text,
      preprocess text,
      sentiment text,
      aspect text,
      is_duplicate boolean
    )
    WHERE src.row_number IS NOT NULL AND src.row_number > 0
    ORDER BY src.row_number
    ON CONFLICT (dataset_id, dataset_version, row_number)
    DO UPDATE SET
      comment = EXCLUDED.comment,
      preprocess = EXCLUDED.preprocess,
      sentiment = EXCLUDED.sentiment,
      aspect = EXCLUDED.aspect,
      is_duplicate = EXCLUDED.is_duplicate
    RETURNING row_number
  )
  SELECT COUNT(*)::integer, COALESCE(MAX(row_number), 0)::integer
  INTO v_upserted, v_max_row
  FROM upserted;

  RETURN jsonb_build_object(
    'upserted_count', v_upserted,
    'max_row_number', v_max_row
  );
END;
$$;

-- RPC 8: Validasi akhir jumlah baris absa_dataset_rows & sinkronisasi metadata datasets
CREATE OR REPLACE FUNCTION public.validate_absa_dataset_rows_integrity(
  p_dataset_id uuid,
  p_dataset_version integer DEFAULT 1,
  p_expected_rows integer DEFAULT 0
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_stats jsonb;
  v_actual bigint;
  v_distinct bigint;
  v_min_row integer;
  v_max_row integer;
  v_valid boolean;
BEGIN
  v_stats := public.get_absa_dataset_rows_stats(p_dataset_id, p_dataset_version);
  v_actual := (v_stats->>'actual_row_count')::bigint;
  v_distinct := (v_stats->>'distinct_row_count')::bigint;
  v_min_row := (v_stats->>'min_row_number')::integer;
  v_max_row := (v_stats->>'max_row_number')::integer;

  v_valid := (
    v_actual = p_expected_rows
    AND v_distinct = p_expected_rows
    AND (p_expected_rows = 0 OR (v_min_row = 1 AND v_max_row = p_expected_rows))
  );

  IF v_valid THEN
    UPDATE public.datasets
    SET rows_synced = v_actual::integer
    WHERE id = p_dataset_id;

    UPDATE public.absa_datasets
    SET rows_synced = v_actual::integer
    WHERE id = p_dataset_id;
  END IF;

  RETURN v_stats || jsonb_build_object(
    'expected_rows', p_expected_rows,
    'is_valid', v_valid
  );
END;
$$;

-- ============================================================================
-- BAGIAN G: HAK AKSES TABEL, FUNGSI & SEQUENCE UNTUK PERAN ANON & AUTHENTICATED
-- ============================================================================

GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.absa_datasets TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.absa_dataset_rows TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.absa_training_runs TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.datasets TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.dataset_files TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.dataset_versions TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.training_configurations TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.training_sessions TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.trained_models TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.model_metrics TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.dataset_deletion_logs TO anon, authenticated;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.inspect_dataset_dependencies(uuid) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.delete_dataset_completely(uuid, boolean) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.delete_dataset_safely(uuid, boolean) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.verify_dataset_completely_deleted(uuid) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.inspect_model_dependencies(uuid) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.delete_model_safely(uuid) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.get_absa_dataset_rows_stats(uuid, integer) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.fetch_absa_dataset_rows_json_page(uuid, integer, bigint, bigint, integer) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.upsert_absa_dataset_rows_batch(uuid, integer, jsonb) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.validate_absa_dataset_rows_integrity(uuid, integer, integer) TO anon, authenticated;

-- ============================================================================
-- BAGIAN H: PUBLIKASI SUPABASE REALTIME UNTUK SINKRONISASI DASHBOARD LANGSUNG
-- ============================================================================

DO $$
DECLARE
  v_tbl text;
BEGIN
  IF EXISTS (SELECT 1 FROM pg_publication WHERE pubname = 'supabase_realtime') THEN
    FOREACH v_tbl IN ARRAY ARRAY[
      'datasets',
      'absa_datasets',
      'trained_models',
      'training_sessions',
      'absa_training_runs'
    ]
    LOOP
      IF NOT EXISTS (
        SELECT 1
        FROM pg_publication_tables
        WHERE pubname = 'supabase_realtime'
          AND schemaname = 'public'
          AND tablename = v_tbl
      ) THEN
        EXECUTE format('ALTER PUBLICATION supabase_realtime ADD TABLE public.%I', v_tbl);
      END IF;
    END LOOP;
  END IF;
END $$;

-- ============================================================================
-- BAGIAN I: BACKEND TRAINING JOBS & CHECKPOINT PERSISTENCE (IDEMPOTENT)
-- ============================================================================

CREATE TABLE IF NOT EXISTS public.training_jobs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  dataset_id uuid,
  dataset_version integer NOT NULL DEFAULT 1,
  dataset_name text NOT NULL DEFAULT '',
  model_name text,
  backend text NOT NULL DEFAULT 'node_sparse_lstm',
  status text NOT NULL DEFAULT 'queued'
    CHECK (status IN ('queued', 'loading_data', 'preprocessing', 'training', 'evaluating', 'saving', 'completed', 'cancelled', 'failed')),
  phase_message text NOT NULL DEFAULT 'Menunggu antrian training...',
  job_signature text NOT NULL DEFAULT '',
  random_seed integer NOT NULL DEFAULT 42,
  sample_scope integer NOT NULL DEFAULT 0,
  split_mode text NOT NULL DEFAULT '80_10_10',
  config jsonb NOT NULL DEFAULT '{}'::jsonb,
  preprocessing_config jsonb NOT NULL DEFAULT '{}'::jsonb,
  total_dataset_rows integer NOT NULL DEFAULT 0,
  valid_rows integer NOT NULL DEFAULT 0,
  selected_rows integer NOT NULL DEFAULT 0,
  loaded_rows integer NOT NULL DEFAULT 0,
  train_size integer NOT NULL DEFAULT 0,
  val_size integer NOT NULL DEFAULT 0,
  test_size integer NOT NULL DEFAULT 0,
  skipped_breakdown jsonb NOT NULL DEFAULT '{}'::jsonb,
  progress_pct double precision NOT NULL DEFAULT 0,
  batches_loaded integer NOT NULL DEFAULT 0,
  total_batches_estimate integer NOT NULL DEFAULT 0,
  current_epoch integer NOT NULL DEFAULT 0,
  total_epochs integer NOT NULL DEFAULT 0,
  current_batch integer NOT NULL DEFAULT 0,
  total_batches integer NOT NULL DEFAULT 0,
  latest_loss double precision,
  latest_acc double precision,
  latest_val_loss double precision,
  latest_val_acc double precision,
  best_epoch integer,
  best_val_metric double precision,
  early_stopped_epoch integer,
  stop_reason text,
  stop_reason_message text,
  elapsed_ms double precision NOT NULL DEFAULT 0,
  eta_ms double precision,
  last_checkpoint_epoch integer,
  last_checkpoint_at timestamptz,
  checkpoint_path text,
  can_resume boolean NOT NULL DEFAULT false,
  history jsonb NOT NULL DEFAULT '[]'::jsonb,
  memory_rss_mb double precision,
  memory_free_mb double precision,
  saved_model_id uuid,
  error_message text,
  started_at timestamptz,
  completed_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_training_jobs_status_updated
  ON public.training_jobs (status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_training_jobs_dataset_ver_status
  ON public.training_jobs (dataset_id, dataset_version, status);
CREATE INDEX IF NOT EXISTS idx_training_jobs_signature_status
  ON public.training_jobs (job_signature, status);
CREATE INDEX IF NOT EXISTS idx_training_jobs_created_at
  ON public.training_jobs (created_at DESC);

ALTER TABLE public.training_jobs ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'training_jobs' AND policyname = 'training_jobs_select_policy'
  ) THEN
    CREATE POLICY training_jobs_select_policy
      ON public.training_jobs FOR SELECT TO anon, authenticated USING (true);
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'training_jobs' AND policyname = 'training_jobs_insert_policy'
  ) THEN
    CREATE POLICY training_jobs_insert_policy
      ON public.training_jobs FOR INSERT TO anon, authenticated WITH CHECK (true);
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'training_jobs' AND policyname = 'training_jobs_update_policy'
  ) THEN
    CREATE POLICY training_jobs_update_policy
      ON public.training_jobs FOR UPDATE TO anon, authenticated USING (true) WITH CHECK (true);
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'training_jobs' AND policyname = 'training_jobs_delete_policy'
  ) THEN
    CREATE POLICY training_jobs_delete_policy
      ON public.training_jobs FOR DELETE TO anon, authenticated USING (true);
  END IF;
END $$;

CREATE OR REPLACE FUNCTION public.set_training_jobs_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_training_jobs_updated_at ON public.training_jobs;
CREATE TRIGGER trg_training_jobs_updated_at
  BEFORE UPDATE ON public.training_jobs
  FOR EACH ROW
  EXECUTE FUNCTION public.set_training_jobs_updated_at();

GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.training_jobs TO anon, authenticated;

-- ============================================================================
-- BAGIAN J: TABEL model_predictions (SELURUH HASIL KLASIFIKASI DATA UJI)
-- ============================================================================
-- Menyimpan SELURUH baris hasil klasifikasi data uji per model (mis. 2.002 baris
-- penuh, tanpa batas 10/200/1.000 baris) agar dapat dibaca ulang via keyset
-- pagination saat memuat Model & Riwayat Training Tersimpan (Supabase).

ALTER TABLE public.trained_models
  ADD COLUMN IF NOT EXISTS predictions_storage_path text;

ALTER TABLE public.trained_models
  ADD COLUMN IF NOT EXISTS predictions_count integer NOT NULL DEFAULT 0;

CREATE TABLE IF NOT EXISTS public.model_predictions (
  id bigserial PRIMARY KEY,
  model_id uuid NOT NULL REFERENCES public.trained_models(id) ON DELETE CASCADE,
  dataset_id uuid REFERENCES public.datasets(id) ON DELETE CASCADE,
  test_index integer NOT NULL,
  row_number integer NOT NULL DEFAULT 1,
  review text NOT NULL DEFAULT '',
  processed_text text NOT NULL DEFAULT '',
  aspect text NOT NULL DEFAULT '',
  actual_sentiment text NOT NULL DEFAULT '',
  predicted_sentiment text NOT NULL DEFAULT '',
  confidence double precision NOT NULL DEFAULT 0,
  is_correct boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT uq_model_predictions_model_test_idx UNIQUE (model_id, test_index)
);

CREATE INDEX IF NOT EXISTS idx_model_predictions_model_id_keyset
  ON public.model_predictions (model_id, id);

CREATE INDEX IF NOT EXISTS idx_model_predictions_model_test_index
  ON public.model_predictions (model_id, test_index);

CREATE INDEX IF NOT EXISTS idx_model_predictions_model_is_correct
  ON public.model_predictions (model_id, is_correct);

CREATE INDEX IF NOT EXISTS idx_model_predictions_model_aspect
  ON public.model_predictions (model_id, aspect);

CREATE INDEX IF NOT EXISTS idx_model_predictions_dataset_id
  ON public.model_predictions (dataset_id);

ALTER TABLE public.model_predictions ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'model_predictions' AND policyname = 'model_predictions_select_policy'
  ) THEN
    CREATE POLICY model_predictions_select_policy
      ON public.model_predictions FOR SELECT TO anon, authenticated USING (true);
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'model_predictions' AND policyname = 'model_predictions_insert_policy'
  ) THEN
    CREATE POLICY model_predictions_insert_policy
      ON public.model_predictions FOR INSERT TO anon, authenticated WITH CHECK (true);
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'model_predictions' AND policyname = 'model_predictions_update_policy'
  ) THEN
    CREATE POLICY model_predictions_update_policy
      ON public.model_predictions FOR UPDATE TO anon, authenticated USING (true) WITH CHECK (true);
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM pg_policies
    WHERE schemaname = 'public' AND tablename = 'model_predictions' AND policyname = 'model_predictions_delete_policy'
  ) THEN
    CREATE POLICY model_predictions_delete_policy
      ON public.model_predictions FOR DELETE TO anon, authenticated USING (true);
  END IF;
END $$;

GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.model_predictions TO anon, authenticated;
GRANT USAGE, SELECT ON SEQUENCE public.model_predictions_id_seq TO anon, authenticated;

-- RPC statistik akurat seluruh hasil klasifikasi data uji per model
CREATE OR REPLACE FUNCTION public.get_model_predictions_stats(p_model_id uuid)
RETURNS jsonb
LANGUAGE sql
STABLE
SECURITY INVOKER
AS $$
  SELECT jsonb_build_object(
    'model_id', p_model_id,
    'total_rows', COUNT(*)::bigint,
    'correct_count', COUNT(*) FILTER (WHERE is_correct)::bigint,
    'incorrect_count', COUNT(*) FILTER (WHERE NOT is_correct)::bigint,
    'accuracy', CASE
      WHEN COUNT(*) > 0
      THEN (COUNT(*) FILTER (WHERE is_correct))::double precision / COUNT(*)::double precision
      ELSE 0::double precision
    END
  )
  FROM public.model_predictions
  WHERE model_id = p_model_id;
$$;

-- RPC upsert batch hasil klasifikasi data uji (aman, idempotent, tanpa duplikasi)
CREATE OR REPLACE FUNCTION public.upsert_model_predictions_batch(
  p_model_id uuid,
  p_dataset_id uuid,
  p_rows jsonb
)
RETURNS jsonb
LANGUAGE plpgsql
SECURITY INVOKER
AS $$
DECLARE
  v_upserted integer := 0;
BEGIN
  IF p_rows IS NULL OR jsonb_typeof(p_rows) <> 'array' OR jsonb_array_length(p_rows) = 0 THEN
    RETURN jsonb_build_object('model_id', p_model_id, 'upserted_count', 0);
  END IF;

  INSERT INTO public.model_predictions (
    model_id,
    dataset_id,
    test_index,
    row_number,
    review,
    processed_text,
    aspect,
    actual_sentiment,
    predicted_sentiment,
    confidence,
    is_correct
  )
  SELECT
    p_model_id,
    p_dataset_id,
    x.test_index,
    COALESCE(x.row_number, x.test_index + 1),
    COALESCE(x.review, ''),
    COALESCE(x.processed_text, ''),
    COALESCE(x.aspect, ''),
    COALESCE(x.actual_sentiment, ''),
    COALESCE(x.predicted_sentiment, ''),
    COALESCE(x.confidence, 0),
    COALESCE(
      x.is_correct,
      (COALESCE(x.actual_sentiment, '') <> '' AND x.actual_sentiment = COALESCE(x.predicted_sentiment, ''))
    )
  FROM jsonb_to_recordset(p_rows) AS x(
    test_index integer,
    row_number integer,
    review text,
    processed_text text,
    aspect text,
    actual_sentiment text,
    predicted_sentiment text,
    confidence double precision,
    is_correct boolean
  )
  ON CONFLICT (model_id, test_index) DO UPDATE SET
    dataset_id = EXCLUDED.dataset_id,
    row_number = EXCLUDED.row_number,
    review = EXCLUDED.review,
    processed_text = EXCLUDED.processed_text,
    aspect = EXCLUDED.aspect,
    actual_sentiment = EXCLUDED.actual_sentiment,
    predicted_sentiment = EXCLUDED.predicted_sentiment,
    confidence = EXCLUDED.confidence,
    is_correct = EXCLUDED.is_correct;

  GET DIAGNOSTICS v_upserted = ROW_COUNT;

  RETURN jsonb_build_object(
    'model_id', p_model_id,
    'upserted_count', v_upserted
  );
END;
$$;

GRANT EXECUTE ON FUNCTION public.get_model_predictions_stats(uuid) TO anon, authenticated;
GRANT EXECUTE ON FUNCTION public.upsert_model_predictions_batch(uuid, uuid, jsonb) TO anon, authenticated;

-- Daftarkan model_predictions ke publication supabase_realtime jika tersedia
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_publication WHERE pubname = 'supabase_realtime') THEN
    IF NOT EXISTS (
      SELECT 1 FROM pg_publication_tables
      WHERE pubname = 'supabase_realtime'
        AND schemaname = 'public'
        AND tablename = 'model_predictions'
    ) THEN
      ALTER PUBLICATION supabase_realtime ADD TABLE public.model_predictions;
    END IF;
  END IF;
END $$;


